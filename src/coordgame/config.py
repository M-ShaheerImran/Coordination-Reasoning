from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

BOOL_TAG = "tag:yaml.org,2002:bool"


class _Loader(yaml.SafeLoader):
    pass


_Loader.yaml_implicit_resolvers = {
    key: [(tag, rx) for tag, rx in resolvers if tag != BOOL_TAG]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(BOOL_TAG, re.compile(r"^(?:true|false)$"), list("tf"))


def read_yaml(path):
    return yaml.load(Path(path).read_text(), Loader=_Loader)


PROVIDERS = ("anthropic", "openai", "deepseek", "qwen")
FRAMINGS = ("standard", "relabeled")


@dataclass(frozen=True)
class Family:
    name: str
    provider: str
    model: str
    levels: dict
    max_tokens: int
    base_url: str | None = None
    price: dict | None = None

    @property
    def level_names(self):
        return list(self.levels)


@dataclass(frozen=True)
class Experiment:
    families: tuple
    framings: tuple
    sessions_per_cell: int
    rounds: int
    max_retries: int
    concurrency: int
    max_errors: int
    seed: int
    mixed_matchups: bool
    output_dir: Path

    def family(self, name):
        for fam in self.families:
            if fam.name == name:
                return fam
        raise KeyError(name)

    def design(self):
        return {
            "global": {
                "rounds": self.rounds,
                "framings": list(self.framings),
                "mixed_matchups": self.mixed_matchups,
                "max_retries": self.max_retries,
            },
            "families": {
                f.name: {
                    "provider": f.provider,
                    "model": f.model,
                    "levels": f.levels,
                    "max_tokens": f.max_tokens,
                }
                for f in self.families
            },
        }


def _family(name, spec):
    provider = spec.get("provider")
    if provider not in PROVIDERS:
        raise ValueError(f"family {name}: provider must be one of {PROVIDERS}")
    levels = spec.get("levels") or {}
    if not levels or list(levels)[0] != "off":
        raise ValueError(f"family {name}: levels must start with 'off'")
    return Family(
        name=name,
        provider=provider,
        model=spec["model"],
        levels={k: dict(v or {}) for k, v in levels.items()},
        max_tokens=int(spec.get("max_tokens", 4096)),
        base_url=spec.get("base_url"),
        price=spec.get("price"),
    )


def load_config(path, sessions=None, only=None, out=None):
    raw = read_yaml(path)
    framings = tuple(raw.get("framings", FRAMINGS))
    for framing in framings:
        if framing not in FRAMINGS:
            raise ValueError(f"unknown framing: {framing}")
    names = set(raw["families"])
    if only:
        unknown = set(only) - names
        if unknown:
            raise ValueError(f"unknown families: {sorted(unknown)}")
    families = []
    for name, spec in raw["families"].items():
        selected = name in only if only else spec.get("enabled", True)
        if selected:
            families.append(_family(name, spec))
    if not families:
        raise ValueError("no families selected")
    return Experiment(
        families=tuple(families),
        framings=framings,
        sessions_per_cell=int(sessions or raw["sessions_per_cell"]),
        rounds=int(raw["rounds"]),
        max_retries=int(raw.get("max_retries", 2)),
        concurrency=int(raw.get("concurrency", 4)),
        max_errors=int(raw.get("max_errors", 5)),
        seed=int(raw.get("seed", 0)),
        mixed_matchups=bool(raw.get("mixed_matchups", False)),
        output_dir=Path(out or raw["output_dir"]),
    )
