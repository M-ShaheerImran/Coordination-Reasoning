import json
import os
import threading
from collections import Counter
from pathlib import Path

ROUNDS = "rounds.jsonl"
ERRORS = "errors.jsonl"
DESIGN = "design.json"


class Sink:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, row):
        line = json.dumps(row, ensure_ascii=False)
        with self.lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def prune_incomplete(path, rounds):
    rows = read_jsonl(path)
    counts = Counter(r["session_key"] for r in rows)
    keep = [r for r in rows if counts[r["session_key"]] == rounds]
    complete = {k for k, n in counts.items() if n == rounds}
    dropped = len(rows) - len(keep)
    if dropped or (Path(path).exists() and len(rows) != _line_count(path)):
        tmp = Path(str(path) + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for row in keep:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    return complete, dropped


def _line_count(path):
    with Path(path).open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def register_design(path, design):
    path = Path(path)
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["global"] != design["global"]:
            raise RuntimeError("global settings differ from the existing run in " + str(path.parent))
        for name, spec in design["families"].items():
            if name in stored["families"] and stored["families"][name] != spec:
                raise RuntimeError(f"family {name} differs from the existing run in {path.parent}")
        stored["families"].update(design["families"])
        design = stored
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(design, indent=2))
    return design
