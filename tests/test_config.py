from pathlib import Path

import pytest
import yaml

from coordgame.config import load_config, read_yaml

ROOT = Path(__file__).resolve().parents[1]


def test_experiment_config_loads():
    exp = load_config(ROOT / "config" / "experiment.yaml")
    names = [f.name for f in exp.families]
    assert names == ["claude", "gpt5", "deepseek", "qwen"]
    for fam in exp.families:
        assert fam.level_names[0] == "off"


def test_disabled_family_can_be_selected():
    exp = load_config(ROOT / "config" / "experiment.yaml", only=["qwen_8b"])
    assert [f.name for f in exp.families] == ["qwen_8b"]


def test_unknown_family_rejected():
    with pytest.raises(ValueError):
        load_config(ROOT / "config" / "experiment.yaml", only=["nope"])


def test_off_and_on_stay_strings():
    raw = read_yaml(ROOT / "config" / "experiment.yaml")
    assert list(raw["families"]["qwen"]["levels"]) == ["off", "on"]
    assert raw["families"]["qwen"]["levels"]["on"]["extra_body"]["enable_thinking"] is True
    assert raw["families"]["qwen"]["levels"]["off"]["extra_body"]["enable_thinking"] is False


def test_off_required(tmp_path):
    raw = read_yaml(ROOT / "config" / "dry_run.yaml")
    raw["families"]["qwen"]["levels"] = {"on": {}, "off": {}}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load_config(path)
