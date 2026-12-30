from pathlib import Path

import pytest

from coordgame.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def exp(tmp_path):
    return load_config(ROOT / "config" / "dry_run.yaml", sessions=2, out=tmp_path / "run")
