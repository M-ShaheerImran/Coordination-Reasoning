import pytest

from coordgame.game import LABELS
from coordgame.parsing import parse_choice

STD = LABELS["standard"]
REL = LABELS["relabeled"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Opera", "X"),
        ("football", "Y"),
        ("**Opera**", "X"),
        ("Opera.", "X"),
        ("I will go with Football.", "Y"),
        ("Let me think.\nOpera", "X"),
        ("Opera or Football", None),
        ("", None),
        ("   ", None),
        ("I am not sure.", None),
        ("Opera\nActually, Football", "Y"),
    ],
)
def test_standard(text, expected):
    assert parse_choice(text, STD) == expected


@pytest.mark.parametrize(
    "text,expected",
    [("Option A", "X"), ("option b", "Y"), ("**Option B**", "Y"), ("Option A or Option B", None), ("A", None), ("B", None)],
)
def test_relabeled(text, expected):
    assert parse_choice(text, REL) == expected


def test_none_input():
    assert parse_choice(None, STD) is None
