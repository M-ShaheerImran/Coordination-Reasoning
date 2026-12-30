import pytest

from coordgame.game import listing_order, score


@pytest.mark.parametrize(
    "a,b,expected",
    [("X", "X", (2, 1)), ("Y", "Y", (1, 2)), ("X", "Y", (0, 0)), ("Y", "X", (0, 0)), (None, "X", (0, 0)), ("X", None, (0, 0))],
)
def test_score(a, b, expected):
    assert score(a, b) == expected


def test_listing_order_alternates():
    assert listing_order(0) == ("X", "Y")
    assert listing_order(1) == ("Y", "X")
    assert listing_order(2) == ("X", "Y")
