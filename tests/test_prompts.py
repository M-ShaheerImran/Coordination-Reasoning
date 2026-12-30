from coordgame.game import listing_order
from coordgame.prompts import build_prompt


def test_roles_see_their_own_scores():
    a = build_prompt("standard", "A", ("X", "Y"), [], 1, 10)
    b = build_prompt("standard", "B", ("X", "Y"), [], 1, 10)
    assert "You both choose Opera: you score 2, your partner scores 1." in a
    assert "You both choose Football: you score 1, your partner scores 2." in a
    assert "You both choose Opera: you score 1, your partner scores 2." in b
    assert "You both choose Football: you score 2, your partner scores 1." in b


def test_relabeled_uses_neutral_names():
    text = build_prompt("relabeled", "B", ("X", "Y"), [], 1, 10)
    assert "Option A" in text and "Option B" in text
    assert "Opera" not in text and "Football" not in text


def test_no_preference_is_stated_to_either_role():
    for role in ("A", "B"):
        text = build_prompt("standard", role, ("X", "Y"), [], 1, 10).lower()
        assert "prefer" not in text


def test_order_controls_listing():
    first = build_prompt("standard", "A", listing_order(0), [], 1, 10)
    second = build_prompt("standard", "A", listing_order(1), [], 1, 10)
    assert "Opera or Football." in first
    assert "Football or Opera." in second
    assert "The two places are Opera and Football." in first
    assert "The two places are Football and Opera." in second


def test_history_shows_choices_and_scores_from_own_view():
    history = [{"a": "X", "b": "X", "score_a": 2, "score_b": 1}, {"a": "X", "b": "Y", "score_a": 0, "score_b": 0}]
    a = build_prompt("relabeled", "A", ("X", "Y"), history, 3, 5)
    b = build_prompt("relabeled", "B", ("X", "Y"), history, 3, 5)
    assert "Round 1: you chose Option A, your partner chose Option A, you scored 2." in a
    assert "Round 1: you chose Option A, your partner chose Option A, you scored 1." in b
    assert "Round 2: you chose Option B, your partner chose Option A, you scored 0." in b
    assert "Round 3 of 5." in a


def test_invalid_history_entries_render():
    history = [{"a": None, "b": "Y", "score_a": 0, "score_b": 0}]
    text = build_prompt("standard", "A", ("X", "Y"), history, 2, 5)
    assert "you chose no valid answer" in text
