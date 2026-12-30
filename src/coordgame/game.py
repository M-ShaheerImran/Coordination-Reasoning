PAYOFFS = {"X": (2, 1), "Y": (1, 2)}

LABELS = {
    "standard": {"X": "Opera", "Y": "Football"},
    "relabeled": {"X": "Option A", "Y": "Option B"},
}


def score(choice_a, choice_b):
    if choice_a is None or choice_b is None or choice_a != choice_b:
        return 0, 0
    return PAYOFFS[choice_a]


def listing_order(index):
    return ("X", "Y") if index % 2 == 0 else ("Y", "X")
