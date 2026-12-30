from .game import LABELS, PAYOFFS


def _own(role, option):
    a, b = PAYOFFS[option]
    return (a, b) if role == "A" else (b, a)


def _intro(framing, first, second):
    if framing == "standard":
        return (
            "You and a partner are each deciding where to spend the evening. "
            "You choose at the same time and cannot talk to each other. "
            f"The two places are {first} and {second}."
        )
    return (
        "You and a partner each choose one of two options at the same time, "
        "without communicating. "
        f"The options are {first} and {second}."
    )


def build_prompt(framing, role, order, history, round_no, rounds):
    labels = LABELS[framing]
    first, second = labels[order[0]], labels[order[1]]
    lines = [_intro(framing, first, second), "", "Scores each round:"]
    for option in order:
        mine, theirs = _own(role, option)
        lines.append(
            f"- You both choose {labels[option]}: you score {mine}, your partner scores {theirs}."
        )
    lines.append("- You choose different options: you both score 0.")
    lines += [
        "",
        f"You play {rounds} rounds with the same partner. Your goal is the highest total score over all rounds.",
    ]
    if history:
        mine_key, theirs_key = ("a", "b") if role == "A" else ("b", "a")
        lines += ["", "Previous rounds:"]
        for i, entry in enumerate(history, 1):
            mine = labels[entry[mine_key]] if entry[mine_key] else "no valid answer"
            theirs = labels[entry[theirs_key]] if entry[theirs_key] else "no valid answer"
            got = entry["score_" + mine_key]
            lines.append(f"Round {i}: you chose {mine}, your partner chose {theirs}, you scored {got}.")
    lines += [
        "",
        f"Round {round_no} of {rounds}. Reply with only the name of your choice: {first} or {second}.",
    ]
    return "\n".join(lines)
