import re


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parse_choice(text, labels):
    if not text or not text.strip():
        return None
    norm = {key: _norm(label) for key, label in labels.items()}
    whole = _norm(text)
    for key, label in norm.items():
        if whole == label:
            return key
    lines = [line for line in text.strip().splitlines() if line.strip()]
    last = _norm(lines[-1])
    found = [key for key, label in norm.items() if re.search(rf"\b{re.escape(label)}\b", last)]
    return found[0] if len(found) == 1 else None
