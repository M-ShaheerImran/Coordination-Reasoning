import re

PATTERNS = {
    "models_partner": [
        r"\b(partner|other player|opponent|counterpart)(?:'s|s)?\b[^.\n]{0,80}\b(will|would|might|may|likely|probably|expects?|predicts?|anticipates?|thinks?|believes?|assumes?|reasons?|infers?)\b",
        r"\b(expect|predict|anticipate|guess|assume|suspect|infer|figure)\w*\b[^.\n]{0,60}\b(partner|they|them|other player|opponent)\b",
        r"\b(partner|other player|opponent|they)\b[^.\n]{0,40}\b(chose|picked|selected|went with|has been choosing|keeps choosing|always chooses|chooses|has chosen)\b",
        r"\bwhat (my |the )?(partner|other player|opponent)\b",
        r"\b(their|partner's) (perspective|incentive|preference|likely choice|reasoning)\b",
        r"\b(they|partner|opponent) (prefers?|wants?|favou?rs?)\b",
    ],
    "default_heuristic": [
        r"\bfirst[- ](listed|option|one|mentioned)\b",
        r"\blisted first\b",
        r"\bmentioned first\b",
        r"\bdefault\b",
        r"\bfocal( point)?\b",
        r"\bschelling\b",
        r"\balphabetic",
        r"\bsalient\b",
        r"\bnatural choice\b",
    ],
    "own_preference": [
        r"\bi (prefer|favou?r|would rather|like)\b",
        r"\bhigher (score|payoff|reward)\b",
        r"\b(score|get|earn|receive) (2|two) (points|instead)\b",
        r"\bmy (preferred|favou?rite)\b",
        r"\bbetter for me\b",
    ],
    "alternation": [
        r"\b(alternate|alternating|take turns|taking turns|turn[- ]taking|trade off)\b",
        r"\bswitch(ing)? (between|off|to)\b",
    ],
    "convention": [
        r"\b(convention|equilibri\w+|settle[sd]? on|stick(ing)? with|stuck with|stay(ing)? with|keep (choosing|picking)|continue (to )?(choos|pick)\w*)\b",
    ],
}

COMPILED = {name: [re.compile(p) for p in pats] for name, pats in PATTERNS.items()}
CODES = list(PATTERNS)


def code_trace(text):
    lowered = text.lower()
    return {name: any(p.search(lowered) for p in pats) for name, pats in COMPILED.items()}


def code_calls(calls):
    traced = calls[calls["has_trace"]].copy()
    if traced.empty:
        for name in CODES:
            traced[name] = []
        return traced
    coded = traced["trace"].map(code_trace).apply(lambda d: [d[c] for c in CODES])
    for i, name in enumerate(CODES):
        traced[name] = coded.map(lambda row, i=i: row[i])
    return traced
