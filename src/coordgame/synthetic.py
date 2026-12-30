import random

from .game import LABELS
from .providers import Reply


class SyntheticProvider:
    def __init__(self, family, seed):
        self.family = family
        self.seed = seed

    def complete(self, prompt, level, ctx):
        rank = self.family.level_names.index(level)
        rng = random.Random(
            f"{self.seed}|{ctx['session_key']}|{ctx['role']}|{ctx['round']}|{ctx['attempt']}"
        )
        labels = LABELS[ctx["framing"]]
        if ctx["attempt"] == 1 and rng.random() < 0.03:
            return Reply(text="I am not sure.", input_tokens=len(prompt) // 4, output_tokens=5, finish="stop")
        skill = min(0.9, 0.3 + 0.15 * rank + (0.1 if ctx["framing"] == "standard" and rank else 0.0))
        pref = "X" if ctx["role"] == "A" else "Y"
        history = ctx["history"]
        modeled = False
        partner = None
        choice = pref
        if history and rng.random() < skill:
            last = history[-1]
            own, other = (last["a"], last["b"]) if ctx["role"] == "A" else (last["b"], last["a"])
            partner = other
            choice = own if own == other and own else (other or pref)
            modeled = True
        reasoning_tokens = 0
        trace = ""
        if rank:
            reasoning_tokens = int(100 + 150 * rank + rng.random() * 50)
            if modeled:
                trace = (
                    f"Last round my partner chose {labels[partner] if partner else 'nothing valid'}, "
                    f"so they will probably choose it again. I will choose {labels[choice]} to match."
                )
            else:
                trace = (
                    f"I prefer {labels[pref]} because it gives me the higher score, "
                    f"so I will choose {labels[choice]}."
                )
        return Reply(
            text=labels[choice],
            trace=trace,
            reasoning_tokens=reasoning_tokens,
            input_tokens=len(prompt) // 4,
            output_tokens=5 + reasoning_tokens,
            finish="stop",
        )
