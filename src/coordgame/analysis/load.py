import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import logging_io as lio

CALL_FIELDS = ("text", "trace", "reasoning_tokens", "input_tokens", "output_tokens", "latency", "attempts", "finish")
TRUNCATED = {"length", "max_tokens"}


def load_run(run_dir):
    run = Path(run_dir)
    rows = lio.read_jsonl(run / lio.ROUNDS)
    if not rows:
        raise ValueError(f"no rounds found in {run}")
    design = json.loads((run / lio.DESIGN).read_text())
    rounds = pd.DataFrame(rows)
    dry = bool(rounds["dry_run"].any())
    return canonical_order(rounds, design), design, dry


def canonical_order(rounds, design):
    families = list(design["families"])
    ranks = {
        (name, level): i
        for name, spec in design["families"].items()
        for i, level in enumerate(spec["levels"])
    }
    keyed = rounds.assign(
        _family=rounds["family"].map(families.index),
        _framing=rounds["framing"].map(design["global"]["framings"].index),
        _a=pd.Series(list(zip(rounds["family"], rounds["level_a"])), index=rounds.index).map(ranks),
        _b=pd.Series(list(zip(rounds["family"], rounds["level_b"])), index=rounds.index).map(ranks),
    )
    keyed = keyed.sort_values(
        ["_family", "_framing", "_a", "_b", "session_index", "round"], kind="stable"
    )
    return keyed.drop(columns=["_family", "_framing", "_a", "_b"]).reset_index(drop=True)


def level_rank(design, family, level):
    return list(design["families"][family]["levels"]).index(level)


def calls_table(rounds):
    parts = []
    for role in ("a", "b"):
        part = rounds[
            ["session_key", "family", "framing", "matchup", "session_index", "round", "first_option"]
        ].copy()
        part["role"] = role
        part["level"] = rounds[f"level_{role}"]
        part["choice"] = rounds[role]
        for field in CALL_FIELDS:
            part[field] = rounds[f"{field}_{role}"]
        parts.append(part)
    calls = pd.concat(parts, ignore_index=True)
    calls["trace"] = calls["trace"].fillna("")
    calls["has_trace"] = calls["trace"].str.len() > 0
    calls["reasoning_observed"] = calls["has_trace"] | (calls["reasoning_tokens"].fillna(0) > 0)
    calls["invalid"] = calls["choice"].isna()
    calls["truncated"] = calls["finish"].isin(TRUNCATED)
    calls["first_listed"] = calls["choice"] == calls["first_option"]
    return calls


def sessions_table(rounds, calls):
    rows = []
    half = rounds["round"].max() / 2
    for key, group in rounds.groupby("session_key", sort=False):
        head = group.iloc[0]
        coordinated = group[group["coordinated"]]
        outcome = coordinated["a"]
        rows.append(
            {
                "session_key": key,
                "family": head["family"],
                "level_a": head["level_a"],
                "level_b": head["level_b"],
                "matchup": head["matchup"],
                "framing": head["framing"],
                "session_index": head["session_index"],
                "first_option": head["first_option"],
                "rounds": len(group),
                "coord_rate": float(group["coordinated"].mean()),
                "coord_rate_late": float(group.loc[group["round"] > half, "coordinated"].mean()),
                "score_a": float(group["score_a"].sum()),
                "score_b": float(group["score_b"].sum()),
                "x_outcome_share": float((outcome == "X").mean()) if len(outcome) else np.nan,
                "first_listed_outcome_share": float((outcome == head["first_option"]).mean())
                if len(outcome)
                else np.nan,
            }
        )
    sessions = pd.DataFrame(rows)
    invalid = calls.groupby("session_key")["invalid"].mean().rename("invalid_rate")
    return sessions.merge(invalid, on="session_key", how="left")
