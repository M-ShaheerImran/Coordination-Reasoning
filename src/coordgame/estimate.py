import numpy as np
import pandas as pd

from . import logging_io as lio
from .runner import plan_sessions


def plan_table(exp):
    rows = []
    for session in plan_sessions(exp):
        rows.append({"family": session.family, "sessions": 1, "calls": 2 * exp.rounds})
    table = pd.DataFrame(rows).groupby("family").sum().reset_index()
    order = {f.name: i for i, f in enumerate(exp.families)}
    return table.sort_values("family", key=lambda col: col.map(order)).reset_index(drop=True)


def usage_model(pilot_dir):
    rows = lio.read_jsonl(f"{pilot_dir}/{lio.ROUNDS}")
    if not rows:
        raise ValueError(f"no rounds in {pilot_dir}")
    df = pd.DataFrame(rows)
    parts = []
    for role in ("a", "b"):
        parts.append(
            pd.DataFrame(
                {
                    "family": df["family"],
                    "round": df["round"],
                    "input": df[f"input_tokens_{role}"],
                    "output": df[f"output_tokens_{role}"],
                }
            )
        )
    calls = pd.concat(parts)
    model = {}
    for family, group in calls.groupby("family"):
        rounds = group["round"].to_numpy(float)
        if len(set(rounds)) > 1:
            slope, intercept = np.polyfit(rounds, group["input"].to_numpy(float), 1)
        else:
            slope, intercept = 0.0, float(group["input"].mean())
        model[family] = {
            "input_intercept": float(intercept),
            "input_slope": float(slope),
            "output_mean": float(group["output"].mean()),
        }
    return model


def estimate(exp, pilot_dir=None):
    table = plan_table(exp)
    if not pilot_dir:
        return table
    model = usage_model(pilot_dir)
    inputs, outputs, costs = [], [], []
    for _, row in table.iterrows():
        spec = model.get(row["family"])
        if spec is None:
            inputs.append(np.nan)
            outputs.append(np.nan)
            costs.append(np.nan)
            continue
        per_round = sum(spec["input_intercept"] + spec["input_slope"] * r for r in range(1, exp.rounds + 1))
        sessions = row["sessions"]
        total_in = 2 * sessions * per_round
        total_out = row["calls"] * spec["output_mean"]
        inputs.append(total_in)
        outputs.append(total_out)
        price = exp.family(row["family"]).price
        costs.append(
            (total_in * price["input"] + total_out * price["output"]) / 1e6 if price else np.nan
        )
    table["input_tokens"] = np.round(inputs)
    table["output_tokens"] = np.round(outputs)
    table["cost"] = np.round(costs, 2)
    return table
