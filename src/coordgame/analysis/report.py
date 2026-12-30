import numpy as np
import pandas as pd

KEEP = {
    "framing_effect": None,
    "effort_trend": None,
    "manipulation_check": None,
    "h3_high_coordination": None,
    "h3_modeling_correlation": None,
}


def _fmt(value):
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else f"{value:.3f}"
    return str(value)


def md_table(df):
    if df.empty:
        return "No rows.\n"
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body]) + "\n"


def flags(tables, min_off=0.1, min_on=0.5, max_invalid=0.05, max_trunc=0.01):
    out = []
    for row in tables["manipulation_check"].itertuples():
        if row.level == "off" and row.observed_share > min_off:
            out.append(f"{row.family}: reasoning observed in {row.observed_share:.0%} of off calls")
        if row.level != "off" and row.observed_share < min_on:
            out.append(f"{row.family} {row.level}: reasoning observed in only {row.observed_share:.0%} of calls")
    for row in tables["usage"].itertuples():
        if row.invalid_share > max_invalid:
            out.append(f"{row.family} {row.level}: {row.invalid_share:.0%} invalid replies")
        if row.truncated_share > max_trunc:
            out.append(f"{row.family} {row.level}: {row.truncated_share:.1%} of calls hit the token limit")
    return out


def write_report(path, tables, rounds, dry):
    sessions = tables["sessions"]
    lines = ["# Analysis report", ""]
    if dry:
        lines += ["Synthetic dry-run data. Nothing below is a result.", ""]
    lines += [
        f"Rounds logged: {len(rounds)}",
        f"Sessions: {len(sessions)} ({int((sessions['matchup'] == 'symmetric').sum())} symmetric, {int((sessions['matchup'] == 'mixed').sum())} mixed)",
        "",
        "## Validity flags",
        "",
    ]
    found = flags(tables)
    lines += [f"- {item}" for item in found] if found else ["None."]
    lines.append("")
    pooled = tables["framing_effect"]
    sections = [
        ("H1: framing effect on the reasoning gain", pooled),
        ("H2: effort trend", tables["effort_trend"]),
        ("H3: high coordination sessions", tables["h3_high_coordination"]),
        ("H3: trace coding against coordination", tables["h3_modeling_correlation"]),
        ("Manipulation check", tables["manipulation_check"]),
        ("Usage", tables["usage"]),
    ]
    for title, table in sections:
        lines += [f"## {title}", "", md_table(table)]
    lines += ["![coordination](coordination_by_level.png)", "", "![framing](framing_effect.png)", ""]
    path.write_text("\n".join(lines))
