from pathlib import Path

from .load import calls_table, load_run, sessions_table
from .plots import coordination_by_level, framing_effect_plot
from .report import write_report
from .tables import HIGH, build_all


def run_analysis(run_dir, threshold=HIGH):
    rounds, design, dry = load_run(run_dir)
    calls = calls_table(rounds)
    sessions = sessions_table(rounds, calls)
    tables, coded = build_all(rounds, calls, sessions, design, threshold)
    out = Path(run_dir) / "analysis"
    out.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    coordination_by_level(tables["cell_summary"], design, out / "coordination_by_level.png", dry)
    if not tables["framing_effect"].empty:
        framing_effect_plot(tables["framing_effect"], out / "framing_effect.png", dry)
    write_report(out / "report.md", tables, rounds, dry)
    return out, tables


def coding_sheet(run_dir, per_cell=10, seed=0):
    from .tables import code_calls

    rounds, design, dry = load_run(run_dir)
    calls = calls_table(rounds)
    coded = code_calls(calls)
    if coded.empty:
        raise ValueError("no reasoning traces in this run")
    parts = []
    for _, group in coded.groupby(["family", "level", "framing"], sort=False):
        parts.append(group.sample(min(per_cell, len(group)), random_state=seed))
    import pandas as pd

    sheet = pd.concat(parts, ignore_index=True)
    sheet = sheet[
        ["session_key", "round", "role", "family", "level", "framing", "choice", "trace"]
        + ["models_partner", "default_heuristic", "own_preference", "alternation", "convention"]
    ].rename(columns={c: f"auto_{c}" for c in ["models_partner", "default_heuristic", "own_preference", "alternation", "convention"]})
    for column in ("models_partner", "default_heuristic", "own_preference", "other", "notes"):
        sheet[f"manual_{column}"] = ""
    out = Path(run_dir) / "analysis"
    out.mkdir(exist_ok=True)
    path = out / "coding_sheet.csv"
    sheet.to_csv(path, index=False)
    return path
