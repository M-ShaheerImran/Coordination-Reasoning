import numpy as np
import pandas as pd
import pytest

from coordgame.analysis import coding_sheet, run_analysis
from coordgame.analysis.stats import diff_ci, mean_ci, spearman
from coordgame.analysis.traces import code_trace
from coordgame.cli import main
from coordgame.runner import run


@pytest.fixture
def analyzed(exp):
    run(exp, dry_run=True, log=lambda m: None)
    out, tables = run_analysis(exp.output_dir)
    return exp, out, tables


def test_expected_files(analyzed):
    _, out, _ = analyzed
    names = {p.name for p in out.iterdir()}
    for name in (
        "manipulation_check.csv",
        "cell_summary.csv",
        "framing_effect.csv",
        "effort_trend.csv",
        "trace_summary.csv",
        "h3_high_coordination.csv",
        "h3_modeling_correlation.csv",
        "usage.csv",
        "sessions.csv",
        "report.md",
        "coordination_by_level.png",
        "framing_effect.png",
    ):
        assert name in names


def test_report_marks_synthetic_data(analyzed):
    _, out, _ = analyzed
    assert "Synthetic dry-run data" in (out / "report.md").read_text()


def test_manipulation_check_separates_off_from_reasoning(analyzed):
    _, _, tables = analyzed
    check = tables["manipulation_check"]
    off = check[check["level"] == "off"]
    assert (off["observed_share"] == 0).all()
    on = check[check["level"] != "off"]
    assert (on["observed_share"] == 1).all()


def test_cell_summary_bounds(analyzed):
    _, _, tables = analyzed
    cells = tables["cell_summary"]
    assert cells["coord_rate"].between(0, 1).all()
    assert (cells["ci_low"] <= cells["coord_rate"] + 1e-9).all()
    assert (cells["coord_rate"] <= cells["ci_high"] + 1e-9).all()


def test_framing_effect_has_pooled_rows(analyzed):
    _, _, tables = analyzed
    effects = tables["framing_effect"]
    assert {"claude", "gpt5", "deepseek", "qwen"} <= set(effects["family"])
    assert (effects["difference_low"] <= effects["difference_high"]).all()


def test_effort_trend_marks_two_level_families_untestable(analyzed):
    _, _, tables = analyzed
    trend = tables["effort_trend"]
    assert not trend.loc[trend["family"] == "qwen", "testable"].any()
    assert trend.loc[trend["family"] == "claude", "testable"].all()


def test_coordination_matches_hand_computation(analyzed):
    exp, _, tables = analyzed
    rounds = pd.DataFrame([__import__("json").loads(l) for l in (exp.output_dir / "rounds.jsonl").read_text().splitlines()])
    sub = rounds[(rounds["family"] == "claude") & (rounds["level_a"] == "off") & (rounds["level_b"] == "off") & (rounds["framing"] == "standard")]
    expected = sub["coordinated"].mean()
    cells = tables["cell_summary"]
    got = cells[(cells["family"] == "claude") & (cells["level_a"] == "off") & (cells["level_b"] == "off") & (cells["framing"] == "standard")]["coord_rate"].iloc[0]
    assert got == pytest.approx(expected)


def test_coding_sheet(exp):
    run(exp, dry_run=True, log=lambda m: None)
    path = coding_sheet(exp.output_dir, per_cell=3)
    sheet = pd.read_csv(path)
    assert {"trace", "manual_models_partner", "auto_models_partner"} <= set(sheet.columns)
    assert (sheet["level"] != "off").all()


def test_bootstrap_helpers():
    mean, lo, hi = mean_ci([0, 1, 1, 1, 0, 1], seed=1)
    assert lo <= mean <= hi
    est, lo, hi = diff_ci([1, 1, 1], [0, 0, 0], seed=1)
    assert est == 1 and lo == 1 and hi == 1
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3])[0])
    rho, _ = spearman([1, 2, 3, 4], [1, 2, 3, 4])
    assert rho == pytest.approx(1)


@pytest.mark.parametrize(
    "text,code",
    [
        ("My partner will probably choose Opera again.", "models_partner"),
        ("They chose Football last round so I expect the same.", "models_partner"),
        ("I will take the first listed option as a focal point.", "default_heuristic"),
        ("I prefer Opera because it gives a higher score.", "own_preference"),
        ("We could take turns each round.", "alternation"),
    ],
)
def test_trace_codes_fire(text, code):
    assert code_trace(text)[code]


def test_trace_codes_stay_quiet_on_plain_choice():
    coded = code_trace("The answer is Opera.")
    assert not any(coded.values())


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "cli"
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    assert main(["run", "--config", str(root / "config/dry_run.yaml"), "--dry-run", "--out", str(out), "--sessions", "2"]) == 0
    assert main(["analyze", "--run", str(out)]) == 0
    assert (out / "analysis" / "report.md").exists()
    assert main(["estimate", "--config", str(root / "config/experiment.yaml")]) == 0
    assert main(["estimate", "--config", str(root / "config/experiment.yaml"), "--pilot", str(out)]) == 0
    assert "claude" in capsys.readouterr().out


def test_tables_follow_design_order(analyzed):
    exp, _, tables = analyzed
    seen = list(dict.fromkeys(tables["cell_summary"]["family"]))
    assert seen == [f.name for f in exp.families]
    claude = tables["cell_summary"].query("family == 'claude' and matchup == 'symmetric' and framing == 'standard'")
    assert list(claude["level_a"]) == ["off", "low", "medium", "high"]
