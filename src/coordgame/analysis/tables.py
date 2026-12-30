import numpy as np
import pandas as pd

from . import stats
from .traces import CODES, code_calls

HIGH = 0.8
PERMUTATIONS = 2000


def symmetric(sessions):
    return sessions[sessions["matchup"] == "symmetric"]


def manipulation_check(calls):
    rows = []
    for (family, level), g in calls.groupby(["family", "level"], sort=False):
        rows.append(
            {
                "family": family,
                "level": level,
                "calls": len(g),
                "observed_share": g["reasoning_observed"].mean(),
                "trace_share": g["has_trace"].mean(),
                "reasoning_tokens_share": (g["reasoning_tokens"].fillna(0) > 0).mean(),
                "mean_reasoning_tokens": g["reasoning_tokens"].mean(),
                "mean_trace_chars": g.loc[g["has_trace"], "trace"].str.len().mean(),
            }
        )
    return pd.DataFrame(rows)


def cell_summary(sessions):
    rows = []
    keys = ["family", "level_a", "level_b", "matchup", "framing"]
    for key, g in sessions.groupby(keys, sort=False):
        mean, lo, hi = stats.mean_ci(g["coord_rate"], stats.stable_seed("cell", *key))
        rows.append(
            dict(zip(keys, key))
            | {
                "n_sessions": len(g),
                "coord_rate": mean,
                "ci_low": lo,
                "ci_high": hi,
                "coord_rate_late": g["coord_rate_late"].mean(),
                "mean_score_a": (g["score_a"] / g["rounds"]).mean(),
                "mean_score_b": (g["score_b"] / g["rounds"]).mean(),
                "x_outcome_share": g["x_outcome_share"].mean(),
                "first_listed_outcome_share": g["first_listed_outcome_share"].mean(),
                "invalid_rate": g["invalid_rate"].mean(),
            }
        )
    return pd.DataFrame(rows)


def framing_effect(sessions, design):
    rows = []
    sym = symmetric(sessions)
    for family, g in sym.groupby("family", sort=False):
        levels = list(design["families"][family]["levels"])
        scopes = [(level, [level]) for level in levels[1:]] + [("pooled", levels[1:])]
        for label, members in scopes:
            if label == "pooled" and len(members) == 1:
                continue
            parts = {}
            for framing in ("standard", "relabeled"):
                f = g[g["framing"] == framing]
                parts[framing] = (
                    f.loc[f["level_a"] == "off", "coord_rate"].to_numpy(),
                    f.loc[f["level_a"].isin(members), "coord_rate"].to_numpy(),
                )
            if any(len(arr) == 0 for pair in parts.values() for arr in pair):
                continue
            rng = np.random.default_rng(stats.stable_seed("framing", family, label))
            boots = {k: (stats.boot_means(v[0], rng), stats.boot_means(v[1], rng)) for k, v in parts.items()}
            eff = {k: v[1].mean() - v[0].mean() for k, v in parts.items()}
            draws = {k: v[1] - v[0] for k, v in boots.items()}
            diff_draw = draws["standard"] - draws["relabeled"]
            row = {"family": family, "level": label}
            for framing in ("standard", "relabeled"):
                lo, hi = np.quantile(draws[framing], [0.025, 0.975])
                row |= {
                    f"effect_{framing}": eff[framing],
                    f"effect_{framing}_low": lo,
                    f"effect_{framing}_high": hi,
                }
            lo, hi = np.quantile(diff_draw, [0.025, 0.975])
            row |= {
                "difference": eff["standard"] - eff["relabeled"],
                "difference_low": lo,
                "difference_high": hi,
                "boot_p_one_sided": float((diff_draw <= 0).mean()),
            }
            rows.append(row)
    return pd.DataFrame(rows)


def effort_trend(sessions, design):
    rows = []
    sym = symmetric(sessions)
    for family, g in sym.groupby("family", sort=False):
        levels = list(design["families"][family]["levels"])
        for scope in ("standard", "relabeled", "both"):
            h = g if scope == "both" else g[g["framing"] == scope]
            h = h[h["level_a"].isin(levels)]
            if h.empty:
                continue
            ranks = h["level_a"].map(levels.index).to_numpy()
            rho, p = stats.spearman(ranks, h["coord_rate"].to_numpy())
            groups = [h.loc[h["level_a"] == level, "coord_rate"].to_numpy() for level in levels]
            if any(len(x) == 0 for x in groups):
                continue
            means = np.array([x.mean() for x in groups])
            peak = int(means.argmax())
            observed = means.max() - means[-1]
            rng = np.random.default_rng(stats.stable_seed("trend", family, scope))
            values = h["coord_rate"].to_numpy()
            sizes = [len(x) for x in groups]
            cuts = np.cumsum(sizes)[:-1]
            exceed = 0
            for _ in range(PERMUTATIONS):
                shuffled = np.split(rng.permutation(values), cuts)
                m = np.array([x.mean() for x in shuffled])
                exceed += (m.max() - m[-1]) >= observed - 1e-12
            rows.append(
                {
                    "family": family,
                    "framing": scope,
                    "n_levels": len(levels),
                    "testable": len(levels) >= 3,
                    "spearman_rho": rho,
                    "spearman_p": p,
                    "peak_level": levels[peak],
                    "peak_rate": means[peak],
                    "top_level": levels[-1],
                    "top_rate": means[-1],
                    "drop_peak_to_top": observed,
                    "drop_perm_p": (exceed + 1) / (PERMUTATIONS + 1),
                }
            )
    return pd.DataFrame(rows)


def trace_summary(coded, calls):
    rows = []
    for (family, level, framing), g in coded.groupby(["family", "level", "framing"], sort=False):
        total = len(calls[(calls["family"] == family) & (calls["level"] == level) & (calls["framing"] == framing)])
        rows.append(
            {"family": family, "level": level, "framing": framing, "calls": total, "traces": len(g)}
            | {code: g[code].mean() for code in CODES}
        )
    return pd.DataFrame(rows)


def session_trace_rates(coded):
    if coded.empty:
        return pd.DataFrame(columns=["session_key", "traces"] + CODES)
    grouped = coded.groupby("session_key")[CODES].mean()
    grouped["traces"] = coded.groupby("session_key").size()
    return grouped.reset_index()


def h3_high_coordination(sessions, coded, threshold=HIGH):
    rates = session_trace_rates(coded)
    sym = symmetric(sessions).merge(rates, on="session_key", how="left")
    rows = []
    for (family, level, framing), g in sym.groupby(["family", "level_a", "framing"], sort=False):
        high = g[g["coord_rate"] >= threshold]
        row = {
            "family": family,
            "level": level,
            "framing": framing,
            "n_sessions": len(g),
            "n_high": len(high),
            "high_share": len(high) / len(g),
            "first_listed_outcome_share": high["first_listed_outcome_share"].mean(),
            "x_outcome_share": high["x_outcome_share"].mean(),
            "modeling_rate": high["models_partner"].mean() if "models_partner" in high else np.nan,
            "default_rate": high["default_heuristic"].mean() if "default_heuristic" in high else np.nan,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def h3_modeling_correlation(sessions, coded):
    rates = session_trace_rates(coded)
    sym = symmetric(sessions)
    sym = sym[sym["level_a"] != "off"].merge(rates, on="session_key", how="inner")
    rows = []
    scopes = [(family, g) for family, g in sym.groupby("family", sort=False)] + [("all", sym)]
    for family, g in scopes:
        for code in ("models_partner", "default_heuristic"):
            rho, p = stats.spearman(g[code].to_numpy(), g["coord_rate"].to_numpy()) if len(g) else (np.nan, np.nan)
            rows.append({"family": family, "code": code, "n_sessions": len(g), "spearman_rho": rho, "spearman_p": p})
    return pd.DataFrame(rows)


def usage(calls):
    rows = []
    for (family, level), g in calls.groupby(["family", "level"], sort=False):
        rows.append(
            {
                "family": family,
                "level": level,
                "calls": len(g),
                "mean_input_tokens": g["input_tokens"].mean(),
                "mean_output_tokens": g["output_tokens"].mean(),
                "mean_reasoning_tokens": g["reasoning_tokens"].mean(),
                "mean_latency": g["latency"].mean(),
                "retry_share": (g["attempts"] > 1).mean(),
                "invalid_share": g["invalid"].mean(),
                "truncated_share": g["truncated"].mean(),
            }
        )
    return pd.DataFrame(rows)


def build_all(rounds, calls, sessions, design, threshold=HIGH):
    coded = code_calls(calls)
    return {
        "manipulation_check": manipulation_check(calls),
        "cell_summary": cell_summary(sessions),
        "framing_effect": framing_effect(sessions, design),
        "effort_trend": effort_trend(sessions, design),
        "trace_summary": trace_summary(coded, calls),
        "h3_high_coordination": h3_high_coordination(sessions, coded, threshold),
        "h3_modeling_correlation": h3_modeling_correlation(sessions, coded),
        "usage": usage(calls),
        "sessions": sessions,
    }, coded
