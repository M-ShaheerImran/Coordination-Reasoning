import math

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
COLORS = {"standard": "#257de0", "relabeled": "#f47230"}
MARKERS = {"standard": "o", "relabeled": "s"}
NAMES = {"standard": "Opera and Football", "relabeled": "Option A and Option B"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _stamp(fig, dry):
    if dry:
        fig.text(0.01, 0.01, "Synthetic dry-run data, not model output", color=MUTED, fontsize=8)


def coordination_by_level(cells, design, path, dry=False):
    sym = cells[cells["matchup"] == "symmetric"]
    families = [f for f in design["families"] if f in set(sym["family"])]
    cols = min(4, len(families))
    rows = math.ceil(len(families) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.2 * rows + 0.6), squeeze=False, facecolor=SURFACE)
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, family in zip(axes.flat, families):
        ax.set_visible(True)
        _style(ax)
        levels = list(design["families"][family]["levels"])
        for framing, shift in (("standard", -0.07), ("relabeled", 0.07)):
            part = sym[(sym["family"] == family) & (sym["framing"] == framing)].set_index("level_a")
            xs, ys, lo, hi = [], [], [], []
            for i, level in enumerate(levels):
                if level in part.index:
                    row = part.loc[level]
                    xs.append(i + shift)
                    ys.append(row["coord_rate"])
                    lo.append(row["coord_rate"] - row["ci_low"])
                    hi.append(row["ci_high"] - row["coord_rate"])
            ax.errorbar(
                xs,
                ys,
                yerr=[lo, hi],
                color=COLORS[framing],
                marker=MARKERS[framing],
                markersize=6,
                linewidth=2,
                elinewidth=1.2,
                capsize=0,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=NAMES[framing],
            )
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_xlim(-0.4, len(levels) - 0.6)
        ax.set_ylim(0, 1.02)
        ax.set_title(family, loc="left", color=INK, fontsize=10, fontweight="bold")
        if ax in axes[:, 0]:
            ax.set_ylabel("Coordination rate", color=MUTED, fontsize=9)
        ax.set_xlabel("Reasoning level", color=MUTED, fontsize=9)
    axes.flat[0].text(-0.35, 0.51, "random play", color=MUTED, fontsize=8, ha="left", va="bottom")
    handles = [
        Line2D([0], [0], color=COLORS[f], marker=MARKERS[f], markersize=6, linewidth=2, markeredgecolor=SURFACE, label=NAMES[f])
        for f in ("standard", "relabeled")
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    _stamp(fig, dry)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def framing_effect_plot(effects, path, dry=False):
    picks = []
    for _, group in effects.groupby("family", sort=False):
        pooled = group[group["level"] == "pooled"]
        picks.append(pooled.iloc[0] if len(pooled) else group.iloc[-1])
    pooled = pd.DataFrame(picks).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 0.8 * len(pooled) + 1.6), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ys = list(range(len(pooled)))[::-1]
    for y, (_, row) in zip(ys, pooled.iterrows()):
        ax.plot([row["difference_low"], row["difference_high"]], [y, y], color=COLORS["standard"], linewidth=2, solid_capstyle="round")
        ax.plot(row["difference"], y, marker="o", markersize=7, color=COLORS["standard"], markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(pooled["family"], color=INK)
    ax.set_ylim(-0.6, len(pooled) - 0.4)
    ax.set_xlabel("Reasoning gain under Opera and Football minus gain under Option A and Option B", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _stamp(fig, dry)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
