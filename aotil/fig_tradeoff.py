#!/usr/bin/env python3
"""Figure fig:tradeoff: the score that chooses mu, against mu at S = 500.

One panel. The score of a search is the purity of its smoothed subset minus that subset's correlation on the 58
validation models (purity - r_val), which is exactly what aotil/mu_select.py maximizes. One line per loss through the
mu grid (log axis, every grid value is a tick). Higher is better: a more coherent subset and a stronger (more
negative) inversion both raise the score. The chosen mu is not marked in the figure; Appendix B names it.
The test models are not drawn, since the choice never reads them.

  draw(table, chosen, out, preview)   table: the run's subsets at S = 500 (search, mu, smoothing, r_val, purity);
                                      chosen: {"Laplacian": mu, "GTV": mu}, only checked to be on the grid
Same fonts, colours and sizes as figures.py (its second and third series colours for the two losses).
make_paper.py calls it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import GRID, SERIES, SMALL, _save  # noqa: E402

REPORTED_S = 500
MINUS = "\N{MINUS SIGN}"


def scores(table: pd.DataFrame) -> pd.DataFrame:
    """The smoothed searches at S = 500 with score = purity - r_val (the score that chooses mu), sorted by loss and
    mu."""
    t = table[table.S == REPORTED_S] if "S" in table.columns else table
    t = t[t.smoothing.astype(bool) & (t.mu > 0)].drop_duplicates(["search", "mu"])
    return t.assign(score=t.purity - t.r_val).sort_values(["search", "mu"])


def draw(table: pd.DataFrame, chosen: dict, out: Path, preview: Path | None = None) -> None:
    """Draw the score of every mu for the two losses. The chosen mu is only checked to be on the run's grid."""
    t = scores(table)
    with plt.rc_context(SMALL):
        fig, ax = plt.subplots(figsize=(3.03, 1.8))
        fig.subplots_adjust(left=0.135, right=0.985, top=0.87, bottom=0.2)
        grid = set()
        for name, color, marker in SERIES[1:]:
            g = t[t.search == name]
            ax.plot(g.mu, g.score, color=color, lw=1.1, marker=marker, ms=3.2, mew=0, zorder=4)
            if int(np.isclose(g.mu, float(chosen[name])).sum()) != 1:
                raise ValueError(f"{name}: the chosen mu {chosen[name]} is not on the grid of the run")
            grid |= set(g.mu.astype(float))
        ticks = sorted(grid)
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{m:g}" for m in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(ticks[0] / 1.5, ticks[-1] * 1.5)
        lo, hi = np.floor(t.score.min() * 10 - 1e-9) / 10, np.ceil(t.score.max() * 10 + 1e-9) / 10
        ax.set_ylim(lo, hi)
        ax.set_yticks(np.round(np.arange(lo, hi + 1e-9, 0.2), 1))
        ax.set_xlabel(r"Regularization weight $\mu$", labelpad=2)
        ax.set_ylabel(f"Purity {MINUS} " + r"corr$_\mathrm{val}$")
        ax.grid(True, axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        handles = [Line2D([0], [0], color=color, lw=1.1, marker=marker, ms=3.2, mew=0, label=name)
                   for name, color, marker in SERIES[1:]]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handlelength=2.2, columnspacing=1.4,
                   bbox_to_anchor=(0.56, 1.01))
        _save(fig, out, preview)
