#!/usr/bin/env python3
"""The trade-off figure (Figure fig:tradeoff): purity against the correlation of every search at S = 500, the picture
mu is chosen from. It replaces the mu sweep figure.

Two panels with a shared purity axis: left the correlation on the 58 validation models (r_val, the panel the choice
uses), right on the 58 test models (corr_te, shown only as the held-out result of that choice). One line per loss
through the mu grid in increasing mu: solid with filled markers for the search followed by smoothing, dashed with
open markers for the search alone. OODSelect (mu = 0) is one point each way. A ring marks each loss's chosen mu on
its smoothed line; a few mu values are written next to their points (each loss's chosen mu, and the two ends of
GTV's line; the Laplacian's ends lie on top of its other points). More negative x is a stronger inversion and higher
y a more coherent subset, so the best searches lie towards the upper left.

  draw(table, chosen, out, preview)   table: the run's subsets at S = 500 (search, mu, smoothing, r_val, r_te, purity);
                                      chosen: {"Laplacian": mu, "GTV": mu}
Same fonts, colours and sizes as figures.py (the dataviz categorical slots 1-3, in the same order). make_paper.py
calls it; on its own: .venv/bin/python aotil/fig_tradeoff.py --run results/2026-11-17
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figures import GRID, INK, INK2, MUTED, SERIES, SMALL, _save  # noqa: E402

REPORTED_S = 500
SURFACE = "white"
PANELS = (("r_val", "Validation models"), ("r_te", "Test models"))
MINUS = "\N{MINUS SIGN}"
# The mu values written next to their points on the smoothed lines, besides each loss's chosen mu (always written),
# with each label's offset in points per panel: (dx, dy, horizontal alignment, vertical alignment). Placed by hand
# for the paper's run so that no label sits on a line; a label without an entry goes to the right of its point.
RIGHT, ABOVE, BELOW = (4, 0, "left", "center"), (0, 4.5, "center", "bottom"), (0, -4.5, "center", "top")
LABELS = {("GTV", 0.01): dict(r_val=RIGHT, r_te=RIGHT),
          ("GTV", 30.0): dict(r_val=ABOVE, r_te=ABOVE),
          ("GTV", 100.0): dict(r_val=BELOW, r_te=RIGHT),
          ("Laplacian", 10.0): dict(r_val=(-5, 0.5, "right", "center"), r_te=(-4.5, 3, "right", "center"))}


def _label(ax, x, y, text, dx, dy, ha, va):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.6, color=INK2, ha=ha, va=va,
                zorder=7)


def draw(table: pd.DataFrame, chosen: dict, out: Path, preview: Path | None = None) -> None:
    """Draw the figure from the subsets at S = 500 and the chosen mu of each loss."""
    t = table[table.S == REPORTED_S] if "S" in table.columns else table
    t = t.assign(smoothing=t.smoothing.astype(bool))
    with plt.rc_context(SMALL):
        fig, axes = plt.subplots(1, 2, figsize=(3.03, 2.25), sharex=True, sharey=True,
                                 gridspec_kw=dict(wspace=0.08, left=0.13, right=0.985, top=0.80, bottom=0.165))
        (name0, color0, marker0), losses = SERIES[0], SERIES[1:]
        for ax, (col, title) in zip(axes, PANELS):
            for name, color, marker in losses:
                for sm in (False, True):
                    g = t[(t.search == name) & (t.smoothing == sm)].sort_values("mu")
                    ax.plot(g[col], g.purity, color=color, lw=1.1 if sm else 0.8, ls="-" if sm else (0, (3, 2)),
                            marker=marker, ms=2.9, mew=0.6, mec=color, mfc=color if sm else SURFACE,
                            alpha=1.0 if sm else 0.75, zorder=4 if sm else 3)
                    if not sm:
                        continue
                    labelled = {m for (n, m) in LABELS if n == name} | {float(chosen[name])}
                    for mu in sorted(labelled):
                        row = g[np.isclose(g.mu, mu)]
                        if row.empty:
                            continue
                        x, y = float(row[col].iloc[0]), float(row.purity.iloc[0])
                        _label(ax, x, y, f"{mu:g}", *LABELS.get((name, mu), {}).get(col, RIGHT))
                        if np.isclose(mu, chosen[name]):
                            ax.plot([x], [y], marker="o", ms=6.2, mfc="none", mec=INK, mew=0.8, ls="", zorder=6)
            for sm in (False, True):
                g = t[(t.search == name0) & (t.smoothing == sm)]
                if len(g):
                    ax.plot(g[col], g.purity, marker=marker0, ms=3.3, mew=0.6, mec=color0,
                            mfc=color0 if sm else SURFACE, ls="", zorder=5)
            ax.set_title(title, pad=2)
            ax.grid(True, color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        lo = min(float(t.r_val.min()), float(t.r_te.min()))
        hi = max(float(t.r_val.max()), float(t.r_te.max()))
        lo, hi = np.floor(lo * 10 - 1e-9) / 10, np.ceil(hi * 10 + 1e-9) / 10
        axes[0].set_xlim(lo - 0.02, hi + 0.02)
        ticks = np.round(np.arange(lo, hi - 0.05, 0.2), 1)        # no tick at the right end: its label would run
        axes[0].set_xticks(ticks)                                  # into the next panel's first one
        axes[0].set_xticklabels([f"{MINUS}{abs(v):g}" if v < 0 else f"{v:g}" for v in ticks])
        axes[0].set_ylim(0, 1.0)
        axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1])
        axes[0].set_yticklabels(["0", "", "0.5", "", "1"])
        axes[0].set_ylabel("Purity")
        axes[0].set_xlabel(r"corr$_\mathrm{val}$ ($\leftarrow$ stronger inversion)", labelpad=2)
        axes[1].set_xlabel(r"corr$_\mathrm{te}$ ($\leftarrow$ stronger inversion)", labelpad=2)

        def series(name, color, marker):
            return Line2D([0], [0], color=color, lw=1.1, marker=marker, ms=2.9, mew=0, label=name)
        handles = [Line2D([0], [0], color=color0, ls="", marker=marker0, ms=3.3, mew=0, label=name0),
                   *(series(*s) for s in losses),
                   Line2D([0], [0], color=INK2, lw=1.1, marker="o", ms=2.9, mew=0.6, mec=INK2, mfc=INK2,
                          label="+ smoothing"),
                   Line2D([0], [0], color=INK2, lw=0.8, ls=(0, (3, 2)), marker="o", ms=2.9, mew=0.6, mec=INK2,
                          mfc=SURFACE, label="search alone"),
                   Line2D([0], [0], ls="", marker="o", ms=6.2, mfc="none", mec=INK, mew=0.8, label=r"chosen $\mu$")]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handlelength=2.2, columnspacing=1.0,
                   labelspacing=0.25, bbox_to_anchor=(0.56, 1.005))
        _save(fig, out, preview)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder (needs smooth/subsets.csv and manifest.json)")
    ap.add_argument("--out", type=Path, help="PDF to write (default <run>/paper/figures/fig_tradeoff.pdf)")
    a = ap.parse_args(argv)
    mu = json.loads((a.run / "manifest.json").read_text())["settings"]["mu"]
    if not isinstance(mu, dict):
        mu = dict(laplacian=mu, gtv=mu)
    out = a.out or a.run / "paper" / "figures" / "fig_tradeoff.pdf"
    draw(pd.read_csv(a.run / "smooth" / "subsets.csv"), {"Laplacian": mu["laplacian"], "GTV": mu["gtv"]}, out,
         out.with_suffix(".png"))
    print(f"drew {out} and {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
