#!/usr/bin/env python3
"""Checks for fig_tradeoff.py (the score that chooses mu, against mu). Run from the repo root:
.venv/bin/python aotil/test_fig_tradeoff.py

1. scores on a hand-made table: only the searches with smoothing at S = 500 and mu > 0, one row per (loss, mu),
   score = purity - r_val, sorted by loss and mu; the test correlation r_te plays no part.
2. scores agrees with the scores mu_select.choose maximizes, on the same rows.
3. draw writes the PDF and the PNG, and refuses a chosen mu that is not on the run's grid.
4. On the latest complete run under results/, when there is one: the same agreement on its smooth/subsets.csv,
   2 losses x 9 mu.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_tradeoff  # noqa: E402
import mu_select  # noqa: E402

FAILS = []
GRID = (0.1, 1.0, 10.0)


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def table() -> pd.DataFrame:
    """A subsets table: OODSelect (mu 0) and both losses at three mu, with and without smoothing, at S = 500, one
    duplicated row (the main budget search and the sweep at the same mu) and one row at another budget."""
    rng = np.random.default_rng(0)
    rows = [dict(unit="oodselect_S500", search="OODSelect", method="oodselect", mu=0.0, S=500, smoothing=sm,
                 r_val=-0.95, r_te=-0.9, purity=0.5, components=0, comp_points=0) for sm in (False, True)]
    for method, name in (("gtv", "GTV"), ("laplacian", "Laplacian")):
        for mu in reversed(GRID):                                        # unsorted on purpose
            for sm in (False, True):
                rows.append(dict(unit=f"{method}_mu{mu:g}_S500", search=name, method=method, mu=mu, S=500,
                                 smoothing=sm, r_val=-rng.uniform(0.5, 1.0), r_te=rng.uniform(-1, 1),
                                 purity=rng.uniform(0.1, 1.0), components=3, comp_points=100))
    rows.append(dict(rows[-1], unit="laplacian_S500"))                    # same search, mu and smoothing again
    rows.append(dict(rows[-1], unit="laplacian_S100", S=100, purity=1.0, r_val=-1.0))
    return pd.DataFrame(rows)


def check_scores():
    print("1. scores")
    t = table()
    s = fig_tradeoff.scores(t)
    check(len(s) == 2 * len(GRID) and s.smoothing.astype(bool).all() and (s.mu > 0).all() and set(s.S) == {500},
          "one row per loss and mu: smoothing only, mu > 0, S = 500, duplicates dropped")
    check(np.allclose(s.score, s.purity - s.r_val), "score = purity - r_val")
    check(list(s.search) == ["GTV"] * 3 + ["Laplacian"] * 3 and all(list(g.mu) == list(GRID) for _, g in
                                                                       s.groupby("search")), "sorted by loss and mu")
    other = fig_tradeoff.scores(t.assign(r_te=-t.r_te))
    check(np.array_equal(other.score.to_numpy(), s.score.to_numpy()), "r_te is never read")


def choose_scores(t: pd.DataFrame) -> pd.DataFrame:
    """mu_select.choose's score of every (loss, mu), as a table."""
    c = mu_select.choose(t)
    names = dict(laplacian="Laplacian", gtv="GTV")
    return pd.DataFrame([dict(search=names[loss], mu=s["mu"], score_choose=s["score"])
                         for loss, rows in c["scores"].items() for s in rows])


def agree(s: pd.DataFrame, m: pd.DataFrame) -> tuple[bool, float]:
    j = s.merge(m, on=["search", "mu"], how="outer", indicator=True)
    gap = float(np.abs(j.score - j.score_choose).max())
    return bool((j._merge == "both").all() and len(j) == len(s) == len(m)), gap


def check_against_mu_select():
    print("2. against mu_select.choose")
    t = table()
    t = t.drop_duplicates(["method", "mu", "S", "smoothing"])     # choose takes one row per search
    same, gap = agree(fig_tradeoff.scores(t), choose_scores(t))
    check(same and gap <= 1e-12, "the same rows and the same scores as the choice of mu")


def check_draw():
    print("3. draw")
    t = table()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "fig_tradeoff.pdf"
        fig_tradeoff.draw(t, {"Laplacian": 10.0, "GTV": 1.0}, out, out.with_suffix(".png"))
        check(out.stat().st_size > 0 and out.with_suffix(".png").stat().st_size > 0, "writes the PDF and the PNG")
        try:
            fig_tradeoff.draw(t, {"Laplacian": 10.0, "GTV": 3.0}, Path(tmp) / "bad.pdf")
            check(False, "a chosen mu off the grid raises")
        except ValueError:
            check(True, "a chosen mu off the grid raises")


def latest_complete(results: Path = Path("results")) -> Path | None:
    runs = [m.parent for m in results.glob("*/manifest.json") if json.loads(m.read_text()).get("complete")]
    return max(runs, key=lambda p: p.name) if runs else None


def check_run():
    print("4. the latest complete run")
    run = latest_complete()
    src = run / "smooth" / "subsets.csv" if run else None
    if src is None or not src.exists():
        print("  skip  no complete run under results/ on this machine")
        return
    t = pd.read_csv(src)
    s = fig_tradeoff.scores(t)
    same, gap = agree(s, choose_scores(t))
    check(same and len(s) == 18, f"{run}: the same {len(s)} searches (2 losses x 9 mu)")
    check(gap <= 1e-12, f"the same scores (largest difference {gap:.1e})")


def main() -> int:
    check_scores()
    check_against_mu_select()
    check_draw()
    check_run()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
