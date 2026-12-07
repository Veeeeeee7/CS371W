#!/usr/bin/env python3
"""Checks for trial_tests.py (the purity tests across a search's trials). Run from the repo root:
.venv/bin/python aotil/test_trial_tests.py

1. ranked_trials: the completed trials by val_last, lowest first, a tie to the earlier trial; failed trials left out.
2. trial_values on a small graph: the best trial's subset is the top-S mask of its weights, the smoothed one
   subsets.smooth's; purity and the correlations are graph.purity's and subsets.probit_r's.
3. tests on hand-made groups: Mann-Whitney against the four other searches, Wilcoxon (paired by trial) against GTV
   alone, the reference row without a test, Holm's correction; k keeps the k best trials of each search.
4. Table tab:trialtests from these tests (paper_numbers.latex_trialtests): two decimals for the medians, the Holm p
   with three decimals, $<$0.001, leading zeros.
5. smoothing_tests: smoothing's paired gain in purity - corr_te over the K best trials of each search, the trials it
   raises, the one-sided Wilcoxon p (scipy's on the same differences) and Holm over the three searches.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph  # noqa: E402
import paper_numbers as pn  # noqa: E402
import subsets  # noqa: E402
import trial_tests as tt  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def check_ranked():
    print("1. ranked_trials")
    trials = pd.DataFrame(dict(trial=[0, 1, 2, 3, 4], state=["complete", "complete", "failed", "complete", "complete"],
                               val_last=[-0.5, -0.9, np.nan, -0.9, -0.7]))
    r = tt.ranked_trials(trials)
    check(r.trial.tolist() == [1, 3, 4, 0], f"lowest val_last first, a tie to the earlier trial, no failed trial: {r.trial.tolist()}")


def check_values():
    print("2. trial_values")
    rng = np.random.default_rng(1)
    m, S = 300, 40
    lon, lat = -82 + rng.random(m), 28 + rng.random(m)
    A = graph.build_adjacency(lon, lat, k=10)
    Z = (rng.random((50, m)) < 0.6).astype(float)
    arrays = dict(Z=Z, acc=rng.uniform(0.55, 0.9, 50), test=np.arange(40, 50), val=np.arange(30, 40))
    thetas = rng.normal(size=(4, m)).astype(np.float32)
    v = tt.trial_values(thetas, np.array([2, 0]), arrays, A, S)
    check(len(v) == 4 and v["rank"].tolist() == [0, 0, 1, 1] and v.trial.tolist() == [2, 2, 0, 0], "two rows per trial, in rank order")
    plain, smooth = subsets.top_mask(thetas[2], S), subsets.smooth(thetas[2], A, S)[0]
    a, b = v.iloc[0], v.iloc[1]
    check(a.purity == graph.purity(plain, A) and b.purity == graph.purity(smooth, A)
          and a.r_te == subsets.probit_r(Z[40:], arrays["acc"][40:], plain)
          and b.r_val == subsets.probit_r(Z[30:40], arrays["acc"][30:40], smooth),
          "purity and the correlations of the top-S mask and of the smoothed mask")
    thetas[1] = np.nan
    try:
        tt.trial_values(thetas, np.array([1]), arrays, A, S)
        ok = False
    except ValueError:
        ok = True
    check(ok, "a failed trial (no stored weights) is refused")


def groups(n=30, seed=0):
    """Six groups of n trials: GTV + smoothing has the highest purity; ranks 0..n-1."""
    rng = np.random.default_rng(seed)
    centre = {("OODSelect", False): 0.10, ("OODSelect", True): 0.60, ("Laplacian", False): 0.55,
              ("Laplacian", True): 0.84, ("GTV", False): 0.70, ("GTV", True): 0.88}
    rows = []
    for (name, sm), c in centre.items():
        for rank in range(n):
            rows.append(dict(search=name, smoothing=sm, rank=rank, trial=100 - rank,
                             purity=c + 0.03 * rng.standard_normal() - 0.002 * rank, r_te=-0.9 + 0.01 * rank))
    return pd.DataFrame(rows)


def check_tests():
    print("3. tests")
    v = groups()
    t = tt.tests(v, 20)
    check(t.group.tolist() == ["OODSelect", "OODSelect + smoothing", "Laplacian", "Laplacian + smoothing", "GTV",
                               "GTV + smoothing"] and (t.n == 20).all(), "six groups of the 20 best trials, in Table tab:search's order")
    ours = v[(v.search == "GTV") & v.smoothing & (v["rank"] < 20)].sort_values("trial")
    lap = v[(v.search == "Laplacian") & v.smoothing & (v["rank"] < 20)]
    gtv = v[(v.search == "GTV") & ~v.smoothing & (v["rank"] < 20)].sort_values("trial")
    row = t.set_index("group")
    check(np.isclose(row.loc["Laplacian + smoothing", "p_raw"],
                     mannwhitneyu(ours.purity, lap.purity, alternative="greater").pvalue)
          and row.loc["Laplacian + smoothing", "test"] == "Mann-Whitney U", "Mann-Whitney, one-sided, against another search")
    check(np.isclose(row.loc["GTV", "p_raw"], wilcoxon(ours.purity.to_numpy(), gtv.purity.to_numpy(),
                                                       alternative="greater").pvalue)
          and "paired" in row.loc["GTV", "test"], "Wilcoxon signed-rank, paired by trial, against GTV alone")
    ref = row.loc["GTV + smoothing"]
    check(ref.test == "reference" and np.isnan(ref.p_raw) and np.isnan(ref.p_holm), "GTV + smoothing is the reference: no test")
    p = t[t.p_raw.notna()].sort_values("p_raw")
    m = len(p)
    expect = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p.p_raw.to_numpy()))
    check(m == 5 and np.allclose(p.p_holm, expect) and (p.p_holm >= p.p_raw).all(), "Holm over the five tests")
    check(np.isclose(ref.purity_median, np.median(ours.purity)) and np.isclose(ref.purity_q1, np.percentile(ours.purity, 25))
          and int(ref.n_r_te_negative) == 20, "median, quartiles and the count of trials with corr_te < 0")
    check((tt.tests(v, 10).n == 10).all() and (tt.tests(v, 10).k == 10).all(), "k = 10: the 10 best trials of each")
    flipped = v.copy()
    flipped.loc[(flipped.search == "GTV") & flipped.smoothing, "purity"] = 0.05
    worst = tt.tests(flipped, 20)
    check((worst.p_raw.dropna() > 0.9).all(), "a GTV + smoothing with the lowest purity gives p near 1 (one-sided)")
    same = v.copy()
    same.loc[(same.search == "GTV") & ~same.smoothing, "purity"] = same.loc[(same.search == "GTV") & same.smoothing, "purity"].to_numpy()
    check(tt.tests(same, 20).set_index("group").loc["GTV", "p_raw"] == 1.0, "identical paired groups: p = 1, no error")


def check_latex():
    print("4. Table tab:trialtests")
    tex = pn.latex_trialtests(tt.tests(groups(), 20)).splitlines()
    check(tex[0] == r"\begin{tabular}{@{}lccc@{}}" and tex[1] == r"\toprule" and tex[-2] == r"\bottomrule" and len(tex) == 12
          and tex[2].endswith(r"& $\boldsymbol{p}$ \\"), "booktabs, six rows, one p column (Holm)")
    check(tex[4].startswith("OODSelect & 0.") and tex[5].startswith(r"\quad + smoothing & 0.") and "$<$0.001" in tex[4]
          and tex[-3].endswith("& -- \\\\") and "$-$0." in tex[4], "the paper's row labels; $<$0.001; -- for the reference")
    check(pn.fmt_p(0.04567) == "0.046" and pn.fmt_p(0.0004) == "$<$0.001" and pn.fmt_p(1.0) == "1.000"
          and pn.fmt_signed(-0.8) == "$-$0.80", "three decimals for p, two for medians, leading zeros")


def check_smoothing():
    print("5. smoothing_tests")
    v = groups()
    t = tt.smoothing_tests(v, 20).set_index("search")
    check(list(t.index) == ["OODSelect", "Laplacian", "GTV"] and (t.n == 20).all() and (t.k == 20).all(),
          "one row per search over its 20 best trials")
    for name in t.index:
        g = v[(v.search == name) & (v["rank"] < 20)]
        a = g[~g.smoothing].set_index("rank").sort_index()
        b = g[g.smoothing].set_index("rank").sort_index()
        d = ((b.purity - b.r_te) - (a.purity - a.r_te)).to_numpy()
        ok = t.loc[name, "n_raised"] == int((d > 0).sum()) and np.isclose(
            t.loc[name, "p_raw"], wilcoxon(d, alternative="greater").pvalue)
        check(ok, f"{name}: the trials smoothing raises and scipy's one-sided Wilcoxon on the paired differences")
    p = t.p_raw.sort_values()
    check(np.allclose(t.p_holm[p.index], np.maximum.accumulate(np.minimum(1, (3 - np.arange(3)) * p.to_numpy()))),
          "Holm over the three searches")
    same = v.copy()
    for col in ("purity", "r_te"):
        same.loc[same.smoothing, col] = same.loc[~same.smoothing, col].to_numpy()
    check((tt.smoothing_tests(same, 20).p_raw == 1.0).all(), "no change with smoothing: p = 1, no error")


def main() -> int:
    check_ranked()
    check_values()
    check_tests()
    check_latex()
    check_smoothing()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
