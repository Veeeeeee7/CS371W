#!/usr/bin/env python3
"""Checks for paper_numbers.py (the tables and numbers make_paper.py writes). Run from the repo root:
.venv/bin/python aotil/test_paper_numbers.py

1. The number formats: signed cells ($-$0.97, $+$0.84), Delta cells ($-$0.034, 0.017), shares, percentages, p-values.
2. Table tab:search from a hand-made subsets table, row for row in the paper's layout, at the mu of each loss that the
   run's manifest records; a missing search prints "missing".
3. The mu sweep table and the choice of mu: mu_select's rule applied to the run's own sweep, and whether it picks the
   run's mu; nothing from an incomplete sweep.
4. budget_numbers on a hand-made budget grid: the counts of the Sensitivity Analysis and its tables.
5. Table tab:perf and the numbers of the Performance Analysis from a hand-made by_model_strength table (perf.py's
   columns).
6. Table tab:shift in the paper's layout; the numbers of the other paragraphs from hand-made run outputs (the three
   sets' missing values and distances to the coast, the regions' land cover, the tests against random regions and
   over the trials).
7. On the latest complete run under results/, when there is one: all seven tables (the same as its paper/tables/
   when make_paper.py has written them), every section of numbers, and the choice of mu reproduces the run's mu.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as pn  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def check_formats():
    print("1. formats")
    check(pn.sgn(-0.9716) == "$-$0.97" and pn.sgn(0.838) == "$+$0.84" and pn.sgn(-0.5, tex=False) == "-0.50",
          "signed cells")
    check(pn.gap(-0.0338) == "$-$0.034" and pn.gap(0.0172) == "0.017", "Delta cells")
    check(pn.share(0.7864) == "0.79" and pn.pct(0.523) == "52%" and pn.thousands(96467) == "96,467",
          "shares, percentages, thousands")
    check(pn.fmt_p(0.04567) == "0.046" and pn.fmt_p(0.0004) == "$<$0.001" and pn.fmt_signed(-0.8) == "$-$0.80",
          "p-values with three decimals or $<$0.001; signed medians")


MU = dict(laplacian=10, gtv=30)                 # the mu of each loss in the hand-made runs below
MANIFEST = dict(settings=dict(mu=MU))


TAB_SEARCH = r"""\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Points} & $\boldsymbol{\text{corr}_\text{te}}$ \textbf{[95\% CI]} & \textbf{\# Comps} & \textbf{Purity} \\
\midrule
All Zone A & $+$0.84 [$+$0.74, $+$0.90] & -- & -- \\
OODSelect & $-$0.97 [$-$0.98, $-$0.95] & 0 (0) & 0.11 \\
\quad + smoothing & $-$0.91 [$-$0.95, $-$0.85] & 7 (203) & 0.65 \\
Laplacian & $-$0.92 [$-$0.95, $-$0.86] & 7 (227) & 0.50 \\
\quad + smoothing & $-$0.86 [$-$0.92, $-$0.78] & 8 (343) & 0.81 \\
GTV & $-$0.85 [$-$0.91, $-$0.75] & 7 (383) & 0.79 \\
\quad + smoothing & $-$0.80 [$-$0.88, $-$0.69] & 8 (421) & 0.86 \\
\bottomrule
\end{tabular}"""


def subsets_table():
    rows = []
    vals = {("OODSelect", False): (-0.9716, -0.984, -0.954, 0, 0, 0.1064), ("OODSelect", True): (-0.911, -0.946, -0.853, 7, 203, 0.6546),
            ("Laplacian", False): (-0.918, -0.951, -0.865, 7, 227, 0.5038), ("Laplacian", True): (-0.865, -0.918, -0.781, 8, 343, 0.810),
            ("GTV", False): (-0.846, -0.906, -0.753, 7, 383, 0.7864), ("GTV", True): (-0.803, -0.879, -0.688, 8, 421, 0.858)}
    for (search, sm), (r, lo, hi, c, p, pu) in vals.items():
        rows.append(dict(search=search, smoothing=sm, S=500, mu=MU.get(search.lower(), 0), group="budget grid",
                         r_te=r, ci_lo=lo, ci_hi=hi, components=c, comp_points=p, purity=pu))
        if search != "OODSelect":               # the same loss at another mu: never the row of the main results
            rows.append(dict(search=search, smoothing=sm, S=500, mu=3, group="mu sweep", r_te=-0.5, ci_lo=-0.6,
                             ci_hi=-0.4, components=1, comp_points=20, purity=0.3))
    return pd.DataFrame(rows)


def check_tables():
    print("2. Table tab:search")
    R = dict(shift=dict(corr_te_all=0.8379, corr_te_all_ci=(0.7404, 0.9010), n_test_models=58),
             subsets=subsets_table(), manifest=MANIFEST)
    check(pn.run_mu(R) == {"OODSelect": 0.0, "Laplacian": 10.0, "GTV": 30.0}, "run_mu: one mu per loss from the manifest")
    check(pn.pick(R, "GTV", 500, True).purity == 0.858 and pn.pick(R, "GTV", 500, True, mu=3).purity == 0.3
          and pn.pick(R, "Laplacian").mu == 10, "pick: the row at the run's mu of the loss unless mu is given")
    try:
        pn.run_mu(dict(manifest=None))
        ok = False
    except ValueError:
        ok = True
    check(ok, "run_mu refuses a run whose manifest records no mu")
    t = pn.table_search(R)
    check(t["tex"] == TAB_SEARCH and t["label"] == "tab:search" and len(t["rows"]) == 7,
          "the LaTeX block row for row in the paper's layout, at the run's mu of each loss")
    gone = dict(R, subsets=R["subsets"][~((R["subsets"].search == "GTV") & R["subsets"].smoothing)])
    last = pn.table_search(gone)["tex"].splitlines()[-3]
    check(last == r"\quad + smoothing & missing & missing & missing \\", f"a missing search: {last}")


def check_mu():
    print("3. the mu sweep and the choice of mu")
    mus = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    rows = []
    for sm in (False, True):
        for i, mu in enumerate(mus):
            # GTV + smoothing: purity - r_val peaks at mu = 30 (i = 7); the Laplacian's at mu = 10 (i = 6).
            g_score, l_score = 1.5 - 0.05 * abs(i - 7), 1.4 - 0.05 * abs(i - 6)
            for search, score in (("GTV", g_score), ("Laplacian", l_score)):
                purity = 0.6 if sm else 0.3
                rows.append(dict(search=search, method=search.lower(), mu=mu, S=500, smoothing=sm,
                                 group="budget grid" if mu == MU[search.lower()] else "mu sweep", r_te=-0.7,
                                 purity=purity, r_val=purity - score, ci_lo=0, ci_hi=0, components=5, comp_points=300))
        rows.append(dict(search="OODSelect", method="oodselect", mu=0, S=500, smoothing=sm, group="budget grid",
                         r_te=-0.97, purity=0.11, ci_lo=0, ci_hi=0, components=0, comp_points=0, r_val=-0.98))
    R = dict(subsets=pd.DataFrame(rows), manifest=MANIFEST)
    sw = pn.mu_sweep(R)
    check(sw["complete"] and sw["mus"] == mus and len(sw["table"]) == 36 and len(sw["reference"]) == 2,
          "the sweep table: 9 mu x 2 losses x (alone, + smoothing), and the two OODSelect rows")
    ch = pn.mu_choice(R)
    check(ch["mu"] == dict(laplacian=10.0, gtv=30.0) and ch["run_mu"] == ch["mu"] and ch["reproduces"],
          f"the rule on the run's own sweep picks the run's mu ({ch['mu']})")
    check([x["mu"] for x in ch["scores"]["gtv"] if x["chosen"]] == [30.0] and len(ch["scores"]["laplacian"]) == 9,
          "every mu's score, the chosen one flagged")
    other = dict(R, manifest=dict(settings=dict(mu=dict(laplacian=3, gtv=30))))
    check(pn.mu_choice(other)["reproduces"] is False, "a run at another mu does not reproduce the rule's pick")
    half = dict(R, subsets=R["subsets"][R["subsets"].mu != 1])
    check(pn.mu_sweep(half)["complete"] is False and pn.mu_choice(half) is None, "no choice from an incomplete sweep")


def budget_rows(ood_r=-0.95):
    """A budget grid: OODSelect inverts the most and is the least coherent; with smoothing GTV is the most coherent,
    its inversion weakens above 500, and the Laplacian's holds up to 2,500."""
    rows = []
    for search in pn.SEARCHES:
        for sm in (False, True):
            for b in BUDGETS:
                if not sm:
                    r = dict(OODSelect=ood_r, Laplacian=-0.85, GTV=-0.80)[search]
                    pur = dict(OODSelect=0.1, Laplacian=0.5, GTV=0.7)[search]
                else:
                    r = dict(OODSelect=-0.90, Laplacian=-0.84 if b <= 2500 else -0.60,
                             GTV=-0.80 if b <= 500 else -0.50)[search]
                    pur = dict(OODSelect=0.4, Laplacian=0.8, GTV=0.9)[search]
                rows.append(dict(search=search, smoothing=sm, S=b, mu=MU.get(search.lower(), 0), group="budget grid",
                                 r_te=r, purity=pur))
    return pd.DataFrame(rows)


BUDGETS = [10, 20, 50, 100, 250, 500, 750, 1000, 2500, 5000, 7500, 10000, 15000]


def check_budgets():
    print("4. budget numbers")
    bn = pn.budget_numbers(dict(subsets=budget_rows(), zoo=dict(n_ood=17346), data=None))
    check(bn["budgets"] == BUDGETS and bn["pairs"] == 39, "13 budgets, 39 pairs")
    check(bn["raises_purity"] == 39 and bn["raises_r_te"] == 33,
          "smoothing raises purity in every pair and corr_te in 33 (not GTV's up to 500)")
    check(bn["lap_sm_holds_to"] == 2500, "the Laplacian + smoothing's inversion holds to 2,500")
    check(bn["r_smoothed"].startswith("S=10: OODSelect -0.90, Laplacian -0.84, GTV -0.80; S=20: ")
          and bn["p_smoothed"].startswith("S=10: OODSelect 0.40, Laplacian 0.80, GTV 0.90; S=20: "),
          "the tables: corr_te signed, purity unsigned, budget by budget")
    check(pn.budget_numbers(dict(subsets=budget_rows().iloc[1:])) is None, "an incomplete grid gives no numbers")


def strength_table() -> pd.DataFrame:
    """A by_model_strength table: per metric, quarters (Weakest ... Strongest) and all models."""
    deltas = dict(acc=[-0.0199, 0.0077, 0.0237, 0.0579, 0.0172], auc=[0.0282, 0.0017, 0.0307, 0.0566, 0.0292],
                  f1=[0.0496, 0.0487, 0.0646, 0.1082, 0.0676])
    holm = dict(acc=[0.75, 0.54, 0.21, 0.022], auc=[0.009, 0.24, 0.073, 0.010], f1=[0.064, 0.064, 0.029, 0.003])
    worse = dict(acc=[0.397, 0.74, 0.86, 1.0, 0.75], auc=[0.79, 0.38, 0.94, 1.0, 0.78], f1=[0.89, 0.99, 1.0, 1.0, 0.97])
    rows = []
    for m in ("acc", "auc", "f1"):
        for k, g in enumerate(pn.QUARTER_LABELS):
            rows.append(dict(metric=m, group=g, n_models=[73, 73, 72, 72, 290][k], n_tiles=25 if m == "auc" else 27,
                             id_acc_pooled=0.7, id=[0.659, 0.770, 0.794, 0.825, 0.762][k],
                             ood=[0.679, 0.762, 0.770, 0.767, 0.744][k], delta=deltas[m][k], ci_lo=-0.05, ci_hi=0.1,
                             tiles_worse=15, wilcoxon_p=0.01, models_worse=worse[m][k],
                             holm_p_quarters=holm[m][k] if k < 4 else np.nan))
    return pd.DataFrame(rows)


def check_perf():
    print("5. Table tab:perf and the Performance Analysis")
    R = dict(perf_strength=strength_table())
    t = pn.table_perf(R)
    lines = t["tex"].splitlines()
    check(lines[2] == r"\textbf{Quartile} & \textbf{Accuracy} $\boldsymbol{\Delta}$ & \textbf{AUROC} "
                      r"$\boldsymbol{\Delta}$ & \textbf{F1} $\boldsymbol{\Delta}$ \\"
          and lines[4] == r"Weakest & $-$0.020 & 0.028 & 0.050 \\" and lines[7] == r"Strongest & 0.058 & 0.057 & 0.108 \\"
          and lines[8] == r"\midrule" and lines[9] == r"All models & 0.017 & 0.029 & 0.068 \\",
          "the rows in the paper's format, all models after a rule")
    items = {i["label"]: i["value"] for i in pn.perf_items(R["perf_strength"], lambda label, value: dict(
        label=label, value=value))}
    check(items["models per quartile (by pooled ID accuracy, weakest first)"] == "73, 73, 72, 72"
          and items["weakest quartile: share of its models less accurate on Zone A"] == "39.7%"
          and items["strongest quartile: models; share worse on Zone A (accuracy, AUROC, F1)"] == "72; 1.00, 1.00, 1.00"
          and items["per-tile ID accuracy: second and strongest quartile"] == "0.770, 0.825"
          and items["accuracy Delta by quartile (weakest first)"] == "-0.020, 0.008, 0.024, 0.058",
          "the quartiles' models, shares, accuracies and Deltas")
    sig = [v for k, v in items.items() if k.startswith("quartiles significant")][0]
    check(sig == "Strongest; 0.0220", f"significant in all three metrics after Holm: {sig}")


SHIFT = dict(n_models=290, metrics=dict(
    acc=dict(pooled_delta=-0.0338, tile_id=0.7617, tile_ood=0.7444, tile_delta=0.0172, ci_delta=(-0.0419, 0.0763),
             n_tiles=27),
    auc=dict(pooled_delta=-0.0381, tile_id=0.8173, tile_ood=0.7881, tile_delta=0.0292, ci_delta=(-0.0378, 0.0962),
             n_tiles=25),
    f1=dict(pooled_delta=-0.0161, tile_id=0.7226, tile_ood=0.6550, tile_delta=0.0676, ci_delta=(-0.0081, 0.1432),
            n_tiles=27)))


def check_other():
    print("6. Table tab:shift, and the numbers of the other paragraphs")
    t = pn.table_shift(dict(shift=SHIFT))["tex"].splitlines()
    check(t[0] == r"\begin{tabular}{@{}lcccc@{}}" and t[2] == r" & \textbf{Pooled} & \multicolumn{3}{c}{\textbf{Per tile}} \\"
          and t[6] == r"Accuracy & $-$0.034 & 0.762 & 0.744 & 0.017 [$-$0.042, 0.076] \\"
          and t[8] == r"F1 & $-$0.016 & 0.723 & 0.655 & 0.068 [$-$0.008, 0.143] \\" and len(t) == 11,
          "tab:shift: pooled Delta, then per tile ID, OOD and Delta [95% CI], one row per metric")
    f = pd.DataFrame(dict(set=["Train"] * 4 + ["ID test"] * 2 + ["OOD"] * 2, point_id=range(8),
                          landcover=[21, 22, 90, 82, 90, 21, 42, 81],
                          hand=[1.0, np.nan, 1.0, 1.0, np.nan, 1.0, 1.0, 1.0],
                          log10_dist_coast=[3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 4.0, 5.0]))
    st = pn.set_stats(dict(figure1=f))
    check(st["missing"]["hand"] == 0.25 and st["missing"]["landcover"] == 0 and st["any_missing"] == 0.25
          and st["any_missing_by_set"] == {"Train": 0.25, "ID test": 0.5, "OOD": 0.0}
          and np.isclose(st["coast_km"]["Train"], 5.5) and np.isclose(st["coast_km"]["ID test"], 100)
          and st["developed"]["Train"] == 0.5, "the three sets: missing shares, median distance to the coast, developed land")
    pts = pd.DataFrame(dict(component_name=["W"] * 4 + ["V"] * 3 + ["C"] * 2 + ["X"], in_component=[True] * 9 + [False],
                            label=[0, 0, 0, 1, 1, 1, 0, 1, 1, 1], landcover=[90, 95, 90, 42, 90, 90, 81, 82, 82, 90]))
    g = pn.gis_numbers(dict(region_points=pts))
    check(g["points"] == 9 and g["regions"] == 3 and g["wetland"] == dict(names=["V", "W"], points=7)
          and g["other"] == dict(names=["C"], points=2) and g["nonflood"]["W"] == 3 and g["crops"]["C"] == 1.0,
          "the regions: wetland regions by their majority land cover, non-flood points, crops")
    rows = []
    for pool in ("Other Zone A", "Zone AE"):
        for metric in ("eta", "unmatched"):
            for name, kind, obs, med, p_raw, p_holm in (("A", "region", 0.6, 0.3, 0.01, 0.02), ("B", "region", 0.4, 0.3, 0.3, 0.3),
                                                        ("All regions", "pooled", 0.5, 0.3, 0.004, np.nan)):
                if metric == "unmatched":
                    obs, med, p_raw, p_holm = 0.0, 0.03, 1.0, (np.nan if kind == "pooled" else 1.0)
                rows.append(dict(pool=pool, metric=metric, region=name, kind=kind, observed=obs, null_median=med,
                                 p_raw=p_raw, p_holm=p_holm))
    rt = pn.region_test_numbers(dict(region_tests=pd.DataFrame(rows), region_tests_summary=dict(draws=1000, knn=10)))
    check(rt["eta_significant_both"] == ["A"] and rt["eta_above_both"] == 2 and rt["unmatched_p_min"] == 1.0
          and rt["eta_pooled_p"] == {"Other Zone A": 0.004, "Zone AE": 0.004}, "the tests against random regions")
    tt = pd.DataFrame(dict(k=[20, 20, 10], search=["GTV", "OODSelect", "GTV"], smoothing=[True, False, True],
                           r_te_median=[-0.69, -0.97, -0.5], p_holm=[np.nan, 1e-7, np.nan]))
    tn = pn.trial_numbers(dict(trial_tests=tt, trial_summary=dict(k=20, gtv_smoothing_r_te_negative=20, n=20)))
    check(tn == dict(k=20, n_tests=1, p_max=1e-7, negative=20, n=20, r_te_median=-0.69),
          "the trial tests: the rows of the run's K only")


def latest_complete(results: Path = Path("results")) -> Path | None:
    runs = [m.parent for m in results.glob("*/manifest.json") if json.loads(m.read_text()).get("complete")]
    return max(runs, key=lambda p: p.name) if runs else None


def check_run():
    print("7. the latest complete run")
    run = latest_complete()
    if run is None:
        print("  skip  no complete run under results/ on this machine")
        return
    R = pn.load(run)
    tabs = pn.tables(R)
    labels = [t["label"] for t in tabs]
    check(labels == ["tab:shift", "tab:search", "tab:regions", "tab:perf", "tab:models", "tab:trialtests",
                     "tab:regiontests"], f"{run}: the seven tables {labels}")
    there = {t["name"]: run / "paper" / "tables" / f"{t['name']}.tex" for t in tabs}
    there = {n: f for n, f in there.items() if f.exists()}
    differ = [t["name"] for t in tabs if t["name"] in there and there[t["name"]].read_text() != t["tex"] + "\n"]
    check(not differ, f"the same LaTeX as the {len(there)} tables in {run}/paper/tables/"
                      f"{' (differ: ' + ', '.join(differ) + ')' if differ else ''}")
    secs = pn.numbers(R)
    check(len(secs) == 15 and all(items for _, items in secs)
          and all(set(i) == {"label", "value"} and i["value"] for _, items in secs for i in items),
          f"{len(secs)} sections of numbers, none empty, every item a label and a value")
    check(pn.mu_choice(R)["reproduces"], "the rule on the run's own mu sweep picks the run's mu")


def main() -> int:
    check_formats()
    check_tables()
    check_mu()
    check_budgets()
    check_perf()
    check_other()
    check_run()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
