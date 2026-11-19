#!/usr/bin/env python3
"""Checks for paper_numbers.py (the tables and numbers make_paper.py writes). Run from the repo root:
.venv/bin/python aotil/test_paper_numbers.py

1. The paper's number formats: signed cells ($-$0.97, $+$0.84), Delta cells ($-$0.034, 0.017), shares, words.
2. paper_tables finds each table's tabular block by its label; paper_check passes rows the paper has, fails the
   others, and lists the paper rows that were not generated; a phrase passes only when the paper contains it.
3. The Table 2 block from a hand-made subsets table, row for row in the paper's format, at the mu of each loss that
   the run's manifest records (one mu per loss; a single number in the runs before 2026-11-17).
4. The mu sweep table and the choice of mu: the manifest's rule applied to the run's own sweep, and whether it picks
   the run's mu.
5. budget_numbers on a hand-made budget grid.
6. Table tab:perf and its paragraph from a hand-made by_model_strength table (perf.py's columns): the rows in the
   paper's format, the numbers and phrases, the self-check against Table tab:shift; a commented-out table or
   sentence of the paper is not in the paper (strip_comments keeps an escaped \\%).
"""
from __future__ import annotations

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
    check(pn.share(0.7864) == "0.79" and pn.word(8) == "eight" and pn.tex_thousands(10000) == "10{,}000",
          "shares, number words, math-mode thousands")


MU = dict(laplacian=10, gtv=30)                 # the mu of each loss in the hand-made runs below
MANIFEST = dict(settings=dict(mu=MU, mu_rule="R1"))


TEX = r"""
\begin{table}[t]
\begin{tabular}{@{}lccc@{}}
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
\end{tabular}
\caption{Subset search.}
\label{tab:search}
\end{table}
OODSelect finds an inversion of $-0.97$ on test models it never saw.
"""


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
    print("2-3. tables against a paper")
    R = dict(shift=dict(corr_te_all=0.8379, corr_te_all_ci=(0.7404, 0.9010), n_test_models=58),
             subsets=subsets_table(), manifest=MANIFEST)
    check(pn.run_mu(R) == {"OODSelect": 0.0, "Laplacian": 10.0, "GTV": 30.0}
          and pn.run_mu(dict(manifest=dict(settings=dict(mu=3)))) == {"OODSelect": 0.0, "Laplacian": 3.0, "GTV": 3.0},
          "run_mu: one mu per loss from the manifest (a single number in older runs is both losses')")
    check(pn.pick(R, "GTV", 500, True).purity == 0.858 and pn.pick(R, "GTV", 500, True, mu=3).purity == 0.3
          and pn.pick(R, "Laplacian").mu == 10, "pick: the row at the run's mu of the loss unless mu is given")
    try:
        pn.run_mu(dict(manifest=None))
        ok = False
    except ValueError:
        ok = True
    check(ok, "run_mu refuses a run whose manifest records no mu")
    t = pn.table_search(R)
    check(pn.paper_tables(TEX)["tab:search"].count("\\\\") == 8, "the paper's tab:search block is found by its label")
    res = pn.paper_check([t], [], TEX)
    check(all(s == "PASS" for _, s, _ in res) and len(res) == len(t["tex"].splitlines()),
          f"every generated row is in the paper ({len(res)} rows PASS)")
    R["subsets"].loc[(R["subsets"].search == "GTV") & R["subsets"].smoothing, "r_te"] = -0.79
    res = pn.paper_check([pn.table_search(R)], [], TEX)
    fails = [w for w, s, _ in res if s == "FAIL"]
    check(len(fails) == 2 and any("not generated" in w for w in fails), f"a changed cell fails, and the paper's row is listed: {fails}")
    secs = [("Results", [dict(label="OODSelect", value="-0.97", phrase="OODSelect finds an inversion of $-0.97$"),
                         dict(label="wrong", value="-0.96", phrase="OODSelect finds an inversion of $-0.96$")])]
    res = pn.paper_check([], secs, TEX)
    check([s for _, s, _ in res] == ["PASS", "FAIL"], "a phrase passes only when the paper contains it")


def check_mu():
    print("4. the mu sweep and the choice of mu")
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
    check(ch["rule"] == "R1" and ch["mu"] == dict(laplacian=10.0, gtv=30.0) and ch["reproduces"],
          f"rule R1 on the run's own sweep picks the run's mu ({ch['mu']})")
    other = dict(R, manifest=dict(settings=dict(mu=dict(laplacian=3, gtv=30), mu_rule="R1")))
    check(pn.mu_choice(other)["reproduces"] is False, "a run at another mu does not reproduce the rule's pick")
    full = dict(R, subsets=R["subsets"].assign(r_test_search=R["subsets"].r_te, n=500), zoo=None, data=None,
                shift=None, match=None, components=None)
    passed = {n: ok for n, ok, _ in pn.checks(full)}
    check(passed.get("mu: rule R1 on this run's own mu sweep picks the run's mu") is True
          and passed.get("mu: the chosen GTV + smoothing search has >= 3 components and r_val <= -0.5") is True,
          "the self-checks include the rule's reproduction and the stop check of the chosen GTV search")
    half = dict(R, subsets=R["subsets"][R["subsets"].mu != 1])
    check(pn.mu_sweep(half)["complete"] is False and pn.mu_choice(half) is None
          and pn.mu_choice(dict(R, manifest=dict(settings=dict(mu=3)))) is None,
          "no choice from an incomplete sweep, or from a run whose manifest names no rule")


def check_budgets():
    print("5. budget numbers")
    budgets = [10, 20, 50, 100, 250, 500, 750, 1000, 2500, 5000, 7500, 10000, 15000]
    rows = []
    for s_i, search in enumerate(pn.SEARCHES):
        for sm in (False, True):
            for b in budgets:
                r = 0.5 if b == 15000 else (-0.2 if (sm and b < 50) else -0.8)
                pur = 0.9 if search == "GTV" else 0.5
                rows.append(dict(search=search, smoothing=sm, S=b, mu=MU.get(search.lower(), 0), group="budget grid",
                                 r_te=r - (0.05 if search == "Laplacian" and sm else 0), purity=pur))
    R = dict(subsets=pd.DataFrame(rows), zoo=dict(n_ood=17346), data=None)
    bn = pn.budget_numbers(R)
    check(bn["largest_all_invert"] == 10000 and bn["plain_all_invert_to_10000"] and bn["smoothed_from"] == 50,
          "inverts up to 10,000 alone, from 50 with smoothing")
    check(bn["none_inverts_at_largest"] and round(bn["largest_share"], 2) == 0.86 and all(bn["gtv_most_coherent"]),
          "none inverts at 15,000 (86% of Zone A); GTV the most coherent")
    check(np.isclose(bn["gtv_vs_lap_sm"][0], 0.05), "GTV + smoothing inverts 0.05 less than the Laplacian + smoothing")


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
    print("6. Table tab:perf and its paragraph")
    R = dict(perf_strength=strength_table())
    t = pn.table_perf(R)
    lines = t["tex"].splitlines()
    check(lines[2] == r"\textbf{Quartile} & \textbf{Accuracy} $\boldsymbol{\Delta}$ & \textbf{AUROC} "
                      r"$\boldsymbol{\Delta}$ & \textbf{F1} $\boldsymbol{\Delta}$ \\"
          and lines[4] == r"Weakest & $-$0.020 & 0.028 & 0.050 \\" and lines[7] == r"Strongest & 0.058 & 0.057 & 0.108 \\"
          and lines[8] == r"\midrule" and lines[9] == r"All models & 0.017 & 0.029 & 0.068 \\",
          "the rows in the paper's format, all models after a rule")
    items = {i["label"]: i for i in pn.perf_items(R["perf_strength"], lambda label, value, phrase=None, raw=None:
                                                  dict(label=label, value=value, phrase=phrase))}
    phrases = [i["phrase"] for i in items.values() if i["phrase"]]
    check("only 40\\% of its models are less accurate there" in phrases
          and "it does lose 0.028 AUROC and 0.050 F1" in phrases
          and "The strongest quartile loses 0.058 accuracy, 0.057 AUROC, and 0.108 F1" in phrases
          and "all 72 of its models do worse on Zone A in every metric" in phrases
          and "Holm's correction over the four quartiles, $p\\leq0.022$" in phrases
          and "ID accuracy rises from 0.770 in the second quartile to 0.825 in the strongest" in phrases,
          "the paragraph's phrases")
    sig = [i for k, i in items.items() if k.startswith("quartiles significant")][0]
    check(sig["value"] == "Strongest", f"significant in all three metrics after Holm: {sig['value']}")
    shift = dict(metrics={m: dict(tile_id=0.762, tile_ood=0.744, tile_delta=d, wilcoxon_p=0.01, n_tiles=n)
                          for m, d, n in (("acc", 0.0172, 27), ("auc", 0.0292, 25), ("f1", 0.0676, 27))},
                 palm_beach=dict(tile="30_10", county_fips="12099"))
    chk = dict((name, ok) for name, ok, _ in pn.checks(dict(R, shift=shift)) if name.startswith("perf"))
    check(len(chk) == 2 and all(chk.values()), "self-checks: all models = Table tab:shift; the quartiles hold every model")
    shift["metrics"]["f1"]["tile_delta"] = 0.07
    chk = dict((name, ok) for name, ok, _ in pn.checks(dict(R, shift=shift)) if name.startswith("perf"))
    check(not chk["perf: the All models rows of Table tab:perf equal Table tab:shift (per tile)"],
          "a different Table tab:shift fails the self-check")
    body = "\n".join(f"% {x}" for x in t["tex"].splitlines())
    tex = ("\\begin{table}\n% \\begin{tabular}{l}\n% x\n% \\end{tabular}\n\\end{table}\n"
           "\\begin{table}[t]\n" + body + "\n% \\label{tab:perf}\n\\end{table}\n"
           "% The strongest quartile loses 0.058 accuracy, 0.057 AUROC, and 0.108 F1.\n"
           "Kept: only 40\\% of its models are less accurate there % a comment\n")
    res = {w: st for w, st, _ in pn.paper_check([t], [("perf", list(items.values()))], tex)}
    check(res.get("tab:perf") == "NOT IN PAPER", "a commented-out table is not in the paper")
    check(res.get("perf: strongest quartile: accuracy, AUROC, F1 Delta") == "FAIL"
          and res.get("perf: weakest quartile: accuracy Delta; share of its models less accurate on Zone A") == "PASS",
          "a commented-out sentence fails; text before a comment, with an escaped \\%, passes")
    check(pn.strip_comments("95\\% CI % note\n% gone\nkeep") == "95\\% CI \n\nkeep", "strip_comments")


def main() -> int:
    check_formats()
    check_tables()
    check_mu()
    check_budgets()
    check_perf()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
