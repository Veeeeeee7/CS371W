#!/usr/bin/env python3
"""Choose the regularization weight mu of each loss from the trade-off between inversion and coherence.

Input: the subsets table of a run (smooth/subsets.csv), its rows at S = 500: for every mu of the grid, both losses
alone and followed by smoothing. Only two columns decide: r_val, the correlation of the hard top-S subset on the 58
validation models (more negative = a stronger inversion), and purity (higher = more coherent). The test correlation
r_te is never read by a rule: it stays the paper's held-out evaluation.

Rules, applied to each loss separately, on its searches *with smoothing* (the analyzed method ends with smoothing):
  R1  equal weight: the mu that maximizes purity - r_val. Ties go to the smaller mu.
  R3  inversion first: the mu with the highest purity among the searches whose r_val is at most
      r_val(OODSelect without smoothing) + 0.05. Ties go to the smaller mu.

  choose(subsets, rule)  the chosen mu of each loss, the score of every mu, and the two stop checks of the chosen
                         GTV + smoothing search (at least 3 components of >= c = 20 points; r_val <= -0.5)
  tradeoff(subsets)      every S = 500 row with r_val, r_te, purity, components and smoothing (the trade-off table)

Command line (writes tradeoff.csv and choice.json):
  .venv/bin/python aotil/mu_select.py --run results/2026-11-12 --out results/2026-11-17/mu_select --rule R1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RULES = ("R1", "R3")
LOSSES = ("laplacian", "gtv")
REPORTED_S = 500
R3_MARGIN = 0.05           # R3 keeps the searches within this of OODSelect's validation correlation
MIN_COMPONENTS = 3         # stop checks of the chosen GTV + smoothing search
MAX_R_VAL = -0.5
TRADEOFF_COLS = ["unit", "search", "method", "mu", "S", "smoothing", "r_val", "r_te", "ci_lo", "ci_hi", "purity",
                 "components", "comp_points"]


def at_budget(subsets: pd.DataFrame, S: int = REPORTED_S) -> pd.DataFrame:
    t = subsets[subsets.S == S].copy()
    t["smoothing"] = t.smoothing.astype(bool)
    return t


def tradeoff(subsets: pd.DataFrame, S: int = REPORTED_S) -> pd.DataFrame:
    """Every row at budget S, sorted by search, smoothing and mu, with score = purity - r_val (rule R1's)."""
    t = at_budget(subsets, S)
    t = t[[c for c in TRADEOFF_COLS if c in t.columns]].copy()
    t["score_R1"] = t.purity - t.r_val
    order = {"oodselect": 0, "laplacian": 1, "gtv": 2}
    t["_o"] = t.method.map(order)
    return t.sort_values(["_o", "smoothing", "mu"]).drop(columns="_o").reset_index(drop=True)


def choose(subsets: pd.DataFrame, rule: str = "R1", S: int = REPORTED_S) -> dict:
    """The chosen mu per loss under `rule`, with the score of every mu and the stop checks."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; one of {RULES}")
    t = at_budget(subsets, S)
    ood = t[(t.method == "oodselect") & ~t.smoothing]
    threshold = float(ood.r_val.iloc[0]) + R3_MARGIN if len(ood) else None
    if rule == "R3" and threshold is None:
        raise ValueError("rule R3 needs the OODSelect search without smoothing at this budget")
    out = dict(rule=rule, S=S, uses="r_val and purity of the searches with smoothing; r_te is not read",
               r3_threshold=threshold, mu={}, scores={})
    for loss in LOSSES:
        g = t[(t.method == loss) & t.smoothing].sort_values("mu")
        if g.empty:
            raise ValueError(f"no {loss} search with smoothing at S = {S}")
        if rule == "R1":
            score = (g.purity - g.r_val).to_numpy()
            eligible = np.ones(len(g), bool)
        else:
            score = g.purity.to_numpy()
            eligible = (g.r_val <= threshold).to_numpy()
            if not eligible.any():
                raise ValueError(f"rule R3: no {loss} search with smoothing has r_val <= {threshold:.3f}")
        best = np.where(eligible, score, -np.inf).max()
        pick = int(np.flatnonzero(eligible & (score == best))[0])      # sorted by mu: a tie goes to the smaller mu
        out["mu"][loss] = float(g.mu.iloc[pick])
        out["scores"][loss] = [dict(mu=float(m), score=float(s), eligible=bool(e), r_val=float(rv),
                                    purity=float(p), components=int(c), comp_points=int(n), chosen=i == pick)
                               for i, (m, s, e, rv, p, c, n) in enumerate(zip(
                                   g.mu, score, eligible, g.r_val, g.purity, g.components, g.comp_points))]
    chosen = t[(t.method == "gtv") & t.smoothing & np.isclose(t.mu, out["mu"]["gtv"])].iloc[0]
    out["gtv_smoothing_check"] = dict(
        mu=out["mu"]["gtv"], components=int(chosen.components), comp_points=int(chosen.comp_points),
        r_val=float(chosen.r_val), min_components=MIN_COMPONENTS, max_r_val=MAX_R_VAL,
        ok=bool(chosen.components >= MIN_COMPONENTS and chosen.r_val <= MAX_R_VAL))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder whose smooth/subsets.csv holds the mu sweep")
    ap.add_argument("--out", type=Path, required=True, help="folder for tradeoff.csv and choice.json")
    ap.add_argument("--rule", choices=RULES, default="R1")
    a = ap.parse_args(argv)
    src = a.run / "smooth" / "subsets.csv"
    if not src.exists():
        raise SystemExit(f"{src} is missing: run `run_experiments.py --stage search smooth --out {a.run}` first")
    subsets = pd.read_csv(src)
    table = tradeoff(subsets)
    choice = choose(subsets, a.rule)
    other = {r: choose(subsets, r)["mu"] for r in RULES if r != a.rule}
    choice.update(source=str(src), source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), other_rules=other)
    table["chosen"] = [bool(sm and m in choice["mu"] and np.isclose(mu, choice["mu"][m]))
                       for m, mu, sm in zip(table.method, table.mu, table.smoothing)]
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "tradeoff.csv", index=False)
    (a.out / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(f"mu_select: rule {a.rule} on {src}")
    for loss in LOSSES:
        rows = ", ".join(f"{s['mu']:g}: {s['score']:.4f}{'' if s['eligible'] else ' (not eligible)'}"
                         f"{' <-' if s['chosen'] else ''}" for s in choice["scores"][loss])
        print(f"  {loss}: mu = {choice['mu'][loss]:g}   ({rows})")
    chk = choice["gtv_smoothing_check"]
    print(f"  GTV + smoothing at mu {chk['mu']:g}: {chk['components']} components holding {chk['comp_points']} points, "
          f"r_val {chk['r_val']:+.3f}: {'ok' if chk['ok'] else 'STOP'}")
    print(f"  the other rule(s): {other}")
    print(f"wrote {a.out / 'tradeoff.csv'} and {a.out / 'choice.json'}")
    return 0 if chk["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
