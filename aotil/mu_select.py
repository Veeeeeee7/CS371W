#!/usr/bin/env python3
"""The choice of the regularization weight mu of each loss (Experiment Settings, "Regularization weight"; Appendix B,
Regularization Weight).

Input: the subsets table of a run (smooth/subsets.csv), its rows at S = 500: for every mu of the grid, both losses
alone and followed by smoothing. Only two columns decide: r_val, the correlation of the hard top-S subset on the 58
validation models (more negative = a stronger inversion), and purity (higher = more coherent). The test correlation
r_te is never read.

The rule, applied to each loss separately on its searches *with smoothing* (the analyzed method ends with smoothing):
the mu that maximizes the score purity - r_val. Ties go to the smaller mu.

  choose(subsets)   the chosen mu of each loss and the score of every mu (make_paper.py applies it to a run's own mu
                    sweep; fig_tradeoff.py draws the scores)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOSSES = ("laplacian", "gtv")
REPORTED_S = 500


def choose(subsets: pd.DataFrame, S: int = REPORTED_S) -> dict:
    """The chosen mu per loss, with the score, r_val, purity and components of every mu."""
    t = subsets[subsets.S == S].copy()
    t["smoothing"] = t.smoothing.astype(bool)
    out = dict(S=S, uses="r_val and purity of the searches with smoothing; r_te is not read", mu={}, scores={})
    for loss in LOSSES:
        g = t[(t.method == loss) & t.smoothing].sort_values("mu")
        if g.empty:
            raise ValueError(f"no {loss} search with smoothing at S = {S}")
        score = (g.purity - g.r_val).to_numpy()
        pick = int(np.flatnonzero(score == score.max())[0])           # sorted by mu: a tie goes to the smaller mu
        out["mu"][loss] = float(g.mu.iloc[pick])
        out["scores"][loss] = [dict(mu=float(m), score=float(s), r_val=float(rv), purity=float(p), components=int(c),
                                    comp_points=int(n), chosen=i == pick)
                               for i, (m, s, rv, p, c, n) in enumerate(zip(
                                   g.mu, score, g.r_val, g.purity, g.components, g.comp_points))]
    return out
