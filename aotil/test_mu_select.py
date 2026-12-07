#!/usr/bin/env python3
"""Checks for mu_select.py (the choice of mu from the validation trade-off). Run from the repo root:
.venv/bin/python aotil/test_mu_select.py

1. The rule on a hand-made table: the mu that maximizes purity - r_val among the searches with smoothing; the
   searches without smoothing, other budgets and the test correlation r_te play no part; a tie goes to the smaller mu.
2. The scores: one row per mu of each loss with its score, r_val, purity and components, the chosen one flagged.
3. An error when a loss has no search with smoothing at the budget.
4. On the latest complete run under results/, when there is one: the rule on the run's own mu sweep picks the mu
   its manifest records (settings.mu).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mu_select  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def table(gtv: dict, lap: dict, ood_r_val: float = -0.98) -> pd.DataFrame:
    """A subsets table at S = 500. gtv / lap: mu -> (r_val, purity[, components]) of the search with smoothing; the
    same search without smoothing is strong and incoherent at every mu."""
    rows = [dict(unit="oodselect_S500", search="OODSelect", method="oodselect", mu=0.0, S=500, smoothing=sm,
                 r_val=ood_r_val + (0.07 if sm else 0), r_te=0.9, purity=0.6 if sm else 0.1, components=0,
                 comp_points=0) for sm in (False, True)]
    for method, name, spec in (("gtv", "GTV", gtv), ("laplacian", "Laplacian", lap)):
        for mu, v in spec.items():
            rows.append(dict(unit=f"{method}_mu{mu:g}_S500", search=name, method=method, mu=float(mu), S=500,
                             smoothing=True, r_val=v[0], r_te=0.9, purity=v[1], components=v[2] if len(v) > 2 else 5,
                             comp_points=300))
            rows.append(dict(unit=f"{method}_mu{mu:g}_S500", search=name, method=method, mu=float(mu), S=500,
                             smoothing=False, r_val=-0.99, r_te=-0.99, purity=0.99, components=0, comp_points=0))
    rows.append(dict(unit="gtv_mu1_S100", search="GTV", method="gtv", mu=1.0, S=100, smoothing=True, r_val=-1.0,
                     r_te=-1.0, purity=1.0, components=9, comp_points=100))        # another budget: ignored
    return pd.DataFrame(rows)


T = table(gtv={1: (-0.90, 0.70), 3: (-0.92, 0.86), 10: (-0.82, 0.78), 30: (-0.93, 0.91)},
          lap={1: (-0.94, 0.78), 3: (-0.93, 0.81), 10: (-0.92, 0.86), 30: (-0.92, 0.86)})


def check_rule():
    print("1. the rule")
    c = mu_select.choose(T)
    check(c["mu"] == dict(laplacian=10.0, gtv=30.0) and c["S"] == 500,
          f"the largest purity - r_val with smoothing: {c['mu']}")
    check([s["mu"] for s in c["scores"]["laplacian"] if s["chosen"]] == [10.0],
          "a tie (Laplacian 10 and 30, both 1.78) goes to the smaller mu")
    check(mu_select.choose(T.drop(columns="r_te"))["mu"] == c["mu"], "r_te is never read")
    check(mu_select.choose(T.assign(r_te=T.r_te[::-1].to_numpy()))["mu"] == c["mu"]
          and len(c["scores"]["gtv"]) == 4, "the searches without smoothing and other budgets play no part")


def check_scores():
    print("2. the scores")
    c = mu_select.choose(T)
    g = c["scores"]["gtv"]
    check([s["mu"] for s in g] == [1.0, 3.0, 10.0, 30.0], "one row per mu, in increasing mu")
    check(abs(g[3]["score"] - 1.84) < 1e-12 and abs(g[1]["score"] - 1.78) < 1e-12
          and g[3]["r_val"] == -0.93 and g[3]["purity"] == 0.91 and g[3]["components"] == 5
          and g[3]["comp_points"] == 300, "each row: score = purity - r_val, r_val, purity, components (points)")
    check([s["chosen"] for s in g] == [False, False, False, True], "exactly the chosen mu is flagged")


def check_missing():
    print("3. a loss without searches")
    try:
        mu_select.choose(T[T.method != "laplacian"])
        ok = False
    except ValueError:
        ok = True
    check(ok, "an error when a loss has no search with smoothing at S = 500")


def latest_complete(results: Path = Path("results")) -> Path | None:
    runs = [m.parent for m in results.glob("*/manifest.json") if json.loads(m.read_text()).get("complete")]
    return max(runs, key=lambda p: p.name) if runs else None


def check_run():
    print("4. the latest complete run")
    run = latest_complete()
    if run is None or not (run / "smooth" / "subsets.csv").exists():
        print("  skip  no complete run under results/ on this machine")
        return
    mu = json.loads((run / "manifest.json").read_text())["settings"]["mu"]
    c = mu_select.choose(pd.read_csv(run / "smooth" / "subsets.csv"))
    check(c["mu"] == {k: float(mu[k]) for k in mu_select.LOSSES},
          f"{run}: the rule picks {c['mu']}, the manifest records {mu}")


def main() -> int:
    check_rule()
    check_scores()
    check_missing()
    check_run()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
