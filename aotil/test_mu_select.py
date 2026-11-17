#!/usr/bin/env python3
"""Checks for mu_select.py (the choice of mu from the validation trade-off). Run from the repo root:
.venv/bin/python aotil/test_mu_select.py

1. Rule R1 on a hand-made table: the mu that maximizes purity - r_val among the searches with smoothing; the searches
   without smoothing and the test correlation r_te play no part; a tie goes to the smaller mu.
2. Rule R3: the highest purity among the searches with smoothing whose r_val is within 0.05 of OODSelect's (without
   smoothing); a tie goes to the smaller mu; an error when no search qualifies.
3. The stop checks of the chosen GTV + smoothing search (at least 3 components, r_val <= -0.5).
4. The command line writes tradeoff.csv (every S = 500 row) and choice.json (rule, mu per loss, every mu's score).
5. On the stored 2026-11-12 run, when it exists: R1 gives Laplacian 10 and GTV 30, R3 gives Laplacian 1 and GTV 0.3.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mu_select  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def table(gtv: dict, lap: dict, ood_r_val: float = -0.98, plain: dict | None = None) -> pd.DataFrame:
    """A subsets table at S = 500. gtv / lap: mu -> (r_val, purity[, components]) of the search with smoothing;
    plain: the same for GTV without smoothing (default: a strong, incoherent search at every mu)."""
    rows = [dict(unit="oodselect_S500", search="OODSelect", method="oodselect", mu=0.0, S=500, smoothing=sm,
                 r_val=ood_r_val + (0.07 if sm else 0), r_te=0.9, purity=0.6 if sm else 0.1, components=0,
                 comp_points=0) for sm in (False, True)]
    for method, name, spec in (("gtv", "GTV", gtv), ("laplacian", "Laplacian", lap)):
        for mu, v in spec.items():
            rows.append(dict(unit=f"{method}_mu{mu:g}_S500", search=name, method=method, mu=float(mu), S=500,
                             smoothing=True, r_val=v[0], r_te=0.9, purity=v[1], components=v[2] if len(v) > 2 else 5,
                             comp_points=300))
            p = (plain or {}).get(mu, (-0.99, 0.99)) if method == "gtv" else (-0.99, 0.99)
            rows.append(dict(unit=f"{method}_mu{mu:g}_S500", search=name, method=method, mu=float(mu), S=500,
                             smoothing=False, r_val=p[0], r_te=-0.99, purity=p[1], components=0, comp_points=0))
    rows.append(dict(unit="gtv_mu1_S100", search="GTV", method="gtv", mu=1.0, S=100, smoothing=True, r_val=-1.0,
                     r_te=-1.0, purity=1.0, components=9, comp_points=100))        # another budget: ignored
    return pd.DataFrame(rows)


def check_r1():
    print("1. rule R1")
    t = table(gtv={1: (-0.90, 0.70), 3: (-0.92, 0.86), 10: (-0.82, 0.78), 30: (-0.93, 0.91)},
              lap={1: (-0.94, 0.78), 3: (-0.93, 0.81), 10: (-0.92, 0.86), 30: (-0.92, 0.86)})
    c = mu_select.choose(t, "R1")
    check(c["mu"] == dict(laplacian=10.0, gtv=30.0), f"the largest purity - r_val with smoothing: {c['mu']}")
    check([s["mu"] for s in c["scores"]["laplacian"] if s["chosen"]] == [10.0]
          and abs(c["scores"]["gtv"][1]["score"] - 1.78) < 1e-12, "a tie (Laplacian 10 and 30) goes to the smaller mu")
    check(mu_select.choose(t.drop(columns="r_te"), "R1")["mu"] == c["mu"], "r_te is never read")
    check(mu_select.choose(t.assign(r_te=t.r_te[::-1].to_numpy()), "R1")["mu"] == c["mu"]
          and len(c["scores"]["gtv"]) == 4, "the searches without smoothing and other budgets play no part")


def check_r3():
    print("2. rule R3")
    # OODSelect without smoothing: r_val -0.98, so the threshold is -0.93.
    t = table(gtv={0.3: (-0.94, 0.80), 3: (-0.92, 0.86), 30: (-0.93, 0.80)},
              lap={0.01: (-0.938, 0.73), 1: (-0.942, 0.78), 10: (-0.925, 0.86)})
    c = mu_select.choose(t, "R3")
    check(abs(c["r3_threshold"] + 0.93) < 1e-12 and c["mu"] == dict(laplacian=1.0, gtv=0.3),
          f"the highest purity among r_val <= {c['r3_threshold']:.2f}; a tie in purity goes to the smaller mu: {c['mu']}")
    check([s["eligible"] for s in c["scores"]["gtv"]] == [True, False, True], "the searches past the threshold are not eligible")
    try:
        mu_select.choose(table(gtv={3: (-0.5, 0.9)}, lap={3: (-0.95, 0.8)}), "R3")
        ok = False
    except ValueError:
        ok = True
    check(ok, "an error when no search of a loss qualifies")
    try:
        mu_select.choose(t, "R2")
        ok = False
    except ValueError:
        ok = True
    check(ok, "an unknown rule is refused")


def check_stop():
    print("3. the stop checks")
    lap = {3: (-0.9, 0.8)}
    ok = mu_select.choose(table(gtv={3: (-0.9, 0.9, 3)}, lap=lap), "R1")["gtv_smoothing_check"]
    few = mu_select.choose(table(gtv={3: (-0.9, 0.9, 2)}, lap=lap), "R1")["gtv_smoothing_check"]
    weak = mu_select.choose(table(gtv={3: (-0.4, 0.9, 8)}, lap=lap), "R1")["gtv_smoothing_check"]
    check(ok["ok"] and not few["ok"] and not weak["ok"],
          "3 components and r_val -0.9 pass; 2 components fail; r_val -0.4 fails")


def check_cli():
    print("4. the command line")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "run" / "smooth").mkdir(parents=True)
        t = table(gtv={3: (-0.92, 0.86), 30: (-0.93, 0.91)}, lap={3: (-0.93, 0.81), 10: (-0.92, 0.86)})
        t.to_csv(tmp / "run" / "smooth" / "subsets.csv", index=False)
        with redirect_stdout(io.StringIO()):
            code = mu_select.main(["--run", str(tmp / "run"), "--out", str(tmp / "out"), "--rule", "R1"])
        choice = json.loads((tmp / "out" / "choice.json").read_text())
        trade = pd.read_csv(tmp / "out" / "tradeoff.csv")
        check(code == 0 and choice["rule"] == "R1" and choice["mu"] == dict(laplacian=10.0, gtv=30.0)
              and set(choice["other_rules"]) == {"R3"} and len(choice["source_sha256"]) == 64,
              "choice.json: the rule, the mu of each loss, the other rule's picks, the source's hash")
        check(len(trade) == 10 and set(trade.S) == {500} and int(trade.chosen.sum()) == 2
              and {"r_val", "r_te", "purity", "components", "smoothing", "score_R1"} <= set(trade.columns),
              "tradeoff.csv: every S = 500 row, the two chosen searches flagged")


def check_stored():
    print("5. the stored 2026-11-12 run")
    src = Path("results/2026-11-12/smooth/subsets.csv")
    if not src.exists():
        print(f"  skip  {src} is not on this machine")
        return
    t = pd.read_csv(src)
    r1, r3 = mu_select.choose(t, "R1"), mu_select.choose(t, "R3")
    check(r1["mu"] == dict(laplacian=10.0, gtv=30.0) and r1["gtv_smoothing_check"]["ok"],
          f"R1: {r1['mu']}; the chosen GTV + smoothing search passes the stop checks")
    check(r3["mu"] == dict(laplacian=1.0, gtv=0.3), f"R3: {r3['mu']}")


def main() -> int:
    check_r1()
    check_r3()
    check_stop()
    check_cli()
    check_stored()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
