#!/usr/bin/env python3
"""Checks for region_tests.py (regions against random same-size regions). Run from the repo root:
.venv/bin/python aotil/test_region_tests.py

1. grow: n distinct points, connected in the pool's graph, the seed first; the same generator gives the same
   region; a seed in a piece smaller than n is redrawn; n larger than every piece is refused.
2. p_greater: (1 + #{null >= observed}) / (1 + B), with an undefined null value counted as >= observed.
3. Scorer on a synthetic world: the real regions through it give region_match.run's region rows and its "All
   regions" row, value for value; a region of Zone AE points never matches a point in a tile it touches.
4. test_table and Table tab:regiontests (paper_numbers.latex_regiontests) on a hand-made null: p-values, Holm across
   the regions but not on the pooled row, the null's median and 95% range, the formats.
5. On the latest complete run under results/, when there is one: the sanity check passes, and draws made in one
   process and in two are identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph  # noqa: E402
import paper_numbers as pn  # noqa: E402
import region_match as rm  # noqa: E402
import region_tests as rt  # noqa: E402
from test_region_match import synthetic_world  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def check_grow():
    print("1. grow")
    rng = np.random.default_rng(3)
    lon, lat = -82 + rng.random(400), 28 + rng.random(400)
    A = graph.build_adjacency(lon, lat, k=10)
    g = rt.PoolGraph(A)
    ok = True
    for b in range(30):
        r = rt.grow(g, 37, np.random.default_rng([0, 0, b]))
        n_pieces, _ = connected_components(A[r][:, r], directed=False)
        ok &= len(r) == 37 and len(set(r.tolist())) == 37 and n_pieces == 1
    check(ok, "30 regions of 37 points: distinct points, one connected piece each")
    a, b = rt.grow(g, 37, np.random.default_rng([0, 0, 5])), rt.grow(g, 37, np.random.default_rng([0, 0, 5]))
    c = rt.grow(g, 37, np.random.default_rng([0, 0, 6]))
    check(np.array_equal(a, b) and not np.array_equal(a, c), "the same generator gives the same region, another one another")
    # A path of 5 points and a separate path of 30: a region of 10 points can only grow in the second.
    edges = [(i, i + 1) for i in range(4)] + [(i, i + 1) for i in range(5, 34)]
    i, j = np.array(edges).T
    P = sp.coo_matrix((np.ones(len(edges)), (i, j)), shape=(35, 35))
    P = ((P + P.T) > 0).astype(float).tocsr()
    g2 = rt.PoolGraph(P)
    regions = [rt.grow(g2, 10, np.random.default_rng(s)) for s in range(40)]
    check(g2.piece_size.tolist() == [5] * 5 + [30] * 30 and all(r.min() >= 5 for r in regions)
          and all(np.ptp(r) == 9 for r in regions), "a seed in the 5-point piece is redrawn; a path region is an interval")
    try:
        rt.grow(g2, 31, np.random.default_rng(0))
        ok = False
    except ValueError:
        ok = True
    check(ok, "n larger than every connected piece is refused")


def check_p():
    print("2. p_greater")
    null = np.array([0.1, 0.2, 0.3, 0.4])
    check(rt.p_greater(0.3, null) == 3 / 5 and rt.p_greater(0.5, null) == 1 / 5 and rt.p_greater(0.0, null) == 1.0,
          "(1 + #{null >= observed}) / (1 + B), ties counted")
    check(rt.p_greater(0.5, np.array([0.1, np.nan, 0.2, 0.3])) == 2 / 5, "an undefined null value counts as >= observed")


def world():
    ood, idd = synthetic_world(n_ood=600, n_id=600)
    ctx = rm.prepare(ood, idd, ["f1", "f2", "f3"])
    members = {0: np.flatnonzero(ood.tile_50km == "0_0")[:40], 1: np.flatnonzero(ood.tile_50km == "1_1")[:25],
               2: np.flatnonzero(ood.tile_50km.isin(["1_0", "2_0"]))[:30]}
    mask = np.zeros(len(ood), bool)
    for cols in members.values():
        mask[cols] = True
    return ctx, members, mask


def check_scorer():
    print("3. Scorer")
    ctx, members, mask = world()
    sc = rt.Scorer(ctx)
    ref = rm.run(ctx, mask, members)
    check(sc.eps == ref["summary"]["eps"], f"the same caliper as region_match.run ({sc.eps:.4f})")
    mine = pd.DataFrame(sc.rows({c: sc.zone_a(cols) for c, cols in members.items()}))
    theirs = ref["table"][ref["table"].kind.isin(["region", "pooled"])].copy()
    theirs["component"] = theirs.component.fillna(rt.POOLED).astype(int)
    cols = ["n", "n_matched", "unmatched", "eta", "pos_points", "pos_matches", "dist_median", "n_missing"]
    a = mine.set_index("component")[cols].sort_index().to_numpy(float)
    b = theirs.set_index("component")[cols].sort_index().to_numpy(float)
    check(np.array_equal(a, b, equal_nan=True) and len(mine) == 4, "the real regions reproduce region_match.run's rows exactly")
    pool = sc.pool
    region = np.flatnonzero(np.isin(pool.tile_code, [0, 1]))[:50]
    y, idx, dist, missing = sc.zone_ae(region)
    hit = idx[idx >= 0]
    check(len(y) == 50 and missing == 0 and len(hit) > 0 and not np.isin(pool.tile_code[hit], np.unique(pool.tile_code[region])).any()
          and np.all(dist[idx >= 0] <= sc.eps) and all(pool.landcover[j] == pool.landcover[region[r]]
                                                       for r, row in enumerate(idx) for j in row[row >= 0]),
          "a Zone AE region: matches within eps, of the same land cover, never in a tile the region touches")


def check_table():
    print("4. test_table and Table tab:regiontests")
    observed = pd.DataFrame(dict(component=[0, 1, rt.POOLED], n=[60, 40, 100], eta=[0.70, 0.30, 0.54],
                                 unmatched=[0.00, 0.05, 0.02]))
    rng = np.random.default_rng(0)
    rows = []
    for pool in rt.POOLS:
        for b in range(199):
            for cid in (0, 1, rt.POOLED):
                rows.append(dict(pool=pool, draw=b, component=cid, eta=0.3 + 0.05 * rng.standard_normal(),
                                 unmatched=abs(0.05 * rng.standard_normal())))
    null = pd.DataFrame(rows)
    t = rt.test_table(observed, null, {0: "Liberty", 1: "Dixie"})
    check(len(t) == 12 and t.region.tolist()[:3] == ["Liberty", "Dixie", "All regions"] and t.metric.tolist()[0] == "eta"
          and t.pool.tolist()[:6] == ["Other Zone A"] * 3 + ["Zone AE"] * 3, "rows: metric, pool, regions by size, then all regions")
    r = t[(t.pool == "Zone AE") & (t.metric == "eta")].set_index("region")
    v = null[(null.pool == "Zone AE") & (null.component == 0)].eta.to_numpy()
    check(r.loc["Liberty", "p_raw"] == 1 / 200 and np.isclose(r.loc["Liberty", "null_median"], np.median(v))
          and np.isclose(r.loc["Liberty", "null_lo"], np.percentile(v, 2.5)) and int(r.loc["Liberty", "draws"]) == 199,
          "an observed value above every null value: p = 1 / (1 + B); the null's median and 95% range")
    check(np.isclose(r.loc["Liberty", "p_holm"], min(1, 2 * r.loc["Liberty", "p_raw"]))
          and r.loc["Dixie", "p_holm"] >= r.loc["Dixie", "p_raw"] and np.isnan(r.loc["All regions", "p_holm"]),
          "Holm across the two regions; the pooled row is not corrected")
    u = t[(t.pool == "Other Zone A") & (t.metric == "unmatched")].set_index("region")
    check(u.loc["Liberty", "p_raw"] == 1.0, "an unmatched share of 0 can never be significant (every null value is >= 0)")
    tex = pn.latex_regiontests(t).splitlines()
    check(tex[0] == r"\begin{tabular}{@{}lccccc@{}}" and "Random regions of other Zone A" in tex[2]
          and "Random regions of Zone AE" in tex[2] and tex[4].startswith(r"\textbf{Region} & \textbf{Observed} & ")
          and "Liberty & 0.70 & 0." in tex[7] and tex[7].count("0.010") == 2 and r"\addlinespace" not in tex
          and sum("multicolumn" in x for x in tex) == 3 and r"Label disagreement $\eta$" in tex[6]
          and tex[-2] == r"\bottomrule", "the paper's layout (a header per pool, two blocks), two decimals for the "
                                          "shares, three for the p-values")


def latest_complete(results: Path = Path("results")) -> Path | None:
    runs = [m.parent for m in results.glob("*/manifest.json") if json.loads(m.read_text()).get("complete")]
    return max(runs, key=lambda p: p.name) if runs else None


def check_run():
    print("5. the latest complete run")
    run = latest_complete()
    if run is None:
        print("  skip  no complete run under results/ on this machine")
        return
    data = Path(json.loads((run / "manifest.json").read_text())["settings"]["data"])
    if not (data / "dataset_FL.parquet").exists():
        print(f"  skip  {data}/dataset_FL.parquet is not on this machine")
        return
    S = rt.load(run, data)
    san = rt.sanity(S)["check"]
    check(san["ok"] and san["equals_region_match_run"] and san["equals_stored_table"] and san["max_abs_diff_vs_stored"] == 0.0,
          f"the real regions reproduce Table tab:regions exactly ({san['rows']} rows, eps {san['eps']:.4f})")
    one = rt.all_draws(S, 3, 1, data)
    two = rt.all_draws(S, 3, 2, data)
    check(one.equals(two) and len(one) == 2 * 3 * (len(S["members"]) + 1) and (one[one.component >= 0].n > 0).all(),
          "3 draws per pool: the same in one process and in two")
    sizes = {c: len(v) for c, v in S["members"].items()}
    check(all(int(r["size"]) == sizes[int(r.component)] for _, r in one[one.component >= 0].iterrows()),
          "every random region has its real region's size")


def main() -> int:
    check_grow()
    check_p()
    check_scorer()
    check_table()
    check_run()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
