#!/usr/bin/env python3
"""Significance tests for the region analysis (Table tab:regions): each region against random contiguous regions of
the same size.

The table makes three claims about the regions of the analyzed subset. Each gets a one-sided permutation-style test:
  eta above the Zone AE baseline          a region's eta against random regions drawn from Zone AE
  the concept shift is in the regions     a region's eta against random regions drawn from the rest of Zone A
  no covariate shift                      a region's unmatched share against both; no significance is expected, and
                                          a large p is "no evidence of covariate shift", not proof of its absence
The unit is a whole region, never a point: points of a region are neighbours and spatially correlated, so a test
over points would be far too optimistic. In CS terms: the null distribution is built by resampling connected
subgraphs of the same node count from a k-nearest-neighbour graph, and scoring each with the same function.

Random region of n points in a pool (grow): draw a seed point uniformly from the pool; if its connected piece of
the pool's graph has fewer than n points, draw again; then breadth-first search from the seed, shuffling each new
frontier (the unvisited neighbours of the previous level, sorted by index and then permuted) and taking its points
in that order until the region has n points. The result is connected.
Two pools:
  Other Zone A   the Zone A test points outside the analyzed subset, on the search's graph A (graph.build_adjacency
                 of the OOD points, k = 10) restricted to them
  Zone AE        the Zone AE test points of the matching pool (those with every feature), on their own graph
                 (graph.build_adjacency of their coordinates, k = 10)
Scoring (Scorer): exactly region_match.run's treatment of a region: the same standardization and caliper eps,
candidates only in test tiles that hold no point of the region, the same land cover, up to 5 matches; unmatched
share and eta from region_match.set_row. Passing the real regions through it must reproduce the run's Table
tab:regions rows exactly, and run() stops when it does not.
Draws: B = 1,000 per pool. Draw b makes one random region for every real region (of that region's size; the regions
of one draw are drawn independently and may overlap), which gives one null value per region and one pooled value
(the regions' matches stacked, as in the "All regions" row). Draw b of a pool uses its own generator,
numpy.random.default_rng([SEED, pool number, b]) with SEED = 0, so the result does not depend on how the draws are
spread over processes.
p-values, one-sided "greater": (1 + #{null >= observed}) / (1 + B); a null value that is undefined (eta of a random
region with no matched point) counts as >= observed. Holm's correction across the regions within each (pool,
metric); the pooled tests are not corrected.

Writes <run>/region_tests/: region_tests.csv (per region and pooled, for each pool and metric: the observed value,
the null median and 95% range, the raw and Holm p-values), null_draws.parquet (every random region), summary.json
(the seed, B, eps, the sanity check) and tab_region_tests.tex.
Command line: .venv/bin/python aotil/region_tests.py --run results/2026-11-17 --jobs 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph  # noqa: E402
import region_match as rm  # noqa: E402
import regions  # noqa: E402
from search import unit_name  # noqa: E402
from shift import holm  # noqa: E402
from zoo import read_features  # noqa: E402

TAG = "FL_band_AE_s0"
DATA = Path("data/processed_v4")
REPORTED_S, KNN = 500, 10
SEED, B = 0, 1000
POOLS = ("Other Zone A", "Zone AE")              # pool number = position here (it enters each draw's generator)
POOL_NAMES = {"Other Zone A": "other Zone A", "Zone AE": "Zone AE"}    # as Table tab:regiontests heads them
METRICS = ("eta", "unmatched")
POOLED = -1                                      # the component id of the pooled row


# ------------------------------------------------------------------ random regions
class PoolGraph:
    """A pool's graph in CSR form with the size of each point's connected piece."""

    def __init__(self, A):
        A = A.tocsr()
        self.n = A.shape[0]
        self.indptr, self.indices = A.indptr, A.indices
        _, labels = connected_components(A, directed=False)
        self.piece_size = np.bincount(labels)[labels]


def grow(g: PoolGraph, n: int, rng: np.random.Generator) -> np.ndarray:
    """A random connected region of n points of the pool (indices into the pool), the seed first."""
    if n > g.piece_size.max():
        raise ValueError(f"no connected piece of the pool has {n} points")
    while True:
        seed = int(rng.integers(g.n))
        if g.piece_size[seed] >= n:
            break
    visited = np.zeros(g.n, bool)
    visited[seed] = True
    region, level = [seed], np.array([seed])
    while len(region) < n:
        frontier = np.unique(np.concatenate([g.indices[g.indptr[i]:g.indptr[i + 1]] for i in level]))
        frontier = rng.permutation(frontier[~visited[frontier]])
        level = frontier[: n - len(region)]
        visited[level] = True
        region.extend(level.tolist())
    return np.asarray(region, int)


# ------------------------------------------------------------------ scoring
class Scorer:
    """Match a region as region_match.run matches one, for a region of Zone A points or of pool (Zone AE) points."""

    def __init__(self, ctx: dict, k: int = rm.MAX_MATCHES, pct: float = rm.CALIPER_PCT):
        self.ctx, self.pool, self.k, self.n_tiles = ctx, ctx["pool"], k, ctx["n_tiles"]
        pool = self.pool
        own = rm.own_tile_exclusion(pool.tile_code, self.n_tiles)
        nearest = rm.match(pool, pool.z, pool.landcover, own, np.arange(len(pool)), k=1)[1][:, 0]
        self.eps = rm.caliper(nearest, pct)
        self.y_ood = ctx["ood"].label.to_numpy()
        self.lc_ood = ctx["ood"][rm.LANDCOVER].to_numpy()

    def zone_a(self, cols) -> tuple:
        """(labels, match indices, distances, points left out for a missing feature) of a region of OOD columns."""
        ctx = self.ctx
        cols = np.asarray(cols, int)
        tiles = np.unique(ctx["ood_tile"][cols])
        q = cols[ctx["ood_complete"][cols]]
        excluded = rm.own_tile_exclusion(ctx["ood_tile"][q], self.n_tiles)
        excluded[:, tiles] = True
        idx, dist = rm.match(self.pool, ctx["ood_z"][q], self.lc_ood[q], excluded, k=self.k, eps=self.eps)
        return self.y_ood[q], idx, dist, len(cols) - len(q)

    def zone_ae(self, members) -> tuple:
        """The same for a region of pool points (indices into the pool): every tile the region touches is excluded,
        so no point can match itself or a neighbour in its tiles."""
        pool = self.pool
        p = np.asarray(members, int)
        excluded = np.zeros((len(p), self.n_tiles), bool)
        excluded[:, np.unique(pool.tile_code[p])] = True
        idx, dist = rm.match(pool, pool.z[p], pool.landcover[p], excluded, self_index=p, k=self.k, eps=self.eps)
        return pool.y[p], idx, dist, 0

    def rows(self, parts: dict) -> list[dict]:
        """parts: component -> (labels, idx, dist, n_missing). One row per component and the pooled row (the
        components' matches stacked, as region_match.run stacks them for "All regions")."""
        out = []
        for cid, (y, idx, dist, missing) in parts.items():
            row = rm.set_row(str(cid), "region", y, idx, dist, self.pool, n_missing=missing)
            row["component"] = int(cid)
            out.append(row)
        y = np.concatenate([p[0] for p in parts.values()])
        idx = np.concatenate([p[1] for p in parts.values()])
        dist = np.concatenate([p[2] for p in parts.values()])
        row = rm.set_row("All regions", "pooled", y, idx, dist, self.pool, n_missing=sum(p[3] for p in parts.values()))
        row["component"] = POOLED
        out.append(row)
        return out


# ------------------------------------------------------------------ the run's inputs
def load(run_dir: Path, data_dir: Path = DATA) -> dict:
    """The matching context of a run, its analyzed subset and regions, the scorer and the two pool graphs."""
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    mu = man["settings"]["mu"]
    mu_gtv = mu["gtv"] if isinstance(mu, dict) else mu
    z = dict(np.load(run_dir / "zoo" / f"{TAG}.npz", allow_pickle=True))
    key = unit_name("gtv", mu_gtv, REPORTED_S) + "+smoothing"
    m = np.load(run_dir / "smooth" / "masks.npz")
    mask = np.unpackbits(m[key])[: int(m["d"])].astype(bool)
    feats = rm.numeric_features(data_dir / "FEATURES.txt")
    points = regions.load_points(data_dir / "dataset_FL.parquet", read_features(data_dir / "FEATURES.txt"))
    ood = regions.ood_rows(points, z)
    idd = points.loc[np.asarray(z["point_id_id"]).astype(str)].reset_index(drop=True)
    ctx = rm.prepare(ood, idd, feats)
    pts = pd.read_parquet(run_dir / "regions" / "points.parquet")
    comps = pd.read_csv(run_dir / "regions" / "components.csv")
    members = {int(c): g.ood_index.to_numpy() for c, g in pts[pts.in_component].groupby("component")}
    if not members or not mask[np.concatenate(list(members.values()))].all():
        raise SystemExit("no regions, or their points are not all in the analyzed subset (wrong run folder?)")
    A = graph.build_adjacency(np.asarray(z["lon"], float), np.asarray(z["lat"], float), k=KNN)
    others = np.flatnonzero(~mask)
    pool_df = ctx["pool_df"]
    complete = idd[feats].notna().all(axis=1).to_numpy()
    lon_id, lat_id = np.asarray(z["lon_id"], float)[complete], np.asarray(z["lat_id"], float)[complete]
    if np.abs(lon_id - pool_df.lon.to_numpy()).max() > 1e-9 or np.abs(lat_id - pool_df.lat.to_numpy()).max() > 1e-9:
        raise SystemExit("the cell's ID coordinates do not match the matching pool's")
    graphs = {"Other Zone A": PoolGraph(A[others][:, others]),
              "Zone AE": PoolGraph(graph.build_adjacency(lon_id, lat_id, k=KNN))}
    return dict(run=run_dir, man=man, mu_gtv=mu_gtv, mask=mask, ctx=ctx, members=members, comps=comps,
                others=others, graphs=graphs, scorer=Scorer(ctx))


def sanity(S: dict) -> dict:
    """The real regions through the scorer against Table tab:regions: region_match.run on the same context (every
    value must be equal, bit for bit), and the stored match/table.csv (the same numbers after their round trip through
    CSV)."""
    sc = S["scorer"]
    mine = pd.DataFrame(sc.rows({c: sc.zone_a(cols) for c, cols in S["members"].items()}))
    ref = rm.run(S["ctx"], S["mask"], S["members"])
    theirs = ref["table"][ref["table"].kind.isin(["region", "pooled"])].copy()
    theirs["component"] = theirs.component.fillna(POOLED).astype(int)
    cols = ["n", "n_matched", "unmatched", "eta", "pos_points", "pos_matched", "pos_matches", "dist_median", "n_missing"]
    a = mine.set_index("component")[cols].sort_index()
    b = theirs.set_index("component")[cols].sort_index()
    exact = bool(a.index.equals(b.index) and np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True))
    stored = pd.read_csv(S["run"] / "match" / "table.csv", float_precision="round_trip")
    stored = stored[stored.kind.isin(["region", "pooled"])].copy()
    stored["component"] = stored.component.fillna(POOLED).astype(int)
    c = stored.set_index("component")[cols].sort_index()
    same_file = bool(a.index.equals(c.index) and np.array_equal(a.to_numpy(float), c.to_numpy(float), equal_nan=True))
    eps_file = json.loads((S["run"] / "match" / "summary.json").read_text())["eps"]
    out = dict(equals_region_match_run=exact, equals_stored_table=same_file, eps=sc.eps,
               eps_equals_stored=bool(sc.eps == ref["summary"]["eps"] == eps_file),
               max_abs_diff_vs_stored=float(np.nanmax(np.abs(a.to_numpy(float) - c.to_numpy(float))))
               if a.shape == c.shape else None, rows=len(a))
    out["ok"] = bool(exact and same_file and out["eps_equals_stored"])
    return dict(check=out, observed=mine)


# ------------------------------------------------------------------ the draws
_STATE: dict = {}


def _init(run_dir: str, data_dir: str) -> None:
    _STATE.update(load(Path(run_dir), Path(data_dir)))


def draw(S: dict, pool: str, b: int) -> list[dict]:
    """Draw b of a pool: one random region per real region, scored; a row per region and the pooled row."""
    rng = np.random.default_rng([SEED, POOLS.index(pool), b])
    g, sc = S["graphs"][pool], S["scorer"]
    parts, info = {}, {}
    for cid, cols in S["members"].items():
        r = grow(g, len(cols), rng)
        if pool == "Other Zone A":
            parts[cid] = sc.zone_a(S["others"][r])
            tiles = np.unique(S["ctx"]["ood_tile"][S["others"][r]])
        else:
            parts[cid] = sc.zone_ae(r)
            tiles = np.unique(sc.pool.tile_code[r])
        info[cid] = dict(size=len(r), seed_point=int(r[0]), n_tiles=len(tiles))
    out = []
    for row in sc.rows(parts):
        cid = row["component"]
        extra = info.get(cid, dict(size=sum(v["size"] for v in info.values()), seed_point=-1, n_tiles=-1))
        out.append(dict(pool=pool, draw=b, component=cid, size=extra["size"], n=row["n"], n_matched=row["n_matched"],
                        unmatched=row["unmatched"], eta=row["eta"], n_missing=row["n_missing"],
                        flood_share=row["pos_points"], seed_point=extra["seed_point"], n_tiles=extra["n_tiles"]))
    return out


def _chunk(args) -> list[dict]:
    pool, draws = args
    return [row for b in draws for row in draw(_STATE, pool, b)]


def all_draws(S: dict, n_draws: int, jobs: int, data_dir: Path) -> pd.DataFrame:
    tasks = [(pool, list(range(start, min(start + 25, n_draws)))) for pool in POOLS for start in range(0, n_draws, 25)]
    if jobs <= 1:
        rows = [row for pool, draws in tasks for b in draws for row in draw(S, pool, b)]
    else:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init, initargs=(str(S["run"]), str(data_dir))) as ex:
            rows = [row for chunk in ex.map(_chunk, tasks) for row in chunk]
    return pd.DataFrame(rows).sort_values(["pool", "draw", "component"], kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------ p-values
def p_greater(observed: float, null: np.ndarray) -> float:
    """(1 + #{null >= observed}) / (1 + B); an undefined null value counts as >= observed."""
    null = np.asarray(null, float)
    return float((1 + np.sum((null >= observed) | np.isnan(null))) / (1 + len(null)))


def test_table(observed: pd.DataFrame, null: pd.DataFrame, names: dict) -> pd.DataFrame:
    """A row per (pool, metric, region or pooled): observed, null median and 95% range, raw and Holm p-values."""
    obs = observed.set_index("component")
    rows = []
    for pool in POOLS:
        for metric in METRICS:
            block = []
            for cid in obs.index:
                v = null[(null.pool == pool) & (null.component == cid)][metric].to_numpy(float)
                o = float(obs.loc[cid, metric])
                block.append(dict(pool=pool, metric=metric, component=int(cid),
                                  region="All regions" if cid == POOLED else names[cid],
                                  kind="pooled" if cid == POOLED else "region", n=int(obs.loc[cid, "n"]),
                                  observed=o, null_median=float(np.nanmedian(v)), null_mean=float(np.nanmean(v)),
                                  null_lo=float(np.nanpercentile(v, 2.5)), null_hi=float(np.nanpercentile(v, 97.5)),
                                  n_null_ge=int(np.sum((v >= o) | np.isnan(v))), n_null_undefined=int(np.isnan(v).sum()),
                                  draws=len(v), p_raw=p_greater(o, v), p_holm=np.nan))
            adjusted = holm({r["component"]: r["p_raw"] for r in block if r["kind"] == "region"})
            for r in block:
                if r["kind"] == "region":
                    r["p_holm"] = adjusted[r["component"]]
            rows += block
    t = pd.DataFrame(rows)
    order = {c: i for i, c in enumerate(sorted((c for c in obs.index if c != POOLED),
                                               key=lambda c: (-int(obs.loc[c, "n"]), names[c])))}
    order[POOLED] = len(order)
    t["_o"] = t.component.map(order)
    t["_p"] = t.pool.map({p: i for i, p in enumerate(POOLS)})
    t["_m"] = t.metric.map({m: i for i, m in enumerate(METRICS)})
    return t.sort_values(["_m", "_p", "_o"]).drop(columns=["_o", "_p", "_m"]).reset_index(drop=True)


def latex(t: pd.DataFrame) -> str:
    """The paper's Table tab:regiontests: two blocks (label disagreement eta, unmatched share); per region and for
    all regions, the observed value and, for each pool, the median of the random regions with their 95% range and
    the p-value (Holm-adjusted across the regions; the All regions row's is uncorrected). Two decimals for the
    shares, three for the p-values, leading zeros."""
    def p(x):
        return "$<$0.001" if x < 0.0005 else f"{x:.3f}"
    pools = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{Random regions of {POOL_NAMES[x]}}}}}" for x in POOLS)
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", rf" & & {pools} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"\textbf{Region} & \textbf{Observed} & \textbf{Median [95\% range]} & $\boldsymbol{p}$ & "
             r"\textbf{Median [95\% range]} & $\boldsymbol{p}$ \\"]
    titles = dict(eta=r"Label disagreement $\eta$", unmatched="Unmatched share")
    for metric in METRICS:
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{titles[metric]}}}}} \\"]
        g = t[t.metric == metric]
        a = g[g.pool == POOLS[0]].reset_index(drop=True)
        e = g[g.pool == POOLS[1]].reset_index(drop=True)
        for (_, x), (_, y) in zip(a.iterrows(), e.iterrows()):
            px, py = (x.p_raw, y.p_raw) if x.kind == "pooled" else (x.p_holm, y.p_holm)
            lines.append(f"{x.region} & {x.observed:.2f} & {x.null_median:.2f} [{x.null_lo:.2f}, {x.null_hi:.2f}] & "
                         f"{p(px)} & {y.null_median:.2f} [{y.null_lo:.2f}, {y.null_hi:.2f}] & {p(py)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ everything
def run(run_dir: Path, data_dir: Path = DATA, n_draws: int = B, jobs: int = 1, out_dir: Path | None = None) -> dict:
    t0 = time.time()
    S = load(run_dir, data_dir)
    out_dir = Path(out_dir) if out_dir else Path(run_dir) / "region_tests"
    san = sanity(S)
    if not san["check"]["ok"]:
        raise SystemExit(f"STOP: the real regions through the scorer do not reproduce Table tab:regions: {san['check']}")
    names = dict(zip(S["comps"].component.astype(int), S["comps"].name))
    largest = max(len(v) for v in S["members"].values())
    for pool, g in S["graphs"].items():
        if g.piece_size.max() < largest:
            raise SystemExit(f"STOP: the largest region has {largest} points, but no connected piece of the pool "
                             f"{pool!r} has more than {int(g.piece_size.max())}: no random region of that size exists")
    null = all_draws(S, n_draws, jobs, data_dir)
    table = test_table(san["observed"], null, names)
    sizes = {int(c): int(len(v)) for c, v in S["members"].items()}
    pools = {p: dict(points=int(g.n), pieces_at_least=({str(n): int((g.piece_size >= n).sum()) for n in sorted(set(sizes.values()))}))
             for p, g in S["graphs"].items()}
    summary = dict(run=str(run_dir), analyzed=f"GTV + smoothing, mu {S['mu_gtv']:g}, S {REPORTED_S}", seed=SEED,
                   generator="numpy.random.default_rng([seed, pool number, draw]); pool numbers: "
                             + ", ".join(f"{i} = {p}" for i, p in enumerate(POOLS)),
                   draws=n_draws, pools=pools, region_sizes=sizes, knn=KNN, eps=S["scorer"].eps,
                   max_matches=S["scorer"].k, sanity=san["check"], secs=round(time.time() - t0, 1), jobs=jobs,
                   null_undefined=int(null.eta.isna().sum()))
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "region_tests.csv", index=False)
    null.to_parquet(out_dir / "null_draws.parquet", index=False)
    (out_dir / "tab_region_tests.tex").write_text(latex(table) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return dict(table=table, null=null, summary=summary, out=out_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder of run_experiments.py (after --stage match)")
    ap.add_argument("--data", type=Path, default=DATA, help=f"dataset folder (default {DATA})")
    ap.add_argument("--draws", type=int, default=B, help=f"random regions per real region and pool (default {B})")
    ap.add_argument("--jobs", type=int, default=1, help="processes (the result does not depend on it)")
    ap.add_argument("--out", type=Path, help="output folder (default <run>/region_tests)")
    a = ap.parse_args(argv)
    out = run(a.run, a.data, a.draws, a.jobs, a.out)
    s = out["summary"]
    print(f"region_tests: {s['analyzed']}; sanity check ok (the scorer reproduces Table tab:regions exactly: {s['sanity']})")
    print(f"  {s['draws']} draws per pool, seed {s['seed']}, {s['secs']} s on {s['jobs']} process(es); pools {s['pools']}")
    with pd.option_context("display.width", 250, "display.float_format", lambda x: f"{x:.4f}"):
        print(out["table"][["metric", "pool", "region", "n", "observed", "null_median", "null_lo", "null_hi",
                            "n_null_ge", "p_raw", "p_holm"]].to_string(index=False))
    print(f"wrote {out['out']}/region_tests.csv, null_draws.parquet, tab_region_tests.tex and summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
