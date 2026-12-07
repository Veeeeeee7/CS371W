#!/usr/bin/env python3
"""The Performance Analysis (Table tab:perf) and the run times of the appendix, from a run folder (no new search, no
model refit). run_experiments.py runs it as its stage perf.

  by_strength      Which models carry the per-tile shift (Table tab:perf)? The models are sorted by their pooled ID
                   accuracy (stable sort) and cut into four quarters by numpy.array_split of the sorted indices
                   (weakest first). For each quarter and for all models, each metric of Table tab:shift (accuracy,
                   AUROC, F1) is computed exactly as shift.py computes it (shift.tile_values): within each test tile,
                   over the tiles where the metric is defined (27 for accuracy and F1, 25 for AUROC). Per quarter:
                   the per-tile ID and OOD values averaged over the quarter's models and the tiles; Delta = ID minus
                   OOD of each tile averaged over the quarter's models, then over the tiles (positive: worse on Zone
                   A), with a 95% t-interval over the tiles, the tiles with Delta > 0, a two-sided Wilcoxon
                   signed-rank test over the tiles, and Holm's correction over the four quarters of a metric; and
                   the share of the quarter's models whose own mean per-tile Delta is positive. The "All models" rows
                   must equal shift/summary.json.
  runtime          The wall time of the three S = 500 searches at the chosen mu (search_secs of their result.json) and
                   of the smoothing stage (manifest.json).

Writes <run>/perf/: by_model_strength.csv and runtime.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shift  # noqa: E402
from search import unit_name  # noqa: E402
from shift import holm, t_interval  # noqa: E402

TAG = "FL_band_AE_s0"
REPORTED_S = 500
DATASET = Path("data/processed_v4/dataset_FL.parquet")
SEARCHES = (("oodselect", "OODSelect"), ("laplacian", "Laplacian"), ("gtv", "GTV"))
QUARTERS = ("Weakest 25%", "Second 25%", "Third 25%", "Strongest 25%")
ALL_MODELS = "All models"
STRENGTH_METRICS = ("acc", "auc", "f1")
STRENGTH_COLS = ["metric", "group", "n_models", "n_tiles", "id_acc_pooled", "id", "ood", "delta", "ci_lo", "ci_hi",
                 "tiles_worse", "wilcoxon_p", "models_worse", "holm_p_quarters"]


# ------------------------------------------------------------------ runtime
def runtime(run_dir: Path, man: dict, mu: dict) -> pd.DataFrame:
    """search_secs of the three S = 500 searches at the chosen mu, and the smoothing stage's wall time."""
    rows = []
    for method, name in SEARCHES:
        unit = unit_name(method, 0 if method == "oodselect" else mu[method], REPORTED_S)
        r = json.loads((run_dir / "search" / unit / "result.json").read_text())
        rows.append(dict(what="search", search=name, unit=unit, method=method, mu=r["mu"], S=r["S"],
                         secs=r["search_secs"], minutes=r["search_secs"] / 60, trials=r["n_trials"]))
    sm = man.get("stages", {}).get("smooth", {})
    rows.append(dict(what="smoothing stage", unit="smooth", secs=sm.get("secs"), minutes=(sm.get("secs") or 0) / 60))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ by model strength
def quarters(id_acc: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """(name, model indices) of the four quarters by pooled ID accuracy, weakest first, then all models."""
    parts = np.array_split(np.argsort(np.asarray(id_acc), kind="stable"), len(QUARTERS))
    return [*zip(QUARTERS, parts), (ALL_MODELS, np.arange(len(id_acc)))]


def by_strength(v: dict) -> pd.DataFrame:
    """Table tab:perf: the per-tile shift of each quarter of the models (by pooled ID accuracy) and of all models.

    v: shift.tile_values of the cell. One row per (metric, group), columns STRENGTH_COLS."""
    id_acc = v["Zi"].mean(1)                             # pooled ID accuracy of every model
    groups = quarters(id_acc)
    rows = []
    for m in STRENGTH_METRICS:
        I, A = v["matrices"][m]
        keep = ~np.isnan(I).all(0)                       # the tiles where the metric is defined (as shift.py)
        I, A = I[:, keep], A[:, keep]
        block = []
        for name, q in groups:
            d_tile = np.nanmean(I[q] - A[q], axis=0)     # each tile's Delta, mean over the group's models
            lo, hi = t_interval(d_tile)
            block.append(dict(metric=m, group=name, n_models=int(len(q)), n_tiles=int(keep.sum()),
                              id_acc_pooled=float(id_acc[q].mean()), id=float(np.nanmean(I[q])),
                              ood=float(np.nanmean(A[q])), delta=float(d_tile.mean()), ci_lo=lo, ci_hi=hi,
                              tiles_worse=int((d_tile > 0).sum()), wilcoxon_p=float(wilcoxon(d_tile).pvalue),
                              models_worse=float((np.nanmean(I[q] - A[q], axis=1) > 0).mean()),
                              holm_p_quarters=np.nan))
        adj = holm({b["group"]: b["wilcoxon_p"] for b in block if b["group"] in QUARTERS})
        for b in block:
            b["holm_p_quarters"] = adj.get(b["group"], np.nan)
        rows += block
    return pd.DataFrame(rows, columns=STRENGTH_COLS)


def check_strength(table: pd.DataFrame, summary: dict) -> float:
    """The largest difference between the "All models" rows and the run's shift/summary.json (ID, OOD, Delta,
    its interval, the Wilcoxon p, the tiles worse); raises when a tile count differs."""
    gap = 0.0
    for m in STRENGTH_METRICS:
        a, ref = table[(table.metric == m) & (table.group == ALL_MODELS)].iloc[0], summary["metrics"][m]
        if int(a.n_tiles) != int(ref["n_tiles"]) or int(a.tiles_worse) != int(ref["tiles_worse"]):
            raise SystemExit(f"perf: {m}: tiles {a.n_tiles} / worse {a.tiles_worse} against shift/summary.json "
                             f"{ref['n_tiles']} / {ref['tiles_worse']}")
        gap = max(gap, abs(a.id - ref["tile_id"]), abs(a.ood - ref["tile_ood"]), abs(a.delta - ref["tile_delta"]),
                  abs(a.ci_lo - ref["ci_delta"][0]), abs(a.ci_hi - ref["ci_delta"][1]),
                  abs(a.wilcoxon_p - ref["wilcoxon_p"]))
    return gap


# ------------------------------------------------------------------ both
def run(run_dir: Path, dataset: Path = DATASET, out_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "perf"
    man = json.loads((run_dir / "manifest.json").read_text())
    z = dict(np.load(run_dir / "zoo" / f"{TAG}.npz", allow_pickle=True))
    ds = pd.read_parquet(dataset, columns=["point_id", "tile_50km"]).astype({"point_id": str}).set_index("point_id")
    tile_id = ds.loc[np.asarray(z["point_id_id"]).astype(str), "tile_50km"].astype(str).to_numpy()
    strength = by_strength(shift.tile_values(z, tile_id))
    strength_gap = check_strength(strength, json.loads((run_dir / "shift" / "summary.json").read_text()))
    if strength_gap > 1e-12:
        raise SystemExit(f"perf: the All models rows differ from shift/summary.json by {strength_gap:.2e}")
    times = runtime(run_dir, man, man["settings"]["mu"])
    out_dir.mkdir(parents=True, exist_ok=True)
    strength.to_csv(out_dir / "by_model_strength.csv", index=False)
    times.to_csv(out_dir / "runtime.csv", index=False)
    return dict(by_strength=strength, strength_check=strength_gap, runtime=times, out=out_dir)
