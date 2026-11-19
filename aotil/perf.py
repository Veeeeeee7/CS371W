#!/usr/bin/env python3
"""Breakdowns of the performance analysis, from a finished run folder (no new search, no model refit).

  label_shift      Is the shift from Zone AE (ID) to Zone A (OOD) missed floods or false alarms? Recall
                   TP / (TP + FN) on the flood points and specificity TN / (TN + FP) on the non-flood points, for
                   every model, on the ID and on the OOD test points. A prediction is the model's stored one, as
                   everywhere in the paper (shift.py: correct when the true-class score S > 0.5, a 0.5 tie going
                   to class 0). Averaged exactly as shift.py averages accuracy and F1: pooled (each model over all
                   points of a set, then over the models) and per tile (each model within each test tile, over the
                   models, then over the tiles where the metric is defined: a tile needs flood points in both zones
                   for recall, non-flood points in both zones for specificity). Delta = ID minus OOD, with 95%
                   t-intervals over the tiles, a two-sided Wilcoxon signed-rank test over the tiles and Holm's
                   correction over the two metrics. Accuracy is recomputed the same way and must equal the run's
                   shift/summary.json (a check that this is shift.py's averaging). The same table under the
                   strict rule "right only when S > 0.5" (a tie is always wrong) is written next to it, to show
                   how little the tie rule matters.
  class_share      The share of flood points among the 500 points of each S = 500 search at the run's chosen mu
                   (OODSelect, the Laplacian and GTV, alone and + smoothing), against Zone A's overall share: a
                   search could invert the correlation just by picking one class.
  runtime          The wall time of each S = 500 search (search_secs of its result.json) and of the smoothing stage
                   (manifest.json).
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

Writes <run>/perf/: label_shift.csv, label_shift_per_tile.csv, label_shift_strict_ties.csv, tab_label_shift.tex
(the layout of the paper's Table 1), subset_class_share.csv, runtime.csv, by_model_strength.csv (make_paper.py turns
it into tab_perf.tex and a section of numbers.md). Command line: .venv/bin/python aotil/perf.py --run results/2026-11-17
"""
from __future__ import annotations

import argparse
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
LABEL_METRICS = ("recall", "specificity")
NAMES = dict(recall="recall", specificity="specificity", acc="accuracy")
SEARCHES = (("oodselect", "OODSelect"), ("laplacian", "Laplacian"), ("gtv", "GTV"))
QUARTERS = ("Weakest 25%", "Second 25%", "Third 25%", "Strongest 25%")
ALL_MODELS = "All models"
STRENGTH_METRICS = ("acc", "auc", "f1")
STRENGTH_COLS = ["metric", "group", "n_models", "n_tiles", "id_acc_pooled", "id", "ood", "delta", "ci_lo", "ci_hi",
                 "tiles_worse", "wilcoxon_p", "models_worse", "holm_p_quarters"]


# ------------------------------------------------------------------ shift by label
def correct(S: np.ndarray, y: np.ndarray, tie_to_class0: bool = True) -> np.ndarray:
    """models x points: is each model's prediction right? shift.py's rule: S > 0.5, and a score of exactly 0.5 is
    right for class 0 (argmax picks class 0 on a tie). tie_to_class0=False is the strict S > 0.5."""
    Z = np.asarray(S) > 0.5
    return Z | ((np.asarray(S) == 0.5) & (np.asarray(y)[None] == 0)) if tie_to_class0 else Z


def rates(Z: np.ndarray, y: np.ndarray) -> dict:
    """Each model's accuracy, recall (share of the flood points it gets right) and specificity (share of the
    non-flood points it gets right) on the given points; NaN where the class is absent."""
    flood = np.asarray(y) == 1
    n = Z.shape[0]
    return dict(acc=Z.mean(1) if Z.shape[1] else np.full(n, np.nan),
                recall=Z[:, flood].mean(1) if flood.any() else np.full(n, np.nan),
                specificity=Z[:, ~flood].mean(1) if (~flood).any() else np.full(n, np.nan))


def label_shift(z, tile_id: np.ndarray, tie_to_class0: bool = True) -> dict:
    """Recall, specificity (and accuracy, as a check) pooled and per tile. z: the cell's arrays; tile_id: the tile
    of each ID test point (the cell stores the OOD points' tiles). Returns dict(table, per_tile, ties)."""
    yo, yi = np.asarray(z["y_ood"]), np.asarray(z["y_id"])
    Zo, Zi = correct(z["S_ood"], yo, tie_to_class0), correct(z["S_id"], yi, tie_to_class0)
    to, ti = np.asarray(z["tile_50km"]).astype(str), np.asarray(tile_id).astype(str)
    pooled_i, pooled_o = rates(Zi, yi), rates(Zo, yo)
    tiles = sorted(set(to) | set(ti))
    metrics = ("acc", *LABEL_METRICS)
    per = {m: dict(ID=[], A=[]) for m in metrics}
    rows = []
    for tile in tiles:
        mo, mi = to == tile, ti == tile
        ri, ro = rates(Zi[:, mi], yi[mi]), rates(Zo[:, mo], yo[mo])
        row = dict(tile=tile, n_id=int(mi.sum()), n_ood=int(mo.sum()),
                   flood_id=int((yi[mi] == 1).sum()), flood_ood=int((yo[mo] == 1).sum()),
                   nonflood_id=int((yi[mi] == 0).sum()), nonflood_ood=int((yo[mo] == 0).sum()))
        defined = dict(acc=row["n_id"] > 0 and row["n_ood"] > 0,
                       recall=row["flood_id"] > 0 and row["flood_ood"] > 0,
                       specificity=row["nonflood_id"] > 0 and row["nonflood_ood"] > 0)
        for m in metrics:
            ok = defined[m]
            per[m]["ID"].append(ri[m] if ok else np.full(Zo.shape[0], np.nan))
            per[m]["A"].append(ro[m] if ok else np.full(Zo.shape[0], np.nan))
            row[f"{m}_id"] = float(ri[m].mean()) if ok else np.nan
            row[f"{m}_ood"] = float(ro[m].mean()) if ok else np.nan
            row[f"{m}_delta"] = float((ri[m] - ro[m]).mean()) if ok else np.nan
        rows.append(row)
    out = []
    for m in metrics:
        I, A = np.array(per[m]["ID"]).T, np.array(per[m]["A"]).T          # models x tiles
        keep = ~np.isnan(I).all(0)
        d_tile = np.nanmean(I[:, keep] - A[:, keep], axis=0)
        ci_id, ci_ood, ci_delta = (t_interval(np.nanmean(I[:, keep], axis=0)),
                                   t_interval(np.nanmean(A[:, keep], axis=0)), t_interval(d_tile))
        out.append(dict(metric=m, pooled_id=float(pooled_i[m].mean()), pooled_ood=float(pooled_o[m].mean()),
                        pooled_delta=float(pooled_i[m].mean() - pooled_o[m].mean()),
                        tile_id=float(np.nanmean(I[:, keep])), tile_ood=float(np.nanmean(A[:, keep])),
                        tile_delta=float(d_tile.mean()), ci_id_lo=ci_id[0], ci_id_hi=ci_id[1],
                        ci_ood_lo=ci_ood[0], ci_ood_hi=ci_ood[1], ci_delta_lo=ci_delta[0], ci_delta_hi=ci_delta[1],
                        n_tiles=int(keep.sum()), tiles_total=len(tiles), tiles_worse=int((d_tile > 0).sum()),
                        wilcoxon_p=float(wilcoxon(d_tile).pvalue)))
    table = pd.DataFrame(out)
    adjusted = holm({r.metric: r.wilcoxon_p for r in table.itertuples() if r.metric in LABEL_METRICS})
    table["holm_p"] = table.metric.map(adjusted)        # accuracy is the check row: not part of the family
    ties = dict(id=int((np.asarray(z["S_id"]) == 0.5).sum()), ood=int((np.asarray(z["S_ood"]) == 0.5).sum()),
                id_nonflood=int(((np.asarray(z["S_id"]) == 0.5) & (yi[None] == 0)).sum()),
                ood_nonflood=int(((np.asarray(z["S_ood"]) == 0.5) & (yo[None] == 0)).sum()),
                id_scores=int(np.asarray(z["S_id"]).size), ood_scores=int(np.asarray(z["S_ood"]).size))
    return dict(table=table, per_tile=pd.DataFrame(rows), ties=ties, n_models=int(Zo.shape[0]))


def latex_label_shift(table: pd.DataFrame) -> str:
    """Recall and specificity in the layout of the paper's Table 1 (tab:shift): one row per metric with the pooled
    Delta, then per tile the ID value, the OOD value and Delta with its 95% interval."""
    def share(x):
        return f"{x:.3f}"

    def gap(x):
        return ("$-$" if x < 0 else "") + f"{abs(x):.3f}"
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
             r" & \textbf{Pooled} & \multicolumn{3}{c}{\textbf{Per tile}} \\",
             r"\cmidrule(lr){2-2}\cmidrule(l){3-5}",
             r"\textbf{Metric} & $\boldsymbol{\Delta}$ & \textbf{ID} & \textbf{OOD} & $\boldsymbol{\Delta}$ "
             r"\textbf{[95\% CI]} \\", r"\midrule"]
    for r in table.itertuples():
        if r.metric in LABEL_METRICS:
            nm = NAMES[r.metric]
            lines.append(f"{nm[0].upper() + nm[1:]} & {gap(r.pooled_delta)} & {share(r.tile_id)} & {share(r.tile_ood)} & "
                         f"{gap(r.tile_delta)} [{gap(r.ci_delta_lo)}, {gap(r.ci_delta_hi)}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# ------------------------------------------------------------------ class share
def run_mu(man: dict) -> dict:
    mu = man["settings"]["mu"]
    return mu if isinstance(mu, dict) else dict(laplacian=mu, gtv=mu)


def class_share(run_dir: Path, y_ood: np.ndarray, mu: dict) -> pd.DataFrame:
    """The flood share of each S = 500 subset at the chosen mu, alone and + smoothing."""
    m = np.load(run_dir / "smooth" / "masks.npz")
    d = int(m["d"])
    overall = float(np.mean(y_ood == 1))
    rows = []
    for method, name in SEARCHES:
        unit = unit_name(method, 0 if method == "oodselect" else mu[method], REPORTED_S)
        for sm in (False, True):
            mask = np.unpackbits(m[unit + ("+smoothing" if sm else "")])[:d].astype(bool)
            n, pos = int(mask.sum()), int((y_ood[mask] == 1).sum())
            rows.append(dict(search=name, unit=unit, mu=0 if method == "oodselect" else mu[method], smoothing=sm, n=n,
                             n_flood=pos, n_nonflood=n - pos, flood_share=pos / n, zone_a_flood_share=overall,
                             difference=pos / n - overall))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ runtime
def runtime(run_dir: Path, man: dict, mu: dict) -> pd.DataFrame:
    """search_secs of every S = 500 search (the three at the chosen mu flagged), and the smoothing stage."""
    rows = []
    for udir in sorted((run_dir / "search").glob(f"*_S{REPORTED_S}")):
        f = udir / "result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        chosen = r["method"] == "oodselect" or np.isclose(r["mu"], mu[r["method"]])
        rows.append(dict(what="search", unit=r["unit"], method=r["method"], mu=r["mu"], S=r["S"], chosen_mu=bool(chosen),
                         secs=r["search_secs"], minutes=r["search_secs"] / 60, trials=r["n_trials"],
                         failed_trials=r["n_failed"], best_trial_steps=r["steps"], threads=r["threads"],
                         process_secs=man.get("units", {}).get(r["unit"], {}).get("secs")))
    order = {"oodselect": 0, "laplacian": 1, "gtv": 2}
    rows.sort(key=lambda x: (not x["chosen_mu"], order[x["method"]], x["mu"]))
    st = man.get("stages", {})
    sm, se = st.get("smooth", {}), st.get("search", {})
    rows.append(dict(what="smoothing stage: every search's subset alone and + smoothing, evaluated", unit="smooth",
                     secs=sm.get("secs"), minutes=(sm.get("secs") or 0) / 60, trials=sm.get("units")))
    rows.append(dict(what="search stage: all searches, several at a time (wall)", unit="search", secs=se.get("secs"),
                     minutes=(se.get("secs") or 0) / 60, trials=se.get("units")))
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


# ------------------------------------------------------------------ all four
def run(run_dir: Path, dataset: Path = DATASET, out_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "perf"
    man = json.loads((run_dir / "manifest.json").read_text())
    mu = run_mu(man)
    z = dict(np.load(run_dir / "zoo" / f"{TAG}.npz", allow_pickle=True))
    ds = pd.read_parquet(dataset, columns=["point_id", "tile_50km"]).astype({"point_id": str}).set_index("point_id")
    tile_id = ds.loc[np.asarray(z["point_id_id"]).astype(str), "tile_50km"].astype(str).to_numpy()
    ls = label_shift(z, tile_id)
    strict = label_shift(z, tile_id, tie_to_class0=False)["table"]
    # shift.py's averaging: the accuracy row must be the run's own Table 1.
    ref = json.loads((run_dir / "shift" / "summary.json").read_text())["metrics"]["acc"]
    acc = ls["table"][ls["table"].metric == "acc"].iloc[0]
    gap = max(abs(acc.pooled_delta - ref["pooled_delta"]), abs(acc.tile_delta - ref["tile_delta"]),
              abs(acc.ci_delta_lo - ref["ci_delta"][0]), abs(acc.ci_delta_hi - ref["ci_delta"][1]),
              abs(acc.wilcoxon_p - ref["wilcoxon_p"]), abs(acc.tile_id - ref["tile_id"]))
    if gap > 1e-12 or int(acc.n_tiles) != int(ref["n_tiles"]):
        raise SystemExit(f"perf: accuracy recomputed here differs from shift/summary.json by {gap:.2e}")
    strength = by_strength(shift.tile_values(z, tile_id))
    strength_gap = check_strength(strength, json.loads((run_dir / "shift" / "summary.json").read_text()))
    if strength_gap > 1e-12:
        raise SystemExit(f"perf: the All models rows differ from shift/summary.json by {strength_gap:.2e}")
    shares = class_share(run_dir, np.asarray(z["y_ood"]), mu)
    times = runtime(run_dir, man, mu)
    out_dir.mkdir(parents=True, exist_ok=True)
    ls["table"].to_csv(out_dir / "label_shift.csv", index=False)
    ls["per_tile"].to_csv(out_dir / "label_shift_per_tile.csv", index=False)
    strict.to_csv(out_dir / "label_shift_strict_ties.csv", index=False)
    (out_dir / "tab_label_shift.tex").write_text(latex_label_shift(ls["table"]) + "\n")
    shares.to_csv(out_dir / "subset_class_share.csv", index=False)
    times.to_csv(out_dir / "runtime.csv", index=False)
    strength.to_csv(out_dir / "by_model_strength.csv", index=False)
    return dict(label_shift=ls, strict=strict, class_share=shares, runtime=times, accuracy_check=gap,
                by_strength=strength, strength_check=strength_gap, out=out_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder of run_experiments.py")
    ap.add_argument("--dataset", type=Path, default=DATASET, help=f"the dataset, for the ID points' tiles ({DATASET})")
    ap.add_argument("--out", type=Path, help="output folder (default <run>/perf)")
    a = ap.parse_args(argv)
    out = run(a.run, a.dataset, a.out)
    ls = out["label_shift"]
    with pd.option_context("display.width", 250, "display.float_format", lambda x: f"{x:.4f}"):
        print(f"label shift over {ls['n_models']} models (accuracy reproduces shift/summary.json: max |diff| "
              f"{out['accuracy_check']:.1e}; scores exactly 0.5: ID {ls['ties']['id']:,} of {ls['ties']['id_scores']:,} "
              f"({ls['ties']['id_nonflood']:,} on non-flood points), OOD {ls['ties']['ood']:,} of "
              f"{ls['ties']['ood_scores']:,} ({ls['ties']['ood_nonflood']:,} on non-flood points))")
        print(ls["table"].to_string(index=False))
        print("the same under the strict rule S > 0.5 (a tie always wrong):")
        print(out["strict"][["metric", "pooled_id", "pooled_ood", "pooled_delta", "tile_id", "tile_ood", "tile_delta",
                             "ci_delta_lo", "ci_delta_hi", "n_tiles", "wilcoxon_p", "holm_p"]].to_string(index=False))
        print()
        print(out["class_share"].to_string(index=False))
        print()
        print(out["runtime"][["what", "unit", "chosen_mu", "secs", "minutes", "trials", "best_trial_steps"]].to_string(index=False))
        print()
        print(f"by model strength (All models rows reproduce shift/summary.json: max |diff| "
              f"{out['strength_check']:.1e}):")
        print(out["by_strength"].to_string(index=False))
    print(f"wrote {out['out']}/label_shift.csv, label_shift_per_tile.csv, label_shift_strict_ties.csv, "
          f"tab_label_shift.tex, subset_class_share.csv, runtime.csv, by_model_strength.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
