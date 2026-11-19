#!/usr/bin/env python3
"""Checks for perf.py (the performance breakdowns). Run from the repo root: .venv/bin/python aotil/test_perf.py

1. correct and rates: a score of exactly 0.5 is right for a non-flood point and wrong for a flood point (shift.py's
   rule); recall is the share of flood points a model gets right, specificity the share of non-flood points.
2. label_shift on a hand-made cell with known answers: pooled and per-tile recall and specificity; a tile without
   flood points in one zone is skipped for recall only, one without non-flood points for specificity only; the
   accuracy row is shift.py's; Holm over the two metrics.
3. The LaTeX table in the layout of the paper's Table 1 (one row per metric).
4. class_share from stored masks, and runtime from result.json files.
5. by_strength on a hand-made cell with known answers: the four quarters by pooled ID accuracy (numpy.array_split,
   weakest first), each quarter's per-tile ID, OOD and Delta, the share of its models worse on Zone A, Holm over the
   four quarters only; the All models rows equal shift.py's summary (check_strength), and a tile count that
   disagrees with the summary stops the run.
6. On the stored 2026-11-17 run, when it exists: the All models rows equal shift/summary.json, and the quarters'
   per-tile Delta are those of the paper's Table tab:perf.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf  # noqa: E402
import shift  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def check_rates():
    print("1. correct and rates")
    S = np.array([[0.9, 0.5, 0.5, 0.2, 0.7, 0.4]])
    y = np.array([1, 1, 0, 0, 0, 1])
    Z = perf.correct(S, y)
    check(Z.tolist() == [[True, False, True, False, True, False]], "a 0.5 tie: wrong for a flood point, right for a non-flood point")
    check(perf.correct(S, y, tie_to_class0=False).tolist() == [[True, False, False, False, True, False]],
          "the strict rule S > 0.5 counts every tie as wrong")
    r = perf.rates(Z, y)
    check(np.isclose(r["recall"][0], 1 / 3) and np.isclose(r["specificity"][0], 2 / 3) and np.isclose(r["acc"][0], 0.5),
          "recall 1/3, specificity 2/3, accuracy 1/2")
    r = perf.rates(Z[:, y == 0], y[y == 0])
    check(np.isnan(r["recall"][0]) and np.isclose(r["specificity"][0], 2 / 3), "no flood point: recall undefined")


def cell(blocks: list[tuple], copies: int = 10) -> tuple[dict, np.ndarray]:
    """blocks: (zone 'id' / 'ood', tile, label, n points, the share each kind of model gets right). Every kind of
    model appears `copies` times, which leaves each mean over the models unchanged."""
    parts = {"id": dict(S=[], y=[], tile=[]), "ood": dict(S=[], y=[], tile=[])}
    for zone, tile, label, n, shares in blocks:
        ok = np.array([np.arange(n) < round(s * n) for s in shares for _ in range(copies)])      # models x n
        parts[zone]["S"].append(np.where(ok, 0.8, 0.2))
        parts[zone]["y"].append(np.full(n, label))
        parts[zone]["tile"] += [tile] * n
    z = dict(S_id=np.hstack(parts["id"]["S"]), y_id=np.concatenate(parts["id"]["y"]),
             S_ood=np.hstack(parts["ood"]["S"]), y_ood=np.concatenate(parts["ood"]["y"]),
             tile_50km=np.array(parts["ood"]["tile"]))
    return z, np.array(parts["id"]["tile"])


def check_label_shift():
    print("2. label_shift")
    two = [1.0, 0.5]                    # two kinds of model
    z, tile_id = cell([
        # tile A: recall ID (1.0, 0.5), OOD (0.5, 0.5); specificity ID (1.0, 1.0), OOD (0.5, 1.0)
        ("id", "A", 1, 10, [1.0, 0.5]), ("id", "A", 0, 10, [1.0, 1.0]),
        ("ood", "A", 1, 10, [0.5, 0.5]), ("ood", "A", 0, 10, [0.5, 1.0]),
        # tile B: recall ID (0.8, 0.8), OOD (0.4, 0.6); no non-flood point in Zone A: specificity skipped
        ("id", "B", 1, 10, [0.8, 0.8]), ("id", "B", 0, 10, [0.6, 0.6]), ("ood", "B", 1, 10, [0.4, 0.6]),
        # tile C: no flood point in Zone AE: recall skipped; specificity ID (0.9, 0.7), OOD (0.9, 0.9)
        ("id", "C", 0, 10, [0.9, 0.7]), ("ood", "C", 1, 10, two), ("ood", "C", 0, 10, [0.9, 0.9]),
        # tile D: recall ID (0.6, 0.6), OOD (0.6, 0.2); specificity ID (0.5, 0.5), OOD (0.7, 0.7)
        ("id", "D", 1, 10, [0.6, 0.6]), ("id", "D", 0, 10, [0.5, 0.5]),
        ("ood", "D", 1, 10, [0.6, 0.2]), ("ood", "D", 0, 10, [0.7, 0.7])])
    out = perf.label_shift(z, tile_id)
    t = out["table"].set_index("metric")
    rec, spec = t.loc["recall"], t.loc["specificity"]
    check(int(rec.n_tiles) == 3 and int(spec.n_tiles) == 3 and int(rec.tiles_total) == 4,
          "recall uses tiles A, B, D; specificity uses A, C, D (4 tiles in all)")
    # per tile, mean over the models: recall ID A .75, B .8, D .6; OOD A .5, B .5, D .4
    check(np.isclose(rec.tile_id, np.mean([0.75, 0.8, 0.6])) and np.isclose(rec.tile_ood, np.mean([0.5, 0.5, 0.4]))
          and np.isclose(rec.tile_delta, np.mean([0.25, 0.3, 0.2])) and int(rec.tiles_worse) == 3,
          f"per-tile recall: ID {rec.tile_id:.4f}, OOD {rec.tile_ood:.4f}, Delta {rec.tile_delta:.4f}")
    # specificity ID A 1.0, C .8, D .5; OOD A .75, C .9, D .7
    check(np.isclose(spec.tile_delta, np.mean([0.25, -0.1, -0.2])) and int(spec.tiles_worse) == 1,
          f"per-tile specificity Delta {spec.tile_delta:.4f}")
    # pooled recall: each model over all flood points of a zone. ID: A, B, D (30 points); OOD: A, B, C, D (40).
    pooled_id = np.mean([(1.0 + 0.8 + 0.6) / 3, (0.5 + 0.8 + 0.6) / 3])
    pooled_ood = np.mean([(0.5 + 0.4 + 1.0 + 0.6) / 4, (0.5 + 0.6 + 0.5 + 0.2) / 4])
    check(np.isclose(rec.pooled_id, pooled_id) and np.isclose(rec.pooled_ood, pooled_ood)
          and np.isclose(rec.pooled_delta, pooled_id - pooled_ood), "pooled recall over all flood points of each zone")
    lo, hi = shift.t_interval(np.array([0.25, 0.3, 0.2]))
    check(np.isclose(rec.ci_delta_lo, lo) and np.isclose(rec.ci_delta_hi, hi), "the Delta's 95% t-interval over the tiles")
    expect = shift.holm(dict(recall=rec.wilcoxon_p, specificity=spec.wilcoxon_p))
    check(np.isclose(rec.holm_p, expect["recall"]) and np.isclose(spec.holm_p, expect["specificity"])
          and np.isnan(t.loc["acc", "holm_p"]), "Holm over recall and specificity (accuracy is the check row)")
    per = out["per_tile"].set_index("tile")
    check(np.isnan(per.loc["B", "specificity_delta"]) and np.isnan(per.loc["C", "recall_delta"])
          and np.isclose(per.loc["C", "specificity_delta"], -0.1), "the per-tile table marks the skipped tiles")
    models = pd.DataFrame(dict(kind=["rf"] * 20, auc_id=np.linspace(0.7, 0.8, 20), auc_ood=np.linspace(0.7, 0.8, 20)))
    z2 = dict(z, point_id=np.array([f"O{i}" for i in range(len(z["y_ood"]))]),
              point_id_id=np.array([f"I{i}" for i in range(len(z["y_id"]))]))
    ds = pd.DataFrame(dict(point_id=list(z2["point_id"]) + list(z2["point_id_id"]),
                           tile_50km=list(z["tile_50km"]) + list(tile_id), meta_point_county="12001")).set_index("point_id")
    ref = shift.shift(z2, models, ds)["summary"]["metrics"]["acc"]
    acc = t.loc["acc"]
    check(acc.tile_delta == ref["tile_delta"] and acc.pooled_delta == ref["pooled_delta"]
          and acc.wilcoxon_p == ref["wilcoxon_p"] and int(acc.n_tiles) == ref["n_tiles"],
          "the accuracy row equals shift.py's, so the averaging is the paper's")
    return out["table"]


def check_latex(table):
    print("3. the LaTeX table")
    tex = perf.latex_label_shift(table).splitlines()
    check(tex[0] == r"\begin{tabular}{@{}lcccc@{}}" and r"\multicolumn{3}{c}{\textbf{Per tile}}" in tex[2]
          and tex[6].startswith("Recall & 0.") and tex[7].startswith("Specificity & ") and tex[6].count("&") == 4
          and len(tex) == 10 and "$-$0." in tex[7] and tex[6].rstrip().endswith("] \\\\"),
          "the paper's Table 1 layout: one row per metric (pooled Delta; per tile ID, OOD, Delta [CI]), $-$ for a negative Delta")


def check_share_and_runtime():
    print("4. class_share and runtime")
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        y = np.array([1] * 6 + [0] * 6)
        masks = {}
        for unit in ("oodselect_S500", "laplacian_mu10_S500", "gtv_mu30_S500"):
            for sm in ("", "+smoothing"):
                m = np.zeros(12, bool)
                m[[0, 1, 2, 6]] = True
                masks[unit + sm] = np.packbits(m)
        (run / "smooth").mkdir()
        np.savez(run / "smooth" / "masks.npz", d=np.int64(12), **masks)
        t = perf.class_share(run, y, dict(laplacian=10, gtv=30))
        check(len(t) == 6 and (t.n == 4).all() and np.allclose(t.flood_share, 0.75) and np.allclose(t.zone_a_flood_share, 0.5)
              and t.unit.tolist()[2:4] == ["laplacian_mu10_S500"] * 2, "the flood share of each subset against Zone A's")
        for unit, method, mu, secs in (("oodselect_S500", "oodselect", 0, 60.0), ("gtv_mu30_S500", "gtv", 30, 120.0),
                                       ("gtv_mu3_S500", "gtv", 3, 90.0), ("gtv_mu30_S100", "gtv", 30, 30.0)):
            (run / "search" / unit).mkdir(parents=True)
            (run / "search" / unit / "result.json").write_text(json.dumps(dict(
                unit=unit, method=method, mu=mu, S=int(unit.rsplit("_S", 1)[1]), search_secs=secs, n_trials=100,
                n_failed=0, steps=1000, threads=1)))
        man = dict(stages=dict(smooth=dict(secs=0.6, units=55), search=dict(secs=4000.0, units=55)),
                   units={"gtv_mu30_S500": dict(secs=123.0)})
        rt = perf.runtime(run, man, dict(laplacian=10, gtv=30))
        s = rt[rt.what == "search"]
        check(s.unit.tolist() == ["oodselect_S500", "gtv_mu30_S500", "gtv_mu3_S500"] and s.chosen_mu.tolist() == [True, True, False]
              and s.secs.tolist() == [60.0, 120.0, 90.0], "every S = 500 search, those at the chosen mu first; other budgets left out")
        check(rt.iloc[-2].secs == 0.6 and rt.iloc[-1].secs == 4000.0, "the smoothing and the search stage from the manifest")


def synthetic_shift(z: dict, tile_id: np.ndarray) -> dict:
    """shift.py's summary of a hand-made cell (point ids, a model table and a point table made up around it)."""
    n = z["S_id"].shape[0]
    models = pd.DataFrame(dict(kind=["rf"] * n, auc_id=np.linspace(0.7, 0.8, n), auc_ood=np.linspace(0.7, 0.8, n)))
    z2 = dict(z, point_id=np.array([f"O{i}" for i in range(len(z["y_ood"]))]),
              point_id_id=np.array([f"I{i}" for i in range(len(z["y_id"]))]))
    ds = pd.DataFrame(dict(point_id=list(z2["point_id"]) + list(z2["point_id_id"]),
                           tile_50km=list(z["tile_50km"]) + list(tile_id), meta_point_county="12001")).set_index("point_id")
    return shift.shift(z2, models, ds)["summary"]


def check_strength():
    print("5. by_strength")
    # four kinds of model, two copies each (8 models, quarters of 2), listed weakest first on ID. Within every tile
    # each kind is right on the same share of flood and non-flood points: ID 0.6, 0.7, 0.8, 0.9; OOD 0.7, 0.65,
    # 0.7, 0.7 in tiles A to D and 0.7, 0.65, 0.75, 0.6 in tile E. Per tile, Delta of the kinds: -0.1, +0.05,
    # +0.1, +0.2 (A to D) and -0.1, +0.05, +0.05, +0.3 (E).
    blocks = []
    for tile in "ABCDE":
        ood = [0.7, 0.65, 0.75, 0.6] if tile == "E" else [0.7, 0.65, 0.7, 0.7]
        for label in (0, 1):
            blocks += [("id", tile, label, 20, [0.6, 0.7, 0.8, 0.9]), ("ood", tile, label, 20, ood)]
    z, tile_id = cell(blocks, copies=2)
    v = shift.tile_values(z, tile_id)
    t = perf.by_strength(v)
    acc = t[t.metric == "acc"].set_index("group")
    check(list(t.columns) == perf.STRENGTH_COLS and len(t) == 15
          and list(acc.index) == [*perf.QUARTERS, perf.ALL_MODELS], "15 rows: 3 metrics x (4 quarters + all models)")
    q = perf.quarters(v["Zi"].mean(1))
    check([list(map(int, g)) for _, g in q[:4]] == [[0, 1], [2, 3], [4, 5], [6, 7]] and len(q[4][1]) == 8,
          "the quarters by pooled ID accuracy, weakest first")
    check(np.allclose(acc.id_acc_pooled[:4], [0.6, 0.7, 0.8, 0.9]) and np.allclose(acc.id[:4], [0.6, 0.7, 0.8, 0.9])
          and np.allclose(acc.ood[:4], [0.7, 0.65, 0.71, 0.68]), "each quarter's pooled and per-tile ID, per-tile OOD")
    check(np.allclose(acc.delta[:4], [-0.1, 0.05, 0.09, 0.22]) and np.isclose(acc.delta[perf.ALL_MODELS], 0.065)
          and acc.tiles_worse.tolist() == [0, 5, 5, 5, 5], "each group's per-tile Delta and its tiles worse on Zone A")
    lo, hi = shift.t_interval(np.array([0.1, 0.1, 0.1, 0.1, 0.05]))
    check(np.isclose(acc.ci_lo["Third 25%"], lo) and np.isclose(acc.ci_hi["Third 25%"], hi),
          "the Delta's 95% t-interval over the tiles")
    check(acc.models_worse.tolist() == [0.0, 1.0, 1.0, 1.0, 0.75], "the share of each group's models worse on Zone A")
    adj = shift.holm(acc.wilcoxon_p[:4].to_dict())
    check(np.allclose(acc.holm_p_quarters[:4], [adj[g] for g in perf.QUARTERS])
          and np.isnan(acc.holm_p_quarters[perf.ALL_MODELS]), "Holm over the four quarters; none for all models")
    check(t[t.metric == "auc"].n_tiles.iloc[0] == 5 and t[t.metric == "f1"].n_tiles.iloc[0] == 5,
          "AUROC and F1 on every tile (both classes in both sets)")
    summary = synthetic_shift(z, tile_id)
    check(perf.check_strength(t, summary) <= 1e-12, "the All models rows equal shift.py's summary, all three metrics")
    bad = json.loads(json.dumps(summary))
    bad["metrics"]["auc"]["n_tiles"] = 4
    try:
        perf.check_strength(t, bad)
        check(False, "a tile count that disagrees with shift/summary.json stops the run")
    except SystemExit:
        check(True, "a tile count that disagrees with shift/summary.json stops the run")


def check_stored():
    print("6. the stored 2026-11-17 run")
    run = Path("results/2026-11-17")
    if not ((run / "zoo" / f"{perf.TAG}.npz").exists() and perf.DATASET.exists()):
        print(f"  skip  {run} is not on this machine")
        return
    z = dict(np.load(run / "zoo" / f"{perf.TAG}.npz", allow_pickle=True))
    ds = pd.read_parquet(perf.DATASET, columns=["point_id", "tile_50km"]).astype({"point_id": str}).set_index("point_id")
    t = perf.by_strength(shift.tile_values(z, ds.loc[np.asarray(z["point_id_id"]).astype(str), "tile_50km"]))
    gap = perf.check_strength(t, json.loads((run / "shift" / "summary.json").read_text()))
    check(gap <= 1e-12, f"the All models rows equal shift/summary.json (largest difference {gap:.1e})")
    d = t.pivot(index="group", columns="metric", values="delta").loc[list(perf.QUARTERS), ["acc", "auc", "f1"]]
    paper = [[-0.020, 0.028, 0.050], [0.008, 0.002, 0.049], [0.024, 0.031, 0.065], [0.058, 0.057, 0.108]]
    check(np.array_equal(d.to_numpy().round(3), paper) and t.n_models.tolist()[:4] == [73, 73, 72, 72],
          "the quarters (73, 73, 72, 72 models) and their per-tile Delta as Table tab:perf prints them")


def main() -> int:
    check_rates()
    table = check_label_shift()
    check_latex(table)
    check_share_and_runtime()
    check_strength()
    check_stored()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
