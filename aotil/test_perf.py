#!/usr/bin/env python3
"""Checks for perf.py (Table tab:perf and the run times). Run from the repo root: .venv/bin/python aotil/test_perf.py

1. by_strength on a hand-made cell with known answers: the four quarters by pooled ID accuracy (numpy.array_split,
   weakest first), each quarter's per-tile ID, OOD and Delta, the share of its models worse on Zone A, Holm over the
   four quarters only; the All models rows equal shift.py's summary (check_strength), and a tile count that
   disagrees with the summary stops the run.
2. runtime from result.json files and the manifest: the three S = 500 searches at the run's mu, then smoothing.
3. On the latest complete run under results/, when there is one: the All models rows equal shift/summary.json, and
   the quarters' per-tile Delta are those of Table tab:perf.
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


def check_runtime():
    print("2. runtime")
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        for unit, method, mu, secs in (("oodselect_S500", "oodselect", 0, 60.0), ("laplacian_mu10_S500", "laplacian", 10, 90.0),
                                       ("gtv_mu30_S500", "gtv", 30, 120.0), ("gtv_mu3_S500", "gtv", 3, 80.0),
                                       ("gtv_mu30_S100", "gtv", 30, 30.0)):
            (run / "search" / unit).mkdir(parents=True)
            (run / "search" / unit / "result.json").write_text(json.dumps(dict(
                unit=unit, method=method, mu=mu, S=int(unit.rsplit("_S", 1)[1]), search_secs=secs, n_trials=100,
                n_failed=0, steps=1000, threads=1)))
        man = dict(stages=dict(smooth=dict(secs=0.6, units=55), search=dict(secs=4000.0, units=55)))
        rt = perf.runtime(run, man, dict(laplacian=10, gtv=30))
        s = rt[rt.what == "search"]
        check(s.unit.tolist() == ["oodselect_S500", "laplacian_mu10_S500", "gtv_mu30_S500"]
              and s.secs.tolist() == [60.0, 90.0, 120.0] and np.allclose(s.minutes, [1.0, 1.5, 2.0]),
              "the three S = 500 searches at the run's mu, from their result.json; other mu and budgets left out")
        check(len(rt) == 4 and rt.iloc[-1].what == "smoothing stage" and rt.iloc[-1].secs == 0.6,
              "then the smoothing stage, from the manifest")


def synthetic_shift(z: dict, tile_id: np.ndarray) -> dict:
    """shift.py's summary of a hand-made cell (point ids, a model table and a point table made up around it)."""
    n = z["S_id"].shape[0]
    models = pd.DataFrame(dict(kind=["rf"] * n, auc_id=np.linspace(0.7, 0.8, n), auc_ood=np.linspace(0.7, 0.8, n)))
    z2 = dict(z, point_id=np.array([f"O{i}" for i in range(len(z["y_ood"]))]),
              point_id_id=np.array([f"I{i}" for i in range(len(z["y_id"]))]))
    ds = pd.DataFrame(dict(point_id=list(z2["point_id"]) + list(z2["point_id_id"]),
                           tile_50km=list(z["tile_50km"]) + list(tile_id))).set_index("point_id")
    return shift.shift(z2, models, ds)["summary"]


def check_strength():
    print("1. by_strength")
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


def latest_complete(results: Path = Path("results")) -> Path | None:
    runs = [m.parent for m in results.glob("*/manifest.json") if json.loads(m.read_text()).get("complete")]
    return max(runs, key=lambda p: p.name) if runs else None


def check_run():
    print("3. the latest complete run")
    run = latest_complete()
    if run is None:
        print("  skip  no complete run under results/ on this machine")
        return
    dataset = Path(json.loads((run / "manifest.json").read_text())["settings"]["data"]) / "dataset_FL.parquet"
    if not dataset.exists():
        print(f"  skip  {dataset} is not on this machine")
        return
    z = dict(np.load(run / "zoo" / f"{perf.TAG}.npz", allow_pickle=True))
    ds = pd.read_parquet(dataset, columns=["point_id", "tile_50km"]).astype({"point_id": str}).set_index("point_id")
    t = perf.by_strength(shift.tile_values(z, ds.loc[np.asarray(z["point_id_id"]).astype(str), "tile_50km"]))
    gap = perf.check_strength(t, json.loads((run / "shift" / "summary.json").read_text()))
    check(gap <= 1e-12, f"the All models rows equal shift/summary.json (largest difference {gap:.1e})")
    d = t.pivot(index="group", columns="metric", values="delta").loc[list(perf.QUARTERS), ["acc", "auc", "f1"]]
    paper = [[-0.020, 0.028, 0.050], [0.008, 0.002, 0.049], [0.024, 0.031, 0.065], [0.058, 0.057, 0.108]]
    check(np.array_equal(d.to_numpy().round(3), paper) and t.n_models.tolist()[:4] == [73, 73, 72, 72],
          "the quarters (73, 73, 72, 72 models) and their per-tile Delta as Table tab:perf prints them")


def main() -> int:
    check_strength()
    check_runtime()
    check_run()
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
