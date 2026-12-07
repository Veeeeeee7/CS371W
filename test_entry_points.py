#!/usr/bin/env python3
"""Checks for the entry points on a small synthetic dataset (aotil/synthetic.py; about a minute).
Run from the repo root: .venv/bin/python test_entry_points.py

1. --help of each script exits 0 and shows its examples; run_experiments.py --dry-run lists the 55 searches.
2. run_experiments.py --stage all with the three S = 500 searches at the chosen mu of each loss (2 trials, 60
   steps): every stage writes its outputs and marks itself in manifest.json (git commit, settings with the mu of each
   loss, package versions, input hashes, timings); the run is not "complete" (52 searches missing); a second call
   skips every finished unit; a missing input names the stage to run.
3. make_paper.py --no-copy on that run: Tables tab:shift, tab:search, tab:regions and tab:models as .tex blocks in
   the paper's format, numbers.md with self-checks and the check against a paper file, the maps and feature figures;
   the budget and trade-off figures are skipped (their searches are missing); the figure install keeps old versions
   as figures/old/<name>_vN.
4. export_components.py --method GTV+smoothing on that run: the folder and its zip, the GeoPackage layers and the CSVs
   with the documented columns, counts that agree with the run's Table tab:regions.
5. The analysis modules on that run: trial_tests (the purity tests across trials), perf (recall and specificity
   shift, class shares, runtimes, the shift by model strength) and region_tests (regions against random same-size
   regions) write their tables; make_paper.py then adds Tables tab:perf and tab:trialtests.
6. make_poster_figures.py on that run: the maps PDF; the two CSVs against the run's own numbers (the ID and OOD
   accuracy of the search's test models as the shift stage computes them, the OOD accuracy on the subset of GTV +
   smoothing, the trend lines fitted in probit space); GTV + smoothing in as many regions as regions/components.csv;
   the label anchors (hand-placed for the 2026-11-17 regions, else one column east of the state, within its edges).
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "aotil"))
import synthetic  # noqa: E402

FAILS = []
PY = sys.executable


def main_units() -> list[str]:
    """The three S = 500 searches of the main results: OODSelect and each loss at its chosen mu."""
    import run_experiments as rx
    from search import unit_name
    return [unit_name("oodselect", 0, 500), unit_name("laplacian", rx.MU["laplacian"], 500),
            unit_name("gtv", rx.MU["gtv"], 500)]


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def quiet(fn, *args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = fn(*args)
    return code, buf.getvalue()


def check_help():
    print("1. --help and --dry-run")
    for script in ("run_experiments.py", "make_paper.py", "export_components.py", "make_poster_figures.py"):
        got = subprocess.run([PY, script, "--help"], cwd=ROOT, capture_output=True, text=True)
        check(got.returncode == 0 and "Examples" in got.stdout, f"{script} --help")
    with tempfile.TemporaryDirectory() as tmp:
        got = subprocess.run([PY, "run_experiments.py", "--dry-run", "--out", f"{tmp}/r", "--jobs", "8"], cwd=ROOT,
                             capture_output=True, text=True)
        check(got.returncode == 0 and "55 of 55 to run" in got.stdout and "estimated total" in got.stdout
              and "gtv_mu0.01_S500" in got.stdout and "oodselect_S15000" in got.stdout,
              "--dry-run: the 55 searches (39 budget grid + 16 mu sweep) and an estimate")


def check_pipeline(tmp: Path) -> Path:
    print("2. run_experiments.py")
    import run_experiments as rx
    data = synthetic.dataset(tmp / "data")
    run = tmp / "run"
    units = main_units()
    gtv = units[2]
    args = ["--stage", "all", "--out", str(run), "--logs", str(tmp / "logs"), "--data", str(data),
            "--counties", str(data / "counties.parquet"), "--jobs", "3", "--trials", "2", "--max-steps", "60",
            "--patience", "20", "--only", *units]
    code, out = quiet(rx.main, args)
    man = json.loads((run / "manifest.json").read_text())
    check(code == 0 and all(man["stages"][s]["status"] == "done" for s in rx.STAGES), "every stage done")
    check(man["git"]["commit"] and man["packages"]["torch"] and man["settings"]["trials"] == 2
          and any(k.endswith("dataset_FL.parquet") for k in man["inputs"]) and man["complete"] is False,
          "manifest: commit, packages, settings, input hashes; not complete (52 searches missing)")
    check(man["settings"]["mu"] == rx.MU and man["settings"]["mu_rule"] == rx.MU_RULE
          and man["settings"]["analyzed"] == f"GTV + smoothing, mu {rx.MU['gtv']:g}, S 500",
          f"manifest: the mu of each loss ({man['settings']['mu']}) and the rule that chose it")
    files = ["zoo/FL_band_AE_s0.npz", "zoo/zoo.json", "data/data.json", "data/figure1.parquet",
             "data/variogram/features.csv", "shift/summary.json", "shift/per_tile.csv", "smooth/subsets.csv",
             "smooth/masks.npz", "regions/points.parquet", "regions/components.csv", "match/table.csv",
             "match/pairs.parquet", "match/summary.json"] + [f"search/{u}/{f}" for u in units
                                                            for f in ("result.json", "theta_trials.npy")]
    missing = [f for f in files if not (run / f).exists()]
    check(not missing, f"every stage's outputs ({len(files)} files){': missing ' + str(missing) if missing else ''}")
    sub = pd.read_csv(run / "smooth" / "subsets.csv")
    check(len(sub) == 6 and set(sub.S) == {500} and (sub.n == 500).all(), "6 subsets of 500 points (3 searches x smoothing)")
    t = pd.read_csv(run / "match" / "table.csv")
    check(t.kind.tolist()[-3:] == ["pooled", "other", "baseline"] and (t.kind == "region").sum() >= 1,
          f"Table tab:regions rows: {(t.kind == 'region').sum()} regions, all regions, Other Zone A, baseline")
    log_ok = (tmp / "logs" / "run_experiments.log").exists() and (tmp / "logs" / "search" / f"{gtv}.log").exists()
    check(log_ok and f"search: done {gtv}" in out, "logs: the run's and one per search; progress lines")
    theta = np.load(run / "search" / gtv / "theta.npy")
    every = np.load(run / "search" / gtv / "theta_trials.npy")
    check(every.shape == (2, len(theta)) and any(np.array_equal(row, theta) for row in every),
          "theta_trials.npy holds every trial's theta, the best trial's among them")
    code, out = quiet(rx.main, args)
    check(code == 0 and "all 3 searches finished" in out and "zoo: finished before; skipped" in out
          and np.array_equal(theta, np.load(run / "search" / gtv / "theta.npy")),
          "a second call skips the finished units")
    try:
        quiet(rx.main, ["--stage", "shift", "--out", str(tmp / "empty"), "--logs", str(tmp / "logs2"),
                        "--data", str(data)])
        ok = False
    except SystemExit as e:
        ok = "--stage zoo" in str(e)
    check(ok, "a missing cell names the stage to run (zoo)")
    return run


def check_make_paper(tmp: Path, run: Path):
    print("3. make_paper.py")
    import make_paper
    paper = tmp / "paper.tex"
    paper.write_text("We train 290 tabular models.\n")
    code, out = quiet(make_paper.main, ["--run", str(run), "--no-copy", "--paper", str(paper),
                                         "--counties", str(tmp / "data" / "counties.parquet")])
    tabs = sorted(p.name for p in (run / "paper" / "tables").glob("*.tex"))
    check(code == 0 and tabs == ["tab_models.tex", "tab_regions.tex", "tab_search.tex", "tab_shift.tex"],
          f"the four tables: {tabs}")
    search = (run / "paper" / "tables" / "tab_search.tex").read_text().splitlines()
    check(search[0] == r"\begin{tabular}{@{}lccc@{}}" and search[4].startswith("All Zone A & ")
          and search[6].startswith(r"\quad + smoothing & ") and len(search) == 13, "tab_search in the paper's layout")
    numbers = (run / "paper" / "numbers.md").read_text()
    check("## Self-checks" in numbers and "## Against the paper" in numbers and "[FAIL] run settings" in numbers,
          "numbers.md: self-checks (the test's 2 trials fail the settings check) and the paper check")
    figs = sorted(p.name for p in (run / "paper" / "figures").glob("*.pdf"))
    check(figs == ["fig_feature_boxes.pdf", "fig_maps.pdf"] and "fig_budgets: skipped" in out
          and "fig_tradeoff: skipped" in out,
          f"figures {figs}; budgets and trade-off skipped while their searches are missing")
    fig_dir = tmp / "figures"
    src = run / "paper" / "figures" / "fig_maps.pdf"
    first = make_paper.install(src, fig_dir)
    same = make_paper.install(src, fig_dir)
    other = tmp / "other" / "fig_maps.pdf"
    other.parent.mkdir()
    other.write_bytes(src.read_bytes() + b"%")
    third = make_paper.install(other, fig_dir)
    fourth = make_paper.install(src, fig_dir)
    check("written (new)" in first and "unchanged" in same and (fig_dir / "old" / "fig_maps_v1.pdf").exists()
          and (fig_dir / "old" / "fig_maps_v2.pdf").exists() and "replaced" in third and "replaced" in fourth,
          "install: new, unchanged, then each replacement moves the old file to old/fig_maps_vN.pdf")


def check_export(tmp: Path, run: Path):
    print("4. export_components.py")
    import export_components as ec
    code, out = quiet(ec.main, ["--method", "GTV+smoothing", "--run", str(run), "--out-root", str(tmp / "exports"),
                                "--data", str(tmp / "data"), "--counties", str(tmp / "data" / "counties.parquet")])
    import run_experiments as rx
    folder = next(p for p in (tmp / "exports").glob(f"GTV+smoothing_S500_mu{rx.MU['gtv']:g}_c20_*") if p.is_dir())
    zp = folder.with_suffix(".zip")
    check(code == 0 and zp.exists() and "Table tab:regions check: MATCH" in out,
          f"{folder.name} and its zip (mu read from the run's manifest); Table tab:regions check MATCH")
    names = zipfile.ZipFile(zp).namelist()
    check(any(n.endswith("regions.gpkg") for n in names) and any(n.endswith("README.md") for n in names),
          "the zip holds the GeoPackage and the README")
    import geopandas as gpd
    layers = {lay: gpd.read_file(folder / "regions.gpkg", layer=lay) for lay in
              ("points", "regions", "selected_not_in_component", "matches")}
    check(all(g.crs.to_epsg() == 5070 for g in layers.values()), "every layer in EPSG:5070")
    pts = pd.read_csv(folder / "points.csv")
    check(list(pts.columns) == ec.POINT_COLS and len(pts) == len(layers["points"]), "points.csv has the documented columns")
    summ = pd.read_csv(folder / "components_summary.csv")
    t3 = pd.read_csv(run / "match" / "table.csv")
    t3 = t3[t3.kind == "region"]
    check(sorted(summ.n_points) == sorted(t3.n) and len(list((folder / "components").glob("*.csv"))) == len(summ)
          and len(pts) + len(layers["selected_not_in_component"]) == 500, "counts agree with Table tab:regions and the 500 points")


def check_analyses(tmp: Path, run: Path):
    print("5. trial_tests, perf and region_tests")
    import perf
    import region_tests
    import trial_tests
    out = trial_tests.run(run)
    t = out["table"]
    check(len(t) == 18 and (t.n == 2).all() and int(t.p_raw.notna().sum()) == 15 and len(out["smoothing"]) == 3
          and all((run / "tests" / f).exists() for f in ("trial_tests.csv", "smoothing_tests.csv", "trial_values.csv",
                                                         "tab_trial_tests.tex")),
          "trial_tests: six groups for K = 20, 10 and all (the test run has 2 trials); five tests each; smoothing's "
          "gain per search")
    out = perf.run(run, tmp / "data" / "dataset_FL.parquet")
    ls = out["label_shift"]["table"]
    check(out["accuracy_check"] == 0 and set(ls.metric) == {"acc", "recall", "specificity"} and len(out["class_share"]) == 6
          and all((run / "perf" / f).exists() for f in ("label_shift.csv", "tab_label_shift.tex", "subset_class_share.csv",
                                                        "runtime.csv")),
          "perf: recall and specificity (accuracy equals the shift stage's), six class shares, runtimes")
    bs = out["by_strength"]
    check(out["strength_check"] <= 1e-12 and len(bs) == 15 and (run / "perf" / "by_model_strength.csv").exists(),
          "perf: by model strength, 3 metrics x (4 quarters + all models); all models equal the shift stage's")
    import make_paper
    code, _ = quiet(make_paper.main, ["--run", str(run), "--only", "tables", "--paper", str(tmp / "no_paper.tex")])
    tab = (run / "paper" / "tables" / "tab_perf.tex")
    check(code == 0 and tab.exists() and tab.read_text().splitlines()[4].startswith("Weakest & ")
          and len(tab.read_text().splitlines()) == 12 and (run / "paper" / "tables" / "tab_trialtests.tex").exists(),
          "make_paper.py writes Tables tab:perf and tab:trialtests once perf and trial_tests have run")
    # The synthetic regions (three 40-point cells each) are larger than any connected piece of the synthetic pools,
    # so the full run stops; the draws are checked on the first 15 points' worth of each region instead.
    try:
        region_tests.run(run, tmp / "data", n_draws=4, jobs=1)
        stopped = False
    except SystemExit as e:
        stopped = "no connected piece" in str(e)
    S = region_tests.load(run, tmp / "data")
    san = region_tests.sanity(S)
    S["members"] = {c: cols[:15] for c, cols in S["members"].items()}
    null = region_tests.all_draws(S, 4, 1, tmp / "data")
    names = dict(zip(S["comps"].component.astype(int), S["comps"].name))
    table = region_tests.test_table(san["observed"], null, names)
    n_regions = len(S["members"])
    check(stopped and san["check"]["ok"] and len(table) == 4 * (n_regions + 1) and len(null) == 2 * 4 * (n_regions + 1)
          and (null[null.component >= 0]["size"] == 15).all() and "tabular" in region_tests.latex(table),
          f"region_tests: the scorer reproduces Table tab:regions; {n_regions} regions and the pooled row x 2 pools x 2 metrics; "
          f"a region larger than every piece of a pool stops the run")


def check_poster(tmp: Path, run: Path):
    print("6. make_poster_figures.py")
    import make_poster_figures as mpf
    from scipy.stats import norm
    from search import correctness, model_split, unit_name
    out = tmp / "poster"
    code, text = quiet(mpf.main, ["--run", str(run), "--out", str(out), "--counties",
                                  str(tmp / "data" / "counties.parquet")])
    # The CSVs against the run's own numbers: each test model's accuracy as the shift stage computes it (apart from
    # the script, in shift.tile_values) and its OOD accuracy on the subset of GTV + smoothing at the run's mu.
    z = np.load(run / "zoo" / "FL_band_AE_s0.npz", allow_pickle=True)
    te = model_split(len(z["S_id"]))[2]
    per_model = pd.read_csv(run / "shift" / "per_model.csv").set_index("idx")
    mu = json.loads((run / "manifest.json").read_text())["settings"]["mu"]
    m = np.load(run / "smooth" / "masks.npz")
    key = unit_name("gtv", mu["gtv"] if isinstance(mu, dict) else mu, 500) + "+smoothing"
    ours = np.unpackbits(m[key])[: int(m["d"])].astype(bool)
    want = pd.DataFrame(dict(id=per_model.loc[te, "acc_id"].to_numpy(), all=per_model.loc[te, "acc_ood"].to_numpy(),
                             ours=correctness(z["S_ood"], z["y_ood"])[0][te][:, ours].astype(float).mean(1)))

    def pr(v):
        return norm.ppf(np.clip(v, 1e-6, 1 - 1e-6))
    grid = np.linspace(want["id"].min() - 0.005, want["id"].max() + 0.005, 40)
    trend = {c: norm.cdf(np.polyval(np.polyfit(pr(want["id"]), pr(want[c]), 1), pr(grid))) for c in ("all", "ours")}
    aotl, fit = pd.read_csv(out / "poster_aotl.csv"), pd.read_csv(out / "poster_aotl_fit.csv")
    n = len(pd.read_csv(run / "regions" / "components.csv"))
    count = f"in {n} region{'' if n == 1 else 's'}"
    check(code == 0 and (out / "poster_maps.pdf").read_bytes()[:4] == b"%PDF"
          and list(aotl.columns) == ["id", "all", "ours"] and len(aotl) == len(want)
          and np.allclose(aotl.to_numpy(), want.to_numpy(), atol=1e-4)
          and list(fit.columns) == ["x", "all", "ours"] and len(fit) == len(grid)
          and np.allclose(fit.x, grid, atol=1e-4) and all(np.allclose(fit[c], trend[c], atol=1e-4) for c in trend)
          and any(line.startswith("gtv_") and line.endswith(count) for line in text.splitlines()),
          f"the maps PDF; the {len(aotl)} test models' ID and OOD accuracy (all Zone A test points, the subset of "
          f"GTV + smoothing) as the shift stage computes them; the probit-space trend lines; GTV + smoothing {count}, "
          f"as in regions/")
    east, bottom, top = 1_600_000, 250_000, 960_000
    known = mpf.label_spots(list(mpf.SPOTS), [0] * len(mpf.SPOTS), east, bottom, top)
    mixed = mpf.label_spots(["Palm Beach", "X"], [440_000, 450_000], east, bottom, top)
    many = mpf.label_spots([f"R{i}" for i in range(12)], np.linspace(900_000, 300_000, 12), east, bottom, top)
    ys = sorted((y for _, y in many.values()), reverse=True)
    check(known == mpf.SPOTS and mixed == {"X": (1_640_000, 450_000), "Palm Beach": (1_640_000, 340_000)}
          and all(x == 1_640_000 for x, _ in many.values()) and bottom - 1e-6 <= min(ys) and max(ys) <= top + 1e-6
          and min(a - b for a, b in zip(ys, ys[1:])) >= (top - bottom) / 11 - 1e-6,
          "labels: the 2026-11-17 regions at their hand-placed anchors; any other set in one column east of the "
          "state, 110 km apart or closer so that 12 fit between its edges")


def main() -> int:
    check_help()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run = check_pipeline(tmp)
        check_make_paper(tmp, run)
        check_export(tmp, run)
        check_analyses(tmp, run)
        check_poster(tmp, run)
    if FAILS:
        print(f"\n{len(FAILS)} FAILED")
        return 1
    print("\nALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
