# Spatially Regularized Search for Generalization Failures in Geographic Information Systems

Code for the paper by Kevin Cho and Victor Li (CS371W, Emory University): models trained on FEMA Zone AE flood-map points (detailed
studies) are tested on Zone A points (approximate studies); OODSelect, and OODSelect with a Laplacian or graph total
variation (GTV) spatial loss, search for Zone A subsets where accuracy-on-the-line inverts, and the regions those
subsets form are matched to held-out Zone AE points to separate covariate shift from concept shift.

Everything runs from the repo root in `.venv` (Python 3.12, torch, optuna, xgboost, scikit-learn, geopandas, pyproj).

## The commands

| Command | What it does | Time (Apple M4 Pro) |
|---|---|---|
| `.venv/bin/python run_experiments.py --stage all` | every computation, into `results/<today>/` | 1 h 02 min with `--jobs 10` (2026-11-17) |
| `.venv/bin/python make_paper.py` | tables, numbers and figures from the latest complete run | about 15 s |
| `.venv/bin/python export_components.py --method "GTV+smoothing"` | the regions as a GeoPackage + CSVs + README, zipped | a few seconds |
| `.venv/bin/python make_poster_figures.py` | the poster's map and accuracy-on-the-line data, from `results/2026-11-17` | about 2 s |

Each has `--help` with examples.

### 1. `run_experiments.py`: the computation (the only script that needs torch)

Stages, each resumable (a finished unit is skipped; `--force` redoes it) and selectable with `--stage`:

| Stage | Output in the run folder | Paper |
|---|---|---|
| `zoo` | `zoo/`: the 369 grid settings fitted on the Zone AE training points, 290 kept (1 degenerate, 78 duplicates), scored on the ID and OOD test points | Models, Table tab:models |
| `data` | `data/`: set sizes, flood shares, missing values, tile counts (50 and 110 km), variogram ranges, the 10-NN distance, Figure 1's points | Data Construction, Figure 1 |
| `shift` | `shift/`: pooled and per-tile accuracy, AUROC and F1, t-intervals, Wilcoxon + Holm, Palm Beach, corr_te on all Zone A | Table tab:shift, "Aggregation hides the shift" |
| `search` | `search/<unit>/`: 55 searches, one single-threaded process each, `--jobs` at a time: OODSelect, the Laplacian (mu 10) and GTV (mu 30) at 13 budgets (10 to 15,000), and the mu sweep at S = 500 (each loss at the other 8 values of mu from 0.01 to 100). Each search keeps the final weights of every trial (`theta_trials.npy`) | Table tab:search, the budget and trade-off figures |
| `smooth` | `smooth/`: every search's subset alone and + smoothing: corr_te [95% CI], validation correlation, components, purity | Table tab:search, Ablation, the budget and trade-off figures |
| `regions` | `regions/`: the components of GTV + smoothing at S = 500 (mu 30) and their county names | the maps figure, Table tab:regions |
| `match` | `match/`: caliper matching of each region, all regions, Other Zone A, Zone AE baseline | Table tab:regions |

`manifest.json` records the git commit, the settings, seeds, package versions, input file hashes and timings.
Logs go to `logs/<run folder name>/`. Useful flags: `--out`, `--jobs`, `--dry-run` (the plan and its estimated
time), `--only` (search names such as `gtv_mu30_S500` or `'*_S500'`). Run the full thing in the background with
`caffeinate -i` so the Mac does not sleep.

**The mu of each loss is chosen, not fixed.** `aotil/mu_select.py` reads the mu sweep at S = 500 of a finished run and,
for each loss, takes the mu whose search with smoothing has the largest purity minus validation correlation (rule R1;
the test correlation is never read). Its `choice.json` is copied into `MU` at the top of `run_experiments.py`
(Laplacian 10, GTV 30, from the 2026-11-12 sweep), and the manifest records it. A run stops when the two disagree.

### 2. `make_paper.py`: tables, numbers, figures (no torch)

Reads one run folder (`--run`, default the latest complete one) and

- prints the paper's seven tables of results in the terminal: Tables tab:shift, tab:search, tab:regions,
  tab:models, and tab:perf, tab:trialtests and tab:regiontests once the modules of section 4 below have run. It
  writes each as a paste-ready LaTeX tabular block in the paper's layout to `<run>/paper/tables/`;
- writes `<run>/paper/numbers.md`: every number the paper states, paragraph by paragraph in the paper's order, the
  choice of mu and the mu sweep table behind it, and the run's self-checks. When the paper's LaTeX source is at
  `CS371_Cho_Li/acl_latex.tex` (not part of this repository; `--paper` points elsewhere), it also checks every
  table row and phrase against the paper's text, leaving LaTeX comments out. A statement of the paper that does not
  hold on the run is marked "[does not hold on this run]" and fails the check;
- draws `fig_feature_boxes.pdf`, `fig_maps.pdf`, `fig_budgets.pdf` and `fig_tradeoff.pdf` into `<run>/paper/figures/`
  with PNG previews, and copies the PDFs to `CS371_Cho_Li/figures/` (a replaced file moves to
  `CS371_Cho_Li/figures/old/<name>_vN.pdf` first; `--no-copy` skips the copy).

### 3. `export_components.py`: the regions for GIS

`--method` is one of OODSelect, OODSelect+smoothing, Laplacian, Laplacian+smoothing, GTV, GTV+smoothing; `--S`
(500), `--mu` (the run's chosen mu of the method's loss, read from its manifest), `--min-size` (20) and `--run`
(latest complete) default to the paper's settings. Writes
`exports/<method>_S<S>_mu<mu>_c<c>_<run date>/` (README, `regions.gpkg` in EPSG:5070 with layers points, regions,
selected_not_in_component and matches, `points.csv`, one CSV per region, `components_summary.csv`,
`selected_not_in_component.csv`, `matches.csv`) and a `.zip` of it.

### 4. After a run: the significance tests and breakdowns

Three modules read a finished run folder and write into it (each has `--help`; none starts a search). Run them before
`make_paper.py`, which reads their outputs for Tables tab:perf, tab:trialtests and tab:regiontests and for the
numbers of the Analysis and the appendix:

```bash
.venv/bin/python aotil/trial_tests.py --run results/2026-11-17             # <run>/tests/: purity across trials (Table tab:trialtests), smoothing's gain per search
.venv/bin/python aotil/perf.py --run results/2026-11-17                    # <run>/perf/: the shift by model strength (Table tab:perf), recall, specificity, class shares, runtimes
.venv/bin/python aotil/region_tests.py --run results/2026-11-17 --jobs 8   # <run>/region_tests/: regions vs. random regions (Table tab:regiontests)
```

### 5. `make_poster_figures.py`: the poster's figures

Draws the poster's map of OODSelect against GTV + smoothing at S = 500 (`poster_maps.pdf`, the regions named) and
writes its accuracy-on-the-line data: the ID and OOD accuracy of the 58 test models, on all Zone A test points and on
the subset of GTV + smoothing (`poster_aotl.csv`), with each series' trend line fitted in probit space
(`poster_aotl_fit.csv`). It reads `results/2026-11-17`, the run the poster reports (`--run` for another), and the
county outlines of the data build (`pull_gis_lines.py --state FL`). It checks every input before it writes anything,
into `CS371_Cho_Li/figures/` (`--out` elsewhere).

## Layout

- `aotil/`: the library the entry points import (`aotil/README.md` lists the modules).
- Data build (run once, needs Earth Engine and network access; not part of these commands): `fetch_nfhl.sh`,
  `subset_nfhl.py`, `pull_gis_lines.py`, `pull_land_mask.py`, `sample_points.py`, `fetch_nhdplus_fl.sh`,
  `prep_nhdplus_units.py`, `pull_hydro.py`, `pull_soil_points.py` (with `pull_ssurgo.py`'s Soil Data Access helpers)
  and `pull_gee.py` produce the points and the nine features of `data/processed_v4/dataset_FL.parquet`
  (`data/processed_v4/FEATURES.txt` names each feature's source). The Earth Engine scripts read the Cloud project
  from `--project` or `$EE_PROJECT`.
- `make_fema_map.py`: the reference map of the Zone A and Zone AE polygons over Florida (needs the data build's
  interim files).

## Checks

Each check script exits 0 when every check passes:

```bash
for f in test_entry_points.py aotil/test_*.py test_pull_*.py test_sample_points.py; do .venv/bin/python "$f" > /dev/null 2>&1 && echo "ok    $f" || echo "FAIL  $f"; done
```
