# Spatially Regularized Search for Generalization Failures in Geographic Information Systems

Code for the paper by Kevin Cho and Victor Li (CS371W, Emory University): models trained on FEMA Zone AE flood-map points (detailed
studies) are tested on Zone A points (approximate studies); OODSelect, and OODSelect with a Laplacian or graph total
variation (GTV) spatial loss, search for Zone A subsets where accuracy-on-the-line inverts, and the regions those
subsets form are matched to held-out Zone AE points to separate covariate shift from concept shift.

The code follows the paper. `run_experiments.py` computes everything and saves every result to disk, in one run
folder; `make_paper.py` reads that folder and makes every table and figure of the paper and the numbers of its text.
The tables, figures and sections below carry the paper's names (Table tab:search, Figure fig:maps, Appendix C).

Everything runs from the repo root in `.venv` (Python 3.12, torch, optuna, xgboost, scikit-learn, geopandas, pyproj).

## The commands

| Command | What it does | Time (Apple M4 Pro) |
|---|---|---|
| `.venv/bin/python run_experiments.py --stage all` | every computation; every result saved into `results/<today>/` | about 1 h with `--jobs 10` |
| `.venv/bin/python make_paper.py` | every table and figure of the paper, and the numbers of its text, from the latest complete run | about 15 s |
| `.venv/bin/python export_components.py --method "GTV+smoothing"` | the regions as a GeoPackage + CSVs + README, zipped | a few seconds |
| `.venv/bin/python make_poster_figures.py` | the poster's map and accuracy-on-the-line data, from the latest complete run | about 2 s |

Each has `--help` with examples.

### 1. `run_experiments.py`: every computation (the only script that needs torch)

Stages, each resumable (a finished unit is skipped; `--force` redoes it) and selectable with `--stage`:

| Stage | Output in the run folder | Paper |
|---|---|---|
| `zoo` | `zoo/`: the 369 grid settings fitted on the Zone AE training points, 290 kept (1 degenerate, 78 duplicates), scored on the ID and OOD test points | Experiment Settings, Table tab:models |
| `data` | `data/`: set sizes, flood shares, missing values, tile counts (50 and 110 km), variogram ranges, the 10-NN distance, the points of Figure fig:data | Data Construction, Figure fig:data, Appendix A |
| `shift` | `shift/`: pooled and per-tile accuracy, AUROC and F1, t-intervals, Wilcoxon + Holm, corr_te on all Zone A | Table tab:shift, "Aggregation hides the shift" |
| `search` | `search/<unit>/`: 55 searches, one single-threaded process each, `--jobs` at a time: OODSelect, the Laplacian (mu 10) and GTV (mu 30) at 13 budgets (10 to 15,000), and the mu sweep at S = 500 (each loss at the other 8 values of mu from 0.01 to 100). Each search keeps the final weights of every trial (`theta_trials.npy`) | Table tab:search, Figures fig:budgets and fig:tradeoff |
| `smooth` | `smooth/`: every search's subset alone and + smoothing: corr_te [95% CI], validation correlation, components, purity | Table tab:search, Ablation, Figures fig:budgets and fig:tradeoff |
| `regions` | `regions/`: the components of GTV + smoothing at S = 500 (mu 30) and their county names | Figure fig:maps, Table tab:regions |
| `match` | `match/`: caliper matching of each region, all regions, Other Zone A, Zone AE baseline | Region Analysis, Table tab:regions |
| `trial_tests` | `tests/`: purity and corr_te over the 20 best trials of each S = 500 search, alone and + smoothing; the purity tests and smoothing's gain | Table tab:trialtests (Appendix C, Purity Tests), Ablation |
| `perf` | `perf/`: the per-tile shift of each quarter of the models by ID accuracy; the run times | Table tab:perf (Performance Analysis), Appendix B |
| `region_tests` | `region_tests/`: each region against 1,000 random regions of the same size in Zone AE and in the rest of Zone A | Table tab:regiontests (Appendix C, Region Tests) |

`manifest.json` records the git commit, the settings, seeds, package versions, input file hashes and timings.
Logs go to `logs/<run folder name>/`. Useful flags: `--out`, `--jobs`, `--dry-run` (the plan and its estimated
time), `--only` (search names such as `gtv_mu30_S500` or `'*_S500'`). Run the full thing in the background with
`caffeinate -i` so the Mac does not sleep.

**The mu of each loss** is `MU` at the top of `run_experiments.py` (Laplacian 10, GTV 30): per loss, the mu whose
search with smoothing has the largest purity minus validation correlation on the mu sweep at S = 500
(`aotil/mu_select.py`; the test correlation is never read). Every run holds that sweep, and `make_paper.py` applies
the rule to it and reports whether it picks the run's mu (Appendix B, Regularization Weight).

### 2. `make_paper.py`: the paper's tables, figures and numbers (no torch)

Reads one run folder (`--run`, default the latest complete one under `results/`), computes nothing new, and writes:

- `<run>/paper/tables/`: Tables tab:shift, tab:search, tab:regions, tab:perf, tab:models, tab:trialtests and
  tab:regiontests, each as a LaTeX tabular block in the paper's layout (also printed in the terminal);
- `<run>/paper/figures/`: Figures fig:data (`fig_feature_boxes.pdf`), fig:maps (`fig_maps.pdf`), fig:budgets
  (`fig_budgets.pdf`) and fig:tradeoff (`fig_tradeoff.pdf`), with PNG previews;
- `<run>/paper/numbers.md`: the numbers of the paper's text, section by section, then the choice of mu with every
  mu's score and the mu sweep table behind Figure fig:tradeoff.

`--only tables figures numbers` picks the parts. The two exhibits it does not make: Table tab:metrics holds
definitions only, and Figure fig:gis_maps was laid out in a GIS from the export of section 3. A run with stages
missing gives the tables and numbers of the stages it has, and names the rest.

### 3. `export_components.py`: the regions for GIS

`--method` is one of OODSelect, OODSelect+smoothing, Laplacian, Laplacian+smoothing, GTV, GTV+smoothing; `--S`
(500), `--mu` (the run's chosen mu of the method's loss, read from its manifest), `--min-size` (20) and `--run`
(latest complete) default to the paper's settings. Writes
`exports/<method>_S<S>_mu<mu>_c<c>_<run date>/` (README, `regions.gpkg` in EPSG:5070 with layers points, regions,
selected_not_in_component and matches, `points.csv`, one CSV per region, `components_summary.csv`,
`selected_not_in_component.csv`, `matches.csv`) and a `.zip` of it. Figure fig:gis_maps shows these regions.

### 4. `make_poster_figures.py`: the poster's figures

Draws the poster's map of OODSelect against GTV + smoothing at S = 500 (`poster_maps.pdf`, the regions named) and
writes its accuracy-on-the-line data: the ID and OOD accuracy of the 58 test models, on all Zone A test points and on
the subset of GTV + smoothing (`poster_aotl.csv`), with each series' trend line fitted in probit space
(`poster_aotl_fit.csv`). It reads the latest complete run (`--run` for another) and the county outlines of the data
build (`pull_gis_lines.py --state FL`), checks every input before it writes anything, and writes into `<run>/poster/`
(`--out` elsewhere).

## Layout

- `aotil/`: the library the entry points import (`aotil/README.md` lists the modules).
- Data build (run once, needs Earth Engine and network access; not part of these commands): `fetch_nfhl.sh`,
  `subset_nfhl.py`, `pull_gis_lines.py`, `pull_land_mask.py`, `sample_points.py`, `fetch_nhdplus_fl.sh`,
  `prep_nhdplus_units.py`, `pull_hydro.py`, `pull_soil_points.py` (with `pull_ssurgo.py`'s Soil Data Access helpers)
  and `pull_gee.py` produce the points and the nine features of `data/processed_v4/dataset_FL.parquet`
  (`data/processed_v4/FEATURES.txt` names each feature's source). The Earth Engine scripts read the Cloud project
  from `--project` or `$EE_PROJECT`.
- `make_fema_map.py`: a reference map of the Zone A and Zone AE polygons over Florida (needs the data build's
  interim files; not one of the paper's figures).

## Checks

Each check script exits 0 when every check passes:

```bash
for f in test_entry_points.py aotil/test_*.py test_pull_*.py test_sample_points.py; do .venv/bin/python "$f" > /dev/null 2>&1 && echo "ok    $f" || echo "FAIL  $f"; done
```
