# Choose mu from the validation trade-off, rerun everything at the chosen mu, add significance tests (2026-11-17)

Written 2026-11-17 for Claude Code, by Claude (chat) for Victor. Read all of it before changing anything. Victor comes
from CS, not GIS: explain GIS terms in CS terms in anything you write for him.

## 0. What Victor decided

- **mu is no longer fixed at 3.** It is chosen from the trade-off between inversion and coherence, with the rule in §2.
  The rule uses **validation** correlations and purity only, never the test correlation `r_te`, because `r_te`
  stays the paper's held-out evaluation.
- **Victor accepts that every downstream result changes.** That covers Table 2 (subset search), Table 3 (regions),
  the maps figure, the budget figure, the region exports for the GIS error analysis, and every number in the paper
  that depends on mu.
- **New significance tests for purity** (§5). Our method (GTV + smoothing) is compared with each of the other five
  searches. **New significance tests for the region analysis** (§5c): regions vs. random same-size regions of Zone AE
  and of the rest of Zone A, for eta and the unmatched share.
- **Figure 2 (the mu sweep) becomes a trade-off figure** (§4). The paper drops the mu sensitivity paragraph. The budget
  sensitivity analysis stays, at the chosen mu.

## 1. Ground rules

- **Do not edit `CS371_Cho_Li/`.** Claude (chat) and Victor update the paper from your report. Write every new table,
  figure and number under `results/2026-11-17/`.
- **No other method changes.** The data, the tile split, the model zoo, the model split, the seeds, the trial count,
  S = 500, k = 10, c = 20, the budget grid and the mu grid all stay as they are. If something looks wrong, stop and
  report. Do not fix it silently.
- **Git:** `git switch -c mu-tradeoff`, commit the current tree as `snapshot before mu trade-off`, then commit in
  logical steps. Never push.
- **Environment:** the Mac and `.venv`. Long runs go under `caffeinate -i`, log to `logs/2026-11-17/`, and must be
  resumable (`run_experiments.py` already is).

## 2. Part A: choose mu (no new searches)

Input: `results/2026-11-12/smooth/subsets.csv`, the rows with `S == 500`. For each mu in `MU_GRID`, these hold both
losses with and without smoothing. Use the columns `r_val` (hard top-S subset on the 58 validation models) and
`purity`.

**Rule (Victor confirms R1 or R3 before you start; default R1):**
- **R1, equal weight.** For each loss separately, take the mu in `MU_GRID` that maximizes `purity - r_val` of the
  *smoothed* search. A more negative `r_val` is a stronger inversion, so this rewards both. Ties go to the smaller mu.
- **R3, inversion first.** For each loss separately, take the mu with the highest purity among smoothed searches
  whose `r_val <= r_val(OODSelect, no smoothing) + 0.05`, that is `r_val <= -0.937`. Ties go to the smaller mu.

Smoothed searches are used because the analyzed method ends with smoothing. Each loss gets its own mu.

**Check:** from the 2026-11-12 table, R1 should give GTV mu = 30 and Laplacian mu = 10 (tied with 30, so the smaller
wins). R3 should give GTV mu = 0.3 and Laplacian mu = 1. If your computation differs, stop and report.

**Stop** if the chosen GTV search with smoothing has fewer than 3 components (of at least c = 20 points) or
`r_val > -0.5`.

Write `results/2026-11-17/mu_select/tradeoff.csv` (every S = 500 row with `r_val`, `r_te`, `purity`, components,
smoothing) and `choice.json` (rule, chosen mu per loss, the score of every mu).

## 3. Part B: code changes (small; no change to how the search runs)

1. `aotil/search.py`: also save every trial's final theta as `theta_trials.npy` (float32, T x m, row t = trial t),
   next to `theta.npy`. `run_search` already keeps `thetas` for every trial, so return them and save them. Nothing
   else in the search changes.
2. `run_experiments.py`: `MU` becomes per loss, `MU = {"laplacian": mu_L, "gtv": mu_G}`, set from `choice.json`.
   Use it everywhere mu = 3 was used for the main results (the S = 500 searches, the budget sweep, smoothing,
   regions, match), and record it in `manifest.json`. `MU_GRID` stays as it is (the mu sweep feeds the trade-off
   figure).
3. `export_components.py`: replace the `--mu 3.0` default with the per-loss value from the run's manifest.
4. `make_paper.py` and `aotil/paper_numbers.py`: the unit names lose the hard-coded `mu3`, so read mu from the
   manifest. Update the tests that pin `mu3`. All other tests must still pass.

## 4. Part C: full rerun into `results/2026-11-17/`

`caffeinate -i .venv/bin/python run_experiments.py --stage all --out results/2026-11-17` (with `--jobs` as on
2026-11-12). This reruns the zoo, data, shift, every search (budgets x methods and the mu sweep), smoothing, regions
and match.

**Reproduction check. Stop if it fails.** Every search unit whose (method, mu, S) also exists in 2026-11-12 must give
the same `r_te`, `r_val`, `purity` and components to 1e-6, both with and without smoothing. Before the full run, try
`--only oodselect_S500 gtv_mu3_S500` into a scratch folder and compare. The shift results and the zoo must also match
2026-11-12 exactly. Report every mismatch.

**Trade-off figure** (new `aotil/fig_tradeoff.py`, written to `results/2026-11-17/paper/figures/fig_tradeoff.pdf`):
- Single-column width, two panels side by side, with a shared y-axis (purity) and a correlation x-axis.
- Left panel: validation (`r_val`), the panel used for the choice. Right panel: test (`r_te`).
- One line per loss over `MU_GRID`, solid with smoothing and dashed without. Mark the chosen mu of each loss, and
  draw OODSelect with and without smoothing as single points.
- Label a few mu values. More negative x means a stronger inversion: add the direction to the axis label.
- Same style as the existing figures (`aotil/figures.py`).

Also regenerate the maps figure and the budget figure at the chosen mu, and the region exports with
`export_components.py --method gtv` into `exports/GTV+smoothing_S500_mu<mu>_c20_2026-11-17/` (and the zip, as on
2026-11-12).

## 5. Part D: significance tests for purity (new `aotil/trial_tests.py`)

From the `theta_trials.npy` and `trials.csv` of the three S = 500 searches at the chosen mu (OODSelect, Laplacian
mu_L, GTV mu_G):

1. **Trials:** in each search, the **20 best trials by `val_last`** (lowest first). This is the score the search uses
   to pick its best trial, so the reported subset is the first of these.
2. **Per trial:**
   - The subset is the top-S mask of `sigmoid(theta_t)` (`subsets.top_mask`).
   - The smoothed subset comes from `subsets.smooth(theta_t, A, S)`.
   - Record `graph.purity` and `r_te` (`probit_r` on the test models) for both.

   This gives six groups of 20.
3. **Tests, one-sided, alternative "GTV + smoothing has higher purity":**
   - `scipy.stats.mannwhitneyu(..., alternative="greater")` against OODSelect, OODSelect + smoothing, Laplacian and
     Laplacian + smoothing.
   - `scipy.stats.wilcoxon(..., alternative="greater")` against plain GTV, paired by trial (the same 20 trials, with
     and without smoothing).
   - Holm correction over these five.
4. **Report:** the median and IQR of purity and `r_te` per group, the five raw and Holm p-values, and the number of
   the 20 GTV + smoothing trials with `r_te < 0`.
   - Write `results/2026-11-17/tests/trial_tests.csv` and a LaTeX table `tab_trial_tests.tex` with booktabs, a leading
     zero, three decimals for p-values and two for medians.
   - Robustness, reported but not used in the paper: the same tests with the 10 best trials and with all 100.

## 5b. Part E: performance-analysis breakdowns (analysis only, no new searches)

Write everything to `results/2026-11-17/perf/`.

1. **Shift by label: missed floods or false alarms?**
   - For each model and test tile, compute recall `TP/(TP+FN)` on the positives and specificity `TN/(TN+FP)` on the
     negatives, separately for the ID (Zone AE) and OOD (Zone A) test points of that tile.
   - Predictions are `S > 0.5` from `results/2026-11-17/zoo/FL_band_AE_s0.npz` (`S_id`, `S_ood`, `y_id`, `y_ood`).
     These are the same predictions the paper uses.
   - Average over models per tile, then over tiles, exactly as `aotil/shift.py` does for accuracy and F1. Report the
     ID value, the OOD value and the per-tile difference with a 95% t-interval (`t_interval`).
   - Test with a two-sided Wilcoxon signed-rank test over tiles, Holm over the two metrics (`holm`).
   - A tile where a zone has no positives (or no negatives) is skipped for recall (or specificity). Report how many
     tiles each metric uses.
   - Write `label_shift.csv` and a small LaTeX table `tab_label_shift.tex`, in the same style as Table 1.
2. **Class share of each subset.** For each of the six S = 500 searches at the chosen mu (OODSelect, Laplacian, GTV,
   each with and without smoothing), report the share of positives among the 500 selected points, against Zone A's
   overall share (0.50). Write `subset_class_share.csv`. This checks that no search inverts the correlation just by
   picking one class.
3. **Speed.** Wall time of each S = 500 search (`search_secs` in its `result.json`) and of the whole smoothing stage
   (`manifest.json`). Write `runtime.csv`.

## 5c. Part F: significance tests for the region analysis (new `aotil/region_tests.py`)

Run this after Part C, on the **new** regions (the components of GTV + smoothing at the chosen mu, S = 500). The
paper's Table 3 makes three claims, and each gets a test:
- "every region lies above the Zone AE baseline" in eta;
- "the concept shift is concentrated in the regions": higher eta than the rest of Zone A;
- "no region shows covariate shift": the unmatched share is not higher.

**Unit: a whole region, never a point.** Points within a region are spatially correlated, so a point-level test would
be far too optimistic. Each real region is compared with **random contiguous regions of the same size**, scored by
the same matching.

1. **Random region of size n:**
   - Pick a random seed point from the pool, then grow by breadth-first search over the pool's 10-nearest-neighbor
     graph, taking the frontier in random order, until the region has n points.
   - If the seed's connected piece of the pool has fewer than n points, draw a new seed.
   - Use one fixed generator seed (0) and record it.
2. **Two pools:**
   - **Other Zone A:** the Zone A test points outside the analyzed 500-point subset, on the OOD graph `A`
     (`graph.build_adjacency` with k = 10, as in the search).
   - **Zone AE:** the Zone AE test points of the matching pool (`region_match.Pool`, the points with all features), on
     a new `graph.build_adjacency(lon_id, lat_id, k=10)`.
3. **Scoring:** match each random region exactly as a real region is matched (`region_match`: same standardization,
   same caliper eps, candidates only in test tiles that hold no point of the region, up to 5 matches, the same land
   cover). Record its unmatched share and eta.
   - **Sanity check (stop if it fails):** passing the real regions through your scoring function must reproduce the
     new Table 3 rows exactly.
4. **Draws:** B = 1,000 per pool. Each draw makes one random region for every real region size, so it gives one null
   value per region and one pooled value. The pooled value stacks the matches the same way as the "All regions" row.
5. **p-values, one-sided, "greater":** `(1 + #{null >= observed}) / (1 + B)`.
   - Compute them for eta and for the unmatched share, per region and pooled, against each pool.
   - Holm across regions within each (pool, metric). The pooled tests are reported without correction.
   - For the unmatched share we expect no significance. Report it as "no evidence of covariate shift", not as proof
     that there is none.
6. **Write** `results/2026-11-17/region_tests/`:
   - `region_tests.csv`: per region and pooled, the observed value, the null median and 95% range, and the raw and
     Holm p-values, for each pool and metric;
   - `null_draws.parquet`;
   - `tab_region_tests.tex`: booktabs, leading zero, two decimals for shares, three for p-values.
7. **Runtime:** about 2,000 matching runs, roughly an hour on several cores. Parallelize over draws and keep the
   generator seeds reproducible.

## 6. Report: `docs/RUN-MU-TRADEOFF-2026-11-17.md`

Victor and Claude (chat) update the paper from this report, so make it complete:

1. The rule, the chosen mu per loss, and the trade-off table (validation and test).
2. The reproduction check: what matched and what did not.
3. **Every paper number that changed, old vs. new.** Use `results/2026-11-12/paper/numbers.md` against the new
   `numbers.md`. Mark which tables, figures and paragraphs each number belongs to: Table 2, Table 3, Figure 1 (maps),
   the budget figure, the Results paragraphs, the Ablation paragraph, Development Process ("purity of 0.86").
4. The new regions: count, names (counties), points, unmatched share, eta.
   - Flag it if the GTV + smoothing search at the chosen mu has far from about 10 regions. The paper says c = 20 was
     picked so that the output has around 10 regions.
5. Part D: the test table and the robustness tests.
6. Part E: the label-shift table (recall and specificity: ID, OOD, difference, interval, p-values, tiles used),
   the class share of each subset, and the runtimes.
7. Part F: the region test table (per region and pooled, both pools, eta and unmatched share), and the sanity check.
8. The paths of the new figures, tables and exports, and anything that surprised you.
