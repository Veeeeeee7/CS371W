# aotil: the library behind the entry points

`run_experiments.py`, `make_paper.py`, `export_components.py` and `make_poster_figures.py` (repo root) import these
modules. Only `search.py` has a command line of its own: it is the worker `run_experiments.py` starts for each search.
The stages of `run_experiments.py` compute with these modules and write every result into the run folder;
`paper_numbers.py`, `figures.py` and `fig_tradeoff.py` only read a run folder, for `make_paper.py`. Models trained on
FEMA Zone AE points (detailed studies) are scored on held-out Zone AE points (in-distribution, ID) and on Zone A
points (approximate studies, out-of-distribution, OOD) in the same 50 km test tiles. Terms: a *cell* is one model
population, stored as `<tag>.npz` and `<tag>_models.csv` (the paper's is `FL_band_AE_s0`); a *component* (region) is a
connected piece of at least c = 20 selected points in the 10-nearest-neighbour graph of the Zone A test points.
EPSG:5070 and EPSG:3086 are projections in metres.

| Module | What it does | Used by |
|---|---|---|
| `zoo.py` | the 369 settings of the model grids (Table tab:models), one-hot inputs for land cover and the two soil classes, the drop rules (degenerate: flood predicted for < 5% or > 95% of the ID test points; duplicate: the same 0/1 predictions as an earlier setting), the 70/30 tile split; writes the cell | stage zoo, data |
| `cells.py` | `load_cell`, how a search reads its cell | search |
| `shift.py` | Table tab:shift: pooled and per-tile accuracy, AUROC and F1 over all models (`tile_values`: each model's value in each tile), t-intervals over the tiles, Wilcoxon signed-rank + Holm, corr_te on all Zone A | stage shift, perf |
| `search.py` | the subset search (Algorithm alg:spatial): OODSelect as its authors released it (probit Pearson loss, squared budget penalty, Adam with a cosine learning rate, 100 Optuna TPE trials, patience 500), plus the Laplacian or GTV loss mu R(s) / (S k); one process per search | stage search, make_poster_figures |
| `graph.py` | the symmetric 10-NN graph in EPSG:3086, its Laplacian, purity, components (ids by size) | search, smooth, regions, figures, make_poster_figures |
| `subsets.py` | a subset evaluated: corr_te with its Fisher interval, validation correlation, components, purity, tiles; the post-hoc smoothing (I + D)^-1 (I + A) s (Equation eq:smooth), computed on the complement sigmoid(-theta) | stage smooth, export |
| `regions.py` | the components of a subset and their names (the county holding most points; north/south or west/east, along the axis on which their centres are farther apart, when two share one) | stage regions, export |
| `region_match.py` | the Region Analysis: caliper matching (95th percentile of the Zone AE nearest-match distance, same land cover, up to 5 matches, outside the region's tiles) and eta; rows for each region, all regions, Other Zone A and the Zone AE baseline | stage match, export |
| `variogram_ranges.py` | the effective range of each feature's semivariogram (the Split paragraph's 27 km median) | stage data |
| `fig_feature_boxes.py` | Figure fig:data (the features by set) and the points it draws | stage data, make_paper |
| `figures.py` | Figures fig:maps and fig:budgets | make_paper |
| `mu_select.py` | the choice of mu: per loss, the mu whose search with smoothing has the largest purity minus validation correlation on the mu sweep at S = 500 (the test correlation is never read) | paper_numbers |
| `fig_tradeoff.py` | Figure fig:tradeoff: that score against mu at S = 500, one line per loss | make_paper |
| `paper_numbers.py` | the paper's seven tables of results as LaTeX tabular blocks, and the numbers of its text section by section, from a run folder | make_paper |
| `trial_tests.py` | is GTV + smoothing the most coherent search? Purity of the 20 best trials of each S = 500 search (from `theta_trials.npy`), Mann-Whitney against the other searches, Wilcoxon (paired by trial) against GTV alone, Holm (Table tab:trialtests); smoothing's paired gain in purity minus corr_te for each search (one-sided Wilcoxon, Holm across the searches; the Ablation); writes `<run>/tests/` | stage trial_tests |
| `perf.py` | Table tab:perf: the per-tile shift of each quarter of the models by pooled ID accuracy (as Table tab:shift, with Wilcoxon + Holm over the quarters; all models must equal Table tab:shift); the run times of the appendix; writes `<run>/perf/` | stage perf |
| `region_tests.py` | each region of Table tab:regions against 1,000 random connected regions of the same size from the rest of Zone A and from Zone AE (eta and unmatched share, one-sided, Holm across regions; Table tab:regiontests); writes `<run>/region_tests/` | stage region_tests |
| `synthetic.py` | small synthetic datasets and cells for the checks | the checks |

## How `search.py` follows the authors' code

It reimplements the selection from the authors' release (github.com/olawalesalaudeen/OODSELECT); each function names
the part it mirrors. As in the release: correctness of each model's argmax prediction (a p = 0.5 tie goes to class 0);
models split 60/20/20 into selection, validation and test groups by sklearn `train_test_split` at `random_state=42`;
the Pearson r of probit accuracies clamped to [1e-6, 1 - 1e-6]; weights sigmoid(theta), the subset the top S of theta;
Adam with `CosineAnnealingLR`; early stopping after 500 steps without a better validation r (at most 50,000); the theta
at the stopping step kept; Optuna over the five released hyperparameters; Fisher 95% intervals. Where it departs: the
budget term is the published paper's squared penalty (S - ||s||_1)^2 with lambda drawn log-uniformly from [1e-6, 1e2];
mu > 0 adds the spatial loss to the training loss only (validation and the Optuna objective are unchanged; mu is fixed
within a search, never tuned by it: mu_select.py chooses it afterwards from the validation models); a plain loop replaces the PyTorch Lightning Trainer (same arithmetic); a trial whose r turns NaN is
recorded as failed and the search goes on; theta's start is seeded, and each budget gets its own seed
(seed * 1,000,003 + S), so budgets are selected independently and every search is reproducible on one thread.

## Checks

`aotil/test_<module>.py` checks a module on synthetic cases with known answers (and on the latest complete run under
`results/` when there is one); `test_entry_points.py` (repo root) runs the entry points on a synthetic dataset. Exit
code 0 means every check passed.
