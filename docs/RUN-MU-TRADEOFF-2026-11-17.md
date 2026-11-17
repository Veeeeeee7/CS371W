# Run report: mu chosen from the validation trade-off (2026-11-17)

Carries out `docs/TASK-MU-TRADEOFF-2026-11-17.md`, Parts A to F, with rule R1. Written by Claude Code for Victor and
Claude (chat), who update the paper from it. Nothing in `CS371_Cho_Li/` was edited.

Terms used below, in CS terms:
- **Zone AE / Zone A**: FEMA flood-map labels from detailed studies (Zone AE, the training and in-distribution test
  data, "ID") and from approximate studies (Zone A, the out-of-distribution test data, "OOD").
- **Tile**: one cell of a 50 km grid over Florida. The train/test split is by tile, and the tile is the unit of the
  shift tests, because points in one tile are spatially correlated.
- **Graph**: the 10-nearest-neighbor graph of the 17,346 Zone A test points. A **region** (component) is a connected
  component of at least c = 20 selected points in it. **Purity** is the mean share of a selected point's 10 nearest
  neighbors that are also selected (1 = one solid block, S/m = 0.03 for a random subset).
- **r_val / corr_te**: the correlation between ID accuracy and accuracy on the selected subset, over the 58 validation
  models and over the 58 test models. More negative means a stronger inversion.
- **Caliper matching**: a nearest-neighbor lookup in the standardized feature space with a maximum distance. A region
  point with no Zone AE match within that distance has unfamiliar inputs (**covariate shift**, measured by the
  **unmatched share**). A matched point whose matches carry the other label has the same inputs labeled differently
  (**concept shift**, measured by **eta**, the mean share of a point's matches with a different label).

## Summary

- **Chosen mu (R1): Laplacian 10, GTV 30**, as the brief expected. The stop checks pass (4 components, r_val = -0.926).
- **Reproduction: everything matches.** The zoo, the data numbers, the shift results and all 31 searches that
  2026-11-12 also ran are identical bit for bit. No mismatch.
- **The analyzed method (GTV + smoothing, S = 500) now gives 4 regions holding 479 points**, with purity 0.91 (was
  8 regions, 421 points, 0.86) and the same corr_te of -0.80.
- **Things to decide before editing the paper** (details in the sections named):
  1. **4 regions, not about 10** (section 4). Three of the eight old regions are gone, and the new "Orange (west)"
     is a different place from the old one.
  2. **The concept-shift result is weaker** (sections 3.4 and 7). Pooled eta falls from 0.62 to 0.49. Every region
     is still above the baseline numerically, but only Orange (east) is significantly above random regions. Palm
     Beach (173 points, eta 0.35) is indistinguishable from a random region (p = 0.31 and 0.41).
  3. **The Budget paragraph no longer holds** (section 3.6). At mu = 30, GTV does not invert at S = 10 and 20 with
     smoothing, and barely inverts at 7,500 and 10,000. A mu chosen at S = 500 does not carry over to other budgets.
  4. **The Ablation paragraph changes** (section 3.7): smoothing no longer weakens GTV's corr_te.

## 0. What was run

- Branch `mu-tradeoff` (not pushed): `20b4e1f` snapshot, `47236f5` Parts A and B, `3c40da9` Parts D to F modules,
  `2159322` label-shift table layout, then this report.
- Full rerun: `caffeinate -i .venv/bin/python run_experiments.py --stage all --out results/2026-11-17 --jobs 10`,
  one invocation at commit `3c40da9` with no uncommitted code, 17:13 to 18:15, **1 h 02 min** (search stage 61 min).
- All 22 self-checks of `results/2026-11-17/paper/numbers.md` pass. All 17 check scripts pass
  (`logs/2026-11-17/T3_tests.log`).
- `make_paper.py` was run with `--no-copy`, so the figures in `CS371_Cho_Li/figures/` are still the 2026-11-12 ones.

## 1. The rule, the chosen mu, the trade-off table

**Rule R1 (equal weight).** For each loss separately, take the mu in the grid that maximizes `purity - r_val` of the
search *with smoothing* at S = 500. A tie goes to the smaller mu. Only validation correlations and purity are read.
corr_te is never read.

| Loss | Chosen mu | Score | Runner-up |
|---|---|---|---|
| Laplacian | **10** | 1.7820 | mu 30: 1.7816, mu 100: 1.7735 |
| GTV | **30** | 1.8377 | mu 3: 1.7779, mu 0.3: 1.7398 |

- The Laplacian pick is close to a tie: mu 10 beats mu 30 by 0.0004, which is two neighbor slots out of 5,000 in
  purity. The brief calls it tied. It is not exactly tied, and the tie-break would give mu 10 anyway.
- The GTV pick stands alone: its neighbors in the grid score much lower (mu 10: 1.596, mu 100: 1.295).
- Rule R3 would give Laplacian 1 and GTV 0.3, as the brief expected (threshold r_val <= -0.937).
- The new run's own sweep gives the same picks (self-check "mu: rule R1 on this run's own mu sweep picks the run's
  mu" passes).

**Trade-off table at S = 500** (new run; identical to 2026-11-12 for every row). "comps" is regions (points they
hold). "+sm" is the search followed by smoothing. The score is R1's, on the smoothed search.

| search | mu | alone: r_val | alone: corr_te | alone: purity | alone: comps | +sm: r_val | +sm: corr_te | +sm: purity | +sm: comps | score |
|---|---|---|---|---|---|---|---|---|---|---|
| OODSelect | 0 | -0.987 | -0.972 | 0.106 | 0 (0) | -0.914 | -0.911 | 0.653 | 7 (203) | 1.5669 |
| Laplacian | 0.01 | -0.982 | -0.979 | 0.210 | 1 (20) | -0.938 | -0.900 | 0.732 | 9 (295) | 1.6702 |
| Laplacian | 0.03 | -0.983 | -0.959 | 0.205 | 0 (0) | -0.884 | -0.848 | 0.675 | 8 (279) | 1.5585 |
| Laplacian | 0.1 | -0.978 | -0.962 | 0.183 | 2 (49) | -0.921 | -0.868 | 0.712 | 7 (249) | 1.6330 |
| Laplacian | 0.3 | -0.976 | -0.960 | 0.205 | 2 (66) | -0.917 | -0.884 | 0.674 | 8 (285) | 1.5908 |
| Laplacian | 1 | -0.970 | -0.926 | 0.305 | 3 (92) | -0.942 | -0.893 | 0.776 | 11 (396) | 1.7188 |
| Laplacian | 3 | -0.963 | -0.918 | 0.504 | 7 (227) | -0.932 | -0.865 | 0.810 | 8 (343) | 1.7423 |
| **Laplacian** | **10** | -0.950 | -0.894 | 0.626 | 7 (313) | -0.925 | -0.840 | 0.857 | 8 (414) | **1.7820** |
| Laplacian | 30 | -0.936 | -0.866 | 0.779 | 11 (398) | -0.923 | -0.842 | 0.858 | 10 (425) | 1.7816 |
| Laplacian | 100 | -0.928 | -0.833 | 0.813 | 9 (378) | -0.909 | -0.791 | 0.864 | 8 (391) | 1.7735 |
| GTV | 0.01 | -0.984 | -0.963 | 0.150 | 0 (0) | -0.740 | -0.692 | 0.629 | 8 (249) | 1.3695 |
| GTV | 0.03 | -0.980 | -0.970 | 0.173 | 0 (0) | -0.916 | -0.875 | 0.697 | 12 (322) | 1.6126 |
| GTV | 0.1 | -0.975 | -0.955 | 0.299 | 4 (101) | -0.930 | -0.889 | 0.718 | 9 (315) | 1.6480 |
| GTV | 0.3 | -0.971 | -0.919 | 0.592 | 8 (296) | -0.942 | -0.882 | 0.798 | 9 (365) | 1.7398 |
| GTV | 1 | -0.958 | -0.938 | 0.193 | 1 (23) | -0.916 | -0.862 | 0.715 | 6 (203) | 1.6311 |
| GTV | 3 | -0.921 | -0.846 | 0.786 | 7 (383) | -0.920 | -0.803 | 0.858 | 8 (421) | 1.7779 |
| GTV | 10 | -0.912 | -0.757 | 0.916 | 7 (475) | -0.820 | -0.673 | 0.775 | 7 (339) | 1.5957 |
| **GTV** | **30** | -0.924 | -0.798 | 0.695 | 4 (439) | -0.926 | -0.801 | 0.912 | 4 (479) | **1.8377** |
| GTV | 100 | -0.693 | -0.695 | 0.725 | 9 (325) | -0.443 | -0.543 | 0.852 | 9 (363) | 1.2951 |

Files: `results/2026-11-17/mu_select/tradeoff.csv` and `choice.json` (computed from the 2026-11-12 sweep before any
code change).

## 2. Reproduction check

Script: `logs/2026-11-17/R_compare.py <new run>`. Logs: `R_compare_precheck.log` and `R_compare_full.log`.

| What | Compared with 2026-11-12 | Result |
|---|---|---|
| Pre-check, before the full run (`results/2026-11-17-repro`): zoo, shift, `oodselect_S500`, `gtv_mu3_S500` | arrays, tables, theta, trials, subsets | all identical |
| Zoo: the 16 arrays of the cell, the model and dropped tables, `zoo.json` | bit for bit | identical |
| Data: `data.json`, variogram tables, Figure 1's points | exact | identical |
| Shift: `summary.json`, `per_tile.csv`, `per_model.csv` | exact | identical |
| 31 searches with the same (method, mu, S): 13 OODSelect budgets, 9 Laplacian and 9 GTV at S = 500 | `theta.npy` bit for bit, `trials.csv` and `result.json` without wall times | 31 of 31 identical |
| 62 subset rows (those searches, alone and + smoothing) | r_te, r_val, purity, components and 11 other columns, tolerance 1e-6 | max difference 0 in every column |
| 62 stored masks | exact | identical |

**Nothing mismatched.** The 24 searches without a counterpart are the new ones: the Laplacian at mu 10 and GTV at
mu 30 at the 12 budgets other than 500.

## 3. Every paper number that changed

Source: `results/2026-11-17/paper/numbers_changed.md` (the old and new `numbers.md` compared item by item: 31 numbers
changed, 48 did not) and the two runs' tables. Old values are the 2026-11-12 run at mu = 3.

### 3.1 Introduction (fourth paragraph)

| Sentence | Old | New |
|---|---|---|
| "places ... of its 500 points in ... such regions" | 421, eight | **479, four** |
| "the correlation still inverts to" | -0.80 | -0.80 (unchanged: -0.803 before, -0.801 now) |
| "disagree with their matches ... of the time" | 62% | **49%** |

### 3.2 Experiment Settings, Search paragraph

| Sentence | Old | New |
|---|---|---|
| "We set mu = 3 for both losses ... and we vary mu in a sensitivity analysis" | mu = 3 for both | **mu = 10 for the Laplacian, mu = 30 for GTV**, chosen by R1 on the validation models |

### 3.3 Table 2 and the paragraph "Spatial regularization forces the subset into regions"

Table 2 rows (paste-ready block: `results/2026-11-17/paper/tables/tab_search.tex`):

| Row | Old (mu 3) | New (Laplacian mu 10, GTV mu 30) |
|---|---|---|
| All Zone A | +0.84 [+0.74, +0.90], --, -- | unchanged |
| OODSelect | -0.97 [-0.98, -0.95], 0 (0), 0.11 | unchanged |
| OODSelect + smoothing | -0.91 [-0.95, -0.85], 7 (203), 0.65 | unchanged |
| Laplacian | -0.92 [-0.95, -0.86], 7 (227), 0.50 | **-0.89 [-0.94, -0.83], 7 (313), 0.63** |
| Laplacian + smoothing | -0.86 [-0.92, -0.78], 8 (343), 0.81 | **-0.84 [-0.90, -0.74], 8 (414), 0.86** |
| GTV | -0.85 [-0.91, -0.75], 7 (383), 0.79 | **-0.80 [-0.88, -0.68], 4 (439), 0.69** |
| GTV + smoothing (ours) | -0.80 [-0.88, -0.69], 8 (421), 0.86 | **-0.80 [-0.88, -0.68], 4 (479), 0.91** |

Caption: "with mu = 3 for the Laplacian and GTV" becomes mu = 10 for the Laplacian and mu = 30 for GTV.

Paragraph:

| Sentence | Old | New |
|---|---|---|
| "the subset with the highest purity of" | 0.86 | **0.91** |
| "It places ... of its 500 points in ... components" | 421, eight | **479, four** |
| "corr_te = -0.80 [-0.88, -0.69]" | [-0.88, -0.69] | **[-0.88, -0.68]** |
| "These eight components are the regions we analyze" | eight | **four** |
| OODSelect "25 of the 27 test tiles", "0.11" | | unchanged |

GTV + smoothing still has the highest purity in Table 2. Two orderings changed: GTV alone (0.69) is now less coherent
than the Laplacian with smoothing (0.86), and GTV alone no longer inverts more than GTV with smoothing (both -0.80).

### 3.4 Figure 1 of the Results (maps), Table 3 and "Concept shift without covariate shift"

Maps (`fig_maps.pdf`): panel (b) now shows 4 components holding 479 points, in 5 test tiles (was 8 components, 421
points, 8 tiles). Panel (a) is unchanged. The caption needs no change.

Table 3 rows (paste-ready block: `results/2026-11-17/paper/tables/tab_regions.tex`):

| Old row | | New row | |
|---|---|---|---|
| Orange (east) | 103, 0.00, 0.70 | Orange (east) | **231, 0.00, 0.61** |
| Liberty | 95, 0.00, 0.78 | Palm Beach | **173, 0.01, 0.35** |
| Palm Beach | 50, 0.02, 0.50 | Orange (west) | **49, 0.00, 0.43** |
| Wakulla | 48, 0.00, 0.49 | Dixie | **26, 0.04, 0.55** |
| Brevard | 42, 0.02, 0.45 | | |
| Orange (west) | 35, 0.00, 0.59 | | |
| Seminole | 25, 0.00, 0.56 | | |
| Dixie | 23, 0.04, 0.61 | | |
| All regions | 421, 0.01, 0.62 | All regions | **479, 0.01, 0.49** |
| Other Zone A | 16,846, 0.06, 0.29 | Other Zone A | unchanged as printed (eta 0.289 before, 0.292 now) |
| Zone AE baseline | 10,911, 0.05, 0.31 | Zone AE baseline | unchanged |

Caption: "the eight regions" becomes four.

Paragraph:

| Sentence | Old | New |
|---|---|---|
| "Only ... of the regions' points have no match" | 0.7% | **0.6%** |
| "no region exceeds 5%" | largest 4.3% | still true, largest **3.8%** (Dixie) |
| "eta = ... against 0.31 in the Zone AE baseline" | 0.62 | **0.49** |
| "every region lies above the baseline" | 8 of 8, from 0.45 to 0.78 | numerically still true: 4 of 4, **from 0.35 to 0.61**. See section 7: only one region is significantly above |
| "The rest of Zone A sits at the baseline, with eta = 0.29" | 0.29 | unchanged |
| epsilon = 1.30, q = 6, 75 Zone AE points left out | | unchanged |

### 3.5 Sensitivity Analysis: the "Regularization weight" paragraph and Figure fig:mu

The brief drops this paragraph and replaces the figure with the trade-off figure (`fig_tradeoff.pdf`, section 8).
The numbers of the old paragraph are still true, since the sweep reproduced exactly, but `numbers.md` no longer
produces them. For the replacement text, `numbers.md` has a new section "Analysis: Choice of mu" with the rule, the
chosen mu and every mu's score (the table in section 1).

### 3.6 Budget figure and the "Budget" paragraph

The figure (`fig_budgets.pdf`) is redrawn with the Laplacian at mu 10 and GTV at mu 30. **Most sentences of the
paragraph are now false.** "Inverts" below means corr_te < -0.3, as `make_paper.py` defines it.

| Sentence | Old | New |
|---|---|---|
| "Without smoothing, all three searches invert at every budget up to 10,000 points" | true | **false.** GTV: -0.21 at 7,500 and -0.04 at 10,000. All three invert at every budget up to **5,000** |
| "with smoothing, they do from 50 points up" | true | **false.** GTV + smoothing: +0.31 at 10, +0.30 at 20, -0.21 at 7,500, -0.03 at 10,000. All three invert **from 50 to 5,000** |
| "At 15,000 points, which is 86% of Zone A, none does" | true | still true (+0.47, +0.61, +0.69 alone; +0.66, +0.68, +0.69 with smoothing) |
| "GTV is the most coherent search at every budget from 20 to 10,000 points" | true | **false below 250.** True from **250** to 10,000, with and without smoothing |
| "With smoothing, its purity stays between ... from 50 points up" | 0.86 and 0.97 | **0.53 and 0.99** from 50 up (0.91 and 0.99 from 250 up) |
| "it inverts ... less than the Laplacian with smoothing from 250 points up" | 0.05 to 0.16 | **-0.06 to 0.48.** At 250 it inverts more (-0.74 against -0.68). From 500 up it inverts 0.04 to 0.48 less |
| "the Laplacian ... purity drops to ... at 20 points and to ... at 250 points" | 0.03, 0.30 | **0.01, 0.47** |

The whole grid at the new mu (corr_te and purity; "+" is with smoothing):

| S | OODSelect | OODSelect + | Laplacian | Laplacian + | GTV | GTV + | GTV + regions (points) |
|---|---|---|---|---|---|---|---|
| 10 | -0.76, 0.00 | -0.49, 0.38 | -0.61, 0.58 | -0.49, 0.69 | -0.72, 0.02 | **+0.31**, 0.45 | 0 (0) |
| 20 | -0.85, 0.00 | -0.52, 0.33 | -0.85, 0.01 | -0.48, 0.48 | -0.83, 0.00 | **+0.30**, 0.11 | 0 (0) |
| 50 | -0.94, 0.01 | -0.63, 0.47 | -0.69, 0.49 | -0.68, 0.66 | -0.86, 0.02 | -0.38, 0.53 | 0 (0) |
| 100 | -0.97, 0.02 | -0.76, 0.53 | -0.83, 0.71 | -0.78, 0.87 | -0.59, 0.54 | -0.49, 0.76 | 1 (53) |
| 250 | -0.97, 0.06 | -0.90, 0.57 | -0.88, 0.47 | -0.68, 0.66 | -0.81, 0.86 | -0.74, 0.96 | 4 (248) |
| 500 | -0.97, 0.11 | -0.91, 0.65 | -0.89, 0.63 | -0.84, 0.86 | -0.80, 0.69 | -0.80, 0.91 | 4 (479) |
| 750 | -0.97, 0.13 | -0.84, 0.67 | -0.88, 0.82 | -0.84, 0.91 | -0.61, 0.97 | -0.63, 0.95 | 4 (726) |
| 1,000 | -0.95, 0.17 | -0.83, 0.72 | -0.89, 0.82 | -0.84, 0.89 | -0.60, 0.93 | -0.58, 0.97 | 4 (960) |
| 2,500 | -0.96, 0.34 | -0.74, 0.78 | -0.89, 0.83 | -0.86, 0.90 | -0.42, 0.98 | -0.38, 0.98 | 8 (2,500) |
| 5,000 | -0.95, 0.40 | -0.71, 0.77 | -0.78, 0.83 | -0.68, 0.90 | -0.46, 0.99 | -0.47, 0.99 | 13 (4,989) |
| 7,500 | -0.94, 0.55 | -0.80, 0.84 | -0.73, 0.91 | -0.63, 0.95 | **-0.21**, 0.99 | **-0.21**, 0.99 | 17 (7,470) |
| 10,000 | -0.92, 0.73 | -0.65, 0.92 | -0.51, 0.93 | -0.30, 0.96 | **-0.04**, 0.99 | **-0.03**, 0.99 | 24 (9,971) |
| 15,000 | +0.47, 0.92 | +0.66, 0.97 | +0.61, 0.97 | +0.68, 0.98 | +0.69, 0.99 | +0.69, 0.99 | 16 (14,989) |

### 3.7 Ablation, "Smoothing" paragraph

| Sentence | Old | New |
|---|---|---|
| purity "from ... to ..." for OODSelect, the Laplacian, GTV | 0.11 to 0.65, 0.50 to 0.81, 0.79 to 0.86 | 0.11 to 0.65, **0.63 to 0.86, 0.69 to 0.91** |
| "corr_te weakens by ..." | 0.05 to 0.06 | **0.00 to 0.06.** OODSelect 0.06, Laplacian 0.05, GTV 0.00 (-0.798 to -0.801, marginally stronger) |
| "the Laplacian is about as coherent as GTV without it, with a purity of ... against ..." | 0.81 against 0.79 | **0.86 against 0.69**: now clearly more coherent, not "about as" |
| "but its components hold fewer points, ... against ..." | 343 against 383 | **414 against 439** (still fewer) |
| "GTV with smoothing is the most coherent search, with ... points in ... components" | 421, eight | **479, four** |

### 3.8 Development Process ("purity of 0.86") and other places

- Development Process, "Spatial method": "with a purity of 0.86" becomes **0.91**. This appendix was in the paper at
  17:20 today but is not in the version saved at 18:02 (see section 8), so there may be nothing to change.
- "Budget penalty" phrase checked by `make_paper.py` ("holds up to S = 10,000"): 10,000 becomes 5,000. The current
  paper does not contain this phrase.
- Run times in `numbers.md` (Appendix): fitting the 369 settings took 36 s (30 s before), and the median search took
  7.1 min (9.6 min before). Both are wall times of this run.

### 3.9 Unchanged

Table 1 and "Aggregation hides the shift" (12 numbers), Data Construction and Figure 1 of the data (13), Metrics (2),
Graph (2), Models (2), Matching (2), the Appendix model table, the OODSelect rows of Table 2, and the "Other Zone A"
and "Zone AE baseline" rows of Table 3.

## 4. The new regions

GTV + smoothing at mu = 30, S = 500: **4 regions holding 479 of the 500 points.** The other 21 selected points form
two pieces of 11 and 10 points, below c = 20.

| Region | Points | Unmatched | eta | Flood share: points / their matches | Counties (points) | Tiles | Extent |
|---|---|---|---|---|---|---|---|
| Orange (east) | 231 | 0.004 | 0.605 | 0.10 / 0.67 | Orange 166, Seminole 65 | 1 | 40 km |
| Palm Beach | 173 | 0.006 | 0.347 | 0.58 / 0.42 | Palm Beach 97, Hendry 76 | 2 | 35 km |
| Orange (west) | 49 | 0.000 | 0.435 | 0.96 / 0.54 | Orange 44, Osceola 5 | 1 | 15 km |
| Dixie | 26 | 0.038 | 0.555 | 0.81 / 0.39 | Dixie 26 | 1 | 13 km |
| All regions | 479 | 0.006 | 0.492 | 0.40 / 0.55 | | | |
| Other Zone A | 16,846 | 0.060 | 0.292 | 0.50 / 0.48 | | | |
| Zone AE baseline | 10,911 | 0.050 | 0.307 | 0.53 / 0.50 | | | |

**Flag: 4 regions is far from "around 10".** The 17:20 version of the paper said c = 20 was picked "so that the
output has around 10 regions". The 18:02 version no longer has that clause. With c = 20, mu = 30 gives 4 regions.
Lowering c would not bring it near 10 either: the 21 leftover points form only two pieces (11 and 10 points), so
even c = 10 gives 6 regions.

How the new regions relate to the old eight (190 of the 500 points are in both subsets):

| New region | Made of |
|---|---|
| Orange (east), 231 | 71 of old Orange (east)'s 103 points, 22 of old Seminole's 25, 16 points selected before but in no region, 122 new points |
| Palm Beach, 173 | all 50 points of old Palm Beach, 123 new points |
| Orange (west), 49 | 49 new points. **None is from the old Orange (west)**, whose 35 points are now unselected (27) or in no region (8) |
| Dixie, 26 | all 23 points of old Dixie, 3 new points |

- Old Liberty (95 points, eta 0.78, the highest), Wakulla (48) and Brevard (42) are gone: none of their points is
  selected now.
- **The names "Orange (east)" and "Orange (west)" mislead.** The naming rule splits two same-county regions by mean
  longitude, and these differ by 3 km east-west but 21 km north-south (centres at latitude 28.56 and 28.37). North
  and south would describe them. I did not change the rule.
- Three of the four regions are mostly one class: Orange (east) is 90% non-flood, Orange (west) 96% flood, Dixie 81%
  flood. This was also true of the old regions.

Export for the GIS error analysis: `exports/GTV+smoothing_S500_mu30_c20_2026-11-17/` and its `.zip` (4 regions,
479 points, 21 selected points outside, 2,366 matches; its own check against Table 3 reports MATCH).

## 5. Part D: is GTV + smoothing the most coherent search?

Module `aotil/trial_tests.py`; output `results/2026-11-17/tests/`. Each search contributes its 20 best trials by
`val_last` (the score the search minimizes). For each trial, the top-500 subset and its smoothed version are scored.
The first trial of each search reproduces its Table 2 row exactly (checked in the module).

**Main table (K = 20).** One-sided tests of "GTV + smoothing has the higher purity". `tab_trial_tests.tex` has the
same rows.

| Group | Purity, median [IQR] | corr_te, median [IQR] | Test | Statistic | p | p (Holm) |
|---|---|---|---|---|---|---|
| OODSelect | 0.11 [0.10, 0.11] | -0.97 [-0.98, -0.97] | Mann-Whitney U | 400 | 3.4e-08 | 1.7e-07 |
| OODSelect + smoothing | 0.64 [0.63, 0.66] | -0.88 [-0.90, -0.78] | Mann-Whitney U | 400 | 3.4e-08 | 1.7e-07 |
| Laplacian | 0.71 [0.53, 0.78] | -0.89 [-0.89, -0.87] | Mann-Whitney U | 390 | 1.5e-07 | 4.4e-07 |
| Laplacian + smoothing | 0.86 [0.84, 0.88] | -0.85 [-0.85, -0.84] | Mann-Whitney U | 380 | 6.0e-07 | 1.2e-06 |
| GTV | 0.85 [0.78, 0.94] | -0.72 [-0.74, -0.67] | Wilcoxon signed-rank, paired by trial | 208 | 2.9e-06 | 2.9e-06 |
| GTV + smoothing | 0.96 [0.94, 0.97] | -0.69 [-0.73, -0.67] | reference | | | |

- **All five tests are significant after Holm's correction (every p < 0.001).**
- **20 of the 20 GTV + smoothing trials have corr_te < 0.**

**Robustness** (reported, not for the paper):

| K | Largest Holm p of the five | GTV + smoothing purity, median [IQR] | GTV + smoothing trials with corr_te < 0 |
|---|---|---|---|
| 10 best | 0.0020 | 0.94 [0.92, 0.96] | 10 of 10 |
| 20 best | 0.0000029 | 0.96 [0.94, 0.97] | 20 of 20 |
| all 100 | 3.0e-08 | 0.96 [0.65, 0.98] | 63 of 100 |

Three things to know when wording this:
- The trials of one search are not independent draws: Optuna's sampler steers later trials towards earlier good
  ones, and all come from one seed. The p-values show how separated the groups are, not a sampling guarantee.
- The reported GTV subset is not typical of GTV's good trials. Its purity without smoothing (0.69) is below the
  first quartile of the 20 best (0.78), and its corr_te (-0.80) is stronger than their median (-0.69 with smoothing).
- Over all 100 trials, GTV at mu = 30 inverts in only 63 or 64 trials (the Laplacian in 86, OODSelect in 98 or 99).

## 6. Part E: performance breakdowns

Module `aotil/perf.py`; output `results/2026-11-17/perf/`. No new search.

### 6.1 Shift by label: missed floods or false alarms?

Recall is the share of flood points a model gets right (low recall = missed floods). Specificity is the share of
non-flood points it gets right (low specificity = false alarms). Averaged as Table 1 averages accuracy; the module
recomputes accuracy the same way and it equals the run's Table 1 exactly. Delta is ID minus OOD, so a positive Delta
means the models do worse on Zone A.

| Metric | Pooled ID | Pooled OOD | Pooled Delta | Per tile ID | Per tile OOD | Per tile Delta [95% CI] | Tiles used | Tiles worse on Zone A | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| Recall | 0.648 | 0.659 | -0.011 | 0.698 | 0.650 | +0.048 [-0.040, +0.135] | 27 of 27 | 20 | 0.091 | 0.181 |
| Specificity | 0.813 | 0.859 | -0.046 | 0.783 | 0.779 | +0.004 [-0.023, +0.031] | 25 of 27 | 14 | 0.381 | 0.381 |

- **Neither shift is significant.** The per-tile loss on Zone A is on the recall side (missed floods, +0.048 in 20
  of 27 tiles). Specificity barely moves (+0.004).
- Two tiles have no non-flood point in one of the zones, so specificity uses 25 tiles. These are the two tiles
  AUROC also skips.
- `tab_label_shift.tex` is in the layout of the paper's current Table 1 (one row per metric).
- **One departure from the brief.** The brief says predictions are `S > 0.5`. The paper's predictions also count a
  score of exactly 0.5 as right for a non-flood point (the model's argmax picks class 0 on a tie), and I used that
  rule so the table matches Table 1. 0.2% of the scores are exactly 0.5. Under the strict rule
  (`label_shift_strict_ties.csv`) recall is identical, the per-tile specificity Delta is +0.0040 instead of
  +0.0038, and both p-values are the same.

### 6.2 Class share of each subset

Share of flood points among the 500 selected points. Zone A's overall share is 0.500.

| Search | mu | Flood points | Non-flood points | Flood share | Difference from Zone A |
|---|---|---|---|---|---|
| OODSelect | 0 | 219 | 281 | 0.438 | -0.062 |
| OODSelect + smoothing | 0 | 208 | 292 | 0.416 | -0.084 |
| Laplacian | 10 | 152 | 348 | 0.304 | -0.196 |
| Laplacian + smoothing | 10 | 165 | 335 | 0.330 | -0.170 |
| GTV | 30 | 197 | 303 | 0.394 | -0.106 |
| GTV + smoothing | 30 | 202 | 298 | 0.404 | -0.096 |

**No search selects a single class**, but all six lean towards non-flood points, the Laplacian most (0.30). Within
the analyzed subset the classes are not mixed evenly: three of its four regions are mostly one class (section 4).

### 6.3 Speed

Wall time of each search at the chosen mu, S = 500, 100 trials, one thread, with 10 searches running at a time on
the Apple M4 Pro. `runtime.csv` has all 19 searches at S = 500.

| Search | Seconds | Minutes |
|---|---|---|
| OODSelect | 357 | 5.9 |
| Laplacian, mu 10 | 765 | 12.7 |
| GTV, mu 30 | 424 | 7.1 |
| The other 16 searches at S = 500 | 269 to 1,385 | 4.5 to 23.1 |
| Smoothing stage: all 55 searches, alone and smoothed, with the graph and every evaluation | 0.6 | 0.01 |
| Search stage, 55 searches | 3,656 | 60.9 |

## 7. Part F: the regions against random regions of the same size

Module `aotil/region_tests.py`; output `results/2026-11-17/region_tests/`. Each real region is compared with 1,000
random connected regions of the same number of points, grown by breadth-first search on the pool's
10-nearest-neighbor graph and matched exactly as a real region is. Generator seed 0: draw b of pool p uses
`numpy.random.default_rng([0, p, b])`, with p = 0 for Other Zone A and 1 for Zone AE. p = (1 + #{null >= observed}) /
1,001, one-sided. Holm's correction is across the four regions; the "All regions" row is not corrected.

**Sanity check: passed.** The real regions through the scoring function give the new Table 3 rows exactly: equal
value for value to `region_match.run` on the same inputs and to `match/table.csv` (5 rows, maximum difference 0),
with the same caliper (1.3019).

**eta (concept shift).**

| Region | Points | Observed | Random regions of other Zone A: median [95% range] | p | p (Holm) | Random regions of Zone AE: median [95% range] | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| Orange (east) | 231 | 0.605 | 0.270 [0.098, 0.492] | 0.008 | **0.032** | 0.335 [0.099, 0.531] | 0.007 | **0.028** |
| Palm Beach | 173 | 0.347 | 0.272 [0.103, 0.526] | 0.311 | 0.330 | 0.315 [0.082, 0.573] | 0.410 | 0.494 |
| Orange (west) | 49 | 0.435 | 0.253 [0.054, 0.646] | 0.165 | 0.330 | 0.294 [0.048, 0.694] | 0.247 | 0.494 |
| Dixie | 26 | 0.555 | 0.258 [0.040, 0.708] | 0.098 | 0.294 | 0.279 [0.010, 0.725] | 0.114 | 0.342 |
| All regions | 479 | 0.492 | 0.283 [0.153, 0.420] | **0.005** | not corrected | 0.317 [0.151, 0.464] | **0.012** | not corrected |

**Unmatched share (covariate shift).**

| Region | Points | Observed | Random regions of other Zone A: median [95% range] | p | p (Holm) | Random regions of Zone AE: median [95% range] | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| Orange (east) | 231 | 0.004 | 0.030 [0.000, 0.368] | 0.902 | 1.000 | 0.026 [0.000, 0.264] | 0.938 | 1.000 |
| Palm Beach | 173 | 0.006 | 0.029 [0.000, 0.336] | 0.847 | 1.000 | 0.035 [0.000, 0.301] | 0.883 | 1.000 |
| Orange (west) | 49 | 0.000 | 0.020 [0.000, 0.408] | 1.000 | 1.000 | 0.020 [0.000, 0.408] | 1.000 | 1.000 |
| Dixie | 26 | 0.038 | 0.000 [0.000, 0.423] | 0.463 | 1.000 | 0.000 [0.000, 0.308] | 0.446 | 1.000 |
| All regions | 479 | 0.006 | 0.050 [0.004, 0.221] | 0.967 | not corrected | 0.049 [0.004, 0.175] | 0.972 | not corrected |

What the three claims of Table 3 can now say:

| Claim in the paper | Result |
|---|---|
| "every region lies above the Zone AE baseline" in eta | Numerically true (0.35 to 0.61 against 0.31). **Significant for Orange (east) only** (Holm p = 0.028). Pooled: p = 0.012 |
| "the concept shift is concentrated in the regions" | Pooled eta is above random regions of the rest of Zone A (p = 0.005). Per region, again **Orange (east) only** (Holm p = 0.032) |
| "no region shows covariate shift" | No unmatched share is significant (every p >= 0.45). This is **no evidence of covariate shift**, not proof that there is none |

Why three regions are not significant although their eta is well above 0.31: a random connected region is also
spatially correlated, so its eta varies widely. For 26 points the middle 95% of random regions spans 0.01 to 0.73;
for 231 points it still spans 0.10 to 0.53. Small regions cannot reach significance at these values.

Details: no null value was undefined. The four random regions of one draw are drawn independently and may overlap.
The whole test took 6 s on 8 processes, not the hour the brief estimated, because one matching run takes
milliseconds. `tab_region_tests.tex` prints Holm p-values for the regions and uncorrected ones for "All regions".

## 8. Paths, and what surprised me

**New files** (all under `results/2026-11-17/` unless a path says otherwise):

| What | Path |
|---|---|
| Choice of mu | `mu_select/tradeoff.csv`, `mu_select/choice.json` |
| Tables 1 to 3 and the model table | `paper/tables/tab_shift.tex`, `tab_search.tex`, `tab_regions.tex`, `tab_models.tex` |
| Every number by paragraph; the old-vs-new list | `paper/numbers.md`, `paper/numbers_changed.md` |
| Trade-off figure (new) | `paper/figures/fig_tradeoff.pdf` and `.png` |
| Maps and budget figures (redrawn at the chosen mu) | `paper/figures/fig_maps.pdf`, `fig_budgets.pdf` (and `.png`) |
| Feature figure (same content as before) | `paper/figures/fig_feature_boxes.pdf` |
| Part D | `tests/trial_tests.csv`, `tests/trial_values.csv`, `tests/tab_trial_tests.tex`, `tests/summary.json` |
| Part E | `perf/label_shift.csv`, `perf/label_shift_per_tile.csv`, `perf/label_shift_strict_ties.csv`, `perf/tab_label_shift.tex`, `perf/subset_class_share.csv`, `perf/runtime.csv` |
| Part F | `region_tests/region_tests.csv`, `region_tests/null_draws.parquet`, `region_tests/tab_region_tests.tex`, `region_tests/summary.json` |
| Region export | `exports/GTV+smoothing_S500_mu30_c20_2026-11-17/` and `.zip` |
| Every trial's weights | `search/<unit>/theta_trials.npy` (100 x 17,346, float32) |
| Reproduction pre-check run | `results/2026-11-17-repro/` (can be deleted) |
| Logs and helper scripts | `logs/2026-11-17/` |

The trade-off figure's left axis label is "corr_val"; the paper does not define that symbol yet.

**Code** (branch `mu-tradeoff`): `aotil/mu_select.py`, `fig_tradeoff.py`, `trial_tests.py`, `perf.py`,
`region_tests.py` are new, each with a check script. `run_experiments.py` has `MU = {"laplacian": 10, "gtv": 30}`
and stops if it disagrees with `choice.json`. `make_paper.py` draws `fig_tradeoff.pdf` in place of `fig_mu.pdf`
and no longer writes the numbers of the dropped paragraph.

**Surprises:**

1. **The budget behavior of GTV at mu = 30** (section 3.6). The spatial term is `mu * R / (S k)`, and a weight that
   balances inversion and coherence at S = 500 is too strong at small and large budgets. This is the largest change
   to the paper's text after the regions themselves.
2. **The choice of GTV's mu rests on one search.** mu = 30 is an isolated peak between two weak neighbors, and the
   sweep has one seed. Among that search's 20 best trials the picture is consistent in purity (middle half from
   0.94 to 0.97 with smoothing) but the inversion is weaker than the reported trial's (median -0.69 against -0.80).
3. **The paper changed while the run was going, not by me.** `CS371_Cho_Li/acl_latex.tex` was saved at 18:02 and
   `CHANGES-2026-11-17f.md` at 17:54. The old sentences quoted in section 3 are from that 18:02 version.
4. **`make_paper.py`'s check against the paper is no longer a useful signal.** It reports 66 of 122 PASS. Many of
   the 56 FAILs are wording or layout the paper changed after 2026-11-12 (for example Table 1 now has one row per
   metric), not numbers. Section 3 is built from the two runs' `numbers.md`, which does not depend on the paper's
   wording. I left the phrase templates and the Table 1 template as they were.
5. **Scores of exactly 0.5 exist** (0.2% of all model-point scores), so "S > 0.5" and the paper's tie rule are not
   the same predictions (section 6.1). The effect is in the fourth decimal.
