Read docs/TASK-MU-TRADEOFF-2026-11-17.md in full before changing anything, then carry it out (Parts A to F).

Context: I'm replacing our fixed mu = 3 with a mu chosen from the inversion–coherence trade-off, measured on the
validation models only (never r_te). I accept that every downstream result changes. Use rule R1 for Part A.

The brief has six parts:
A. Choose mu from the saved validation results.
B. Small code changes: save every trial's weights; one mu per loss.
C. Full rerun into results/2026-11-17/, plus the new trade-off figure, maps, budget figure and region exports.
D. Purity significance tests.
E. Performance breakdowns: recall and specificity shift, class share of each subset, runtimes.
F. Region significance tests against random same-size regions. Run F after C, on the new regions.

Key constraints (all in the brief):
- Do not edit anything in CS371_Cho_Li/. Write all new tables, figures and numbers under results/2026-11-17/.
- No method changes beyond the brief: same data, tile split, model zoo, model split, seeds, trials, S, k, c,
  budget grid and mu grid.
- Branch first: git switch -c mu-tradeoff, commit the current tree as "snapshot before mu trade-off", commit in
  logical steps, never push.
- Run long jobs under caffeinate -i, logging to logs/2026-11-17/.
- Run the reproduction check before the full rerun. Every search that exists in results/2026-11-12 at the same
  (method, mu, S) must match it to 1e-6.

Stop and report to me instead of continuing if:
- your Part A picks differ from the brief's expected values,
- the chosen GTV + smoothing search has fewer than 3 components or validation r_val > -0.5,
- the reproduction check fails,
- the Part F sanity check fails (the real regions must reproduce the new Table 3 rows exactly),
- or anything else looks wrong.

When done, write docs/RUN-MU-TRADEOFF-2026-11-17.md exactly as section 6 of the brief describes. It must list
every paper number that changed (old vs. new), the purity tests, the Part E breakdowns, and the Part F region tests.
