#!/usr/bin/env python3
"""Significance tests for purity across the trials of the S = 500 searches (the paper's claim that GTV + smoothing is
the most coherent search). No new search: it reads the final weights of every trial that each search saved.

A search runs T = 100 trials (hyperparameter settings) and reports the one with the lowest validation correlation.
One reported subset per search gives one purity per search, so nothing can be tested. Here each search contributes
its K best trials by that same score (val_last, lowest first; the reported subset is the first of them):
  subset            the top-S mask of trial t's weights (subsets.top_mask on theta_t, as the pipeline takes it)
  + smoothing       subsets.smooth(theta_t, A, S) on the search's graph A
  recorded          purity (graph.purity) and corr_te (subsets.probit_r on the 58 test models) of both
which gives six groups of K values: OODSelect, the Laplacian and GTV, each alone and followed by smoothing.

Tests, one-sided with the alternative "GTV + smoothing has the higher purity":
  Mann-Whitney U (scipy.stats.mannwhitneyu, alternative="greater") against OODSelect, OODSelect + smoothing, the
      Laplacian and the Laplacian + smoothing: two independent groups of trials
  Wilcoxon signed-rank (scipy.stats.wilcoxon, alternative="greater") against GTV alone: the same K trials with and
      without smoothing, paired by trial
  Holm's correction over the five (shift.holm)
The paper's version uses K = 20; K = 10 and all completed trials are written as robustness checks. The trials of a
search are not independent draws (Optuna's sampler steers later trials towards earlier good ones), so the p-values
describe how separated the groups are, not a sampling guarantee.

Smoothing's gain (the paper's Ablation), over the same K = 20 trials of each search: the paired difference in
purity - corr_te between a trial's subset with and without smoothing, the trials where it is positive, and the
one-sided Wilcoxon signed-rank test that smoothing raises it (alternative "greater"), with Holm's correction over the
three searches.

  run(run_folder)   everything, written to <run>/tests/: trial_tests.csv (per K and group: n, median and quartiles of
                    purity and corr_te, the trials with corr_te < 0, the test, its statistic, raw and Holm p-values),
                    smoothing_tests.csv (per search: the K = 20 trials smoothing raises, the test), trial_values.csv
                    (one row per trial and group) and tab_trial_tests.tex (the paper's Table tab:trialtests, K = 20)
Command line: .venv/bin/python aotil/trial_tests.py --run results/2026-11-17
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph  # noqa: E402
import subsets  # noqa: E402
from search import unit_name  # noqa: E402
from shift import holm  # noqa: E402

TAG = "FL_band_AE_s0"
REPORTED_S, KNN = 500, 10
K_MAIN, K_ROBUST = 20, (10, None)          # None: every completed trial
SEARCHES = (("oodselect", "OODSelect"), ("laplacian", "Laplacian"), ("gtv", "GTV"))
GROUPS = [(name, sm) for _, name in SEARCHES for sm in (False, True)]
OURS = ("GTV", True)


def group_label(name: str, smoothing: bool) -> str:
    return f"{name} + smoothing" if smoothing else name


def ranked_trials(trials: pd.DataFrame) -> pd.DataFrame:
    """The completed trials, best first: by val_last (the score the search minimizes), ties to the earlier trial."""
    done = trials[(trials.state == "complete") & trials.val_last.notna()]
    return done.sort_values(["val_last", "trial"], kind="stable").reset_index(drop=True)


def trial_values(thetas: np.ndarray, order: np.ndarray, arrays: dict, A, S: int) -> pd.DataFrame:
    """Purity, corr_te, validation correlation and components of each listed trial's subset, alone and + smoothing."""
    Zt, Zv = arrays["Z"][arrays["test"]], arrays["Z"][arrays["val"]]
    at, av = arrays["acc"][arrays["test"]], arrays["acc"][arrays["val"]]
    rows = []
    for rank, t in enumerate(order):
        theta = thetas[int(t)]
        if not np.isfinite(theta).all():
            raise ValueError(f"trial {t} has no stored weights (a failed trial)")
        for sm in (False, True):
            mask = subsets.smooth(theta, A, S)[0] if sm else subsets.top_mask(theta, S)
            coh = graph.coherence(mask, A)
            rows.append(dict(rank=rank, trial=int(t), smoothing=sm, purity=coh["purity"],
                             r_te=subsets.probit_r(Zt, at, mask), r_val=subsets.probit_r(Zv, av, mask),
                             components=coh["components"], comp_points=coh["comp_points"]))
    return pd.DataFrame(rows)


def tests(values: pd.DataFrame, k: int | None) -> pd.DataFrame:
    """The table of one K: a row per group with its summary, and for the five comparison groups the test of
    "GTV + smoothing has the higher purity" with raw and Holm p-values. values: search, smoothing, rank, trial,
    purity, r_te (trial_values with a search column)."""
    v = values if k is None else values[values["rank"] < k]
    ours = v[(v.search == OURS[0]) & (v.smoothing == OURS[1])].sort_values("trial")
    rows, p_raw = [], {}
    for name, sm in GROUPS:
        g = v[(v.search == name) & (v.smoothing == sm)].sort_values("trial")
        q = lambda col, p: float(np.percentile(g[col], p))            # noqa: E731
        row = dict(k="all" if k is None else k, group=group_label(name, sm), search=name, smoothing=sm, n=len(g),
                   purity_median=q("purity", 50), purity_q1=q("purity", 25), purity_q3=q("purity", 75),
                   r_te_median=q("r_te", 50), r_te_q1=q("r_te", 25), r_te_q3=q("r_te", 75),
                   n_r_te_negative=int((g.r_te < 0).sum()), test="", statistic=np.nan, p_raw=np.nan, p_holm=np.nan)
        if (name, sm) == OURS:
            row["test"] = "reference"
        elif name == OURS[0]:                       # the same trials without smoothing: paired
            if not np.array_equal(g.trial.to_numpy(), ours.trial.to_numpy()):
                raise ValueError("GTV and GTV + smoothing do not hold the same trials")
            d = ours.purity.to_numpy() - g.purity.to_numpy()
            if np.all(d == 0):
                stat, p = 0.0, 1.0
            else:
                res = wilcoxon(ours.purity.to_numpy(), g.purity.to_numpy(), alternative="greater")
                stat, p = float(res.statistic), float(res.pvalue)
            row.update(test="Wilcoxon signed-rank (paired by trial)", statistic=stat, p_raw=p)
        else:
            res = mannwhitneyu(ours.purity.to_numpy(), g.purity.to_numpy(), alternative="greater")
            row.update(test="Mann-Whitney U", statistic=float(res.statistic), p_raw=float(res.pvalue))
        if np.isfinite(row["p_raw"]):
            p_raw[row["group"]] = row["p_raw"]
        rows.append(row)
    adjusted = holm(p_raw)
    for row in rows:
        if row["group"] in adjusted:
            row["p_holm"] = adjusted[row["group"]]
    return pd.DataFrame(rows)


def smoothing_tests(values: pd.DataFrame, k: int) -> pd.DataFrame:
    """Per search, smoothing's paired gain in purity - corr_te over its k best trials: the trials it raises, the
    median gain, and the one-sided Wilcoxon signed-rank p (alternative "greater"), raw and Holm-adjusted over the
    searches."""
    rows = []
    for _, name in SEARCHES:
        v = values[(values.search == name) & (values["rank"] < k)]
        a = v[~v.smoothing.astype(bool)].set_index("rank").sort_index()
        b = v[v.smoothing.astype(bool)].set_index("rank").sort_index()
        if not np.array_equal(a.trial.to_numpy(), b.trial.to_numpy()):
            raise ValueError(f"{name}: the trials with and without smoothing differ")
        d = ((b.purity - b.r_te) - (a.purity - a.r_te)).to_numpy()
        if np.all(d == 0):
            stat, p = 0.0, 1.0
        else:
            res = wilcoxon(d, alternative="greater")
            stat, p = float(res.statistic), float(res.pvalue)
        rows.append(dict(k=k, search=name, n=len(d), n_raised=int((d > 0).sum()), median_gain=float(np.median(d)),
                         test="Wilcoxon signed-rank (paired by trial)", statistic=stat, p_raw=p))
    t = pd.DataFrame(rows)
    adjusted = holm(dict(zip(t.search, t.p_raw)))
    t["p_holm"] = t.search.map(adjusted)
    return t


def fmt_p(p: float) -> str:
    """Three decimals with a leading zero; below 0.001 as $<$0.001."""
    return "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.0005 else f"{p:.3f}")


def fmt_signed(x: float) -> str:
    return ("$-$" if x < 0 else "") + f"{abs(x):.2f}"


def latex(table: pd.DataFrame) -> str:
    """The paper's Table tab:trialtests for one K: purity and corr_te as median [first quartile, third quartile] and
    the Holm-adjusted p of the test that GTV + smoothing has the higher purity (-- on its own row)."""
    lines = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
             r"\textbf{Points} & \textbf{Purity} & $\boldsymbol{\text{corr}_\text{te}}$ & $\boldsymbol{p}$ \\",
             r"\midrule"]
    for _, r in table.iterrows():
        label = r"\quad + smoothing" if r.smoothing else r.search
        lines.append(f"{label} & {r.purity_median:.2f} [{r.purity_q1:.2f}, {r.purity_q3:.2f}] & "
                     f"{fmt_signed(r.r_te_median)} [{fmt_signed(r.r_te_q1)}, {fmt_signed(r.r_te_q3)}] & "
                     f"{fmt_p(r.p_holm)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def run(run_dir: Path, out_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "tests"
    man = json.loads((run_dir / "manifest.json").read_text())
    mu = man["settings"]["mu"]
    if not isinstance(mu, dict):
        mu = dict(laplacian=mu, gtv=mu)
    z = dict(np.load(run_dir / "zoo" / f"{TAG}.npz", allow_pickle=True))
    arrays = subsets.cell_arrays(z)
    A = graph.build_adjacency(arrays["lon"], arrays["lat"], k=KNN)
    stored = pd.read_csv(run_dir / "smooth" / "subsets.csv")
    values, notes = [], []
    for method, name in SEARCHES:
        unit = unit_name(method, 0 if method == "oodselect" else mu[method], REPORTED_S)
        udir = run_dir / "search" / unit
        if not (udir / "theta_trials.npy").exists():
            raise SystemExit(f"{udir}/theta_trials.npy is missing: rerun the search with the current search.py "
                             f"(`run_experiments.py --stage search --only {unit} --force --out {run_dir}`)")
        thetas = np.load(udir / "theta_trials.npy")
        ranked = ranked_trials(pd.read_csv(udir / "trials.csv"))
        res = json.loads((udir / "result.json").read_text())
        if int(ranked.trial.iloc[0]) != int(res["best_trial"]):
            raise SystemExit(f"{unit}: the best trial by val_last is {int(ranked.trial.iloc[0])}, the search reported "
                             f"{res['best_trial']}")
        v = trial_values(thetas, ranked.trial.to_numpy(), arrays, A, REPORTED_S)
        v.insert(0, "search", name)
        v.insert(1, "unit", unit)
        v = v.merge(ranked[["trial", "val_last"]], on="trial")
        # The first trial is the reported subset: it must reproduce the run's own table (its row of Table tab:search).
        for sm in (False, True):
            mine = v[(v["rank"] == 0) & (v.smoothing == sm)].iloc[0]
            theirs = stored[(stored.unit == unit) & (stored.smoothing.astype(bool) == sm)].iloc[0]
            gap = max(abs(mine.purity - theirs.purity), abs(mine.r_te - theirs.r_te))
            if gap > 1e-12:
                raise SystemExit(f"{unit}{' + smoothing' if sm else ''}: the best trial's purity / corr_te differ from "
                                 f"smooth/subsets.csv by {gap:.2e}")
        notes.append(f"{unit}: {len(ranked)} completed trials of {len(thetas)}; best trial {res['best_trial']} "
                     f"reproduces smooth/subsets.csv")
        values.append(v)
    values = pd.concat(values, ignore_index=True)
    tables = [tests(values, k) for k in (K_MAIN, *K_ROBUST)]
    table = pd.concat(tables, ignore_index=True)
    main = tables[0]
    smooth = smoothing_tests(values, K_MAIN)
    ours = values[(values.search == OURS[0]) & values.smoothing & (values["rank"] < K_MAIN)]
    summary = dict(k=K_MAIN, gtv_smoothing_r_te_negative=int((ours.r_te < 0).sum()), n=len(ours),
                   mu=mu, notes=notes)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "trial_tests.csv", index=False)
    smooth.to_csv(out_dir / "smoothing_tests.csv", index=False)
    values.to_csv(out_dir / "trial_values.csv", index=False)
    (out_dir / "tab_trial_tests.tex").write_text(latex(main) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return dict(table=table, smoothing=smooth, values=values, summary=summary, out=out_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="run folder of run_experiments.py")
    ap.add_argument("--out", type=Path, help="output folder (default <run>/tests)")
    a = ap.parse_args(argv)
    out = run(a.run, a.out)
    for n in out["summary"]["notes"]:
        print(n)
    show = out["table"][["k", "group", "n", "purity_median", "purity_q1", "purity_q3", "r_te_median", "r_te_q1",
                         "r_te_q3", "n_r_te_negative", "p_raw", "p_holm"]]
    with pd.option_context("display.width", 220, "display.float_format", lambda x: f"{x:.4f}"):
        print(show.to_string(index=False))
    s = out["summary"]
    print(f"GTV + smoothing: {s['gtv_smoothing_r_te_negative']} of its {s['n']} best trials have corr_te < 0")
    with pd.option_context("display.width", 220):
        print(out["smoothing"].drop(columns="test").to_string(index=False))
    print(f"wrote {out['out']}/trial_tests.csv, smoothing_tests.csv, trial_values.csv, tab_trial_tests.tex and "
          f"summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
