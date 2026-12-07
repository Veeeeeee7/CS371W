#!/usr/bin/env python3
"""Every table and number of the paper, from one run folder of run_experiments.py and the after-run modules
(aotil/perf.py, trial_tests.py, region_tests.py): no torch, no new computation beyond counts and arithmetic on the
stored results. make_paper.py calls it.

  load(run)        the stage outputs of a run folder (a missing one reads as None)
  tables(R)        Tables tab:shift, tab:search, tab:regions, tab:perf, tab:models, tab:trialtests and
                   tab:regiontests: the paper's tabular blocks, exactly in its format (leading zeros, $-$ signs,
                   \\quad + smoothing rows, # Comps cells like 7 (383)), and the same rows as plain text for the
                   terminal
  numbers(R)       every number the paper states, by paragraph in the paper's order, as the paper prints it, each with
                   the phrase the paper should contain (checked by paper_check); a statement without a number is
                   checked the same way, and its phrase is marked when it does not hold on the run
  run_mu(R)        the mu of each search's main results, read from the run's manifest (one mu per loss)
  mu_sweep(R)      the mu sweep table at S = 500 (loss x mu, alone and + smoothing), the data of the trade-off figure
  mu_choice(R)     the rule that chose mu, applied to this run's own mu sweep (mu_select.choose)
  checks(R)        self-checks of the run (PASS / FAIL)
  paper_check(...) the generated tables and phrases against CS371_Cho_Li/acl_latex.tex
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mu_select  # noqa: E402

REPORTED_S, C_MIN = 500, 20
SEARCHES = ("OODSelect", "Laplacian", "GTV")
SEARCH_ROWS = [("OODSelect", "OODSelect", False), (r"\quad + smoothing", "OODSelect", True),
               ("Laplacian", "Laplacian", False), (r"\quad + smoothing", "Laplacian", True),
               ("GTV", "GTV", False), (r"\quad + smoothing", "GTV", True)]
PAPER_SETTINGS = dict(trials=100, max_steps=50_000, patience=500, knn=10, c=20, mu=dict(laplacian=10, gtv=30),
                      mu_rule="R1", search_seed=0, reported_S=500, budget_penalty="squared")
# Appendix Table tab:models: each family's grid as the paper words it (zoo.GRIDS), in the paper's row order.
MODEL_ROWS = [
    ("dt", "Decision tree", r"maximum depth $\in\{1,2,3,4,5,6,8,10,12,\text{none}\}$ $\times$ minimum leaf size "
                            r"$\in\{1,20,200,2000\}$"),
    ("rf", "Random forest", r"trees $\in\{10,30,100\}$ $\times$ maximum depth $\in\{1,2,3,5,8,\text{none}\}$ "
                            r"$\times$ features per split $\in\{1,5,28\}$"),
    ("et", "Extra trees", r"trees $\in\{10,30,100\}$ $\times$ maximum depth $\in\{1,2,3,5,8,\text{none}\}$ "
                          r"$\times$ features per split $\in\{1,5,28\}$"),
    ("hgb", "Histogram gradient boosting", r"learning rate $\in\{0.01,0.03,0.1,0.5\}$ $\times$ iterations "
                                           r"$\in\{3,10,50,300\}$ $\times$ maximum depth $\in\{1,3,\text{none}\}$, "
                                           r"without early stopping"),
    ("xgb", "XGBoost", r"learning rate $\in\{0.01,0.03,0.1,0.5\}$ $\times$ trees $\in\{3,10,50,300\}$ $\times$ "
                       r"maximum depth $\in\{1,3,8\}$, histogram tree method"),
    ("lr", "Logistic regression", r"inverse regularization strength $C\in\{0.001,0.01,0.1,1,100\}$ $\times$ "
                                  r"maximum iterations $\in\{1,2,3,5,100\}$ $\times$ class weights "
                                  r"$\in\{\text{none},\text{balanced}\}$"),
    ("mlp", "Multilayer perceptron", r"hidden layers $\in\{(2),(8),(16),(32),(64,32)\}$ $\times$ maximum epochs "
                                     r"$\in\{3,20,200\}$ $\times$ learning rate $\in\{10^{-4},10^{-3},10^{-2}\}$"),
    ("nb", "Gaussian naive Bayes", r"variance smoothing $\in\{10^{-9},10^{-5},10^{-4},10^{-3},0.003,0.01,0.03,"
                                   r"\allowbreak 0.1,0.2,0.3,0.5,1,2,3,10\}$ $\times$ class priors "
                                   r"$\in\{\text{fitted},\text{equal}\}$"),
]
NLCD_NAMES = {11: "open water", 21: "developed open space", 22: "low-intensity developed",
              23: "medium-intensity developed", 24: "high-intensity developed", 31: "barren land",
              41: "deciduous forest", 42: "evergreen forest", 43: "mixed forest", 52: "shrub and scrub",
              71: "grassland", 81: "pasture and hay", 82: "crops", 90: "woody wetland", 95: "herbaceous wetland"}
SETS = ("Train", "ID test", "OOD")
FEATURE_NAMES = dict(landcover="land cover", soil_floodfreq="soil flood frequency", soil_fluvclass="fluvial class",
                     slope="slope", elev_sd_r300="terrain variability", hand="height above the nearest drainage",
                     wetindexcat="topographic wetness", log10_dist_river="distance to the nearest river",
                     log10_dist_coast="distance to the coast")
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                10: "ten", 11: "eleven", 12: "twelve"}


# ------------------------------------------------------------------ formats
def sgn(x, nd=2, tex=True):
    """'$-$0.97' / '$+$0.84' (signed cells; leading zero kept)."""
    m, p = ("$-$", "$+$") if tex else ("-", "+")
    return (m if x < 0 else p) + f"{abs(x):.{nd}f}"


def gap(x, nd=3, tex=True):
    """'$-$0.034' / '0.017' (minus sign only), as the shift table prints Delta."""
    return (("$-$" if tex else "-") if x < 0 else "") + f"{abs(x):.{nd}f}"


def share(x, nd=2):
    return f"{x:.{nd}f}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}\\%"


def word(n: int) -> str:
    return NUMBER_WORDS.get(int(n), str(int(n)))


def thousands(n: int) -> str:
    return f"{int(n):,}"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def series(words: list[str]) -> str:
    """a; a and b; a, b, and c."""
    return " and ".join(words) if len(words) <= 2 else ", ".join(words[:-1]) + ", and " + words[-1]


def p_text(p: float) -> str:
    """A p-value as the prose writes it: $p<0.001$, else $p=0.012$."""
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def pow10(x: float) -> str:
    """1e-06 -> 10^{-6}, 100 -> 10^{2}, 1 -> 1, as the appendix writes the search ranges."""
    if x == 1:
        return "1"
    e = round(math.log10(x))
    return f"10^{{{e}}}" if np.isclose(10.0 ** e, x) else f"{x:g}"


def minor(version: str) -> str:
    """3.12.2 -> 3.12."""
    return ".".join(str(version).split(".")[:2])


# ------------------------------------------------------------------ loading
def load(run: Path) -> dict:
    """Every stage output of a run folder; a missing one is None."""
    run = Path(run)

    def js(p):
        p = run / p
        return json.loads(p.read_text()) if p.exists() else None

    def csv(p):
        p = run / p
        return pd.read_csv(p) if p.exists() else None

    def pq(p):
        p = run / p
        return pd.read_parquet(p) if p.exists() else None
    R = dict(run=run, manifest=js("manifest.json"), zoo=js("zoo/zoo.json"), models=csv("zoo/FL_band_AE_s0_models.csv"),
             data=js("data/data.json"), figure1=pq("data/figure1.parquet"),
             variogram_summary=js("data/variogram/summary.json"), shift=js("shift/summary.json"),
             per_tile=csv("shift/per_tile.csv"), subsets=csv("smooth/subsets.csv"),
             components=csv("regions/components.csv"), region_points=pq("regions/points.parquet"),
             match=csv("match/table.csv"), match_summary=js("match/summary.json"),
             perf_strength=csv("perf/by_model_strength.csv"), runtime=csv("perf/runtime.csv"),
             trial_tests=csv("tests/trial_tests.csv"), trial_summary=js("tests/summary.json"),
             smoothing_tests=csv("tests/smoothing_tests.csv"), region_tests=csv("region_tests/region_tests.csv"),
             region_tests_summary=js("region_tests/summary.json"))
    if R["subsets"] is not None:
        R["subsets"]["smoothing"] = R["subsets"].smoothing.astype(bool)
    return R


def missing_stages(R: dict) -> list[str]:
    need = dict(zoo="zoo", data="data", shift="shift", subsets="smooth", components="regions", match="match")
    return [stage for key, stage in need.items() if R.get(key) is None]


def run_mu(R) -> dict:
    """The mu of each search's main results, from the run's manifest (settings.mu: one value per loss; one number
    for both losses in the runs before 2026-11-17). OODSelect is mu = 0."""
    mu = ((R.get("manifest") or {}).get("settings") or {}).get("mu")
    if mu is None:
        raise ValueError("the run's manifest.json records no mu (settings.mu)")
    if not isinstance(mu, dict):
        mu = dict(laplacian=mu, gtv=mu)
    return {"OODSelect": 0.0, "Laplacian": float(mu["laplacian"]), "GTV": float(mu["gtv"])}


def pick(R, search, S=REPORTED_S, smoothing=False, mu=None):
    """One subset row: the search at S (at the run's chosen mu of its loss unless mu is given)."""
    t = R["subsets"]
    if t is None:
        return None
    if mu is None:
        mu = run_mu(R)[search]
    g = t[(t.search == search) & (t.S == S) & (t.smoothing == smoothing) & np.isclose(t.mu, mu)]
    return None if g.empty else g.iloc[0]


def n_ood(R) -> int | None:
    """m, the number of Zone A test points (from the zoo, else from the data stage)."""
    if R.get("zoo"):
        return int(R["zoo"]["n_ood"])
    if R.get("data"):
        return int(R["data"]["sets"]["OOD"]["n"])
    return None


def budget_grid(R) -> pd.DataFrame | None:
    t = R["subsets"]
    if t is None:
        return None
    return t[t.group == "budget grid"]


# ------------------------------------------------------------------ tables
def table_shift(R):
    """Table tab:shift: per metric, the pooled Delta, then per tile the ID value, the OOD value and Delta with its
    95% t-interval over the test tiles (mean over all models)."""
    s = R["shift"]["metrics"]
    names = dict(acc="Accuracy", auc="AUROC", f1="F1")
    tex_rows, txt_rows = [], []
    for m in ("acc", "auc", "f1"):
        r = s[m]
        tex_rows.append(f"{names[m]} & {gap(r['pooled_delta'])} & {share(r['tile_id'], 3)} & {share(r['tile_ood'], 3)} & "
                        f"{gap(r['tile_delta'])} [{gap(r['ci_delta'][0])}, {gap(r['ci_delta'][1])}] \\\\")
        txt_rows.append([names[m], gap(r["pooled_delta"], 3, False), share(r["tile_id"], 3), share(r["tile_ood"], 3),
                         f"{gap(r['tile_delta'], 3, False)} [{gap(r['ci_delta'][0], 3, False)}, "
                         f"{gap(r['ci_delta'][1], 3, False)}]"])
    tex = "\n".join([r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
                     r" & \textbf{Pooled} & \multicolumn{3}{c}{\textbf{Per tile}} \\",
                     r"\cmidrule(lr){2-2}\cmidrule(l){3-5}",
                     r"\textbf{Metric} & $\boldsymbol{\Delta}$ & \textbf{ID} & \textbf{OOD} & $\boldsymbol{\Delta}$ "
                     r"\textbf{[95\% CI]} \\", r"\midrule", *tex_rows, r"\bottomrule", r"\end{tabular}"])
    return dict(name="tab_shift", label="tab:shift",
                title=f"Table tab:shift: shift from Zone AE (ID) to Zone A (OOD), mean over all "
                      f"{R['shift']['n_models']} models; per tile: mean over {s['acc']['n_tiles']} test tiles "
                      f"({s['auc']['n_tiles']} for AUROC), Delta with its 95% t-interval",
                head=["Metric", "Pooled Delta", "ID (tile)", "OOD (tile)", "Delta [95% CI] (tile)"], rows=txt_rows,
                tex=tex)


def table_search(R):
    r_all, (lo_all, hi_all) = R["shift"]["corr_te_all"], R["shift"]["corr_te_all_ci"]
    tex_rows = [f"All Zone A & {sgn(r_all)} [{sgn(lo_all)}, {sgn(hi_all)}] & -- & -- \\\\"]
    txt_rows = [["All Zone A", f"{sgn(r_all, 2, False)} [{sgn(lo_all, 2, False)}, {sgn(hi_all, 2, False)}]", "--", "--"]]
    for label, search, sm in SEARCH_ROWS:
        x = pick(R, search, REPORTED_S, sm)
        if x is None:
            tex_rows.append(f"{label} & \\textbf{{XX}} & \\textbf{{XX}} & \\textbf{{XX}} \\\\")
            txt_rows.append([label.replace(r"\quad ", "  "), "missing", "missing", "missing"])
            continue
        tex_rows.append(f"{label} & {sgn(x.r_te)} [{sgn(x.ci_lo)}, {sgn(x.ci_hi)}] & {int(x.components)} "
                        f"({int(x.comp_points)}) & {share(x.purity)} \\\\")
        txt_rows.append([label.replace(r"\quad ", "  "),
                         f"{sgn(x.r_te, 2, False)} [{sgn(x.ci_lo, 2, False)}, {sgn(x.ci_hi, 2, False)}]",
                         f"{int(x.components)} ({int(x.comp_points)})", share(x.purity)])
    head = r"\textbf{Points} & $\boldsymbol{\text{corr}_\text{te}}$ \textbf{[95\% CI]} & \textbf{\# Comps} & \textbf{Purity} \\"
    tex = "\n".join([r"\begin{tabular}{@{}lccc@{}}", r"\toprule", head, r"\midrule", *tex_rows,
                     r"\bottomrule", r"\end{tabular}"])
    return dict(name="tab_search", label="tab:search",
                title=f"Table tab:search: subset search at S = {REPORTED_S} (Laplacian mu = "
                      f"{run_mu(R)['Laplacian']:g}, GTV mu = {run_mu(R)['GTV']:g}); corr_te on the "
                      f"{R['shift']['n_test_models']} test models; # Comps = components of >= {C_MIN} points (points "
                      f"they hold)", head=["Points", "corr_te [95% CI]", "# Comps", "Purity"], rows=txt_rows, tex=tex)


def region_rows(R) -> pd.DataFrame:
    m = R["match"].copy()
    reg = m[m.kind == "region"].copy()
    reg["n_sort"] = -reg.n
    return reg.sort_values(["n_sort", "name"]).drop(columns="n_sort")


def table_regions(R):
    m = R["match"]
    tex_rows, txt_rows = [], []

    def line(name, n, un, eta):
        tex_rows.append(f"{name} & {n:,} & {share(un)} & {share(eta)} \\\\")
        txt_rows.append([name, f"{n:,}", share(un), share(eta)])
    for _, x in region_rows(R).iterrows():
        line(x["name"], int(x.n), x.unmatched, x.eta)
    tex_rows.append(r"\midrule")
    txt_rows.append(None)
    for kind, label in (("pooled", "All regions"), ("other", "Other Zone A"), ("baseline", "Zone AE baseline")):
        x = m[m.kind == kind].iloc[0]
        line(label, int(x.n), x.unmatched, x.eta)
    tex = "\n".join([r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
                     r"\textbf{Region} & \textbf{\# Points} & \textbf{Unmatched} & $\boldsymbol{\eta}$ \\",
                     r"\midrule", *tex_rows, r"\bottomrule", r"\end{tabular}"])
    s = R["match_summary"]
    return dict(name="tab_regions", label="tab:regions",
                title=f"Table tab:regions: matched inputs of the regions of GTV + smoothing at S = {REPORTED_S}, "
                      f"mu = {run_mu(R)['GTV']:g} (caliper eps = {s['eps']:.2f} on q = {s['q']} features, at most {s['max_matches']} matches)",
                head=["Region", "# Points", "Unmatched", "eta"], rows=txt_rows, tex=tex)


QUARTER_LABELS = {"Weakest 25%": "Weakest", "Second 25%": "Second", "Third 25%": "Third", "Strongest 25%": "Strongest",
                  "All models": "All models"}


def table_perf(R):
    """Table tab:perf from perf/by_model_strength.csv (aotil/perf.py): the per-tile Delta of each quarter."""
    t = R["perf_strength"]
    d = t.pivot(index="group", columns="metric", values="delta")
    tex_rows, txt_rows = [], []
    for group, label in QUARTER_LABELS.items():
        if group == "All models":
            tex_rows.append(r"\midrule")
            txt_rows.append(None)
        cells = [d.loc[group, m] for m in ("acc", "auc", "f1")]
        tex_rows.append(f"{label} & " + " & ".join(gap(x, 3) for x in cells) + r" \\")
        txt_rows.append([label, *(gap(x, 3, False) for x in cells)])
    head = (r"\textbf{Quartile} & \textbf{Accuracy} $\boldsymbol{\Delta}$ & \textbf{AUROC} $\boldsymbol{\Delta}$ & "
            r"\textbf{F1} $\boldsymbol{\Delta}$ \\")
    tex = "\n".join([r"\begin{tabular}{@{}lccc@{}}", r"\toprule", head, r"\midrule", *tex_rows, r"\bottomrule",
                     r"\end{tabular}"])
    n = t[t.group == "All models"].n_models.iloc[0]
    return dict(name="tab_perf", label="tab:perf",
                title=f"Table tab:perf: per-tile Delta (ID - OOD) of each quarter of the {n} models by pooled ID "
                      f"accuracy (positive: worse on Zone A)", head=["Quartile", "Accuracy Delta", "AUROC Delta", "F1 Delta"],
                rows=txt_rows, tex=tex)


def table_models(R):
    fam = R["zoo"]["families"]
    tex_rows, txt_rows = [], []
    for code, name, grid in MODEL_ROWS:
        f = fam.get(code, dict(settings=0, models=0))
        tex_rows.append(f"{name} & {grid} & {f['settings']} & {f['models']} \\\\")
        txt_rows.append([name, str(f["settings"]), str(f["models"])])
    tex_rows += [r"\midrule", f"Total & & {R['zoo']['settings']} & {R['zoo']['kept']} \\\\"]
    txt_rows += [None, ["Total", str(R["zoo"]["settings"]), str(R["zoo"]["kept"])]]
    tex = "\n".join([r"\begin{tabular}{@{}lp{0.56\textwidth}rr@{}}", r"\toprule",
                     r"\textbf{Family} & \textbf{Grid} & \textbf{Settings} & \textbf{Models} \\", r"\midrule",
                     *tex_rows, r"\bottomrule", r"\end{tabular}"])
    return dict(name="tab_models", label="tab:models",
                title="Appendix Table tab:models: grid settings and models kept per family",
                head=["Family", "Settings", "Models"], rows=txt_rows, tex=tex)


def tables(R) -> list[dict]:
    out = []
    if R["shift"] is not None:
        out.append(table_shift(R))
        if R["subsets"] is not None:
            out.append(table_search(R))
    if R["match"] is not None and R["match_summary"] is not None:
        out.append(table_regions(R))
    if R.get("perf_strength") is not None:
        out.append(table_perf(R))
    if R["zoo"] is not None:
        out.append(table_models(R))
    if R.get("trial_tests") is not None and R.get("trial_summary"):
        out.append(table_trialtests(R))
    if R.get("region_tests") is not None and R.get("region_tests_summary"):
        out.append(table_regiontests(R))
    return out


def render(table: dict) -> str:
    """A table as aligned plain text with its title."""
    rows = [r for r in table["rows"] if r is not None]
    widths = [max(len(str(c)) for c in col) for col in zip(table["head"], *rows)]
    sep = "  ".join("-" * w for w in widths)

    def fmt(r):
        return "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    lines = [table["title"], sep, fmt(table["head"]), sep]
    for r in table["rows"]:
        lines.append(sep if r is None else fmt(r))
    lines.append(sep)
    return "\n".join(lines)


# ------------------------------------------------------------------ the mu sweep
def table_trialtests(R):
    """Table tab:trialtests from tests/trial_tests.csv (aotil/trial_tests.py, in its layout): the K best trials of
    each search, purity and corr_te as median [interquartile range], the Holm p of the purity tests."""
    import trial_tests
    k = int(R["trial_summary"]["k"])
    t = R["trial_tests"]
    t = t[t.k.astype(str) == str(k)].assign(smoothing=lambda x: x.smoothing.astype(bool))
    rows = [[f"{x.search}{' + smoothing' if x.smoothing else ''}",
             f"{x.purity_median:.2f} [{x.purity_q1:.2f}, {x.purity_q3:.2f}]",
             f"{x.r_te_median:+.2f} [{x.r_te_q1:+.2f}, {x.r_te_q3:+.2f}]",
             "--" if pd.isna(x.p_holm) else f"{x.p_holm:.1e}"] for x in t.itertuples()]
    return dict(name="tab_trialtests", label="tab:trialtests",
                title=f"Table tab:trialtests: the {k} best trials of each search at S = {REPORTED_S}, median "
                      f"[interquartile range]; p: GTV + smoothing has the higher purity (Holm)",
                head=["Points", "Purity", "corr_te", "p (Holm)"], rows=rows, tex=trial_tests.latex(t))


def table_regiontests(R):
    """Table tab:regiontests from region_tests/region_tests.csv (aotil/region_tests.py, in its layout)."""
    import region_tests
    t = R["region_tests"]
    rows = []
    for metric in region_tests.METRICS:
        g = t[t.metric == metric]
        a, e = (g[g.pool == pool].reset_index(drop=True) for pool in region_tests.POOLS)
        rows.append(None)
        for (_, x), (_, y) in zip(a.iterrows(), e.iterrows()):
            px, py = (x.p_raw, y.p_raw) if x.kind == "pooled" else (x.p_holm, y.p_holm)
            rows.append([f"{metric}: {x.region}", f"{x.observed:.2f}",
                         f"{x.null_median:.2f} [{x.null_lo:.2f}, {x.null_hi:.2f}]", f"{px:.3f}",
                         f"{y.null_median:.2f} [{y.null_lo:.2f}, {y.null_hi:.2f}]", f"{py:.3f}"])
    return dict(name="tab_regiontests", label="tab:regiontests",
                title=f"Table tab:regiontests: each region against {int(R['region_tests_summary']['draws']):,} random "
                      f"regions of the same size (p: Holm across the regions; none for All regions)",
                head=["Region", "Observed", f"{region_tests.POOLS[0]}: median [95%]", "p",
                      f"{region_tests.POOLS[1]}: median [95%]", "p"], rows=rows[1:], tex=region_tests.latex(t))


def mu_sweep(R) -> dict | None:
    """The mu sweep at S = 500: one row per (loss, mu, smoothing) and the OODSelect reference rows. The rows with
    smoothing are what the figure fig_tradeoff draws (as purity - r_val against mu)."""
    t = R["subsets"]
    if t is None:
        return None
    sw = t[(t.S == REPORTED_S) & t.search.isin(["Laplacian", "GTV"])].sort_values(["search", "smoothing", "mu"])
    if sw.empty:
        return None
    ref = t[(t.search == "OODSelect") & (t.S == REPORTED_S)].set_index("smoothing")
    plain = sw[~sw.smoothing]
    return dict(table=sw, reference=ref, mus=sorted(plain.mu.unique()),
                complete=all(len(sw[(sw.search == s) & (sw.smoothing == sm)]) == 9
                             for s in ("Laplacian", "GTV") for sm in (False, True)))


def mu_choice(R) -> dict | None:
    """The rule that chose mu (settings.mu_rule of the manifest), applied to this run's own mu sweep: the mu it
    picks per loss, every mu's score, and whether the picks are the run's mu. None while the sweep is incomplete
    or the manifest names no rule (the runs before 2026-11-17)."""
    sw = mu_sweep(R)
    rule = ((R.get("manifest") or {}).get("settings") or {}).get("mu_rule")
    if not sw or not sw["complete"] or rule is None or pick(R, "OODSelect") is None:
        return None
    out = mu_select.choose(R["subsets"], rule)
    used = run_mu(R)
    out["run_mu"] = dict(laplacian=used["Laplacian"], gtv=used["GTV"])
    out["reproduces"] = out["mu"] == out["run_mu"]
    return out


# ------------------------------------------------------------------ numbers
def numbers(R) -> list[tuple[str, list[dict]]]:
    """(paragraph, items) in the paper's order; item = dict(label, value, phrase): value as the paper prints it,
    phrase the text the paper should contain with this value (None: nothing to check). A statement the paper makes
    without a number (a claim) has the phrase only when it holds on this run; when it does not, the phrase is marked
    "[does not hold on this run]", so that the paper check fails."""
    secs = []

    def item(label, value, phrase=None, raw=None):
        return dict(label=label, value=value, phrase=phrase, raw=raw)

    def claim(label, ok, text):
        return item(label, "holds" if ok else "DOES NOT HOLD", text if ok else f"[does not hold on this run] {text}")
    z, d, s, man = R["zoo"], R["data"], R["shift"], R.get("manifest") or {}
    st = man.get("settings") or {}
    mu = run_mu(R) if st.get("mu") is not None else None
    rows = {(n, sm): pick(R, n, REPORTED_S, sm) for n in SEARCHES for sm in (False, True)} \
        if R["subsets"] is not None and mu else {}
    have = bool(rows) and all(v is not None for v in rows.values())
    ood, osm = rows.get(("OODSelect", False)), rows.get(("OODSelect", True))
    lap = rows.get(("Laplacian", False))
    gtv, gsm = rows.get(("GTV", False)), rows.get(("GTV", True))
    match = R["match"]
    reg = region_rows(R) if match is not None else None
    kind = (lambda k: match[match.kind == k].iloc[0]) if match is not None else None
    pooled, base, other = (kind(k) for k in ("pooled", "baseline", "other")) if match is not None else (None,) * 3
    tt = trial_numbers(R)
    rt = region_test_numbers(R)
    S, m = REPORTED_S, n_ood(R)

    # ---------------------------------------------------------------- Abstract and Introduction
    if z and have and reg is not None:
        secs.append(("Abstract and Introduction", [
            item("models, regions", f"{z['kept']}, {len(reg)}",
                 f"Across {z['kept']} tabular models in Florida, our method finds {word(len(reg))} coherent regions"),
            item("the regions' label disagreement (pooled eta)", pct(pooled.eta),
                 f"their labels disagree with similar Zone AE points {pct(pooled.eta)} of the time"),
            item("models", str(z["kept"]), f"We train {z['kept']} tabular models on Zone AE"),
            claim("OODSelect inverts and forms no component", ood.r_te < 0 and int(ood.components) == 0,
                  "OODSelect finds a subset where it inverts, but its points form no region"),
            item("GTV + smoothing: points in regions of the S, regions (it inverts)",
                 f"{int(gsm.comp_points)} of {S}, {int(gsm.components)}",
                 f"Graph total variation followed by smoothing places {int(gsm.comp_points)} of its {S} points in "
                 f"{word(gsm.components)} regions where it still inverts" if gsm.r_te < 0 else
                 "[does not hold on this run] GTV + smoothing inverts"),
            claim("the regions' eta is above the Zone AE baseline's", pooled.eta > base.eta,
                  "yet their labels disagree with their matches more often than between Zone AE points"),
        ]))

    # ---------------------------------------------------------------- Experiments
    if d and z:
        sets, v, t50 = d["sets"], d["variogram"], d["tiles"]["50km"]
        it = [item("points kept", thousands(d["points"]), f"which leaves {thousands(d['points'])} points"),
              item("points by zone and label", ", ".join(f"{k} {n:,}" for k, n in d["points_by_zone_label"].items())),
              item("50 km tiles", str(t50["tiles"]), f"a width that gives about 100 tiles ({t50['tiles']})"),
              item("median variogram range (km)", f"{v['median_km']:.0f}", f"({v['median_km']:.0f} km, Appendix"),
              claim("50 km is almost twice the median range (1.5 to 2 times)", 1.5 <= 50 / v["median_km"] < 2,
                    "is almost twice the median distance over which a feature stays spatially correlated"),
              item("test tiles", str(t50["test_tiles"]), f"which leaves {t50['test_tiles']} test tiles"),
              item("model inputs", str(z["n_inputs"]), f"creates {z['n_inputs']} total features"),
              item("training / ID test / OOD points and flood shares",
                   f"{z['n_train']:,} / {z['n_id']:,} / {z['n_ood']:,}; " + ", ".join(
                       share(sets[k]["flood_share"]) for k in SETS),
                   f"The training, ID test, and OOD sets hold {z['n_train']:,}, {z['n_id']:,}, and {z['n_ood']:,} "
                   f"points, with flood shares of {share(sets['Train']['flood_share'])}, "
                   f"{share(sets['ID test']['flood_share'])}, and {share(sets['OOD']['flood_share'])}")]
        fs = set_stats(R)
        if fs:
            co, dev = fs["coast_km"], fs["developed"]
            it += [claim("the training set holds more developed land (NLCD 21-24) than either test set",
                         dev["Train"] > max(dev["ID test"], dev["OOD"]), "The training set holds more developed land"),
                   item("developed land share (Train, ID test, OOD)", ", ".join(f"{dev[k]:.3f}" for k in SETS)),
                   item("median distance to the coast (ID test, OOD; Train), km",
                        f"{co['ID test']:.1f}, {co['OOD']:.1f}; {co['Train']:.1f}",
                        f"with median distances to the coast of {co['ID test']:.0f} and {co['OOD']:.0f} km against "
                        f"{co['Train']:.0f} km" if min(co["ID test"], co["OOD"]) > co["Train"] else
                        "[does not hold on this run] both test sets lie farther inland"),
                   item("points with a missing value (three sets)", f"{100 * fs['any_missing']:.2f}%",
                        f"the {100 * fs['any_missing']:.1f}\\% of points with a missing value")]
        top = d["landcover_top7"]
        dev7 = [c for c in top[5:] if 21 <= c <= 24]
        it.append(item("Figure fig:data: the seven most common land cover classes",
                       ", ".join(f"{c} {NLCD_NAMES.get(c, '?')}" for c in top),
                       ", ".join(f"{NLCD_NAMES.get(c, '?')} ({c})" for c in top[:5])
                       + f", and developed land ({top[5]} and {top[6]})" if len(dev7) == 2 else None))
        secs.append(("Experiments: Data Construction (Sampling, Split, Data statistics, Figure fig:data)", it))
    if d and z and s and mu and m:
        it = [item("S as a share of the OOD points", f"{100 * S / m:.2f}%",
                   f"We set $S={S}$, which is {100 * S / m:.1f}\\% of the OOD points"),
              item("k of the KNN graph", str(st.get("knn")), f"among the other's $k={st.get('knn')}$ nearest neighbors"),
              item("median distance to the 10th nearest neighbour (Zone A test points), km",
                   f"{d['median_10nn_km']:.3f}", f"at a median distance of {d['median_10nn_km']:.2f} km"),
              item("smallest component c", str(st.get("c")), f"to have at least $c={st.get('c')}$ points"),
              item("random-subset purity S/m", f"{S / m:.4f}", f"which is {share(S / m)} at $S={S}$"),
              item("mu grid", ", ".join(f"{x:g}" for x in st.get("mu_grid", [])),
                   "we choose $\\mu$ from $\\{" + ", ".join(f"{x:g}" for x in st.get("mu_grid", [])) + "\\}$"),
              item("mu (Laplacian, GTV)", f"{mu['Laplacian']:g}, {mu['GTV']:g}",
                   f"This gives $\\mu={mu['Laplacian']:g}$ for the Laplacian and $\\mu={mu['GTV']:g}$ for GTV"),
              item("N, model families", f"{z['kept']}, {len(z['families'])}",
                   f"The $N={z['kept']}$ models come from {word(len(z['families']))} model families")]
        if R.get("models") is not None:
            a = R["models"].acc_id
            it.append(item("range of pooled ID accuracy over the N models", f"{a.min():.4f} to {a.max():.4f}",
                           f"to widen the range of ID accuracy ({a.min():.2f} to {a.max():.2f})"))
        it.append(item("selection / validation / test models", f"{z['n_selection']} / {z['n_validation']} / {z['n_test']}",
                       f"into {z['n_selection']} selection, {z['n_validation']} validation, and {z['n_test']} test "
                       f"models"))
        secs.append(("Experiments: Experiment Settings (Search, Purity, Regularization weight, Models)", it))
    if R["match_summary"]:
        ms = R["match_summary"]
        secs.append(("Experiments: Region Analysis (Matching)", [
            item("matches per point at most", str(ms["max_matches"]), f"up to the {ms['max_matches']} closest"),
            item("Zone AE points without a match at the caliper", f"{100 - ms['caliper_pct']:g}%",
                 f"so that {100 - ms['caliper_pct']:g}\\% of $\\pi_\\text{{AE}}$ points have no match"),
            item("caliper eps, q", f"{ms['eps']:.4f}, {ms['q']}", f"$\\epsilon={ms['eps']:.2f}$ on $q={ms['q']}$ features"),
        ]))

    # ---------------------------------------------------------------- Results
    if s:
        a, u, f = (s["metrics"][k] for k in ("acc", "auc", "f1"))
        worse = [x["tiles_worse"] / x["n_tiles"] for x in (a, u, f)]
        secs.append(("Results: Aggregation hides the shift (Table tab:shift)", [
            item("pooled Delta (accuracy, AUROC, F1)", ", ".join(gap(x["pooled_delta"], 3, False) for x in (a, u, f))),
            claim("all three pooled Delta are negative", all(x["pooled_delta"] < 0 for x in (a, u, f)),
                  "the models seem to do slightly better on Zone A in all three metrics"),
            item("share of tiles where the models do worse on Zone A (accuracy, AUROC, F1)",
                 ", ".join(f"{x['tiles_worse']}/{x['n_tiles']} = {w:.3f}" for x, w in zip((a, u, f), worse)),
                 f"they do worse on Zone A in {pct(min(worse))} to {pct(max(worse))} of the tiles"),
            item("Wilcoxon p, Holm-adjusted (AUROC, F1, accuracy)", f"{u['holm_p']:.4f}, {f['holm_p']:.4f}, "
                 f"{a['holm_p']:.4f}",
                 f"significant in AUROC ($p={u['holm_p']:.3f}$) and F1 ($p={f['holm_p']:.3f}$), but not in accuracy"
                 if max(u["holm_p"], f["holm_p"]) < 0.05 <= a["holm_p"] else
                 "[does not hold on this run] the shift is significant in AUROC and F1 but not in accuracy"),
            item("Wilcoxon p, raw (accuracy, AUROC, F1)", f"{a['wilcoxon_p']:.4f}, {u['wilcoxon_p']:.4f}, "
                 f"{f['wilcoxon_p']:.4f}"),
            item("Table tab:shift caption: tiles (AUROC tiles)", f"{a['n_tiles']} ({u['n_tiles']})",
                 f"over the {a['n_tiles']} test tiles ({u['n_tiles']} for AUROC"),
            item("per-tile Delta intervals include zero (accuracy, AUROC, F1)",
                 ", ".join(str(x["ci_delta"][0] < 0 < x["ci_delta"][1]) for x in (a, u, f))),
        ]))
    if have and s:
        n_t = s["metrics"]["acc"]["n_tiles"]
        best = max(rows, key=lambda k: rows[k].purity)
        it = [claim("accuracy-on-the-line holds on all of Zone A (corr_te > 0)", s["corr_te_all"] > 0,
                    "On all of Zone A, accuracy-on-the-line holds"),
              item("corr_te on all Zone A", sgn(s["corr_te_all"], 2, False)),
              item("OODSelect corr_te", f"{ood.r_te:.2f}",
                   f"OODSelect finds a subset of {S} Zone A points where it inverts" if ood.r_te < 0 else
                   "[does not hold on this run] OODSelect inverts"),
              item("OODSelect: test tiles touched, components", f"{int(ood.tiles)} of {n_t}, {int(ood.components)}",
                   f"OODSelect spreads its points across {int(ood.tiles)} of the {n_t} test tiles"
                   + (", and they form no component" if int(ood.components) == 0 else "")),
              item("GTV + smoothing: highest purity of Table tab:search; points in components of S, components",
                   f"{best[0]}{' + smoothing' if best[1] else ''}; {int(gsm.comp_points)} of {S}, {int(gsm.components)}",
                   f"has the highest purity in Table \\ref{{tab:search}} and places {int(gsm.comp_points)} of its {S} "
                   f"points in {word(gsm.components)} components" if best == ("GTV", True) else
                   "[does not hold on this run] GTV + smoothing has the highest purity in Table tab:search")]
        if tt:
            it.append(item("purity of GTV + smoothing above every other search over the K best trials: largest Holm p",
                           f"K = {tt['k']}; {tt['p_max']:.2e}",
                           f"Over the {tt['k']} best trials of each search, its purity is significantly higher than "
                           f"that of every other search ({p_text(tt['p_max'])}" if tt["p_max"] < 0.05 else
                           "[does not hold on this run] its purity is significantly higher than every other search's"))
        it.append(claim("GTV + smoothing still inverts, more weakly than OODSelect", ood.r_te < gsm.r_te < 0,
                        "It still inverts the correlation, although more weakly than OODSelect"))
        it.append(item("Table tab:search caption: mu (Laplacian, GTV)", f"{mu['Laplacian']:g}, {mu['GTV']:g}",
                       f"with $\\mu={mu['Laplacian']:g}$ for the Laplacian and $\\mu={mu['GTV']:g}$ for GTV"))
        secs.append(("Results: OODSelect inverts the correlation / Spatial regularization forces the subset into "
                     "regions (Table tab:search, Figure fig:maps)", it))
    if match is not None and reg is not None:
        it = [claim("fewer of the regions' points go unmatched than in the Zone AE baseline (pooled)",
                    pooled.unmatched < base.unmatched,
                    "fewer of the regions' points go unmatched than in the Zone AE baseline"),
              item("unmatched share: pooled, largest region, baseline, Other Zone A",
                   f"{pooled.unmatched:.4f}, {reg.unmatched.max():.4f}, {base.unmatched:.4f}, {other.unmatched:.4f}"),
              claim("the regions' eta is above both the Zone AE baseline's and Other Zone A's (pooled)",
                    pooled.eta > max(base.eta, other.eta),
                    "the matched labels disagree more often in the regions than in the Zone AE baseline and the rest "
                    "of Zone A"),
              item("eta: pooled, by region, baseline, Other Zone A",
                   f"{pooled.eta:.3f}; " + ", ".join(f"{x['name']} {x.eta:.3f}" for _, x in reg.iterrows())
                   + f"; {base.eta:.3f}, {other.eta:.3f}"),
              item("Table tab:regions caption: regions", str(len(reg)), f"Matching results for the {word(len(reg))} regions"),
              item("flood share of the points / of their matches",
                   "; ".join(f"{x['name']} {x.pos_points:.2f} / {x.pos_matches:.2f}" for _, x in reg.iterrows())
                   + f"; all regions {pooled.pos_points:.2f} / {pooled.pos_matches:.2f}; Other Zone A "
                     f"{other.pos_points:.2f} / {other.pos_matches:.2f}; baseline {base.pos_points:.2f} / "
                     f"{base.pos_matches:.2f}")]
        if rt:
            sig = rt["eta_significant_both"]
            it += [item("random regions per region", f"{rt['draws']:,}",
                        f"Against {rt['draws']:,} random regions of the same size"),
                   claim("no region's unmatched share is significantly higher (every p > 0.05, both pools)",
                         rt["unmatched_p_min"] > 0.05, "no region's unmatched share is significantly higher"),
                   item("pooled eta against random regions: p (Zone AE, Other Zone A)",
                        f"{rt['eta_pooled_p']['Zone AE']:.4f}, {rt['eta_pooled_p']['Other Zone A']:.4f}",
                        f"Pooled over the {word(len(reg))} regions, $\\eta$ is significantly higher than in random "
                        f"regions of Zone AE ({p_text(rt['eta_pooled_p']['Zone AE'])}) and of the rest of Zone A "
                        f"({p_text(rt['eta_pooled_p']['Other Zone A'])})"
                        if max(rt["eta_pooled_p"].values()) < 0.05 else
                        "[does not hold on this run] the pooled eta is significant against both pools"),
                   item("regions above both null medians; regions significant (Holm) against both pools",
                        f"{rt['eta_above_both']} of {len(reg)}; {', '.join(sig) or 'none'}",
                        f"Region by region, all {word(len(reg))} lie above both, but only {sig[0]} is significant "
                        f"after Holm's correction" if rt["eta_above_both"] == len(reg) and len(sig) == 1 else
                        "[does not hold on this run] every region lies above both pools' medians and exactly one "
                        "is significant")]
        secs.append(("Results: Concept shift without covariate shift (Tables tab:regions, tab:regiontests)", it))

    # ---------------------------------------------------------------- Analysis
    ps = R.get("perf_strength")
    if ps is not None:
        secs.append(("Analysis: Group by model strength (Table tab:perf)", perf_items(ps, item, claim)))
    bn = budget_numbers(R)
    if bn:
        b0, b1 = bn["budgets"][0], bn["budgets"][-1]
        secs.append(("Analysis: Budget (Figure fig:budgets)", [
            item("budgets", ", ".join(str(x) for x in bn["budgets"]),
                 f"for budgets from {b0:,} to {b1:,} points"),
            claim("from 50 to 10,000 points, OODSelect has the most negative corr_te and the lowest purity (alone), "
                  "and the lowest purity with smoothing", all(bn["ood_strongest_lowest"]),
                  "OODSelect has the strongest inversion from 50 to 10,000 points but the lowest purity, and its "
                  "purity stays the lowest with smoothing"),
            item("pairs of search and budget where smoothing raises purity / corr_te",
                 f"{bn['raises_purity']} / {bn['raises_r_te']} of {bn['pairs']}",
                 f"Smoothing raises purity in {bn['raises_purity']} of the {bn['pairs']} pairs of search and budget, "
                 f"and it raises $\\text{{corr}}_\\text{{te}}$ in {bn['raises_r_te']}"),
            claim("from 250 points up, GTV + smoothing has the highest purity of the searches with smoothing",
                  bn["gtv_sm_highest_from_250"], "From 250 points and up, GTV with smoothing generally has the "
                                                 "highest purity"),
            claim("GTV + smoothing inverts more weakly at every budget above 500 than at 500",
                  bn["gtv_sm_weakens_above_500"], "However, its inversion weakens above $S=500$"),
            item("largest budget up to which Laplacian + smoothing keeps corr_te within 0.05 of its value at 500 "
                 "(and below GTV + smoothing's purity from 500 up to it)", f"{bn['lap_sm_holds_to']:,}",
                 f"The Laplacian with smoothing holds its inversion up to {bn['lap_sm_holds_to']:,} points, at a "
                 f"lower purity" if bn["lap_sm_lower_purity"] else
                 "[does not hold on this run] the Laplacian + smoothing has a lower purity than GTV + smoothing"),
            item("r_te by budget, alone", bn["r_plain"]),
            item("r_te by budget, + smoothing", bn["r_smoothed"]),
            item("purity by budget, alone", bn["p_plain"]),
            item("purity by budget, + smoothing", bn["p_smoothed"]),
        ]))
    if have:
        weak = [n for n in SEARCHES if round(rows[(n, True)].r_te, 2) > round(rows[(n, False)].r_te, 2)]
        it = [claim("smoothing raises the purity of every search (Table tab:search)",
                    all(rows[(n, True)].purity > rows[(n, False)].purity for n in SEARCHES),
                    "smoothing raises the purity of every search"),
              item("searches whose corr_te smoothing weakens (Table tab:search's rounded values)", ", ".join(weak),
                   "but weakens the inversion of OODSelect and the Laplacian" if weak == ["OODSelect", "Laplacian"]
                   else "[does not hold on this run] smoothing weakens the inversion of OODSelect and the Laplacian "
                        "only")]
        sm = smoothing_numbers(R)
        if sm:
            it.append(item("paired trials where smoothing raises purity - corr_te; largest Holm p (one-sided Wilcoxon)",
                           f"{sm['raised']} of {sm['n']}; {sm['p_max']:.2e}",
                           f"Over the {sm['k']} best trials of each search at $S={S}$, it raises purity minus "
                           f"$\\text{{corr}}_\\text{{te}}$ in {sm['raised']} of the {sm['n']} paired trials, a significant "
                           f"gain for all three searches (one-sided Wilcoxon signed-rank test, {p_text(sm['p_max'])})"
                           if sm["p_max"] < 0.05 else
                           "[does not hold on this run] smoothing's gain is significant for all three searches"))
            it.append(item("by search: paired trials raised, p", "; ".join(
                f"{r.search} {int(r.n_raised)} of {int(r.n)}, p {r.p_raw:.2e} (Holm {r.p_holm:.2e})"
                for r in sm["table"].itertuples())))
        secs.append(("Analysis: Ablation (Smoothing)", it))
    gis = gis_numbers(R)
    if gis:
        w, o = gis["wetland"], gis["other"]
        flood = [n for n in w["names"] if gis["flood_share"][n] > 0.5]
        dry = [n for n in w["names"] if gis["flood_share"][n] < 0.5]
        it = [item("points and regions inspected", f"{gis['points']}, {gis['regions']}",
                   f"inspect all {gis['points']} points of the {word(gis['regions'])} regions"),
              item("wetland regions (most points on NLCD 90 or 95): regions, points, share",
                   f"{', '.join(w['names'])}; {w['points']} of {gis['points']} ({100 * w['points'] / gis['points']:.1f}%)",
                   f"{cap(word(len(w['names'])))} are wetland regions, which hold {w['points']} of the {gis['points']} "
                   f"points ({pct(w['points'] / gis['points'])})"),
              item("wetland share by region", ", ".join(f"{n} {gis['wetland_share'][n]:.3f}" for n in gis["names"])),
              item("flood share by region", ", ".join(f"{n} {gis['flood_share'][n]:.3f}" for n in gis["names"]))]
        if len(flood) == 2 and len(dry) == 1:
            n = dry[0]
            it.append(item("wetland regions mostly flood; the non-flood points of the other",
                           f"{' and '.join(flood)}; {n} {gis['nonflood'][n]} of {gis['size'][n]}",
                           f"{' and '.join(flood)} are mostly Zone A flood points, while {gis['nonflood'][n]} of the "
                           f"{gis['size'][n]} points of {n} are non-flood"))
        if len(o["names"]) == 1:
            n = o["names"][0]
            it.append(item("the other region: points, share, share on cultivated crops (NLCD 82)",
                           f"{n}; {o['points']} ({100 * o['points'] / gis['points']:.1f}%); "
                           f"{100 * gis['crops'][n]:.1f}%",
                           f"{n} holds the remaining {o['points']} points ({pct(o['points'] / gis['points'])}), "
                           f"{pct(gis['crops'][n])} of them on cultivated crops"))
            if reg is not None:
                it.append(claim(f"{n} has the lowest eta of the regions", reg.set_index("name").eta.idxmin() == n,
                                f"{n} does not show as much concept shift"))
        secs.append(("Analysis: GIS Error Analysis", it))

    # ---------------------------------------------------------------- Appendix A
    if d and z:
        v, t110 = d["variogram"], d["tiles"]["110km"]
        r = pd.Series(v["ranges_km"])
        near, far = r[r <= 50], r[r > 50].sort_values(ascending=False)
        it = [item("variogram sample", str((R.get("variogram_summary") or {}).get("sample", "n/a")),
                   f"from its variogram on {R['variogram_summary']['sample']:,} sampled points"
                   if R.get("variogram_summary") else None),
              item("features within 50 km: count, range (km); all features: count, median",
                   f"{len(near)}, {near.min():.1f} to {near.max():.1f}; {len(r)}, {v['median_km']:.1f}",
                   f"{cap(word(len(near)))} features have distances of {near.min():.0f} to {near.max():.0f} km, and the "
                   f"median over all {word(len(r))} is {v['median_km']:.0f} km"),
              item("features beyond 50 km (km); test tiles of 110 km tiles",
                   ", ".join(f"{k} {x:.1f}" for k, x in far.items()) + f"; {t110['test_tiles']}",
                   cap(series([FEATURE_NAMES.get(k, k) for k in far.index])) + f" stay correlated over "
                   f"{far.min():.0f} to {far.max():.0f} km, but 110 km tiles would leave only {t110['test_tiles']} "
                   f"test tiles"),
              item("training tiles, those holding Zone AE points", f"{z['train_tiles']}, {z['train_tiles_with_points']}",
                   f"Of the {z['train_tiles']} training tiles, {z['train_tiles_with_points']} hold Zone AE points")]
        fs = set_stats(R)
        if fs:
            mi = fs["missing"]
            never = [k for k, x in mi.items() if x == 0]
            per = fs["any_missing_by_set"]
            it += [item("missing over the three sets: soil flood frequency, fluvial class",
                        f"{100 * mi['soil_floodfreq']:.2f}%, {100 * mi['soil_fluvclass']:.2f}%",
                        f"soil flood frequency is missing for {100 * mi['soil_floodfreq']:.1f}\\% of points and fluvial "
                        f"class for {100 * mi['soil_fluvclass']:.1f}\\%"),
                   item("missing: topographic wetness, height above the nearest drainage; features never missing",
                        f"{100 * mi['wetindexcat']:.2f}%, {100 * mi['hand']:.3f}%; {len(never)}",
                        f"Topographic wetness is missing for {100 * mi['wetindexcat']:.1f}\\% and height above the "
                        f"nearest drainage for {100 * mi['hand']:.2f}\\%, and the other {word(len(never))} features are "
                        f"never missing"),
                   item("points with a missing value (ID test; Train, OOD)",
                        f"{100 * per['ID test']:.2f}%; {100 * per['Train']:.2f}%, {100 * per['OOD']:.2f}%",
                        f"with a missing value in {100 * per['ID test']:.1f}\\% of its points, against "
                        f"{100 * per['Train']:.1f}\\% of the training set and {100 * per['OOD']:.1f}\\% of the OOD set"
                        if per["ID test"] > max(per["Train"], per["OOD"]) else
                        "[does not hold on this run] the ID test set is the most affected")]
        if R["match_summary"]:
            it.append(item("Zone AE test points left out of the matching (a numeric feature missing)",
                           str(R["match_summary"]["pool_dropped"]),
                           f"The {R['match_summary']['pool_dropped']} Zone AE test points that lack a numeric feature are "
                           f"left out of the matching"))
        secs.append(("Appendix A: Tile Size, Missing Values", it))

    # ---------------------------------------------------------------- Appendix B
    if z:
        pk = man.get("packages") or {}
        dg = z["degenerate"]
        it = [item("features, training points", f"{len(d['features']) if d else 'n/a'}, {z['n_train']:,}",
                   f"every model trains on all {word(len(d['features']))} features and all {z['n_train']:,} training "
                   f"points" if d else None),
              item("scikit-learn, XGBoost versions", f"{pk.get('scikit-learn')}, {pk.get('xgboost')}",
                   f"the defaults of scikit-learn {pk['scikit-learn']} and XGBoost {pk['xgboost']}"
                   if pk.get("scikit-learn") and pk.get("xgboost") else None),
              item("settings, degenerate, duplicates, N", f"{z['settings']}, {dg}, {z['duplicate']}, {z['kept']}",
                   f"Of the {z['settings']} settings, {dg} {'predicts' if dg == 1 else 'predict'} one class for more "
                   f"than 95\\% of the ID test points and {z['duplicate']} repeat the predictions of an earlier "
                   f"setting, which leaves $N={z['kept']}$ models")]
        if st:
            lam, lr, em, tau, W = (st.get(k) for k in ("lambda_range", "lr_range", "eta_min_range", "tau_range",
                                                        "W_range"))
            it.append(item("trials, steps, patience", f"{st.get('trials')}, {st.get('max_steps')}, {st.get('patience')}",
                           f"with $T={st.get('trials')}$ trials of at most {st.get('max_steps'):,} steps and patience "
                           f"$P={st.get('patience')}$" if st.get("max_steps") else None))
            if all(x is not None for x in (lam, lr, em, tau, W)):
                it.append(item("search ranges: lambda, initial and minimum learning rate, tau, W",
                               f"{lam}, {lr}, {em}, {tau}, {W}",
                               f"draws $\\lambda$ from $[{pow10(lam[0])},{pow10(lam[1])}]$, the initial and minimum "
                               f"learning rates from $[{pow10(lr[0])},{pow10(lr[1])}]$ and $[{pow10(em[0])},"
                               f"{pow10(em[1])}]$, all log-uniformly, $\\tau$ from {tau[0]} to {tau[1]}, and $W$ from "
                               f"{W[0]:,} to {W[1]:,}"))
        ch = mu_choice(R)
        if ch:
            best = {k: sorted((x for x in ch["scores"][k] if x["eligible"]), key=lambda x: -x["score"]) for k in
                    ("laplacian", "gtv")}
            l1, l2 = best["laplacian"][0], best["laplacian"][1]
            it += [item("highest scores: mu (Laplacian, GTV)", f"{l1['mu']:g}, {best['gtv'][0]['mu']:g}",
                        f"The highest scores give $\\mu={l1['mu']:g}$ for the Laplacian and "
                        f"$\\mu={best['gtv'][0]['mu']:g}$ for GTV"),
                   item("Laplacian: the runner-up mu and its score against the chosen one",
                        f"mu {l2['mu']:g}: {l2['score']:.6f} vs {l1['score']:.6f}",
                        f"For the Laplacian, $\\mu={l2['mu']:g}$ scores almost as high ({l2['score']:.4f} against "
                        f"{l1['score']:.4f})")]
        if pk.get("python") and pk.get("torch") and pk.get("optuna"):
            it.append(item("Python, PyTorch, Optuna", f"{pk['python']}, {pk['torch']}, {pk['optuna']}",
                           f"Python {minor(pk['python'])}, PyTorch {minor(pk['torch'])}, and Optuna "
                           f"{minor(pk['optuna'])}"))
        it.append(item("time to fit the settings (s)", f"{z['fit_secs']:.1f}",
                       f"The {z['settings']} settings train in {z['fit_secs']:.0f} seconds"))
        rtm = R.get("runtime")
        if rtm is not None and mu:
            srch = rtm[(rtm.what == "search") & (rtm.S == S)]
            mins = {}
            for n in SEARCHES:
                g = srch[(srch.method == n.lower()) & np.isclose(srch.mu, mu[n])]
                if len(g):
                    mins[n] = float(g.minutes.iloc[0])
            smo = rtm[rtm.what.str.startswith("smoothing stage")]
            if len(mins) == 3:
                it.append(item("minutes of each search at S (its trials)", ", ".join(f"{n} {x:.2f}" for n, x in
                                                                                     mins.items()),
                               f"its {st.get('trials')} trials take {mins['OODSelect']:.1f} minutes for OODSelect, "
                               f"{mins['Laplacian']:.1f} minutes for the Laplacian, and {mins['GTV']:.1f} minutes for "
                               f"GTV"))
            if len(smo):
                it.append(claim("the smoothing stage (every subset) takes under a second", float(smo.secs.iloc[0]) < 1,
                                "smoothing takes under a second"))
        seed = re.search(r"random_state=(\d+)", str(st.get("model_split", "")))
        if seed and st.get("cell_seed") is not None:
            it.append(item("seeds: tiles and search; model split", f"{st['cell_seed']}, {st.get('search_seed')}; "
                           f"{seed.group(1)}",
                           f"all derive from seed {st['cell_seed']}, and the model split uses seed {seed.group(1)}"
                           if st["cell_seed"] == st.get("search_seed") else None))
        if have:
            it += [item("Model development: OODSelect purity alone -> + smoothing; points of + smoothing in "
                        "components", f"{share(ood.purity)} -> {share(osm.purity)}; {int(osm.comp_points)}",
                        f"It raises the purity from {share(ood.purity)} to {share(osm.purity)}"),
                   item("Model development: OODSelect + smoothing points in components", str(int(osm.comp_points)),
                        f"only {int(osm.comp_points)} of its {S} points fall in components"),
                   item("Model development: Laplacian points in components", str(int(lap.comp_points)),
                        f"Without smoothing, it places {int(lap.comp_points)} points in components"),
                   item("Model development: GTV points in components, components (inverts more weakly than the "
                        "Laplacian)", f"{int(gtv.comp_points)}, {int(gtv.components)}",
                        f"It places {int(gtv.comp_points)} points in {word(gtv.components)} components, with a weaker "
                        f"inversion" if gtv.r_te > lap.r_te else
                        "[does not hold on this run] GTV inverts more weakly than the Laplacian"),
                   item("Model development: GTV + smoothing purity (highest), points in components, components",
                        f"{share(gsm.purity)}, {int(gsm.comp_points)}, {int(gsm.components)}",
                        f"GTV with smoothing reaches the highest purity of {share(gsm.purity)} and places "
                        f"{int(gsm.comp_points)} points in {word(gsm.components)} components"
                        if max(rows, key=lambda k: rows[k].purity) == ("GTV", True) else
                        "[does not hold on this run] GTV + smoothing has the highest purity")]
        secs.append(("Appendix B: Model Grids, Search Settings, Regularization Weight, Run Times, Model Development",
                     it))

    # ---------------------------------------------------------------- Appendix C
    it = []
    if tt and have:
        it += [item("best trials per search (K)", str(tt["k"]),
                    f"we take the {tt['k']} trials with the lowest validation correlation"),
               item("tests under Holm's correction", str(tt["n_tests"]),
                    f"Holm's correction covers the {word(tt['n_tests'])} tests"),
               item("GTV + smoothing: trials that invert; their median corr_te; the reported trial's corr_te",
                    f"{tt['negative']} of {tt['n']}; {tt['r_te_median']:.3f}; {gsm.r_te:.3f}",
                    f"All {tt['n']} trials of GTV with smoothing invert, but their median $\\text{{corr}}_\\text{{te}}$ of "
                    f"${tt['r_te_median']:.2f}$ is weaker than the ${gsm.r_te:.2f}$ of the reported trial"
                    if tt["negative"] == tt["n"] and tt["r_te_median"] > gsm.r_te else
                    "[does not hold on this run] all trials invert, more weakly than the reported trial"),
               item("Table tab:trialtests caption: trials, S", f"{tt['k']}, {S}",
                    f"The {tt['k']} best trials of each search at $S={S}$")]
    if rt and reg is not None:
        it += [item("random regions per region; k of their graph", f"{rt['draws']:,}; {rt['knn']}",
                    f"breadth-first search on a {rt['knn']}-nearest-neighbor graph"),
               item("p-value denominator", str(rt["draws"] + 1),
                    f"We repeat this {rt['draws']:,} times for each region. The one-sided $p$-value is "
                    f"$(1+b)/{rt['draws'] + 1}$"),
               item("regions under Holm's correction; points of the All regions row", f"{len(reg)}; {int(pooled.n)}",
                    f"Holm's correction covers the {word(len(reg))} regions. The All regions row treats the "
                    f"{word(len(reg))} regions as one set of {int(pooled.n)} points"),
               item("Table tab:regiontests caption: random regions", f"{rt['draws']:,}",
                    f"Each region against {rt['draws']:,} random regions of the same size")]
    if it:
        secs.append(("Appendix C: Purity Tests, Region Tests (Tables tab:trialtests, tab:regiontests)", it))

    # ---------------------------------------------------------------- the choice of mu, in full
    ch = mu_choice(R)
    if ch:
        names = dict(laplacian="Laplacian", gtv="GTV")
        it = [item("rule", {"R1": "R1, equal weight: the mu that maximizes purity - r_val of the search with smoothing "
                                  "(validation models only; a tie goes to the smaller mu)",
                            "R3": f"R3, inversion first: the highest purity among the searches with smoothing whose "
                                  f"r_val <= {ch['r3_threshold']:.3f} (validation models only; a tie goes to the "
                                  f"smaller mu)"}[ch["rule"]]),
              item("chosen mu (Laplacian, GTV)", f"{ch['mu']['laplacian']:g}, {ch['mu']['gtv']:g}"),
              item("the rule on this run's own mu sweep picks the run's mu", str(ch["reproduces"]))]
        for loss in ("laplacian", "gtv"):
            it.append(item(f"{names[loss]} + smoothing, by mu: score (purity, r_val)", "; ".join(
                f"mu {x['mu']:g}: {x['score']:.4f} ({x['purity']:.2f}, {x['r_val']:+.2f})"
                + ("" if x["eligible"] else " not eligible") + (" <- chosen" if x["chosen"] else "")
                for x in ch["scores"][loss])))
            x = pick(R, names[loss], REPORTED_S, True)
            it.append(item(f"{names[loss]} + smoothing at its chosen mu: r_val, corr_te, purity, components (points)",
                           f"{x.r_val:+.2f}, {x.r_te:+.2f}, {share(x.purity)}, {int(x.components)} "
                           f"({int(x.comp_points)})"))
        secs.append(("The choice of mu in full (Figure fig:tradeoff)", it))
    return secs


def set_stats(R) -> dict | None:
    """From data/figure1.parquet (the three sets' points and features): the missing shares over the three sets,
    the share of points with any missing value (all, by set), the median distance to the coast by set (km) and the
    share of developed land (NLCD 21 to 24) by set."""
    f = R.get("figure1")
    if f is None:
        return None
    feats = [c for c in f.columns if c not in ("set", "point_id")]
    any_m = f[feats].isna().any(axis=1)
    return dict(missing={c: float(f[c].isna().mean()) for c in feats}, any_missing=float(any_m.mean()),
                any_missing_by_set={k: float(any_m[f.set == k].mean()) for k in SETS},
                coast_km={k: float(np.median(10.0 ** f.log10_dist_coast[f.set == k]) / 1000) for k in SETS},
                developed={k: float(f.landcover[f.set == k].between(21, 24).mean()) for k in SETS})


def trial_numbers(R) -> dict | None:
    """The purity tests over the K best trials (tests/ of aotil/trial_tests.py): K, the number of tests Holm's
    correction covers, their largest Holm p, and GTV + smoothing's trials (how many invert, their median corr_te)."""
    t, sm = R.get("trial_tests"), R.get("trial_summary")
    if t is None or not sm:
        return None
    k = int(sm["k"])
    main = t[t.k.astype(str) == str(k)]
    tests = main[main.p_holm.notna()]
    ours = main[(main.search == "GTV") & main.smoothing.astype(bool)]
    return dict(k=k, n_tests=len(tests), p_max=float(tests.p_holm.max()), negative=int(sm["gtv_smoothing_r_te_negative"]),
                n=int(sm["n"]), r_te_median=float(ours.r_te_median.iloc[0]))


def smoothing_numbers(R) -> dict | None:
    """Smoothing's paired gain in purity - corr_te over the K best trials (tests/smoothing_tests.csv); p_max is the
    largest p after Holm's correction across the searches."""
    t = R.get("smoothing_tests")
    if t is None:
        return None
    return dict(table=t, k=int(t.k.iloc[0]), raised=int(t.n_raised.sum()), n=int(t.n.sum()), p_max=float(t.p_holm.max()))


def region_test_numbers(R) -> dict | None:
    """The tests against random regions (region_tests/ of aotil/region_tests.py)."""
    t, sm = R.get("region_tests"), R.get("region_tests_summary")
    if t is None or not sm:
        return None
    eta, un = t[t.metric == "eta"], t[t.metric == "unmatched"]
    reg = eta[eta.kind == "region"]
    above = reg.assign(above=reg.observed > reg.null_median).groupby("region").above.all()
    sig = reg.assign(sig=reg.p_holm < 0.05).groupby("region", sort=False).sig.all()
    un_p = pd.concat([un[un.kind == "region"].p_holm, un[un.kind == "pooled"].p_raw])
    return dict(draws=int(sm["draws"]), knn=int(sm["knn"]), unmatched_p_min=float(un_p.min()),
                eta_pooled_p=eta[eta.kind == "pooled"].set_index("pool").p_raw.to_dict(),
                eta_above_both=int(above.sum()), eta_significant_both=[r for r, ok in sig.items() if ok])


def gis_numbers(R) -> dict | None:
    """The regions' points (regions/points.parquet): flood shares, wetland shares (NLCD 90 and 95) and crop shares
    (NLCD 82) by region; a wetland region holds most of its points on wetland."""
    p = R.get("region_points")
    if p is None:
        return None
    p = p[p.in_component.astype(bool)]
    g = p.groupby("component_name")
    size = g.size()
    names = list(size.sort_values(ascending=False, kind="stable").index)
    wet = g.landcover.apply(lambda x: float(x.isin([90, 95]).mean()))
    w = [n for n in names if wet[n] > 0.5]
    o = [n for n in names if n not in w]
    return dict(points=len(p), regions=len(names), names=names, size=size.to_dict(),
                flood_share=g.label.mean().to_dict(), nonflood=(size - g.label.sum()).astype(int).to_dict(),
                wetland_share=wet.to_dict(), crops=g.landcover.apply(lambda x: float((x == 82).mean())).to_dict(),
                wetland=dict(names=sorted(w), points=int(size[w].sum())), other=dict(names=o, points=int(size[o].sum())))


def perf_items(t: pd.DataFrame, item, claim) -> list[dict]:
    """The numbers of the paragraph "Group by model strength" from perf/by_model_strength.csv."""
    quarters = list(QUARTER_LABELS)[:4]
    g = {m: t[t.metric == m].set_index("group") for m in ("acc", "auc", "f1")}
    weak, strong = quarters[0], quarters[3]
    names = dict(acc="accuracy", auc="AUROC", f1="F1")
    sig = [q for q in quarters if all(g[m].loc[q, "holm_p_quarters"] <= 0.05 for m in g)]
    strong_all = all(g[m].loc[strong, "models_worse"] == 1 for m in g)
    p_strong = max(g[m].loc[strong, "holm_p_quarters"] for m in g)
    acc_d = [g["acc"].loc[q, "delta"] for q in quarters]
    n_strong = int(g["acc"].loc[strong, "n_models"])
    ood = [g["acc"].loc[q, "ood"] for q in quarters[1:]]
    near = round(float(np.mean(ood)), 2)
    n_all = int(g["acc"].loc["All models", "n_models"])
    items = [
        item("models per quartile (by pooled ID accuracy, weakest first)",
             ", ".join(str(int(g["acc"].loc[q, "n_models"])) for q in quarters)),
        item("Table tab:perf caption: models", str(n_all), f"each quartile of the {n_all} models"),
        item("tiles (accuracy and F1, AUROC)", f"{int(g['acc'].n_tiles.iloc[0])}, {int(g['auc'].n_tiles.iloc[0])}"),
        claim("the accuracy Delta grows with the strength of the models", bool(np.all(np.diff(acc_d) > 0)),
              "The accuracy shift grows with the strength of the models"),
        claim("the strongest quartile has the largest Delta in all three metrics",
              all(g[m].loc[strong, "delta"] == max(g[m].loc[q, "delta"] for q in quarters) for m in g),
              "the strongest quartile shifts the most in all three metrics"),
        item("weakest quartile: accuracy Delta; share of its models less accurate on Zone A",
             f"{gap(acc_d[0], 3, False)}; {100 * g['acc'].loc[weak, 'models_worse']:.1f}%",
             f"Only {pct(g['acc'].loc[weak, 'models_worse'])} of the weakest quartile's models are less accurate on "
             f"Zone A"),
        item("strongest quartile: models; share worse on Zone A (accuracy, AUROC, F1)",
             f"{n_strong}; " + ", ".join(f"{g[m].loc[strong, 'models_worse']:.2f}" for m in g),
             f"all {n_strong} of the strongest quartile's models do worse there in every metric" if strong_all else
             "[does not hold on this run] all of the strongest quartile's models do worse in every metric"),
        item("quartiles significant in all three metrics (Wilcoxon over the tiles, Holm over the four quartiles, "
             "p <= 0.05); the strongest's largest Holm p", f"{', '.join(QUARTER_LABELS[q] for q in sig) or 'none'}; "
                                                          f"{p_strong:.4f}",
             f"The strongest is the only quartile whose shift is significant in all three metrics "
             f"($p\\leq{p_strong:.3f}$" if sig == [strong] else
             "[does not hold on this run] the strongest is the only quartile significant in all three metrics"),
        item("per-tile ID accuracy: second and strongest quartile; OOD accuracy of the top three quartiles",
             f"{g['acc'].loc[quarters[1], 'id']:.3f}, {g['acc'].loc[strong, 'id']:.3f}; "
             + ", ".join(f"{x:.3f}" for x in ood),
             f"per-tile ID accuracy rises from {g['acc'].loc[quarters[1], 'id']:.3f} in the second quartile to "
             f"{g['acc'].loc[strong, 'id']:.3f} in the strongest, but accuracy on Zone A stays near {near:.2f}"
             if max(abs(x - near) for x in ood) <= 0.01 else
             "[does not hold on this run] OOD accuracy stays within 0.01 of one value from the second quartile up"),
        item("per-tile OOD accuracy by quartile", ", ".join(f"{g['acc'].loc[q, 'ood']:.3f}" for q in quarters)),
    ]
    for m in g:
        items.append(item(f"{names[m]}: Delta [95% CI], tiles worse, Wilcoxon p, Holm p, models worse, by quartile",
                          "; ".join(f"{QUARTER_LABELS[q]} {gap(r.delta, 3, False)} [{gap(r.ci_lo, 3, False)}, "
                                    f"{gap(r.ci_hi, 3, False)}], {int(r.tiles_worse)}/{int(r.n_tiles)}, "
                                    f"{r.wilcoxon_p:.4f}, {r.holm_p_quarters:.4f}, {r.models_worse:.2f}"
                                    for q, r in g[m].loc[quarters].iterrows())))
    return items


def budget_numbers(R) -> dict | None:
    """The Budget paragraph's statements on the budget grid (13 budgets, each search at its chosen mu, alone and
    + smoothing). "Holds its inversion" up to a budget: from S = 500 to that budget, corr_te stays within 0.05 of its
    value at S = 500."""
    t = budget_grid(R)
    if t is None or t.empty:
        return None
    if not all(len(t[(t.search == s) & (t.smoothing == sm)]) == 13 for s in SEARCHES for sm in (False, True)):
        return None
    r = {sm: t[t.smoothing == sm].pivot(index="S", columns="search", values="r_te") for sm in (False, True)}
    pu = {sm: t[t.smoothing == sm].pivot(index="S", columns="search", values="purity") for sm in (False, True)}
    budgets = sorted(r[False].index)
    mid = [b for b in budgets if 50 <= b <= 10000]
    big = [b for b in budgets if b >= 250]
    above = [b for b in budgets if b > REPORTED_S]
    ref = r[True].loc[REPORTED_S, "Laplacian"]
    holds = REPORTED_S
    for b in [x for x in budgets if x > REPORTED_S]:
        if r[True].loc[b, "Laplacian"] > ref + 0.05:
            break
        holds = b
    span = [b for b in budgets if REPORTED_S <= b <= holds]

    def table(x):
        return "; ".join(f"S={b}: " + ", ".join(f"{s} {x.loc[b, s]:+.2f}" for s in SEARCHES) for b in budgets)
    return dict(budgets=budgets, pairs=int(r[False].size),
                ood_strongest_lowest=(bool(all(r[False].loc[b].idxmin() == "OODSelect" for b in mid)),
                                      bool(all(pu[False].loc[b].idxmin() == "OODSelect" for b in mid)),
                                      bool(all(pu[True].loc[b].idxmin() == "OODSelect" for b in mid))),
                raises_purity=int((pu[True] > pu[False]).sum().sum()), raises_r_te=int((r[True] > r[False]).sum().sum()),
                gtv_sm_highest_from_250=bool(all(pu[True].loc[b].idxmax() == "GTV" for b in big)),
                gtv_sm_weakens_above_500=bool(all(r[True].loc[b, "GTV"] > r[True].loc[REPORTED_S, "GTV"]
                                                  for b in above)),
                lap_sm_holds_to=int(holds),
                lap_sm_lower_purity=bool(all(pu[True].loc[b, "Laplacian"] < pu[True].loc[b, "GTV"] for b in span)),
                r_plain=table(r[False]), r_smoothed=table(r[True]), p_plain=table(pu[False]), p_smoothed=table(pu[True]))


# ------------------------------------------------------------------ self-checks
def checks(R) -> list[tuple[str, bool, str]]:
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))
    man = R.get("manifest") or {}
    st = man.get("settings", {})
    diff = {k: (st.get(k), v) for k, v in PAPER_SETTINGS.items() if st.get(k) != v}
    add("run settings are the paper's (T, steps, patience, k, c, mu per loss and its rule, seed, S, penalty)", not diff,
        "; ".join(f"{k}: run {a} vs paper {b}" for k, (a, b) in diff.items()) or "all equal")
    git = man.get("git", {})
    inv = man.get("invocations", [])
    commits = sorted({i["commit"][:10] for i in inv}) or [git.get("commit", "?")[:10]]
    dirty = sorted({f for i in inv for f in i.get("dirty_files", [])} | set(git.get("dirty_files", [])))
    add("the run's code was committed (no uncommitted code change in any invocation)", not dirty,
        f"commit(s) {', '.join(commits)}; uncommitted: {', '.join(dirty[:8]) or 'none'}")
    add("every invocation of the run used the same commit", len(commits) == 1, ", ".join(commits))
    z = R.get("zoo")
    if z:
        add("zoo: kept + degenerate + duplicate + unusable = settings",
            z["kept"] + z["degenerate"] + z["duplicate"] + z["unusable"] == z["settings"],
            f"{z['kept']} + {z['degenerate']} + {z['duplicate']} + {z['unusable']} = {z['settings']}")
        add("zoo: selection + validation + test = N", z["n_selection"] + z["n_validation"] + z["n_test"] == z["kept"],
            f"{z['n_selection']} + {z['n_validation']} + {z['n_test']} = {z['kept']}")
        add("zoo: per-family models add up to N", sum(f["models"] for f in z["families"].values()) == z["kept"])
    d = R.get("data")
    if d and z:
        add("data: the 50 km grid reproduces the dataset's tiles", d["grid_50km_reproduces_tile_50km"])
        add("data: Figure 1's sets are the cell's sets",
            (d["sets"]["Train"]["n"], d["sets"]["ID test"]["n"], d["sets"]["OOD"]["n"]) == (z["n_train"], z["n_id"], z["n_ood"]),
            f"{d['sets']['Train']['n']}, {d['sets']['ID test']['n']}, {d['sets']['OOD']['n']}")
        add("data: test tiles of the 50 km grid = the cell's test tiles", d["tiles"]["50km"]["test_tiles"] == z["test_tiles"])
    s = R.get("shift")
    if s:
        add("shift: Palm Beach tile's main county is Palm Beach (12099)", s["palm_beach"]["county_fips"] == "12099",
            f"tile {s['palm_beach']['tile']}, county {s['palm_beach']['county_fips']}")
        if z:
            add("shift: tiles with accuracy = the cell's test tiles", s["metrics"]["acc"]["n_tiles"] == z["test_tiles"])
    t = R.get("subsets")
    if t is not None:
        p = t[~t.smoothing]
        g = float((p.r_te - p.r_test_search).abs().max())
        add("searches: corr_te (float64) equals the search's own value (float32) within 1e-3", g < 1e-3, f"max |diff| {g:.1e}")
        add("subsets: every subset has exactly S points", bool((t.n == t.S).all()))
        ch = mu_choice(R)
        if ch:
            add(f"mu: rule {ch['rule']} on this run's own mu sweep picks the run's mu", ch["reproduces"],
                f"rule picks {ch['mu']}, the run used {ch['run_mu']}")
            g = ch["gtv_smoothing_check"]
            add("mu: the chosen GTV + smoothing search has >= 3 components and r_val <= -0.5", g["ok"],
                f"{g['components']} components, r_val {g['r_val']:+.3f}")
    m, comps = R.get("match"), R.get("components")
    if m is not None and comps is not None:
        reg = m[m.kind == "region"]
        pooled = m[m.kind == "pooled"].iloc[0]
        other = m[m.kind == "other"].iloc[0]
        base = m[m.kind == "baseline"].iloc[0]
        add("match: one row per region", len(reg) == len(comps), f"{len(reg)} rows, {len(comps)} regions")
        add("match: no region point lacks a feature", int(reg.n_missing.sum()) == 0 and int(pooled.n_missing) == 0)
        add("match: region points = the components' points", int(reg.n.sum()) == int(comps.n_points.sum()) == int(pooled.n))
        eta_w = float((reg.eta * reg.n_matched).sum() / reg.n_matched.sum())
        add("match: pooled eta = the regions' eta weighted by matched points", abs(eta_w - pooled.eta) < 1e-12,
            f"{pooled.eta:.6f} vs {eta_w:.6f}")
        if z:
            add("match: Other Zone A = the Zone A test points outside the subset",
                int(other.n) + int(other.n_missing) == z["n_ood"] - REPORTED_S,
                f"{int(other.n)} + {int(other.n_missing)} missing = {z['n_ood']} - {REPORTED_S}")
            ms = R["match_summary"]
            add("match: baseline = the Zone AE test points with every feature",
                int(base.n) == z["n_id"] - ms["pool_dropped"], f"{int(base.n)} = {z['n_id']} - {ms['pool_dropped']}")
        add("regions: no tie for the majority county", not bool(comps.majority_tie.any()),
            ", ".join(comps.name[comps.majority_tie]) or "none")
    ps = R.get("perf_strength")
    if ps is not None and s:
        gaps = []
        for m in ("acc", "auc", "f1"):
            a, ref = ps[(ps.metric == m) & (ps.group == "All models")].iloc[0], s["metrics"][m]
            gaps += [abs(a.id - ref["tile_id"]), abs(a.ood - ref["tile_ood"]), abs(a.delta - ref["tile_delta"]),
                     abs(a.wilcoxon_p - ref["wilcoxon_p"]), float(int(a.n_tiles) != int(ref["n_tiles"]))]
        add("perf: the All models rows of Table tab:perf equal Table tab:shift (per tile)", max(gaps) <= 1e-12,
            f"max |diff| {max(gaps):.1e}")
        add("perf: the quartiles hold every model", int(ps[ps.metric == "acc"].n_models.iloc[:4].sum())
            == int(ps[(ps.metric == "acc") & (ps.group == "All models")].n_models.iloc[0]))
    return out


# ------------------------------------------------------------------ the paper
def strip_comments(tex: str) -> str:
    """The LaTeX source without its comments (an unescaped % to the end of the line): a commented-out table or
    sentence is not in the paper."""
    return re.sub(r"(?<!\\)%.*", "", tex)


def paper_tables(tex: str) -> dict:
    """label -> the tabular block of each table environment of the paper (comments left out)."""
    tex = strip_comments(tex)
    out = {}
    for env in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", tex, re.S):
        body = env.group(1)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        tab = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", body, re.S)
        if lab and tab:
            out[lab.group(1)] = tab.group(0)
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def paper_check(tabs: list[dict], secs: list, tex: str) -> list[tuple[str, str, str]]:
    """(what, PASS / FAIL / NOT IN PAPER, detail) for every generated table row and every phrase."""
    out = []
    ptabs = paper_tables(tex)
    for t in tabs:
        if t["label"] not in ptabs:
            out.append((f"{t['label']}", "NOT IN PAPER", "the paper has no table with this label"))
            continue
        mine = [_norm(x) for x in t["tex"].splitlines()]
        theirs = [_norm(x) for x in ptabs[t["label"]].splitlines()]
        for i, row in enumerate(mine):
            ok = row in theirs
            out.append((f"{t['label']} row {i + 1}", "PASS" if ok else "FAIL", row if ok else f"generated: {row}"))
        extra = [r for r in theirs if r not in mine]
        if extra:
            out.append((f"{t['label']}: paper rows not generated", "FAIL", " | ".join(extra)))
    flat = _norm(strip_comments(tex))
    for title, items in secs:
        for it in items:
            if it.get("phrase"):
                ok = _norm(it["phrase"]) in flat
                out.append((f"{title}: {it['label']}", "PASS" if ok else "FAIL", it["phrase"]))
    return out
