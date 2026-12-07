#!/usr/bin/env python3
"""The paper's tables and the numbers of its text, from one run folder of run_experiments.py: no torch, no new
computation beyond counts and arithmetic on the stored results. make_paper.py calls it.

  load(run)        the stage outputs of a run folder (a missing one reads as None)
  tables(R)        Tables tab:shift, tab:search, tab:regions, tab:perf, tab:models, tab:trialtests and
                   tab:regiontests, each as the paper's LaTeX tabular block (leading zeros, $-$ signs, \\quad +
                   smoothing rows, # Comps cells like 7 (383)) and as plain-text rows for the terminal
  numbers(R)       the numbers of the paper's text, section by section in the paper's order, each with a label that
                   says what it is
  run_mu(R)        the mu of each loss, from the run's manifest
  mu_sweep(R)      the mu sweep at S = 500 (loss x mu, alone and + smoothing), the data of Figure fig:tradeoff
  mu_choice(R)     the rule that chooses mu (mu_select.choose), applied to the run's own mu sweep
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mu_select  # noqa: E402

REPORTED_S, C_MIN = 500, 20
SEARCHES = ("OODSelect", "Laplacian", "GTV")
SEARCH_ROWS = [("OODSelect", "OODSelect", False), (r"\quad + smoothing", "OODSelect", True),
               ("Laplacian", "Laplacian", False), (r"\quad + smoothing", "Laplacian", True),
               ("GTV", "GTV", False), (r"\quad + smoothing", "GTV", True)]
# Table tab:models: each family's grid (zoo.GRIDS) as the table prints it, in its row order.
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
QUARTER_LABELS = {"Weakest 25%": "Weakest", "Second 25%": "Second", "Third 25%": "Third", "Strongest 25%": "Strongest",
                  "All models": "All models"}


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
    """0.523 -> '52%'."""
    return f"{100 * x:.{nd}f}%"


def thousands(n: int) -> str:
    return f"{int(n):,}"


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
             subsets=csv("smooth/subsets.csv"),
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
    need = dict(zoo="zoo", data="data", shift="shift", subsets="smooth", components="regions", match="match",
                trial_tests="trial_tests", perf_strength="perf", region_tests="region_tests")
    return [stage for key, stage in need.items() if R.get(key) is None]


def run_mu(R) -> dict:
    """The mu of each loss (settings.mu of the run's manifest); OODSelect is mu = 0."""
    mu = ((R.get("manifest") or {}).get("settings") or {}).get("mu")
    if mu is None:
        raise ValueError("the run's manifest.json records no mu (settings.mu)")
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
            tex_rows.append(f"{label} & missing & missing & missing \\\\")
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


def fmt_p(p: float) -> str:
    """Three decimals with a leading zero; below 0.001 as $<$0.001."""
    return "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.0005 else f"{p:.3f}")


def fmt_signed(x: float) -> str:
    return ("$-$" if x < 0 else "") + f"{abs(x):.2f}"


def latex_trialtests(table: pd.DataFrame) -> str:
    """Table tab:trialtests: purity and corr_te as median [first quartile, third quartile] and the Holm-adjusted p of
    the test that GTV + smoothing has the higher purity (-- on its own row)."""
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


POOL_NAMES = {"Other Zone A": "other Zone A", "Zone AE": "Zone AE"}    # as Table tab:regiontests heads the pools


def latex_regiontests(t: pd.DataFrame) -> str:
    """Table tab:regiontests: two blocks (label disagreement eta, unmatched share); per region and for all regions,
    the observed value and, for each pool, the median of the random regions with their 95% range and the p-value
    (Holm-adjusted across the regions; the All regions row's is uncorrected). Two decimals for the shares, three for
    the p-values, leading zeros."""
    from region_tests import METRICS, POOLS

    def p(x):
        return "$<$0.001" if x < 0.0005 else f"{x:.3f}"
    pools = " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{Random regions of {POOL_NAMES[x]}}}}}" for x in POOLS)
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule", rf" & & {pools} \\", r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"\textbf{Region} & \textbf{Observed} & \textbf{Median [95\% range]} & $\boldsymbol{p}$ & "
             r"\textbf{Median [95\% range]} & $\boldsymbol{p}$ \\"]
    titles = dict(eta=r"Label disagreement $\eta$", unmatched="Unmatched share")
    for metric in METRICS:
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{titles[metric]}}}}} \\"]
        g = t[t.metric == metric]
        a = g[g.pool == POOLS[0]].reset_index(drop=True)
        e = g[g.pool == POOLS[1]].reset_index(drop=True)
        for (_, x), (_, y) in zip(a.iterrows(), e.iterrows()):
            px, py = (x.p_raw, y.p_raw) if x.kind == "pooled" else (x.p_holm, y.p_holm)
            lines.append(f"{x.region} & {x.observed:.2f} & {x.null_median:.2f} [{x.null_lo:.2f}, {x.null_hi:.2f}] & "
                         f"{p(px)} & {y.null_median:.2f} [{y.null_lo:.2f}, {y.null_hi:.2f}] & {p(py)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_trialtests(R):
    """Table tab:trialtests from tests/trial_tests.csv (aotil/trial_tests.py): the K best trials of each search,
    purity and corr_te as median [interquartile range], the Holm p of the purity tests."""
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
                head=["Points", "Purity", "corr_te", "p (Holm)"], rows=rows, tex=latex_trialtests(t))


def table_regiontests(R):
    """Table tab:regiontests from region_tests/region_tests.csv (aotil/region_tests.py)."""
    from region_tests import METRICS, POOLS
    t = R["region_tests"]
    rows = []
    for metric in METRICS:
        g = t[t.metric == metric]
        a, e = (g[g.pool == pool].reset_index(drop=True) for pool in POOLS)
        rows.append(None)
        for (_, x), (_, y) in zip(a.iterrows(), e.iterrows()):
            px, py = (x.p_raw, y.p_raw) if x.kind == "pooled" else (x.p_holm, y.p_holm)
            rows.append([f"{metric}: {x.region}", f"{x.observed:.2f}",
                         f"{x.null_median:.2f} [{x.null_lo:.2f}, {x.null_hi:.2f}]", f"{px:.3f}",
                         f"{y.null_median:.2f} [{y.null_lo:.2f}, {y.null_hi:.2f}]", f"{py:.3f}"])
    return dict(name="tab_regiontests", label="tab:regiontests",
                title=f"Table tab:regiontests: each region against {int(R['region_tests_summary']['draws']):,} random "
                      f"regions of the same size (p: Holm across the regions; none for All regions)",
                head=["Region", "Observed", f"{POOLS[0]}: median [95%]", "p",
                      f"{POOLS[1]}: median [95%]", "p"], rows=rows[1:], tex=latex_regiontests(t))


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


# ------------------------------------------------------------------ the mu sweep and the choice of mu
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
    """The rule that chooses mu (mu_select.choose: per loss, the mu whose search with smoothing has the largest
    purity - r_val), applied to the run's own mu sweep: the mu it picks per loss, every mu's score, and whether the
    picks are the run's mu. None while the sweep is incomplete."""
    sw = mu_sweep(R)
    if not sw or not sw["complete"]:
        return None
    out = mu_select.choose(R["subsets"])
    used = run_mu(R)
    out["run_mu"] = dict(laplacian=used["Laplacian"], gtv=used["GTV"])
    out["reproduces"] = out["mu"] == out["run_mu"]
    return out


# ------------------------------------------------------------------ the numbers of the text
def numbers(R) -> list[tuple[str, list[dict]]]:
    """(section, items) in the paper's order; item = dict(label, value), the value as the paper prints it (with more
    digits where that helps to check its rounding)."""
    secs = []

    def item(label, value):
        return dict(label=label, value=value)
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
            item("models; regions found", f"{z['kept']}; {len(reg)}"),
            item("the regions' label disagreement with similar Zone AE points (pooled eta)",
                 f"{pct(pooled.eta)} ({pooled.eta:.3f})"),
            item("OODSelect at S = 500: corr_te; components", f"{ood.r_te:+.2f}; {int(ood.components)}"),
            item("GTV + smoothing at S = 500: points in regions; regions; corr_te",
                 f"{int(gsm.comp_points)} of {S}; {int(gsm.components)}; {gsm.r_te:+.2f}"),
            item("pooled eta: the regions; the Zone AE baseline", f"{pooled.eta:.3f}; {base.eta:.3f}"),
        ]))

    # ---------------------------------------------------------------- Experiments
    if d and z:
        sets, v, t50 = d["sets"], d["variogram"], d["tiles"]["50km"]
        it = [item("points kept", thousands(d["points"])),
              item("points by zone and label", ", ".join(f"{k} {n:,}" for k, n in d["points_by_zone_label"].items())),
              item("50 km tiles", str(t50["tiles"])),
              item("median variogram range (km)", f"{v['median_km']:.0f} ({v['median_km']:.1f})"),
              item("test tiles", str(t50["test_tiles"])),
              item("model inputs (after one-hot encoding)", str(z["n_inputs"])),
              item("training / ID test / OOD points", f"{z['n_train']:,} / {z['n_id']:,} / {z['n_ood']:,}"),
              item("flood shares (training, ID test, OOD)", ", ".join(share(sets[k]["flood_share"]) for k in SETS))]
        fs = set_stats(R)
        if fs:
            co, dev = fs["coast_km"], fs["developed"]
            it += [item("share of developed land, NLCD 21 to 24 (training, ID test, OOD)",
                        ", ".join(f"{dev[k]:.3f}" for k in SETS)),
                   item("median distance to the coast, km (ID test, OOD; training)",
                        f"{co['ID test']:.1f}, {co['OOD']:.1f}; {co['Train']:.1f}"),
                   item("points with a missing value (three sets)", f"{100 * fs['any_missing']:.2f}%")]
        it.append(item("Figure fig:data: the seven most common land cover classes",
                       ", ".join(f"{NLCD_NAMES.get(c, '?')} ({c})" for c in d["landcover_top7"])))
        secs.append(("Experiments: Data Construction (Sampling, Split, Data statistics, Figure fig:data)", it))
    if d and z and s and mu and m:
        it = [item("S as a share of the OOD points", f"{100 * S / m:.2f}%"),
              item("k of the KNN graph", str(st.get("knn"))),
              item("median distance to the 10th nearest neighbour (Zone A test points), km",
                   f"{d['median_10nn_km']:.3f}"),
              item("smallest component c", str(st.get("c"))),
              item("purity of a random subset, S / m", f"{S / m:.4f}"),
              item("mu grid", ", ".join(f"{x:g}" for x in st.get("mu_grid", []))),
              item("mu (Laplacian, GTV)", f"{mu['Laplacian']:g}, {mu['GTV']:g}"),
              item("N, model families", f"{z['kept']}, {len(z['families'])}")]
        if R.get("models") is not None:
            a = R["models"].acc_id
            it.append(item("range of pooled ID accuracy over the N models", f"{a.min():.4f} to {a.max():.4f}"))
        it.append(item("selection / validation / test models",
                       f"{z['n_selection']} / {z['n_validation']} / {z['n_test']}"))
        secs.append(("Experiments: Experiment Settings (Search, Purity, Regularization weight, Models)", it))
    if R["match_summary"]:
        ms = R["match_summary"]
        secs.append(("Experiments: Region Analysis (Matching)", [
            item("matches per point, at most", str(ms["max_matches"])),
            item("Zone AE points without a match at the caliper", f"{100 - ms['caliper_pct']:g}%"),
            item("caliper eps, q", f"{ms['eps']:.4f}, {ms['q']}"),
        ]))

    # ---------------------------------------------------------------- Results
    if s:
        a, u, f = (s["metrics"][k] for k in ("acc", "auc", "f1"))
        secs.append(("Results: Aggregation hides the shift (Table tab:shift)", [
            item("pooled Delta (accuracy, AUROC, F1)", ", ".join(gap(x["pooled_delta"], 3, False) for x in (a, u, f))),
            item("tiles where the models do worse on Zone A (accuracy, AUROC, F1)",
                 ", ".join(f"{x['tiles_worse']}/{x['n_tiles']} = {pct(x['tiles_worse'] / x['n_tiles'])}"
                           for x in (a, u, f))),
            item("Wilcoxon p, Holm-adjusted (AUROC, F1, accuracy)",
                 f"{u['holm_p']:.4f}, {f['holm_p']:.4f}, {a['holm_p']:.4f}"),
            item("Wilcoxon p, raw (accuracy, AUROC, F1)",
                 f"{a['wilcoxon_p']:.4f}, {u['wilcoxon_p']:.4f}, {f['wilcoxon_p']:.4f}"),
            item("Table tab:shift caption: test tiles (for AUROC)", f"{a['n_tiles']} ({u['n_tiles']})"),
        ]))
    if have and s:
        n_t = s["metrics"]["acc"]["n_tiles"]
        best = max(rows, key=lambda k: rows[k].purity)
        it = [item("corr_te on all Zone A", sgn(s["corr_te_all"], 2, False)),
              item("OODSelect: corr_te", f"{ood.r_te:+.2f}"),
              item("OODSelect: test tiles its points fall in; components", f"{int(ood.tiles)} of {n_t}; "
                                                                           f"{int(ood.components)}"),
              item("the highest purity of Table tab:search; GTV + smoothing's points in components; components",
                   f"{best[0]}{' + smoothing' if best[1] else ''}; {int(gsm.comp_points)} of {S}; "
                   f"{int(gsm.components)}")]
        if tt:
            it.append(item("GTV + smoothing's purity against every other search over the K best trials: K; the "
                           "largest Holm p", f"{tt['k']}; {tt['p_max']:.2e}"))
        it += [item("corr_te: GTV + smoothing; OODSelect", f"{gsm.r_te:+.2f}; {ood.r_te:+.2f}"),
               item("Table tab:search caption: mu (Laplacian, GTV)", f"{mu['Laplacian']:g}, {mu['GTV']:g}")]
        secs.append(("Results: OODSelect inverts the correlation; Spatial regularization forces the subset into "
                     "regions (Table tab:search, Figure fig:maps)", it))
    if match is not None and reg is not None:
        it = [item("unmatched share: all regions, largest region's, Zone AE baseline, Other Zone A",
                   f"{pooled.unmatched:.4f}, {reg.unmatched.max():.4f}, {base.unmatched:.4f}, {other.unmatched:.4f}"),
              item("eta: all regions; by region; Zone AE baseline, Other Zone A",
                   f"{pooled.eta:.3f}; " + ", ".join(f"{x['name']} {x.eta:.3f}" for _, x in reg.iterrows())
                   + f"; {base.eta:.3f}, {other.eta:.3f}"),
              item("Table tab:regions caption: regions", str(len(reg))),
              item("flood share of the points / of their matches",
                   "; ".join(f"{x['name']} {x.pos_points:.2f} / {x.pos_matches:.2f}" for _, x in reg.iterrows())
                   + f"; all regions {pooled.pos_points:.2f} / {pooled.pos_matches:.2f}; Other Zone A "
                     f"{other.pos_points:.2f} / {other.pos_matches:.2f}; baseline {base.pos_points:.2f} / "
                     f"{base.pos_matches:.2f}")]
        if rt:
            sig = rt["eta_significant_both"]
            it += [item("random regions per region", f"{rt['draws']:,}"),
                   item("unmatched share against random regions: the smallest p (Holm across the regions, raw for "
                        "all regions; both pools)", f"{rt['unmatched_p_min']:.3f}"),
                   item("eta of all regions against random regions: p (Zone AE, Other Zone A)",
                        f"{rt['eta_pooled_p']['Zone AE']:.4f}, {rt['eta_pooled_p']['Other Zone A']:.4f}"),
                   item("regions above both pools' null medians; regions significant (Holm) against both pools",
                        f"{rt['eta_above_both']} of {len(reg)}; {', '.join(sig) or 'none'}")]
        secs.append(("Results: Concept shift without covariate shift (Tables tab:regions, tab:regiontests)", it))

    # ---------------------------------------------------------------- Analysis
    ps = R.get("perf_strength")
    if ps is not None:
        secs.append(("Analysis: Performance Analysis (Table tab:perf)", perf_items(ps, item)))
    bn = budget_numbers(R)
    if bn:
        secs.append(("Analysis: Sensitivity Analysis (Figure fig:budgets)", [
            item("budgets", ", ".join(f"{x:,}" for x in bn["budgets"])),
            item("pairs of search and budget where smoothing raises purity / corr_te",
                 f"{bn['raises_purity']} / {bn['raises_r_te']} of {bn['pairs']}"),
            item("largest budget up to which Laplacian + smoothing keeps corr_te within 0.05 of its value at S = 500",
                 f"{bn['lap_sm_holds_to']:,}"),
            item("corr_te by budget, alone", bn["r_plain"]),
            item("corr_te by budget, + smoothing", bn["r_smoothed"]),
            item("purity by budget, alone", bn["p_plain"]),
            item("purity by budget, + smoothing", bn["p_smoothed"]),
        ]))
    if have:
        it = [item("purity, alone -> + smoothing (Table tab:search)",
                   "; ".join(f"{n} {share(rows[(n, False)].purity)} -> {share(rows[(n, True)].purity)}"
                             for n in SEARCHES)),
              item("corr_te, alone -> + smoothing (Table tab:search)",
                   "; ".join(f"{n} {rows[(n, False)].r_te:+.2f} -> {rows[(n, True)].r_te:+.2f}" for n in SEARCHES))]
        sm = smoothing_numbers(R)
        if sm:
            it.append(item("paired trials where smoothing raises purity - corr_te; the largest Holm p (one-sided "
                           "Wilcoxon)", f"{sm['raised']} of {sm['n']}; {sm['p_max']:.2e}"))
            it.append(item("by search: paired trials raised, p", "; ".join(
                f"{r.search} {int(r.n_raised)} of {int(r.n)}, p {r.p_raw:.2e} (Holm {r.p_holm:.2e})"
                for r in sm["table"].itertuples())))
        secs.append(("Analysis: Ablation", it))
    gis = gis_numbers(R)
    if gis:
        w, o = gis["wetland"], gis["other"]
        it = [item("points and regions inspected", f"{gis['points']}, {gis['regions']}"),
              item("wetland regions (most points on NLCD 90 or 95): regions; points; share",
                   f"{', '.join(w['names'])}; {w['points']} of {gis['points']}; {pct(w['points'] / gis['points'], 1)}"),
              item("wetland share by region", ", ".join(f"{n} {gis['wetland_share'][n]:.3f}" for n in gis["names"])),
              item("flood share by region", ", ".join(f"{n} {gis['flood_share'][n]:.3f}" for n in gis["names"])),
              item("non-flood points by region", ", ".join(f"{n} {gis['nonflood'][n]} of {gis['size'][n]}"
                                                           for n in gis["names"]))]
        if o["names"]:
            it.append(item("the other regions: points; share; share on cultivated crops (NLCD 82)",
                           f"{', '.join(o['names'])}; {o['points']}; {pct(o['points'] / gis['points'], 1)}; "
                           + ", ".join(f"{n} {pct(gis['crops'][n], 1)}" for n in o["names"])))
        secs.append(("Analysis: GIS Error Analysis", it))

    # ---------------------------------------------------------------- Appendix A
    if d and z:
        v, t110 = d["variogram"], d["tiles"]["110km"]
        r = pd.Series(v["ranges_km"])
        near, far = r[r <= 50], r[r > 50].sort_values(ascending=False)
        it = []
        if R.get("variogram_summary"):
            it.append(item("variogram sample (points)", f"{R['variogram_summary']['sample']:,}"))
        it += [item("features within 50 km: count, range (km); all features: count, median",
                    f"{len(near)}, {near.min():.1f} to {near.max():.1f}; {len(r)}, {v['median_km']:.1f}"),
               item("features beyond 50 km (km); test tiles of 110 km tiles",
                    ", ".join(f"{FEATURE_NAMES.get(k, k)} {x:.1f}" for k, x in far.items()) + f"; {t110['test_tiles']}"),
               item("training tiles; those holding Zone AE points", f"{z['train_tiles']}; {z['train_tiles_with_points']}")]
        fs = set_stats(R)
        if fs:
            mi = fs["missing"]
            never = [k for k, x in mi.items() if x == 0]
            per = fs["any_missing_by_set"]
            it += [item("missing over the three sets: soil flood frequency, fluvial class",
                        f"{100 * mi['soil_floodfreq']:.2f}%, {100 * mi['soil_fluvclass']:.2f}%"),
                   item("missing: topographic wetness, height above the nearest drainage; features never missing",
                        f"{100 * mi['wetindexcat']:.2f}%, {100 * mi['hand']:.3f}%; {len(never)}"),
                   item("points with a missing value (ID test; training, OOD)",
                        f"{100 * per['ID test']:.2f}%; {100 * per['Train']:.2f}%, {100 * per['OOD']:.2f}%")]
        if R["match_summary"]:
            it.append(item("Zone AE test points left out of the matching (a numeric feature missing)",
                           str(R["match_summary"]["pool_dropped"])))
        secs.append(("Appendix A: Tile Size, Missing Values", it))

    # ---------------------------------------------------------------- Appendix B
    if z:
        pk = man.get("packages") or {}
        it = []
        if d:
            it.append(item("features, training points", f"{len(d['features'])}, {z['n_train']:,}"))
        it += [item("scikit-learn, XGBoost versions", f"{pk.get('scikit-learn')}, {pk.get('xgboost')}"),
               item("settings, degenerate, duplicates, N",
                    f"{z['settings']}, {z['degenerate']}, {z['duplicate']}, {z['kept']}")]
        if st:
            it.append(item("trials, steps, patience", f"{st.get('trials')}, {st.get('max_steps')}, {st.get('patience')}"))
            ranges = [st.get(k) for k in ("lambda_range", "lr_range", "eta_min_range", "tau_range", "W_range")]
            if all(x is not None for x in ranges):
                it.append(item("search ranges: lambda, initial and minimum learning rate, tau, W",
                               ", ".join(str(x) for x in ranges)))
        ch = mu_choice(R)
        if ch:
            best = {k: sorted(ch["scores"][k], key=lambda x: -x["score"]) for k in ("laplacian", "gtv")}
            l1, l2 = best["laplacian"][0], best["laplacian"][1]
            it += [item("highest scores: mu (Laplacian, GTV)", f"{l1['mu']:g}, {best['gtv'][0]['mu']:g}"),
                   item("Laplacian: the runner-up mu and its score against the chosen one",
                        f"mu {l2['mu']:g}: {l2['score']:.4f} vs {l1['score']:.4f}")]
        if pk.get("python") and pk.get("torch") and pk.get("optuna"):
            it.append(item("Python, PyTorch, Optuna", f"{pk['python']}, {pk['torch']}, {pk['optuna']}"))
        it.append(item("time to fit the settings (s)", f"{z['fit_secs']:.1f}"))
        rtm = R.get("runtime")
        if rtm is not None and mu:
            srch = rtm[(rtm.what == "search") & (rtm.S == S)]
            mins = {}
            for n in SEARCHES:
                g = srch[(srch.method == n.lower()) & np.isclose(srch.mu, mu[n])]
                if len(g):
                    mins[n] = float(g.minutes.iloc[0])
            if mins:
                it.append(item("minutes of each search at S = 500 (its trials)",
                               ", ".join(f"{n} {x:.2f}" for n, x in mins.items())))
            smo = rtm[rtm.what.str.startswith("smoothing stage")]
            if len(smo):
                it.append(item("seconds of the smoothing stage (every subset of the run)", f"{float(smo.secs.iloc[0]):.1f}"))
        seed = re.search(r"random_state=(\d+)", str(st.get("model_split", "")))
        if seed and st.get("cell_seed") is not None:
            it.append(item("seeds: tiles, search; model split", f"{st['cell_seed']}, {st.get('search_seed')}; "
                                                               f"{seed.group(1)}"))
        if have:
            it += [item("Model development: OODSelect's purity alone -> + smoothing; + smoothing's points in "
                        "components", f"{share(ood.purity)} -> {share(osm.purity)}; {int(osm.comp_points)} of {S}"),
                   item("Model development: Laplacian (alone): points in components; corr_te",
                        f"{int(lap.comp_points)}; {lap.r_te:+.2f}"),
                   item("Model development: GTV (alone): points in components; components; corr_te",
                        f"{int(gtv.comp_points)}; {int(gtv.components)}; {gtv.r_te:+.2f}"),
                   item("Model development: GTV + smoothing: purity; points in components; components",
                        f"{share(gsm.purity)}; {int(gsm.comp_points)}; {int(gsm.components)}")]
        secs.append(("Appendix B: Model Grids, Search Settings, Regularization Weight, Run Times, Model Development",
                     it))

    # ---------------------------------------------------------------- Appendix C
    it = []
    if tt and have:
        it += [item("best trials per search (K)", str(tt["k"])),
               item("tests under Holm's correction", str(tt["n_tests"])),
               item("GTV + smoothing: trials that invert; their median corr_te; the reported trial's corr_te",
                    f"{tt['negative']} of {tt['n']}; {tt['r_te_median']:.3f}; {gsm.r_te:.3f}")]
    if rt and reg is not None:
        it += [item("random regions per region; k of their graph", f"{rt['draws']:,}; {rt['knn']}"),
               item("p-value denominator (1 + random regions)", str(rt["draws"] + 1)),
               item("regions under Holm's correction; points of the All regions row", f"{len(reg)}; {int(pooled.n)}")]
    if it:
        secs.append(("Appendix C: Purity Tests, Region Tests (Tables tab:trialtests, tab:regiontests)", it))

    # ---------------------------------------------------------------- the choice of mu, in full
    ch = mu_choice(R)
    if ch:
        names = dict(laplacian="Laplacian", gtv="GTV")
        it = [item("rule", "per loss, the mu that maximizes purity - r_val of its search with smoothing (validation "
                           "models only; a tie goes to the smaller mu)"),
              item("chosen mu (Laplacian, GTV)", f"{ch['mu']['laplacian']:g}, {ch['mu']['gtv']:g}"),
              item("the rule on this run's own mu sweep picks the run's mu", str(ch["reproduces"]))]
        for loss in ("laplacian", "gtv"):
            it.append(item(f"{names[loss]} + smoothing, by mu: score (purity, r_val)", "; ".join(
                f"mu {x['mu']:g}: {x['score']:.4f} ({x['purity']:.2f}, {x['r_val']:+.2f})"
                + (" <- chosen" if x["chosen"] else "") for x in ch["scores"][loss])))
            x = pick(R, names[loss], REPORTED_S, True)
            it.append(item(f"{names[loss]} + smoothing at its chosen mu: r_val, corr_te, purity, components (points)",
                           f"{x.r_val:+.2f}, {x.r_te:+.2f}, {share(x.purity)}, {int(x.components)} "
                           f"({int(x.comp_points)})"))
        secs.append(("The choice of mu (Appendix B, Figure fig:tradeoff)", it))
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


def perf_items(t: pd.DataFrame, item) -> list[dict]:
    """The numbers of the Performance Analysis from perf/by_model_strength.csv."""
    quarters = list(QUARTER_LABELS)[:4]
    g = {m: t[t.metric == m].set_index("group") for m in ("acc", "auc", "f1")}
    weak, strong = quarters[0], quarters[3]
    names = dict(acc="accuracy", auc="AUROC", f1="F1")
    sig = [q for q in quarters if all(g[m].loc[q, "holm_p_quarters"] <= 0.05 for m in g)]
    p_strong = max(g[m].loc[strong, "holm_p_quarters"] for m in g)
    n_all = int(g["acc"].loc["All models", "n_models"])
    items = [
        item("models per quartile (by pooled ID accuracy, weakest first)",
             ", ".join(str(int(g["acc"].loc[q, "n_models"])) for q in quarters)),
        item("Table tab:perf caption: models", str(n_all)),
        item("tiles (accuracy and F1, AUROC)", f"{int(g['acc'].n_tiles.iloc[0])}, {int(g['auc'].n_tiles.iloc[0])}"),
        item("accuracy Delta by quartile (weakest first)",
             ", ".join(gap(g["acc"].loc[q, "delta"], 3, False) for q in quarters)),
        item("weakest quartile: share of its models less accurate on Zone A",
             f"{100 * g['acc'].loc[weak, 'models_worse']:.1f}%"),
        item("strongest quartile: models; share worse on Zone A (accuracy, AUROC, F1)",
             f"{int(g['acc'].loc[strong, 'n_models'])}; "
             + ", ".join(f"{g[m].loc[strong, 'models_worse']:.2f}" for m in g)),
        item("quartiles significant in all three metrics (Wilcoxon over the tiles, Holm over the four quartiles, "
             "p <= 0.05); the strongest's largest Holm p",
             f"{', '.join(QUARTER_LABELS[q] for q in sig) or 'none'}; {p_strong:.4f}"),
        item("per-tile ID accuracy: second and strongest quartile",
             f"{g['acc'].loc[quarters[1], 'id']:.3f}, {g['acc'].loc[strong, 'id']:.3f}"),
        item("per-tile OOD accuracy by quartile (weakest first)",
             ", ".join(f"{g['acc'].loc[q, 'ood']:.3f}" for q in quarters)),
    ]
    for m in g:
        items.append(item(f"{names[m]}: Delta [95% CI], tiles worse, Wilcoxon p, Holm p, models worse, by quartile",
                          "; ".join(f"{QUARTER_LABELS[q]} {gap(r.delta, 3, False)} [{gap(r.ci_lo, 3, False)}, "
                                    f"{gap(r.ci_hi, 3, False)}], {int(r.tiles_worse)}/{int(r.n_tiles)}, "
                                    f"{r.wilcoxon_p:.4f}, {r.holm_p_quarters:.4f}, {r.models_worse:.2f}"
                                    for q, r in g[m].loc[quarters].iterrows())))
    return items


def budget_numbers(R) -> dict | None:
    """The numbers of the Sensitivity Analysis on the budget grid (13 budgets, each search at its chosen mu, alone and
    + smoothing). Laplacian + smoothing "holds its inversion" up to a budget when, from S = 500 to that budget, its
    corr_te stays within 0.05 of its value at S = 500."""
    t = budget_grid(R)
    if t is None or t.empty:
        return None
    if not all(len(t[(t.search == s) & (t.smoothing == sm)]) == 13 for s in SEARCHES for sm in (False, True)):
        return None
    r = {sm: t[t.smoothing == sm].pivot(index="S", columns="search", values="r_te") for sm in (False, True)}
    pu = {sm: t[t.smoothing == sm].pivot(index="S", columns="search", values="purity") for sm in (False, True)}
    budgets = sorted(r[False].index)
    ref = r[True].loc[REPORTED_S, "Laplacian"]
    holds = REPORTED_S
    for b in [x for x in budgets if x > REPORTED_S]:
        if r[True].loc[b, "Laplacian"] > ref + 0.05:
            break
        holds = b

    def table(x, fmt):
        return "; ".join(f"S={b}: " + ", ".join(f"{s} {x.loc[b, s]:{fmt}}" for s in SEARCHES) for b in budgets)
    return dict(budgets=budgets, pairs=int(r[False].size),
                raises_purity=int((pu[True] > pu[False]).sum().sum()), raises_r_te=int((r[True] > r[False]).sum().sum()),
                lap_sm_holds_to=int(holds), r_plain=table(r[False], "+.2f"), r_smoothed=table(r[True], "+.2f"),
                p_plain=table(pu[False], ".2f"), p_smoothed=table(pu[True], ".2f"))
