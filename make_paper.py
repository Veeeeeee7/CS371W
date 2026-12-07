#!/usr/bin/env python3
"""Turn one run folder of run_experiments.py into the paper's tables, figures and the numbers of its text (no torch;
seconds). Every table and figure of the paper comes from here, except Table tab:metrics (definitions only) and
Figure fig:gis_maps (laid out in a GIS from the regions that export_components.py writes).

  tables   prints Tables tab:shift, tab:search, tab:regions, tab:perf, tab:models, tab:trialtests and tab:regiontests
           in the terminal and writes each as a LaTeX tabular block in the paper's format to
           <run>/paper/tables/<name>.tex
  figures  draws fig_feature_boxes.pdf (Figure fig:data), fig_maps.pdf (Figure fig:maps), fig_budgets.pdf (Figure
           fig:budgets) and fig_tradeoff.pdf (Figure fig:tradeoff) into <run>/paper/figures/, with PNG previews
  numbers  writes <run>/paper/numbers.md: the numbers of the paper's text, section by section in the paper's order,
           the choice of mu with every mu's score, and the mu sweep table behind Figure fig:tradeoff
The mu of each loss is read from the run's manifest.json (settings.mu), never assumed.

Examples:
  .venv/bin/python make_paper.py                                   # the latest complete run under results/
  .venv/bin/python make_paper.py --run results/<date>
  .venv/bin/python make_paper.py --only tables numbers            # no figures
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "aotil"))
import paper_numbers as pn  # noqa: E402

COUNTIES = Path("data/interim/gis/counties_FL.parquet")
TAG = "FL_band_AE_s0"


def latest_complete(results: Path = Path("results")) -> Path:
    runs = []
    for m in results.glob("*/manifest.json"):
        try:
            if json.loads(m.read_text()).get("complete"):
                runs.append(m.parent)
        except json.JSONDecodeError:
            continue
    if not runs:
        raise SystemExit("no complete run under results/: run `run_experiments.py --stage all` first, or pass "
                         "--run <folder> for an incomplete one")
    return max(runs, key=lambda p: (p.name, p.stat().st_mtime))


# ------------------------------------------------------------------ figures
def figures(R: dict, run: Path, counties: Path) -> list[str]:
    import figures as fg
    import fig_feature_boxes as ffb
    import fig_tradeoff
    import graph
    from search import unit_name
    out_dir = run / "paper" / "figures"
    lines, made = [], []
    if R["data"] is not None and (run / "data" / "figure1.parquet").exists():
        d = pd.read_parquet(run / "data" / "figure1.parquet")
        d["wetness"] = d.wetindexcat / 100            # StreamCat serves the index times 100
        groups = {k: d[d.set == k] for k in ("Train", "ID test", "OOD")}
        ffb.draw(groups, [int(c) for c in R["data"]["landcover_top7"]], out_dir / "fig_feature_boxes.pdf",
                 out_dir / "fig_feature_boxes.png")
        made.append(out_dir / "fig_feature_boxes.pdf")
    else:
        lines.append("fig_feature_boxes: skipped (run `run_experiments.py --stage data`)")
    masks_path = run / "smooth" / "masks.npz"
    mu = pn.run_mu(R)
    want = (unit_name("oodselect", 0, pn.REPORTED_S), unit_name("gtv", mu["GTV"], pn.REPORTED_S) + "+smoothing")
    m = np.load(masks_path) if masks_path.exists() else None
    if m is not None and all(k in m.files for k in want) and (run / "zoo" / f"{TAG}.npz").exists():
        z = np.load(run / "zoo" / f"{TAG}.npz", allow_pickle=True)
        lon, lat, tiles = np.asarray(z["lon"], float), np.asarray(z["lat"], float), np.asarray(z["tile_50km"]).astype(str)
        A = graph.build_adjacency(lon, lat, k=10)
        panels = []
        for key, title in zip(want, ("(a) OODSelect", "(b) GTV + smoothing")):
            mask = np.unpackbits(m[key])[: int(m["d"])].astype(bool)
            comp, sizes = graph.component_labels(mask, A)
            panels.append((title, pd.DataFrame(dict(lon=lon[mask], lat=lat[mask], component=comp,
                                                    in_component=sizes[comp] >= pn.C_MIN))))
        lines += fg.fig_maps(counties, (lon, lat), sorted(set(tiles)), panels, out_dir / "fig_maps.pdf",
                             out_dir / "fig_maps.png")
        made.append(out_dir / "fig_maps.pdf")
    else:
        lines.append(f"fig_maps: skipped (needs the searches {want[0]} and {want[1].split('+')[0]} and "
                     f"`--stage smooth`)")
    bg = pn.budget_grid(R)
    if bg is not None and pn.budget_numbers(R) is not None:
        fg.fig_budgets(bg, out_dir / "fig_budgets.pdf", out_dir / "fig_budgets.png")
        made.append(out_dir / "fig_budgets.pdf")
    else:
        n = 0 if bg is None else len(bg[~bg.smoothing])
        lines.append(f"fig_budgets: skipped (budget grid incomplete: {n} of 39 searches; run "
                     f"`run_experiments.py --stage search smooth`)")
    sw = pn.mu_sweep(R)
    if sw and sw["complete"] and len(sw["reference"]) == 2:
        fig_tradeoff.draw(R["subsets"], {"Laplacian": mu["Laplacian"], "GTV": mu["GTV"]},
                          out_dir / "fig_tradeoff.pdf", out_dir / "fig_tradeoff.png")
        made.append(out_dir / "fig_tradeoff.pdf")
    else:
        lines.append("fig_tradeoff: skipped (mu sweep incomplete; run `run_experiments.py --stage search smooth`)")
    for f in made:
        lines.append(f"drew {f} and {f.with_suffix('.png')}")
    return lines


# ------------------------------------------------------------------ numbers.md
def md_table(df: pd.DataFrame) -> list[str]:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return out


def mu_sweep_md(R) -> list[str]:
    sw = pn.mu_sweep(R)
    if not sw:
        return ["## The mu sweep", "", "Not in this run (run `run_experiments.py --stage search smooth`).", ""]
    mu = pn.run_mu(R)
    rows = []
    t = sw["table"]
    ref = sw["reference"]
    for sm in (False, True):
        if sm in ref.index:
            x = ref.loc[sm]
            rows.append(dict(loss="OODSelect", mu="0", smoothing="yes" if sm else "no", r_val=f"{x.r_val:+.3f}",
                             corr_te=f"{x.r_te:+.3f} [{x.ci_lo:+.2f}, {x.ci_hi:+.2f}]", purity=f"{x.purity:.3f}",
                             comps=f"{int(x.components)} ({int(x.comp_points)})",
                             score=f"{x.purity - x.r_val:.3f}", chosen=""))
        for loss in ("Laplacian", "GTV"):
            for _, x in t[(t.search == loss) & (t.smoothing == sm)].sort_values("mu").iterrows():
                rows.append(dict(loss=loss, mu=f"{x.mu:g}", smoothing="yes" if sm else "no", r_val=f"{x.r_val:+.3f}",
                                 corr_te=f"{x.r_te:+.3f} [{x.ci_lo:+.2f}, {x.ci_hi:+.2f}]", purity=f"{x.purity:.3f}",
                                 comps=f"{int(x.components)} ({int(x.comp_points)})",
                                 score=f"{x.purity - x.r_val:.3f}",
                                 chosen="chosen" if sm and np.isclose(x.mu, mu[loss]) else ""))
    out = ["## The mu sweep at S = 500 (the data of Figure fig:tradeoff)", "",
           f"The run's mu: Laplacian {mu['Laplacian']:g}, GTV {mu['GTV']:g}, chosen on the rows with smoothing from "
           f"r_val and purity only (see \"The choice of mu\" above). r_val: the correlation on the 58 validation "
           f"models; corr_te: on the 58 test models, with its Fisher 95% interval (never used for the choice); "
           f"purity; # Comps (points they hold); score = purity - r_val.", ""]
    return out + md_table(pd.DataFrame(rows)) + [""]


def write_numbers(R, run: Path) -> Path:
    man = R.get("manifest") or {}
    out = [f"# The numbers of the paper's text, from `{run}`", "",
           f"Written {dt.datetime.now():%Y-%m-%d %H:%M} by make_paper.py from the run of git commit "
           f"`{man.get('git', {}).get('commit', '?')[:10]}`, section by section in the paper's order. A value is "
           f"printed as the paper prints it, with more digits where that helps to check its rounding. The tables are "
           f"in `{run}/paper/tables/`.", ""]
    missing = pn.missing_stages(R)
    if missing:
        out += [f"Missing stages (their numbers are left out): {', '.join(missing)}.", ""]
    for title, items in pn.numbers(R):
        out += [f"## {title}", ""]
        out += [f"- {it['label']}: **{it['value']}**" for it in items]
        out.append("")
    out += mu_sweep_md(R)
    path = run / "paper" / "numbers.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    return path


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="run folder (default: the latest complete one under results/)")
    ap.add_argument("--only", nargs="+", choices=["tables", "figures", "numbers"],
                    help="only these parts (default all three)")
    ap.add_argument("--counties", type=Path, default=COUNTIES, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    run = a.run or latest_complete()
    if not (run / "manifest.json").exists():
        raise SystemExit(f"{run} is not a run folder (no manifest.json): run `run_experiments.py --out {run}` first")
    parts = a.only or ["tables", "figures", "numbers"]
    R = pn.load(run)
    print(f"make_paper: run {run}" + (f" (missing stages: {', '.join(pn.missing_stages(R))})"
                                      if pn.missing_stages(R) else ""))
    written = []
    if "tables" in parts:
        tdir = run / "paper" / "tables"
        tdir.mkdir(parents=True, exist_ok=True)
        for t in pn.tables(R):
            print()
            print(pn.render(t))
            (tdir / f"{t['name']}.tex").write_text(t["tex"] + "\n")
            written.append(tdir / f"{t['name']}.tex")
    if "figures" in parts:
        print()
        for line in figures(R, run, a.counties):
            print(line)
    if "numbers" in parts:
        written.append(write_numbers(R, run))
    print("\nwrote:")
    for p in written:
        print(f"  {p}")
    if "figures" in parts:
        print(f"  {run / 'paper' / 'figures'}/ (PDF and PNG)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
