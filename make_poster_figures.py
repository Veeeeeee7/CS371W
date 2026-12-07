#!/usr/bin/env python3
"""Draw the poster's data figures from one run folder of run_experiments.py (no torch; seconds).

The poster compares OODSelect with the run's analyzed method, GTV + smoothing, both at S = 500 (GTV at the run's mu,
read from its manifest.json). The run is results/2026-11-17, the one the poster's text reports, unless --run names
another. Writes into --out (default CS371_Cho_Li/figures/, where the poster's LaTeX reads them):
  poster_maps.pdf       both subsets on Florida: the selected points, those in a region (a connected piece of at least
                        20 selected points of the 10-NN graph, as in the paper's maps figure), the 50 km test tiles,
                        and the names of the regions of GTV + smoothing
  poster_aotl.csv       accuracy on the line for the test models of the search's model split (58 of the 290): ID
                        accuracy, and OOD accuracy on all Zone A test points and on the subset of GTV + smoothing
  poster_aotl_fit.csv   the trend line of each series, fitted in probit space and mapped back to accuracy

Reads <run>/manifest.json, <run>/zoo/FL_band_AE_s0.npz, <run>/smooth/masks.npz, <run>/regions/components.csv (the
regions' names and centres) and the county outlines of the data build (data/interim/gis/counties_FL.parquet, from
pull_gis_lines.py --state FL). Every input is checked before anything is written. The labels of the 2026-11-17 run's
four regions are placed by hand; the regions of any other run are labelled in one column east of the state. The PDF
carries no creation date, so the same run gives the same bytes.

Examples:
  .venv/bin/python make_poster_figures.py                          # results/2026-11-17 into CS371_Cho_Li/figures/
  .venv/bin/python make_poster_figures.py --run results/2026-11-17 --out /tmp/poster
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "aotil"))
import graph  # noqa: E402
import search  # noqa: E402
from perf import run_mu  # noqa: E402

POSTER_RUN = Path("results/2026-11-17")      # the run the poster's text reports
FIG_DIR = Path("CS371_Cho_Li/figures")
COUNTIES = Path("data/interim/gis/counties_FL.parquet")
TAG = "FL_band_AE_s0"
REPORTED_S = 500
TILE_M = 50_000
# Label anchors on panel (b), in EPSG:5070 metres, for the 2026-11-17 run's regions (placed by hand).
SPOTS = {"Orange (north)": (1_640_000, 800_000), "Orange (south)": (1_640_000, 655_000),
         "Palm Beach": (1_640_000, 440_000), "Dixie": (1_090_000, 600_000)}

# Emory palette (brand.emory.edu) and neutrals
BLUE = "#012169"
GOLD = "#B58500"
INK = "#222222"
MUTED = "#8C8C8C"
LAND = "#EDEDED"
POOL = "#C4C4C4"


def set_font() -> str:
    """TeX Gyre Termes (the poster's Times) if present, else Times New Roman or another Times."""
    for path in (list(Path("/usr/share/texmf/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"))
                 + list(Path("/usr/local/texlive").glob("*/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"))
                 + list(Path("/Library/TeX/Root/texmf-dist/fonts/opentype/public/tex-gyre").glob("texgyretermes-*.otf"))):
        font_manager.fontManager.addfont(str(path))
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("TeX Gyre Termes", "Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"):
        if name in names:
            break
    plt.rcParams.update({"font.family": name, "mathtext.fontset": "custom", "mathtext.rm": name,
                         "mathtext.it": f"{name}:italic", "mathtext.bf": f"{name}:bold",
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    return name


def to_albers(lon, lat):
    from pyproj import Transformer
    t = Transformer.from_crs(4269, 5070, always_xy=True)
    x, y = t.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def in_regions(mask: np.ndarray, A) -> tuple[np.ndarray, int]:
    """The selected points that lie in a region (a connected piece of at least graph.C_MIN selected points of the
    kNN graph A, found as for the paper's maps figure) and the number of regions."""
    comp, sizes = graph.component_labels(mask, A)
    inside = np.zeros(len(mask), bool)
    inside[np.flatnonzero(mask)[sizes[comp] >= graph.C_MIN]] = True
    return inside, int((sizes >= graph.C_MIN).sum())


def label_spots(names, ys, east: float, bottom: float, top: float) -> dict:
    """Each region's label anchor (EPSG:5070 metres). The 2026-11-17 run's regions keep their hand-placed SPOTS. Any
    other set of regions is labelled in one column 40 km east of the state (east = its eastern edge), north to south,
    each label at its region's height where it can be: at least 110 km apart (less when that many labels would not
    fit otherwise) and between bottom and top (the state's southern and northern edges)."""
    names, ys = list(names), [float(y) for y in ys]
    if set(names) <= set(SPOTS):
        return {n: SPOTS[n] for n in names}
    order = sorted(zip(names, ys), key=lambda t: -t[1])
    gap = min(110_000, (top - bottom) / max(len(order) - 1, 1))
    ly = [min(y, top) for _, y in order]
    for i in range(1, len(ly)):                  # top down: at least `gap` below the label above
        ly[i] = min(ly[i], ly[i - 1] - gap)
    ly[-1] = max(ly[-1], bottom)
    for i in range(len(ly) - 2, -1, -1):         # bottom up: back above the bottom edge
        ly[i] = max(ly[i], ly[i + 1] + gap)
    return {n: (east + 40_000, y) for (n, _), y in zip(order, ly)}


def florida(counties_path: Path):
    import geopandas as gpd
    counties = gpd.read_parquet(counties_path).to_crs(5070)
    state = counties.dissolve()
    counties["geometry"] = counties.geometry.simplify(800)
    state["geometry"] = state.geometry.simplify(800)
    return counties, state


def blank(ax):
    ax.set_aspect("equal")
    ax.axis("off")


# ------------------------------------------------------------------ results maps
def draw_maps(counties_path: Path, out: Path, Z: dict, masks: dict, found: dict, regions: pd.DataFrame) -> None:
    """masks: OODSelect's subset, then that of GTV + smoothing; found: in_regions() of each; regions: the run's
    regions/components.csv."""
    counties, state = florida(counties_path)
    x, y = to_albers(Z["lon"], Z["lat"])
    tiles = sorted(set(np.asarray(Z["tile_50km"]).astype(str)))
    rx, ry = to_albers(regions.lon_center, regions.lat_center)

    minx, miny, maxx, maxy = state.total_bounds
    pad = 20_000
    # Physical layout (inches): both panels share one scale; panel (b) has room on the east for the
    # region labels, and the legend runs along the bottom.
    W = 19.6
    map_h, top, bottom = 5.55, 0.62, 0.72
    H = map_h + top + bottom
    scale = (maxy - miny + 2 * pad) / map_h                  # metres per inch
    wa = (maxx - minx + 2 * pad) / scale
    east, gap = 2.6, 0.3
    x0 = (W - (2 * wa + gap + east)) / 2
    fig = plt.figure(figsize=(W, H))
    y0 = bottom / H
    axes = [fig.add_axes([x0 / W, y0, wa / W, map_h / H]),
            fig.add_axes([(x0 + wa + gap) / W, y0, (wa + east) / W, map_h / H])]
    titles = ["(a) OODSelect", "(b) GTV + Smoothing (Ours)"]
    for k, (ax, key) in enumerate(zip(axes, masks)):
        counties.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6, zorder=0)
        state.boundary.plot(ax=ax, color="#9A9A9A", linewidth=0.9, zorder=1)
        ax.scatter(x, y, s=0.8, color=POOL, linewidths=0, zorder=2, rasterized=True)
        for t in tiles:
            i, j = (int(v) for v in t.split("_"))
            ax.add_patch(Rectangle((i * TILE_M, j * TILE_M), TILE_M, TILE_M, fill=False, ec="#A8A8A8",
                                   lw=0.8, zorder=3))
        sel = masks[key]
        inside, n_regions = found[key]
        other = sel & ~inside
        ax.scatter(x[other], y[other], s=26, color=GOLD, linewidths=0, zorder=4)
        ax.scatter(x[inside], y[inside], s=26, color=BLUE, linewidths=0, zorder=5)
        ax.set_xlim(minx - pad, maxx + pad + (east * scale if k == 1 else 0))
        ax.set_ylim(miny - pad, maxy + pad)
        blank(ax)
        ty = (map_h + top - 0.12) / map_h
        t = ax.text(0.0, ty, titles[k], transform=ax.transAxes, fontsize=30, fontweight="bold", color=INK,
                    ha="left", va="top")
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transAxes.inverted())
        count = f"{n_regions} region{'' if n_regions == 1 else 's'}"
        ax.text(bb.x1 + 0.2 / (wa + (east if k else 0)), ty, count, transform=ax.transAxes, fontsize=28,
                color="#444444", ha="left", va="top")
        print(f"{key}: {sel.sum()} selected, {inside.sum()} in {count}")
    # region labels on (b)
    ax = axes[1]
    spots = label_spots(regions["name"], ry, maxx, miny, maxy)
    for name, cx, cy in zip(regions["name"], rx, ry):
        lx, ly = spots[name]
        ha = "left" if lx > cx else "right"
        label = re.sub(r"\((\w)", lambda g: "(" + g.group(1).upper(), name)   # Orange (north) -> Orange (North)
        ax.annotate(label, xy=(cx, cy), xytext=(lx, ly), fontsize=26, color=BLUE, ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.6, shrinkA=6, shrinkB=10))
    # scale bar on (a)
    ax = axes[0]
    bx, by = minx + 30_000, miny + 70_000
    ax.plot([bx, bx + 200_000], [by, by], color=INK, lw=3, solid_capstyle="butt")
    ax.text(bx + 100_000, by + 20_000, "200 km", ha="center", va="bottom", fontsize=24, color=INK)
    # legend along the bottom
    handles = [Line2D([0], [0], marker="o", ls="", color=BLUE, ms=13, label="Selected, in a Region"),
               Line2D([0], [0], marker="o", ls="", color=GOLD, ms=13, label="Selected, Not in a Region"),
               Line2D([0], [0], marker="o", ls="", color=POOL, ms=10, label="Other Zone A Test Point"),
               Line2D([0], [0], marker="s", ls="", mfc="none", mec="#A8A8A8", mew=1.8, ms=17,
                      label="Test Tile")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=26, handletextpad=0.25,
               columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(out / "poster_maps.pdf", dpi=400, metadata={"CreationDate": None})   # same bytes for the same run
    plt.close(fig)


# ------------------------------------------------------------------ accuracy on the line
def aotl_data(out: Path, Z: dict, ours: np.ndarray) -> None:
    """ID accuracy of the search's test models against their OOD accuracy on all Zone A test points and on the
    subset `ours`, with the correctness rule and model split of aotil/search.py."""
    acc = search.correctness(Z["S_id"], Z["y_id"])[0].astype(float).mean(1)
    C = search.correctness(Z["S_ood"], Z["y_ood"])[0].astype(float)
    te = search.model_split(len(acc))[2]
    x, y_all, y_sub = acc[te], C[te].mean(1), C[te][:, ours].mean(1)
    pr = lambda v: norm.ppf(np.clip(v, 1e-6, 1 - 1e-6))
    pd.DataFrame(dict(id=x, all=y_all, ours=y_sub)).round(4).to_csv(out / "poster_aotl.csv", index=False)
    grid = np.linspace(x.min() - 0.005, x.max() + 0.005, 40)
    fit = {"x": grid}
    for name, yy in (("all", y_all), ("ours", y_sub)):
        b, a = np.polyfit(pr(x), pr(yy), 1)
        fit[name] = norm.cdf(a + b * pr(grid))
        print(f"aotl {name}: r = {pearsonr(pr(x), pr(yy))[0]:+.3f} over {len(x)} test models")
    pd.DataFrame(fit).round(4).to_csv(out / "poster_aotl_fit.csv", index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=POSTER_RUN, help=f"run folder (default {POSTER_RUN})")
    ap.add_argument("--out", type=Path, default=FIG_DIR, help=f"where the three files go (default {FIG_DIR}/)")
    ap.add_argument("--counties", type=Path, default=COUNTIES, help=f"the county outlines (default {COUNTIES})")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="where relative paths start (default: this script's folder, the repository)")
    a = ap.parse_args(argv)

    def at(p: Path) -> Path:
        return p if p.is_absolute() else a.root / p
    run, out, counties = at(a.run), at(a.out), at(a.counties)
    # Every input is checked before anything is written.
    if not (run / "manifest.json").exists():
        raise SystemExit(f"{run} is not a run folder (no manifest.json): pass --run <run folder>")
    for need, stage in ((run / "zoo" / f"{TAG}.npz", "zoo"), (run / "smooth" / "masks.npz", "smooth"),
                        (run / "regions" / "components.csv", "regions")):
        if not need.exists():
            raise SystemExit(f"{need} is missing: run `run_experiments.py --stage {stage} --out {run}`")
    if not counties.exists():
        raise SystemExit(f"{counties} is missing: the data build writes it (`pull_gis_lines.py --state FL`), or pass "
                         f"--counties")
    mu = run_mu(json.loads((run / "manifest.json").read_text()))["gtv"]
    keys = (search.unit_name("oodselect", 0, REPORTED_S), search.unit_name("gtv", mu, REPORTED_S) + "+smoothing")
    m = np.load(run / "smooth" / "masks.npz")
    missing = [k.split("+")[0] for k in keys if k not in m.files]
    if missing:
        raise SystemExit(f"{run / 'smooth' / 'masks.npz'} lacks {', '.join(missing)}: run `run_experiments.py --stage "
                         f"search smooth --only {' '.join(missing)} --out {run}`")
    masks = {k: np.unpackbits(m[k])[: int(m["d"])].astype(bool) for k in keys}
    try:
        regions = pd.read_csv(run / "regions" / "components.csv")
    except pd.errors.EmptyDataError:                 # the regions stage found no region
        regions = pd.DataFrame(columns=["component", "name", "n_points", "lon_center", "lat_center"])
    Z = np.load(run / "zoo" / f"{TAG}.npz", allow_pickle=True)
    Z = {k: Z[k] for k in ("S_ood", "S_id", "y_ood", "y_id", "lon", "lat", "tile_50km")}
    A = graph.build_adjacency(np.asarray(Z["lon"], float), np.asarray(Z["lat"], float), k=10)
    found = {k: in_regions(masks[k], A) for k in keys}
    inside, n_regions = found[keys[1]]
    if n_regions != len(regions) or inside.sum() != regions.n_points.sum():
        raise SystemExit(f"{keys[1]}: {n_regions} regions holding {inside.sum()} points, but regions/components.csv "
                         f"has {len(regions)} holding {regions.n_points.sum()}: run `run_experiments.py --stage "
                         f"regions --force --out {run}`")

    out.mkdir(parents=True, exist_ok=True)
    print(f"run {run}; font: {set_font()}")
    if out.resolve() == (a.root / FIG_DIR).resolve() and run.resolve() != (a.root / POSTER_RUN).resolve():
        print(f"note: the poster's text reports {POSTER_RUN}, not this run")
    aotl_data(out, Z, masks[keys[1]])
    draw_maps(counties, out, Z, masks, found, regions)
    print(f"wrote {out}/: poster_maps.pdf, poster_aotl.csv, poster_aotl_fit.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
