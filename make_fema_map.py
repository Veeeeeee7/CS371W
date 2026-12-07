#!/usr/bin/env python3
"""Reference map of the FEMA flood map over Florida: the Zone A and Zone AE polygons of the National Flood Hazard
Layer (NFHL) that the dataset's positives are drawn from, with county lines, a 2-degree graticule, a north arrow and
a scale bar. For the data-sources slide and the paper's Data Construction section.

Inputs (all on disk from the data build; nothing is downloaded):
  data/interim/prep/haz_FL_5070.parquet  every NFHL flood-zone polygon in Florida: row_id + WKB in EPSG:5070 (5.4 GB)
  data/interim/prep/idx_FL.parquet       one row per polygon: FLD_ZONE, area_m2, bounding box (sample_points.py --prep)
  data/interim/gis/counties_FL.parquet   TIGER/Line counties, EPSG:5070 (pull_gis_lines.py)
  data/interim/gis/nlcd2021_FL.tif       NLCD 2021 land cover, 30 m (pull_land_mask.py): where the land is
  aotil/figures.py                       the paper's map style (fonts, inks, state edge), imported so both maps match

The coastline comes from NLCD, not from the counties: TIGER/Line county polygons extend over state waters (about
17 km into the Gulf, 5.6 km into the Atlantic), so their outer edge is not the shore. Land is every NLCD pixel that
is neither open water (class 11) nor outside NLCD's coverage (0), read at LAND_FACTOR x 30 m by the majority class.
Florida's land is that land inside the state's county polygons; land outside them (Alabama, Georgia) is drawn grey.
County lines are clipped to Florida's land, so lines between counties over water are not drawn.

Outputs, in --out (default results/<today>/figures):
  fema_zones_FL.pdf   vector frame, lines and text; the zone fills alone are embedded as a --dpi image (small file)
  fema_zones_FL.png   --dpi raster, for slides
and it prints the legend's numbers and a suggested caption.

Cache: one pass over the 5.4 GB file keeps the Zone A / AE rows and simplifies each polygon (Douglas-Peucker,
topology preserved) to --simplify-m. The result goes to data/interim/cache/fema_zones_FL_<m>m.parquet with the
source file's size and mtime in its metadata, and is rebuilt when either (or the tolerance) changes, so restyling
reruns in seconds. The first pass takes about 1.5 minutes. The NLCD land polygon is cached the same way
(data/interim/cache/nlcd_land_FL_<m>m.parquet, about 15 seconds to build).

The legend's polygon counts and areas come from idx_FL.parquet (every Zone A / AE polygon, unsimplified;
area_m2 is exact because EPSG:5070 is an equal-area projection), not from the drawn shapes.

COORDINATES, IN CS TERMS: everything is drawn in EPSG:5070 (NAD83 / Conus Albers), the flat x/y plane in metres the
whole analysis works in (the 50 km tiles are squares in it). Longitude/latitude lines are curves in this plane, and
true north is a few degrees off "up" in Florida, so the graticule and the north arrow are projected with pyproj
rather than assumed.

Usage:
  .venv/bin/python make_fema_map.py [--out DIR] [--width IN] [--dpi N] [--simplify-m M] [--rebuild-cache]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "aotil"))
sys.dont_write_bytecode = True
import figures as paper_fig  # noqa: E402  aotil/figures.py: the paper's map style (also sets the Agg backend)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrow, Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

# ----------------------------------------------------------------- inputs
HAZ = ROOT / "data/interim/prep/haz_FL_5070.parquet"
IDX = ROOT / "data/interim/prep/idx_FL.parquet"
COUNTIES = ROOT / "data/interim/gis/counties_FL.parquet"
NLCD = ROOT / "data/interim/gis/nlcd2021_FL.tif"
CACHE_DIR = ROOT / "data/interim/cache"
CRS_CODE = 5070
NLCD_NOT_LAND = (0, 11)    # outside NLCD coverage, open water
LAND_FACTOR = 4            # NLCD read at 4 x 30 m = 120 m, majority class per cell
MIN_ISLAND_KM2 = 0.1       # land parts smaller than this are dropped (specks at state scale)
MIN_LAKE_KM2 = 1.0         # holes (lakes) smaller than this are filled

# ----------------------------------------------------------------- style
# The zones are categorical (identity), so they take the paper's categorical slots in fixed order: slot 1 (blue) for
# Zone AE, the training zone, and slot 2 (orange) for Zone A. Validated with the dataviz palette checker against the
# land fill below (CVD and normal-vision separation pass; both colours >= 3:1 against LAND).
ZONES = [("AE", "Zone AE: detailed study", "#2a78d6"),
         ("A", "Zone A: approximate study", "#eb6834")]
LAND = "#fafaf8"          # light enough that both zone colours keep 3:1 contrast against it
SEA = "#dce6ef"           # water tint, dark enough that islands drawn without an outline still read as land
OTHER_LAND = "#ebeae5"    # Alabama and Georgia
COUNTY_EDGE = "#cfcec8"
OUTLINE_MIN_KM2 = 500     # only land parts this big get a shoreline (the mainland; every island is < 100 km2):
                          # at state scale a 0.3 pt outline is wider than a small island and turns it grey
GRATICULE = "#c5ced6"
STATE_EDGE = paper_fig.STATE_EDGE
INK, INK2, MUTED = paper_fig.INK, paper_fig.INK2, paper_fig.MUTED
NFHL_ACCESSED = "September 2026"   # fetch_nfhl.sh download; haz_FL_5070.parquet was built from it on 2026-09-18;
                                   # the sources go in the printed caption, not on the map
COUNTY_SIMPLIFY_M = 300            # as aotil/figures.py fig_maps
GRATICULE_LON = (-86, -84, -82, -80)
GRATICULE_LAT = (25, 27, 29, 31)
SCALE_KM = (0, 100, 200)


def log(msg: str) -> None:
    print(msg, flush=True)


def check_crs(path: Path) -> None:
    """Exit unless the GeoParquet file's geometry is in EPSG:5070 (the file is read without geopandas)."""
    md = pq.read_schema(path).metadata or {}
    if b"geo" not in md:
        return                                                    # plain parquet of WKB: EPSG:5070 by construction
    geo = json.loads(md[b"geo"])
    crs = geo["columns"][geo["primary_column"]].get("crs") or {}
    code = (crs.get("id") or {}).get("code")
    if code != CRS_CODE:
        raise SystemExit(f"{path}: geometry CRS is {code}, expected EPSG:{CRS_CODE}")


# ----------------------------------------------------------------- data
def zone_stats() -> pd.DataFrame:
    """Polygon count and area (km2) per zone, from the index: every polygon, unsimplified."""
    idx = pq.read_table(IDX, columns=["FLD_ZONE", "area_m2"]).to_pandas()
    idx = idx[idx.FLD_ZONE.isin([z for z, _, _ in ZONES])]
    return idx.groupby("FLD_ZONE").agg(polygons=("area_m2", "size"), km2=("area_m2", lambda s: s.sum() / 1e6))


def zone_polygons(tol_m: float, rebuild: bool) -> tuple[np.ndarray, np.ndarray]:
    """(zone of each polygon, simplified polygons) for Zone A and AE, from the cache or one pass over HAZ."""
    st = HAZ.stat()
    stamp = {"haz_size": st.st_size, "haz_mtime": int(st.st_mtime), "simplify_m": tol_m}
    path = CACHE_DIR / f"fema_zones_FL_{tol_m:g}m.parquet"
    if path.exists() and not rebuild:
        md = json.loads((pq.read_schema(path).metadata or {}).get(b"make_fema_map", b"{}"))
        if md == stamp:
            t = pq.read_table(path)
            log(f"  zone polygons from cache {path.relative_to(ROOT)}")
            return (t.column("zone").to_numpy(zero_copy_only=False),
                    shapely.from_wkb(t.column("geometry").to_numpy(zero_copy_only=False)))
        log(f"  cache {path.name} is stale (source or tolerance changed): rebuilding")

    log(f"  one pass over {HAZ.name} ({st.st_size / 1e9:.1f} GB) by row group, simplify {tol_m:g} m")
    t0 = time.time()
    idx = pq.read_table(IDX, columns=["row_id", "FLD_ZONE"]).to_pandas()
    idx = idx[idx.FLD_ZONE.isin([z for z, _, _ in ZONES])]
    zone_of = pd.Series(idx.FLD_ZONE.to_numpy(str), index=idx.row_id.to_numpy())
    keep = np.sort(idx.row_id.to_numpy())
    zones, geoms = [], []
    pf = pq.ParquetFile(HAZ)
    for g in range(pf.num_row_groups):
        tb = pf.read_row_group(g, columns=["row_id", "geometry"], use_threads=False)
        rid = tb.column("row_id").to_numpy()
        m = np.isin(rid, keep)
        if m.any():
            wkb = tb.column("geometry").filter(pa.array(m)).to_numpy(zero_copy_only=False)
            s = shapely.simplify(shapely.from_wkb(wkb), tol_m, preserve_topology=True)
            ok = ~shapely.is_empty(s)
            zones.append(zone_of.reindex(rid[m]).to_numpy(str)[ok])
            geoms.append(s[ok])
        del tb
        if g % 10 == 9 or g == pf.num_row_groups - 1:
            log(f"    row group {g + 1}/{pf.num_row_groups}  {time.time() - t0:.0f} s")
    zones, geoms = np.concatenate(zones), np.concatenate(geoms)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t = pa.table({"zone": pa.array(zones, pa.string()),
                  "geometry": pa.array(shapely.to_wkb(geoms), pa.binary())})
    pq.write_table(t.replace_schema_metadata({"make_fema_map": json.dumps(stamp)}), path, compression="zstd")
    log(f"  cached {len(geoms):,} polygons in {path.relative_to(ROOT)} ({time.time() - t0:.0f} s)")
    return zones, geoms


def nlcd_land() -> tuple[shapely.Geometry, tuple]:
    """(land polygon in EPSG:5070, the raster's extent (x0, x1, y0, y1)), from the cache or NLCD."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import shapes

    st = NLCD.stat()
    tol = 30.0 * LAND_FACTOR
    stamp = {"nlcd_size": st.st_size, "nlcd_mtime": int(st.st_mtime), "factor": LAND_FACTOR,
             "min_island_km2": MIN_ISLAND_KM2, "min_lake_km2": MIN_LAKE_KM2}
    path = CACHE_DIR / f"nlcd_land_FL_{tol:g}m.parquet"
    with rasterio.open(NLCD) as r:
        b = r.bounds
        extent = (b.left, b.right, b.bottom, b.top)
        if path.exists():
            md = json.loads((pq.read_schema(path).metadata or {}).get(b"make_fema_map", b"{}"))
            if md == stamp:
                log(f"  land from cache {path.relative_to(ROOT)}")
                return shapely.from_wkb(pq.read_table(path).column("geometry")[0].as_py()), extent
        t0 = time.time()
        h, w = r.height // LAND_FACTOR, r.width // LAND_FACTOR
        v = r.read(1, out_shape=(h, w), resampling=Resampling.mode)
        tr = r.transform * r.transform.scale(r.width / w, r.height / h)
    land = ~np.isin(v, NLCD_NOT_LAND)
    parts = shapely.get_parts(shapely.union_all(np.array(
        [shapely.geometry.shape(g) for g, _ in shapes(land.astype(np.uint8), mask=land, transform=tr)])))
    keep = []
    for p in parts[shapely.area(parts) >= MIN_ISLAND_KM2 * 1e6]:
        lakes = [ring for ring in p.interiors if shapely.Polygon(ring).area >= MIN_LAKE_KM2 * 1e6]
        keep.append(shapely.Polygon(p.exterior, lakes))
    geom = shapely.simplify(shapely.MultiPolygon(keep), tol, preserve_topology=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t = pa.table({"geometry": pa.array([shapely.to_wkb(geom)], pa.binary())})
    pq.write_table(t.replace_schema_metadata({"make_fema_map": json.dumps(stamp)}), path, compression="zstd")
    log(f"  land from {NLCD.name} at {tol:g} m: {len(keep):,} parts, {geom.area / 1e6:,.0f} km2, cached in "
        f"{path.relative_to(ROOT)} ({time.time() - t0:.0f} s)")
    return geom, extent


# ----------------------------------------------------------------- drawing helpers
def draw_lines(ax, geom, color, lw, z) -> None:
    """Every line part of a (multi)linestring or collection, as one LineCollection."""
    from matplotlib.collections import LineCollection
    parts = shapely.get_parts(geom)
    parts = parts[np.isin(shapely.get_type_id(parts), (1, 2))]       # LineString, LinearRing
    ax.add_collection(LineCollection([shapely.get_coordinates(p) for p in parts], colors=color, linewidths=lw,
                                     zorder=z, capstyle="round"))


def polygon_paths(geoms, max_vertices: int = 60_000) -> list[MPath]:
    """Compound matplotlib paths (holes included) for an array of (multi)polygons, in chunks so no single path
    gets too big for the rasteriser. From results/2026-10-16/figures/florida_map.py."""
    parts = shapely.get_parts(geoms)
    parts = parts[shapely.get_type_id(parts) == 3]
    parts = shapely.orient_polygons(parts)                      # shells CCW, holes CW
    coords, ri = shapely.get_coordinates(shapely.get_rings(parts), return_index=True)
    if not len(coords):
        return []
    start = np.r_[True, ri[1:] != ri[:-1]]
    end = np.r_[ri[1:] != ri[:-1], True]
    codes = np.full(len(coords), MPath.LINETO, dtype=np.uint8)
    codes[start] = MPath.MOVETO
    codes[end] = MPath.CLOSEPOLY
    starts = np.flatnonzero(start)
    paths, a = [], 0
    while a < len(coords):
        b = a + max_vertices
        b = len(coords) if b >= starts[-1] else starts[np.searchsorted(starts, b)]
        paths.append(MPath(coords[a:b], codes[a:b]))
        a = b
    return paths


def draw_polys(ax, geoms, face, edge="none", lw=0.0, z=1, rasterized=False) -> None:
    for p in polygon_paths(geoms):
        ax.add_patch(PathPatch(p, facecolor=face, edgecolor=edge, linewidth=lw, zorder=z, rasterized=rasterized,
                               joinstyle="round"))


def graticule(ax, to5070, ext) -> None:
    """Meridians and parallels every 2 degrees, labelled where they leave the bottom and left of the frame."""
    x0, x1, y0, y1 = ext
    kw = dict(color=GRATICULE, lw=0.35, zorder=0.5)
    for lon in GRATICULE_LON:
        x, y = to5070.transform(np.full(400, lon), np.linspace(22, 33, 400))
        ax.plot(x, y, **kw)
        if y.min() < y0 < y.max():
            xb = np.interp(y0, y, x)                                # y increases along a meridian
            if x0 < xb < x1:
                ax.plot([xb, xb], [y0, y0 - 0.006 * (y1 - y0)], color=MUTED, lw=0.5, clip_on=False)
                ax.text(xb, y0 - 0.012 * (y1 - y0), f"{abs(lon)}°W", ha="center", va="top", fontsize=6,
                        color=INK2)
    for lat in GRATICULE_LAT:
        x, y = to5070.transform(np.linspace(-92, -76, 400), np.full(400, lat))
        ax.plot(x, y, **kw)
        if x.min() < x0 < x.max():
            yl = np.interp(x0, x, y)                                # x increases along a parallel
            if y0 < yl < y1:
                ax.plot([x0, x0 - 0.006 * (x1 - x0)], [yl, yl], color=MUTED, lw=0.5, clip_on=False)
                ax.text(x0 - 0.011 * (x1 - x0), yl, f"{lat}°N", ha="right", va="center", fontsize=6,
                        color=INK2)


def north_arrow(ax, to5070, x, y, length) -> None:
    """An arrow pointing to true north at the map centre (computed: in EPSG:5070 north is not exactly up)."""
    (ax0, ax1), (ay0, ay1) = to5070.transform([-83.5, -83.5], [28.0, 28.5])
    ang = np.arctan2(ay1 - ay0, ax1 - ax0)
    dx, dy = length * np.cos(ang), length * np.sin(ang)
    ax.add_patch(FancyArrow(x, y, dx, dy, width=length * 0.07, head_width=length * 0.32, head_length=length * 0.36,
                            length_includes_head=True, color=INK, lw=0, zorder=30))
    ax.text(x + dx * 1.18, y + dy * 1.18, "N", ha="center", va="bottom", fontsize=7, color=INK, zorder=30)


def scale_bar(ax, x, y, height) -> None:
    """Alternating black and white segments at SCALE_KM, labelled in km."""
    for i, (a, b) in enumerate(zip(SCALE_KM[:-1], SCALE_KM[1:])):
        ax.add_patch(Rectangle((x + a * 1000, y), (b - a) * 1000, height, facecolor=INK if i % 2 == 0 else "white",
                               edgecolor=INK, linewidth=0.5, zorder=30))
    for v in SCALE_KM:
        ax.text(x + v * 1000, y + height * 1.8, f"{v}" + (" km" if v == SCALE_KM[-1] else ""), ha="center",
                va="bottom", fontsize=6, color=INK, zorder=30)


# ----------------------------------------------------------------- main
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / dt.date.today().isoformat() / "figures")
    ap.add_argument("--width", type=float, default=3.3, help="figure width in inches (default 3.3)")
    ap.add_argument("--dpi", type=int, default=600, help="PNG resolution and the PDF's zone-fill raster")
    ap.add_argument("--simplify-m", type=float, default=150.0, help="polygon simplification tolerance (m)")
    ap.add_argument("--rebuild-cache", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    a.out = a.out.resolve()
    t0 = time.time()
    log("=== make_fema_map ===")
    for p in (HAZ, IDX, COUNTIES, NLCD):
        if not p.exists():
            raise SystemExit(f"missing {p.relative_to(ROOT)}: build it with the data scripts first")
    check_crs(COUNTIES)
    to5070 = Transformer.from_crs(4269, CRS_CODE, always_xy=True)  # NAD83 lon/lat -> EPSG:5070

    stats = zone_stats()
    zones, geoms = zone_polygons(a.simplify_m, a.rebuild_cache)
    land, ext = nlcd_land()                    # the map frame is NLCD's extent: the counties' bbox + 6 km
    counties = shapely.from_wkb(pq.read_table(COUNTIES, columns=["geometry"]).column("geometry")
                                .to_numpy(zero_copy_only=False))
    state = shapely.union_all(counties)        # Florida with its state waters
    fl_land = shapely.intersection(land, state)
    other_land = shapely.difference(land, state)
    county_lines = shapely.intersection(shapely.union_all(shapely.boundary(
        shapely.simplify(counties, COUNTY_SIMPLIFY_M))), fl_land)
    log(f"  Florida land {fl_land.area / 1e6:,.0f} km2 (NLCD, at {30 * LAND_FACTOR} m)")
    left, bottom, right, top = 0.34, 0.20, 0.06, 0.06              # margins (inches): room for graticule labels
    map_w = a.width - left - right
    map_h = map_w * (ext[3] - ext[2]) / (ext[1] - ext[0])
    H = map_h + bottom + top

    with plt.rc_context(paper_fig.MAPS):
        fig = plt.figure(figsize=(a.width, H))
        ax = fig.add_axes([left / a.width, bottom / H, map_w / a.width, map_h / H])
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_facecolor(SEA)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():                                # the neat line
            s.set_color(MUTED)
            s.set_linewidth(0.6)

        graticule(ax, to5070, ext)                                    # under the land: visible over water only
        draw_polys(ax, np.array([other_land]), OTHER_LAND, z=1, rasterized=True)
        draw_polys(ax, np.array([fl_land]), LAND, z=1, rasterized=True)
        for z, _, color in ZONES:
            # a hairline edge in the fill colour keeps narrow riverine strips visible at state scale
            draw_polys(ax, geoms[zones == z], color, edge=color, lw=0.15, z=2, rasterized=True)
        draw_lines(ax, county_lines, COUNTY_EDGE, 0.25, z=3)
        # the mainland's outer shoreline and the Alabama/Georgia line only: lakes and islands get no outline
        parts = shapely.get_parts(fl_land)
        big = parts[shapely.area(parts) >= OUTLINE_MIN_KM2 * 1e6]
        draw_lines(ax, shapely.get_exterior_ring(big), STATE_EDGE, 0.3, z=4)

        # legend, scale bar, north arrow and credit sit in the open water of the Gulf (lower left)
        handles = [Patch(facecolor=c, edgecolor="none",
                         label=f"{label}\n{stats.loc[z, 'polygons']:,.0f} polygons, {stats.loc[z, 'km2']:,.0f} km²")
                   for z, label, c in ZONES]
        handles.append(Patch(facecolor=LAND, edgecolor=STATE_EDGE, linewidth=0.4, label="Other Florida land"))
        leg = ax.legend(handles=handles, title="FEMA flood zone (NFHL)", loc="upper left",
                        bbox_to_anchor=(0.015, 0.735), frameon=False, fontsize=6, title_fontsize=6.5,
                        handlelength=1.3, handleheight=1.0, labelspacing=0.55, borderaxespad=0.2)
        leg._legend_box.align = "left"
        w, h = ext[1] - ext[0], ext[3] - ext[2]
        scale_bar(ax, ext[0] + 0.04 * w, ext[2] + 0.17 * h, 0.012 * h)
        north_arrow(ax, to5070, ext[0] + 0.40 * w, ext[2] + 0.165 * h, 0.075 * h)

        a.out.mkdir(parents=True, exist_ok=True)
        pdf, png = a.out / "fema_zones_FL.pdf", a.out / "fema_zones_FL.png"
        fig.savefig(pdf, dpi=a.dpi, metadata=paper_fig.PDF_META)
        fig.savefig(png, dpi=a.dpi)
        plt.close(fig)

    log(f"  drawn: {len(geoms):,} polygons ("
        + ", ".join(f"Zone {z} {int((zones == z).sum()):,}" for z, _, _ in ZONES) + ")")
    for z, label, _ in ZONES:
        log(f"  legend {label}: {stats.loc[z, 'polygons']:,.0f} polygons, {stats.loc[z, 'km2']:,.0f} km2")
    log(f"  wrote {pdf.relative_to(ROOT)} ({pdf.stat().st_size / 1e6:.1f} MB) and {png.relative_to(ROOT)} "
        f"({a.width:g} x {H:.2f} in at {a.dpi} dpi) in {time.time() - t0:.0f} s")
    log("  suggested caption: The FEMA National Flood Hazard Layer over Florida. Zone AE polygons come from "
        "detailed studies and Zone A polygons from approximate studies; both mark the 1% annual chance floodplain.")
    log(f"  sources (for the caption or slide footnote): flood zones, FEMA NFHL ({NFHL_ACCESSED}); land and water, "
        f"NLCD 2021; counties, U.S. Census Bureau TIGER/Line; projection NAD83 / Conus Albers (EPSG:{CRS_CODE}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
