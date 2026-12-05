"""Zones and start cells for the top of the queue; exact change magnitude; the list of places for the sub-metre check.

Runs after detect_changes.py and never changes its polygons, site_ids, counts or sample check: by the brief's rule
a connected patch stays one site. A site of ZONE_M2 or more is marked scale = zone. On 100 ha the area term of the
priority reaches its maximum of 3, so above that size area no longer says anything about where to start.
Inside a zone a 250 m grid shows where to start: for every cell, the share of built-like pixels and the mean change
magnitude of the zone's own pixels. The cell score uses the site priority terms that apply to a cell, with the same
formulas: area (of the zone inside the cell) + built_surface + change_strength; the area term keeps a sliver of the
zone at the cell's corner from ranking first. Cells holding less of the zone than the MMU are skipped.

Writes:
  outputs/zone_cells.csv              top START_CELLS cells of every zone: site_id, cell_rank, lat, lon, built_frac, mag, ...
  outputs/site_scale.csv              site_id, scale (site | zone), mag with 6 decimals (the value the confidence rule used)
  data/newtashkent_hires/units.geojson  places for the sub-metre check (hires.py): the first HIRES_TOP sites with
                                      scale = site, the first HIRES_ZONE_CELLS start cells of every zone in the first
                                      HIRES_TOP rows of the queue, and the 8 development points (benchmark only)

Run:  python newtashkent/zones.py [path/to/uzspace_ch2_new_tashkent_pack]
"""
import json
import pathlib
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio import features
from scipy import ndimage
import shapely
from shapely.geometry import MultiPolygon, box

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import detect_changes as dc  # noqa: E402  (same scenes, indices and constants as the frozen run)

ROOT = dc.ROOT
PACK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else dc.PACK
OUT = dc.OUT
HIRES = ROOT / "data" / "newtashkent_hires"

ZONE_M2 = 1_000_000        # 100 ha: the area term of the priority is capped at 3 from here on
CELL_M = 250               # start-cell grid inside a zone
START_CELLS = 5            # cells per zone written to zone_cells.csv
HIRES_TOP = 40             # sub-metre check: first rows of the queue with scale = site
HIRES_ZONE_CELLS = 2       # ... and this many start cells of each zone among the first HIRES_TOP rows
DEV_RADIUS_M = 50          # development points: a 100 m circle, for the local-VLM benchmark only


def s2_queue():
    """The queue as detect_changes.py wrote it. ladder.py rewrites review_queue.csv and keeps this one beside it."""
    queue = pd.read_csv(OUT / "review_queue.csv")
    return pd.read_csv(OUT / "review_queue_s2.csv") if "scale" in queue.columns else queue


def surfaces():
    """Change magnitude and built-like mask on the 10 m grid, computed exactly as in detect_changes.run()."""
    A, nod_a, scl_a, T = dc.load_scene(dc.PERIOD_1)
    B, nod_b, scl_b, _ = dc.load_scene(dc.PERIOD_2)
    ib = dc.indices(B)
    magnitude = np.sqrt(((B - A) ** 2).sum(axis=0))
    built2 = (ib["swir_red"] < dc.BUILT_RATIO) & (ib["ndvi"] < dc.BUILT_NDVI) & (ib["ndti"] < dc.BUILT_NDTI)
    return magnitude, built2, T


def site_raster(sites, shape_hw, transform):
    """Site index (1..n) per pixel; polygons follow pixel edges, so this gives back each site's own pixels."""
    return features.rasterize(((g, i + 1) for i, g in enumerate(sites.geometry)), out_shape=shape_hw,
                              transform=transform, dtype="int32")


def zone_cells(site, labels, index, magnitude, built2, transform):
    """Score every 250 m cell of one zone by the zone's own pixels inside it."""
    rows, cols = np.nonzero(labels == index)
    xs, ys = transform * (cols + 0.5, rows + 0.5)
    cx, cy = np.floor(xs / CELL_M).astype(int), np.floor(ys / CELL_M).astype(int)
    frame = pd.DataFrame({"cx": cx, "cy": cy, "built": built2[rows, cols], "mag": magnitude[rows, cols]})
    cells = frame.groupby(["cx", "cy"]).agg(px=("mag", "size"), built_frac=("built", "mean"), mag=("mag", "mean")).reset_index()
    cells = cells[cells["px"] >= dc.MMU_PX].copy()
    area_term = np.minimum(np.log10(cells["px"] * dc.PIXEL_M2 / 1000.0), 3.0)          # dc.priority(): area
    cells["cell_score"] = (area_term + 3.0 * cells["built_frac"]                            # built_surface
                           + np.minimum(cells["mag"] / dc.T_MAG - 1.0, 2.0)).round(3)       # change_strength
    cells = cells.sort_values(["cell_score", "px"], ascending=False).head(max(START_CELLS, HIRES_ZONE_CELLS)).reset_index(drop=True)
    out = []
    for rank, c in enumerate(cells.itertuples(), 1):
        cell = box(c.cx * CELL_M, c.cy * CELL_M, (c.cx + 1) * CELL_M, (c.cy + 1) * CELL_M)
        polys = [g for g in shapely.get_parts(site.geometry.intersection(cell)) if g.geom_type == "Polygon"]   # drop edge slivers
        part = polys[0] if len(polys) == 1 else MultiPolygon(polys)
        out.append({"site_id": site.site_id, "cell_rank": rank, "geometry": part, "point": part.representative_point(),
                    "built_frac": round(float(c.built_frac), 4), "mag": round(float(c.mag), 4),
                    "zone_area_in_cell_m2": int(c.px * dc.PIXEL_M2), "cell_score": float(c.cell_score),
                    "cell_x_m": int(c.cx * CELL_M), "cell_y_m": int(c.cy * CELL_M)})
    return out


def main():
    queue = s2_queue()
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].merge(
        queue[["site_id", "priority_rank", "area_m2", "mag", "built_frac", "change_type"]], on="site_id")
    sites = sites.sort_values("priority_rank").reset_index(drop=True)
    magnitude, built2, T = surfaces()
    labels = site_raster(sites, magnitude.shape, T)
    index = np.arange(1, len(sites) + 1)

    # exact magnitude per site; the frozen run wrote it with 4 decimals, so two sites just under 1.4 x T_MAG
    # (medium) read 0.1260 and looked misclassified. The check below proves these are the same pixels.
    mag = ndimage.mean(magnitude, labels, index)
    built = ndimage.mean(built2, labels, index)
    if np.abs(mag - sites["mag"]).max() > 6e-5 or np.abs(built - sites["built_frac"]).max() > 6e-5:
        raise RuntimeError("rasterised sites do not reproduce the frozen run's values")
    sites["scale"] = np.where(sites["area_m2"] >= ZONE_M2, "zone", "site")
    pd.DataFrame({"site_id": sites["site_id"], "scale": sites["scale"], "mag": [f"{m:.6f}" for m in mag]}).to_csv(
        OUT / "site_scale.csv", index=False)

    cells = []
    for i, site in sites[sites["scale"] == "zone"].iterrows():
        cells += zone_cells(site, labels, i + 1, magnitude, built2, T)
    cells = gpd.GeoDataFrame(cells, geometry="geometry", crs=dc.CRS)
    pts = gpd.GeoSeries(cells["point"], crs=dc.CRS).to_crs("EPSG:4326")
    cells["lat"], cells["lon"] = pts.y.round(6), pts.x.round(6)
    cols = ["site_id", "cell_rank", "lat", "lon", "built_frac", "mag", "zone_area_in_cell_m2", "cell_score", "cell_x_m", "cell_y_m"]
    cells[cells["cell_rank"] <= START_CELLS][cols].to_csv(OUT / "zone_cells.csv", index=False)

    # places for the sub-metre check
    top = sites.head(HIRES_TOP)
    units = [{"unit_id": s.site_id, "kind": "site", "site_id": s.site_id, "priority_rank": int(s.priority_rank),
              "change_type": s.change_type, "geometry": s.geometry} for s in sites[sites["scale"] == "site"].head(HIRES_TOP).itertuples()]
    for zone in top[top["scale"] == "zone"].itertuples():
        for c in cells[(cells["site_id"] == zone.site_id) & (cells["cell_rank"] <= HIRES_ZONE_CELLS)].itertuples():
            square = gpd.GeoSeries([box(c.cell_x_m, c.cell_y_m, c.cell_x_m + CELL_M, c.cell_y_m + CELL_M)], crs=dc.CRS).to_crs("EPSG:4326")
            ring = [[round(x, 7), round(y, 7)] for x, y in square.iloc[0].exterior.coords]
            units.append({"unit_id": f"{zone.site_id}-C{c.cell_rank}", "kind": "zone_cell", "site_id": zone.site_id,
                          "priority_rank": int(zone.priority_rank), "change_type": zone.change_type, "geometry": c.geometry,
                          "cell_ring": json.dumps(ring)})       # the 250 m cell, drawn on the cut-outs instead of the jagged zone part
    dev = gpd.read_file(PACK / "04_validation" / "dev_examples.gpkg").to_crs(dc.CRS)
    for p in dev.itertuples():
        units.append({"unit_id": p.point_id, "kind": "dev_point", "site_id": None, "priority_rank": None,
                      "change_type": None, "geometry": p.geometry.buffer(DEV_RADIUS_M, 32)})
    units = gpd.GeoDataFrame(units, geometry="geometry", crs=dc.CRS)
    rep = units.geometry.representative_point().to_crs("EPSG:4326")
    units["lat"], units["lon"] = rep.y.round(6), rep.x.round(6)
    HIRES.mkdir(parents=True, exist_ok=True)
    units.to_crs("EPSG:4326").to_file(HIRES / "units.geojson", driver="GeoJSON")

    zones = sites[sites["scale"] == "zone"]
    print(json.dumps({"zones": len(zones), "zone_area_ha": round(float(zones["area_m2"].sum()) / 1e4, 2),
                      "zone_ranks": zones["priority_rank"].tolist(), "zone_cells_written": int((cells["cell_rank"] <= START_CELLS).sum()),
                      "hires_units": units["kind"].value_counts().to_dict(),
                      "mag_max_diff": float(np.abs(mag - sites["mag"]).max())}, indent=1))


if __name__ == "__main__":
    main()
