"""Market view: where and how fast built-like surface grew in New Tashkent between the two Sentinel-2 dates.

An extension for developers and investors, not part of the brief's scoring. It reads the frozen run's sites and the
ground classes (ground.py) and never changes the queue, the sites or the sample check.

Grid: 0.01 degree cells (about 1.11 km north-south, 0.84 km east-west). A cell's id is floor(lat x 100)_floor(lon x 100),
so a client finds the cell of any coordinate without a projection library. Areas are counted on the 10 m pixels of the
EPSG:32642 grid (one pixel = 0.01 ha), only inside the AOI and where both dates are valid.

Per cell (outputs/market_grid.csv, .geojson):
  valid_ha                  AOI area with valid pixels on both dates
  built_2023_ha, built_2025_ha   built-like surface on each date (roofs, concrete, asphalt; ground.py)
  new_built_ha              built-like in 2025, not in 2023, inside a candidate site (the change rule): the growth figure
  new_built_ha_per_year     new_built_ha / years between the dates
  earthworks_ha             pixels of candidate sites typed earthworks: ground being prepared, a leading indicator
  site_ha_<change_type>     candidate-site pixels by change_type
  sites                     candidate sites whose representative point lies in the cell
  growth_rank               rank by new_built_ha (then earthworks_ha)
Per site (outputs/market_sites.csv): new_built_ha and the built-like share inside the site on both dates.
Summary (outputs/market_summary.json): totals, the first cells, the zones (sites of 100 ha or more) as growth areas.

Limits: two dates, so one average rate; built-like is a spectral class (it includes paved ground and some misread soil),
not buildings, floor area or flats; every figure is physical change, never a statement about permits or value.

Run after ladder.py:  python newtashkent/market.py [path/to/pack]
"""
import json
import pathlib
import sys
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio import features
from scipy import ndimage

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import detect_changes as dc  # noqa: E402
from ground import CODE, ground_classes  # noqa: E402

OUT = dc.OUT
PACK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else dc.PACK
CELL_DEG = 0.01
PER_DEG = 100            # cells per degree: the id uses floor(lat * 100), the same arithmetic as any client
PX_HA = dc.PIXEL_M2 / 1e4
TOP_CELLS = 10
TYPES = list(dc.CHANGE_TYPES)


def cell_id(lat, lon):
    return f"{int(np.floor(lat * PER_DEG))}_{int(np.floor(lon * PER_DEG))}"


def main():
    years = (date.fromisoformat(dc.PERIOD_2) - date.fromisoformat(dc.PERIOD_1)).days / 365.25
    with rasterio.open(PACK / "02_sentinel2" / f"s2_{dc.PERIOD_1.replace('-', '')}_10m_6band.tif") as src:
        T, shape = src.transform, (src.height, src.width)
    c1, c2 = ground_classes(dc.PERIOD_1, PACK), ground_classes(dc.PERIOD_2, PACK)
    aoi = dc.aoi_mask(shape, T)
    valid = aoi & (c1 > 0) & (c2 > 0)
    built1, built2 = c1 == CODE["built"], c2 == CODE["built"]

    queue = pd.read_csv(OUT / "review_queue.csv")
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].merge(
        queue[["site_id", "priority_rank", "area_m2", "change_type", "scale", "lat", "lon"]], on="site_id")
    sites = sites.sort_values("priority_rank").reset_index(drop=True)
    site_idx = features.rasterize(((g, i + 1) for i, g in enumerate(sites.geometry)), out_shape=shape, transform=T, dtype="int32")
    in_site = site_idx > 0
    type_of = np.array([0] + [TYPES.index(t) + 1 for t in sites["change_type"]], dtype="uint8")
    site_type = type_of[site_idx]
    new_built = in_site & valid & built2 & ~built1

    # pixel centres inside the AOI -> 0.01 degree cells
    rows, cols = np.nonzero(aoi)
    xs, ys = T * (cols + 0.5, rows + 0.5)
    lon, lat = Transformer.from_crs(dc.CRS, "EPSG:4326", always_xy=True).transform(xs, ys)
    ci, cj = np.floor(lat * PER_DEG).astype(int), np.floor(lon * PER_DEG).astype(int)
    keys, inv = np.unique(ci * 100000 + cj, return_inverse=True)
    n = len(keys)

    def ha(mask):
        return np.bincount(inv, weights=mask[rows, cols].astype(float), minlength=n) * PX_HA

    grid = pd.DataFrame({"i": keys // 100000, "j": keys % 100000})
    grid["cell_id"] = [f"{i}_{j}" for i, j in zip(grid["i"], grid["j"])]
    grid["lat"], grid["lon"] = ((grid["i"] + 0.5) / PER_DEG).round(4), ((grid["j"] + 0.5) / PER_DEG).round(4)
    grid["valid_ha"] = ha(valid)
    grid["built_2023_ha"], grid["built_2025_ha"] = ha(valid & built1), ha(valid & built2)
    grid["new_built_ha"] = ha(new_built)
    grid["new_built_ha_per_year"] = grid["new_built_ha"] / years
    grid["earthworks_ha"] = ha(site_type == TYPES.index("earthworks") + 1)
    for k, t in enumerate(TYPES, 1):
        grid[f"site_ha_{t}"] = ha(site_type == k)
    rep_cells = pd.Series([cell_id(a, b) for a, b in zip(sites["lat"], sites["lon"])]).value_counts()
    grid["sites"] = grid["cell_id"].map(rep_cells).fillna(0).astype(int)
    grid = grid[grid["valid_ha"] > 0].copy()
    grid["built_share_2023"] = grid["built_2023_ha"] / grid["valid_ha"]
    grid["built_share_2025"] = grid["built_2025_ha"] / grid["valid_ha"]
    grid = grid.sort_values(["new_built_ha", "earthworks_ha"], ascending=False).reset_index(drop=True)
    grid["growth_rank"] = np.arange(1, len(grid) + 1)
    cols_out = ["cell_id", "growth_rank", "lat", "lon", "valid_ha", "built_2023_ha", "built_2025_ha", "built_share_2023",
                "built_share_2025", "new_built_ha", "new_built_ha_per_year", "earthworks_ha", "sites"] + [f"site_ha_{t}" for t in TYPES]
    grid = grid[cols_out + ["i", "j"]]
    grid[cols_out].round(4).to_csv(OUT / "market_grid.csv", index=False)

    feats = []
    for r in grid.round(4).to_dict("records"):
        i, j = r.pop("i"), r.pop("j")
        w, s, e, nn = j / PER_DEG, i / PER_DEG, (j + 1) / PER_DEG, (i + 1) / PER_DEG
        feats.append({"type": "Feature", "properties": r,
                      "geometry": {"type": "Polygon", "coordinates": [[[round(w, 4), round(s, 4)], [round(e, 4), round(s, 4)],
                                                                        [round(e, 4), round(nn, 4)], [round(w, 4), round(nn, 4)],
                                                                        [round(w, 4), round(s, 4)]]]}})
    (OUT / "market_grid.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")),
                                            encoding="utf-8")

    # per site: growth inside the site
    index = np.arange(1, len(sites) + 1)
    site_valid = ndimage.sum(valid & in_site, site_idx, index)
    per_site = pd.DataFrame({
        "site_id": sites["site_id"],
        "new_built_ha": ndimage.sum(new_built, site_idx, index) * PX_HA,
        "built_share_2023": ndimage.sum(valid & built1, site_idx, index) / np.maximum(site_valid, 1),
        "built_share_2025": ndimage.sum(valid & built2, site_idx, index) / np.maximum(site_valid, 1),
        "cell_id": [cell_id(a, b) for a, b in zip(sites["lat"], sites["lon"])],
    })
    per_site.round(4).to_csv(OUT / "market_sites.csv", index=False)

    zones = sites[sites["scale"] == "zone"].merge(per_site, on="site_id")
    total_new = float(grid["new_built_ha"].sum())
    top = grid.head(TOP_CELLS)
    summary = {
        "period_1": dc.PERIOD_1, "period_2": dc.PERIOD_2, "years": round(years, 3),
        "grid": {"cell_deg": CELL_DEG, "cells": len(grid), "id_rule": "floor(lat * 100) + '_' + floor(lon * 100)"},
        "aoi_valid_ha": round(float(grid["valid_ha"].sum()), 2),
        "built_2023_ha": round(float(grid["built_2023_ha"].sum()), 2),
        "built_2025_ha": round(float(grid["built_2025_ha"].sum()), 2),
        "new_built_ha": round(total_new, 2),
        "new_built_ha_per_year": round(total_new / years, 2),
        "earthworks_ha": round(float(grid["earthworks_ha"].sum()), 2),
        "site_ha_by_type": {t: round(float(grid[f"site_ha_{t}"].sum()), 2) for t in TYPES},
        "cells_with_growth": int((grid["new_built_ha"] > 0).sum()),
        "top_cells_share_of_new_built": round(float(top["new_built_ha"].sum()) / total_new, 4) if total_new else None,
        "top_cells": top[cols_out].round(4).to_dict("records"),
        "zones": [{"site_id": z.site_id, "priority_rank": int(z.priority_rank), "area_ha": round(z.area_m2 / 1e4, 2),
                   "change_type": z.change_type, "new_built_ha": round(z.new_built_ha, 2),
                   "new_built_ha_per_year": round(z.new_built_ha / years, 2),
                   "built_share_2023": round(z.built_share_2023, 4), "built_share_2025": round(z.built_share_2025, 4),
                   "cell_id": z.cell_id, "lat": z.lat, "lon": z.lon}
                  for z in zones.sort_values("new_built_ha", ascending=False).itertuples()],
        "notes": [
            "Physical change only: not buildings, floor area, flats, permits, ownership or value.",
            "Built-like surface is a spectral class: roofs, concrete and asphalt, plus some misread soil.",
            "new_built_ha counts only pixels inside candidate sites (change rule, MMU, farm filter), so noise outside them is left out.",
            "Two dates, so each rate is an average over the period.",
        ],
    }
    (OUT / "market_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("top_cells", "zones", "notes")}, indent=1))
    print("top cells:", [(c["cell_id"], c["new_built_ha"]) for c in summary["top_cells"][:5]])
    print("zones:", [(z["site_id"], z["area_ha"], z["new_built_ha"]) for z in summary["zones"]])


if __name__ == "__main__":
    main()
