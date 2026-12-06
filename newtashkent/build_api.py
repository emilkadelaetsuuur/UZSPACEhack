"""Static data API v1 for GIS companies and insurers: plain JSON and GeoJSON files under api/v1/, served by any web server.

An extension, not part of the brief's scoring. Built from outputs/ and data/newtashkent/meta.json: it computes nothing
new, needs no server code and no keys, so the site stays static. Every site keeps status = requires_review.

  api/v1/index.json             catalogue: endpoints, fields, cell-id rule, CRS, licences, rules
  api/v1/openapi.json           the same paths as an OpenAPI 3.0 description
  api/v1/sites.geojson          all candidate sites, exact 10 m pixel polygons in EPSG:4326, core fields
  api/v1/sites/{site_id}.json   one site: polygon, every queue field, growth inside the site (market.py)
  api/v1/cells/{cell_id}.json   one 0.01 degree cell, id = floor(lat * 100)_floor(lon * 100): growth figures and the
                                sites touching the cell with their bounding boxes, so a point lookup needs no database
  api/v1/market/summary.json, api/v1/market/grid.geojson   market view (market.py)
  api/v1/ground/summary.json    ground-cover shares in the AOI (build_web_data.py)
  api/v1/soil/summary.json      topsoil reference from SoilGrids 2.0 for the AOI (soil.py); not in the score

A client for point lookups (exposure checks) is newtashkent/api_client.py (standard library only).
Run after market.py, build_web_data.py and soil.py:  python newtashkent/build_api.py
api/ is generated, not committed; pipeline/build_site.py copies it to the site.
"""
import json
import math
import pathlib
import shutil

import geopandas as gpd
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
API = ROOT / "api" / "v1"

CORE = ["site_id", "priority_rank", "area_m2", "change_type", "confidence", "status", "scale", "sensors_used",
        "period_1", "period_2", "cell_id", "new_built_ha"]
FIELDS = {
    "site_id": "Candidate site id, the same in every file of outputs/",
    "lat, lon": "Representative point inside the site polygon, EPSG:4326",
    "area_m2": "Site area in m2, computed in EPSG:32642",
    "period_1, period_2": "Sentinel-2 acquisition dates compared",
    "priority_rank": "Review order, 1 = first",
    "field_share": "Share of the site green again in spring 2025 and spring 2026 (Sentinel-2, seasons.py); half or more reads like a field. A hint, not in the rank: the rule failed its development-point check",
    "priority_reason": "Why the site is at this rank, in words",
    "status": "Always requires_review: physical change only, never a legal, permit or ownership statement",
    "evidence_note": "Observed spectral change and caveats",
    "change_type": "building_footprint, paved_surface, earthworks, road or other (spectral class)",
    "confidence": "high, medium or uncertain",
    "sensors_used": "S2+S1 (Sentinel-2 and Sentinel-1), or S2+S1+VHR where a sub-metre archive pair was used",
    "s1_*": "Sentinel-1 radar values for reference (s1.py): s1_mean_dvv_db site mean VV change in dB, s1_groups groups of 1,000 m2 up by the development-point threshold. Not scored (s1_signal empty): the same rule fires as often outside the sites",
    "scale": "site, or zone for 100 ha and more (review by parts)",
    "hires_*": "Sub-metre archive check (first 40 sites): status, new roofed structures, image dates",
    "new_built_ha": "Built-like surface new in the second period inside the site (market.py)",
    "built_share_2023, built_share_2025": "Share of the site that is built-like surface on each date",
    "cell_id": "0.01 degree cell of the representative point: floor(lat * 100)_floor(lon * 100)",
    "soil_*": "Topsoil 0-30 cm inside the site, SoilGrids 2.0 model estimate at 250 m (soil.py): soil_texture (USDA class), soil_clay/sand/silt in %, soil_soc organic carbon in %, soil_phh2o pH in water, soil_clay_q05/q95 and soil_sand_q05/q95 the model's 90% range, soil_no_value_share the share of the site without a model value. Reference only, not in the rank: the AOI is clay loam almost everywhere and the range at a point is wider than the spread between sites",
}
RULES = [
    "Physical change only. status is requires_review for every site: a detected change does not establish permit status, use, ownership or value.",
    "No personal, address, cadastral or ownership data is published.",
    "Built-like surface and change_type are spectral classes from 10 m pixels, not building counts or floor area.",
    "Counts from the 26-point sample check describe those points only, not accuracy over the area.",
]
LICENCES = [
    "Contains modified Copernicus Sentinel data [2023, 2025] (free, including commercial use, with this attribution).",
    "Road context: OpenStreetMap contributors, ODbL.",
    "hires_* fields are derived from Esri World Imagery Wayback; Esri's terms apply to their use.",
    "s1_* fields: Sentinel-1 RTC from Microsoft Planetary Computer (contains modified Copernicus Sentinel data [2023, 2025]).",
    "field_share: Sentinel-2 L2A from Microsoft Planetary Computer (contains modified Copernicus Sentinel data [2025, 2026]).",
    "soil_* fields and soil/summary.json: SoilGrids 2.0, ISRIC - World Soil Information, CC BY 4.0.",
]


def clean(v):
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def rounded(node):
    if isinstance(node, (int, float)):
        return round(node, 6)
    return [rounded(x) for x in node]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def openapi(example_site, example_cell):
    def get(summary, schema="object", params=None, example=None):
        op = {"summary": summary, "responses": {"200": {"description": "JSON", "content": {"application/json": {"schema": {"type": schema}}}},
                                                "404": {"description": "No such site, or the cell is outside the monitored area"}}}
        if params:
            op["parameters"] = [{"name": p, "in": "path", "required": True, "schema": {"type": "string"}, "example": ex} for p, ex in params]
        return {"get": op}
    return {
        "openapi": "3.0.3",
        "info": {"title": "Arasaka Vision construction change data, New Tashkent", "version": "1",
                 "description": "Static JSON files. " + " ".join(RULES)},
        "servers": [{"url": "/api/v1"}],
        "paths": {
            "/index.json": get("Catalogue: endpoints, fields, rules, licences"),
            "/sites.geojson": get("All candidate sites as a GeoJSON FeatureCollection (exact 10 m polygons, EPSG:4326)"),
            "/sites/{site_id}.json": get("One site: polygon, every queue field, growth inside the site", params=[("site_id", example_site)]),
            "/cells/{cell_id}.json": get("One 0.01 degree cell: growth figures and the sites touching it; id = floor(lat*100)_floor(lon*100)",
                                         params=[("cell_id", example_cell)]),
            "/market/summary.json": get("Market view: totals, first cells by growth, zones"),
            "/market/grid.geojson": get("Market view per cell as a GeoJSON FeatureCollection"),
            "/ground/summary.json": get("Ground-cover class shares in the AOI on both dates"),
            "/soil/summary.json": get("Topsoil reference for the AOI from SoilGrids 2.0: texture shares, medians, spread; not in the score"),
        },
    }


def main():
    if API.exists():
        shutil.rmtree(API)
    queue = pd.read_csv(OUT / "review_queue.csv")
    market_sites = pd.read_csv(OUT / "market_sites.csv")
    soil = pd.read_csv(OUT / "soil_sites.csv")    # soil.py; one row per site, empty values where the model has none
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].merge(queue, on="site_id").merge(market_sites, on="site_id").merge(soil, on="site_id", how="left")
    sites = sites.sort_values("priority_rank").to_crs("EPSG:4326").reset_index(drop=True)
    grid = gpd.read_file(OUT / "market_grid.geojson")
    summary = json.loads((OUT / "market_summary.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "data" / "newtashkent" / "meta.json").read_text(encoding="utf-8"))

    # sites: one file each, and all of them in one FeatureCollection
    features = []
    for r in sites.to_dict("records"):
        geom = r.pop("geometry").__geo_interface__
        geometry = {"type": geom["type"], "coordinates": rounded(json.loads(json.dumps(geom["coordinates"])))}
        props = {k: clean(v) for k, v in r.items()}
        props["priority_terms"] = json.loads(props["priority_terms"]) if props.get("priority_terms") else None
        write(API / "sites" / f"{props['site_id']}.json", {"type": "Feature", "properties": props, "geometry": geometry})
        features.append({"type": "Feature", "properties": {k: props.get(k) for k in CORE}, "geometry": geometry})
    write(API / "sites.geojson", {"type": "FeatureCollection", "features": features})

    # cells: growth figures and every site whose polygon touches the cell
    hits = gpd.sjoin(sites[["site_id", "priority_rank", "change_type", "confidence", "area_m2", "status", "scale", "lat", "lon", "geometry"]],
                     grid[["cell_id", "geometry"]], predicate="intersects")
    bounds = sites.set_index("site_id").geometry.bounds.round(6)
    by_cell = {c: g.sort_values("priority_rank") for c, g in hits.groupby("cell_id")}
    for cell in grid.to_dict("records"):
        geom = cell.pop("geometry")
        listed = by_cell.get(cell["cell_id"])
        cell["bounds"] = [round(v, 6) for v in geom.bounds]
        cell["sites"] = [] if listed is None else [
            {"site_id": s.site_id, "priority_rank": int(s.priority_rank), "change_type": s.change_type, "confidence": s.confidence,
             "area_m2": float(s.area_m2), "status": s.status, "scale": s.scale, "lat": float(s.lat), "lon": float(s.lon),
             "bbox": bounds.loc[s.site_id].tolist()} for s in listed.itertuples()]
        write(API / "cells" / f"{cell['cell_id']}.json", {k: clean(v) for k, v in cell.items()})

    (API / "market").mkdir(parents=True)
    shutil.copy2(OUT / "market_summary.json", API / "market" / "summary.json")
    shutil.copy2(OUT / "market_grid.geojson", API / "market" / "grid.geojson")
    write(API / "ground" / "summary.json", {"period_1": meta["period_1"], "period_2": meta["period_2"], **meta["ground"],
                                            "note": "Share of valid AOI pixels per class; physical surface only."})
    write(API / "soil" / "summary.json", {**json.loads((OUT / "soil_summary.json").read_text(encoding="utf-8")),
                                          "note": "Reference only, not in the rank or the queue. A model estimate, not a survey: a construction decision needs samples taken on site."})

    example_site, example_cell = sites["site_id"].iloc[0], summary["top_cells"][0]["cell_id"]
    write(API / "openapi.json", openapi(example_site, example_cell))
    index = {
        "name": "Arasaka Vision construction change data, New Tashkent", "version": "1",
        "aoi": meta["aoi"], "periods": [meta["period_1"], meta["period_2"]],
        "counts": {"sites": len(sites), "cells": len(grid), "cells_with_sites": len(by_cell)},
        "crs": "Coordinates EPSG:4326; areas computed in EPSG:32642 on the 10 m Sentinel-2 grid",
        "cell_id_rule": "floor(lat * 100) + '_' + floor(lon * 100); cells of 0.01 degree; a missing cell is outside the monitored area",
        "endpoints": [
            {"path": "sites.geojson", "what": "All candidate sites, exact polygons, core fields", "size_mb": None},
            {"path": "sites/{site_id}.json", "what": "One site with every field", "example": f"sites/{example_site}.json"},
            {"path": "cells/{cell_id}.json", "what": "One cell: growth and the sites touching it (point lookup)", "example": f"cells/{example_cell}.json"},
            {"path": "market/summary.json", "what": "Market view: totals, first cells by growth, zones"},
            {"path": "market/grid.geojson", "what": "Market view per cell"},
            {"path": "ground/summary.json", "what": "Ground-cover shares on both dates"},
            {"path": "soil/summary.json", "what": "Topsoil reference from SoilGrids 2.0 (not in the score)"},
            {"path": "openapi.json", "what": "OpenAPI 3.0 description of these paths"},
        ],
        "bulk_files": ["../../outputs/review_queue.csv", "../../outputs/review_queue.geojson", "../../outputs/candidate_sites.gpkg",
                       "../../outputs/market_grid.csv", "../../outputs/market_sites.csv"],
        "client": "newtashkent/api_client.py in the repository: sites within a radius of a point (standard library only)",
        "access": "No key. Send your own User-Agent: the host's proxy refuses some library defaults (e.g. Python-urllib).",
        "fields": FIELDS, "rules": RULES, "licences": LICENCES,
    }
    index["endpoints"][0]["size_mb"] = round((API / "sites.geojson").stat().st_size / 1e6, 1)
    write(API / "index.json", index)
    files = [p for p in API.rglob("*") if p.is_file()]
    print(json.dumps({"files": len(files), "mb": round(sum(p.stat().st_size for p in files) / 1e6, 1),
                      "sites": len(sites), "cells": len(grid), "cells_with_sites": len(by_cell)}))


if __name__ == "__main__":
    main()
