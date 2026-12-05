"""Web-map data for the New Tashkent review queue page (web/index.html).

Reads the data pack and the files written by detect_changes.py and writes data/newtashkent/:
  s2_2023.jpg, s2_2025.jpg   true-colour Sentinel-2 images reprojected to Web Mercator, same stretch for both dates
  meta.json                  image bounds, run summary, parameters, sample-check rows, dev-point rows
  sites.geojson              site polygons (EPSG:4326, simplified by 4 m for display) with queue fields
  rejected.geojson           patches removed by the farm/soil filter, with the reason
  points.geojson             26 validation points and 8 development points with their categories
  chips/<id>_2023.jpg, chips/<id>_2025.jpg   before/after cut-outs for the top sites and every reference point

Run after detect_changes.py:  python newtashkent/build_web_data.py [path/to/pack]
"""
import json
import pathlib
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw
from rasterio import warp
from rasterio.windows import Window

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import detect_changes as dc  # noqa: E402  (same constants and the same sample-check function)

ROOT = dc.ROOT
PACK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else dc.PACK
OUT = dc.OUT
WEB = ROOT / "data" / "newtashkent"
TOP_CHIPS = 40            # cut-outs for the first sites of the queue
CHIP_PX = 240             # cut-out size on screen
STRETCH = 0.3             # reflectance shown as white; identical for both dates so they can be compared
SIMPLIFY_M = 7          # display only: under one 10 m pixel, removes the pixel staircase


def to_rgb(refl):
    """True colour B04, B03, B02 with a fixed linear stretch and mild gamma."""
    rgb = np.clip(refl[[2, 1, 0]] / STRETCH, 0, 1) ** 0.8
    return (rgb * 255).astype("uint8")


def read_scene(date):
    tag = date.replace("-", "")
    with rasterio.open(PACK / "02_sentinel2" / f"s2_{tag}_10m_6band.tif") as src:
        dn = src.read()
        profile = src.profile
    refl = dn.astype("float32") / 10000.0
    refl[:, (dn == 65535).any(axis=0)] = 0
    return refl, profile


def web_image(refl, profile, path):
    """Reproject to EPSG:3857 so a Leaflet image overlay lines up; returns [[south, west], [north, east]]."""
    src_crs, transform = profile["crs"], profile["transform"]
    h, w = refl.shape[1:]
    bounds = rasterio.transform.array_bounds(h, w, transform)
    dst_transform, dw, dh = warp.calculate_default_transform(src_crs, "EPSG:3857", w, h, *bounds)
    rgb = to_rgb(refl)
    out = np.zeros((3, dh, dw), dtype="uint8")
    for band in range(3):
        warp.reproject(rgb[band], out[band], src_transform=transform, src_crs=src_crs,
                       dst_transform=dst_transform, dst_crs="EPSG:3857", resampling=warp.Resampling.bilinear)
    Image.fromarray(out.transpose(1, 2, 0)).save(path, quality=86, optimize=True)
    west, south, east, north = warp.transform_bounds("EPSG:3857", "EPSG:4326",
                                                     *rasterio.transform.array_bounds(dh, dw, dst_transform))
    return [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]


def rounded(node):
    if isinstance(node, (int, float)):
        return round(node, 6)
    return [rounded(item) for item in node]


def write_geojson(frame, path, keep):
    frame = frame.copy()
    frame["geometry"] = frame.geometry.simplify(SIMPLIFY_M, preserve_topology=True)
    frame = frame.to_crs("EPSG:4326")
    feats = []
    for _, row in frame.iterrows():
        geom = row.geometry.__geo_interface__
        props = {}
        for k in keep:
            v = row[k]
            props[k] = round(float(v), 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v)
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": geom["type"], "coordinates": rounded(json.loads(json.dumps(geom["coordinates"])))}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")), encoding="utf-8")


def rings(geom):
    for part in getattr(geom, "geoms", [geom]):
        yield part.exterior
        yield from part.interiors


def chip(rgbs, transform, center_xy, half_m, outlines, name, ring_m=None, target=None):
    """Before/after cut-outs: other sites outlined in grey, the selected site in green, reference ring (10 m rule) in yellow."""
    inv = ~transform
    col, row = inv * center_xy
    half_px = max(int(half_m / 10), 12)
    win = Window(int(col) - half_px, int(row) - half_px, 2 * half_px, 2 * half_px)
    wt = rasterio.windows.transform(win, transform)
    k = CHIP_PX / (2 * half_px * 10)                     # chip pixels per metre

    def draw_outlines(im):
        d = ImageDraw.Draw(im)
        for geom in outlines:
            hit = target is not None and geom.equals(target)
            for ring in rings(geom):
                pts = [((x - wt.c) * k, (wt.f - y) * k) for x, y in ring.coords]
                d.line(pts, fill=(87, 231, 125) if hit else (190, 196, 204), width=2 if hit else 1)

    for label, rgb in rgbs.items():
        h, w = rgb.shape[1:]
        r0, c0 = max(int(win.row_off), 0), max(int(win.col_off), 0)
        r1, c1 = min(int(win.row_off) + 2 * half_px, h), min(int(win.col_off) + 2 * half_px, w)
        tile = np.zeros((2 * half_px, 2 * half_px, 3), dtype="uint8")
        tile[r0 - int(win.row_off):r1 - int(win.row_off), c0 - int(win.col_off):c1 - int(win.col_off)] = rgb[:, r0:r1, c0:c1].transpose(1, 2, 0)
        im = Image.fromarray(tile).resize((CHIP_PX, CHIP_PX), Image.NEAREST)
        scale = CHIP_PX / (2 * half_px)
        draw_outlines(im)
        if ring_m:
            d = ImageDraw.Draw(im)
            c = CHIP_PX / 2
            rad = max(ring_m / 10 * scale, 4)
            d.ellipse((c - rad, c - rad, c + rad, c + rad), outline=(255, 214, 10), width=2)
        im.save(WEB / "chips" / f"{name}_{label}.jpg", quality=85)
    return round(2 * half_px * 10)          # window size in metres


def run():
    (WEB / "chips").mkdir(parents=True, exist_ok=True)
    A, profile = read_scene(dc.PERIOD_1)
    B, _ = read_scene(dc.PERIOD_2)
    bounds = web_image(A, profile, WEB / "s2_2023.jpg")
    web_image(B, profile, WEB / "s2_2025.jpg")

    queue = pd.read_csv(OUT / "review_queue.csv")
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")
    sites = sites[["site_id", "geometry"]].merge(queue, on="site_id")
    sites["priority_terms"] = sites["priority_terms"].map(json.loads)
    keep = ["site_id", "priority_rank", "score", "area_m2", "change_type", "confidence", "lat", "lon", "priority_reason",
            "evidence_note", "priority_terms", "built_frac", "crop1_frac", "bare_frac", "mag", "d_ndvi", "d_ndbi", "d_bsi",
            "d_vis", "road_m", "status", "sensors_used"]
    write_geojson(sites, WEB / "sites.geojson", keep)
    rejected = gpd.read_file(OUT / "rejected_candidates.gpkg")
    write_geojson(rejected, WEB / "rejected.geojson", [c for c in rejected.columns if c != "geometry"])

    # reference points: validation results from the frozen run, development points checked the same way
    val = gpd.read_file(PACK / "04_validation" / "validation_points.gpkg").to_crs(dc.CRS)
    res = pd.read_csv(OUT / "validation_results.csv")
    base = pd.read_csv(OUT / "baseline_validation.csv")[["point_id", "category"]].rename(columns={"category": "baseline_category"})
    val = val[["point_id", "stratum", "suggested_label", "geometry"]].merge(res, on=["point_id", "suggested_label"]).merge(base, on="point_id")
    val["set"] = "validation"
    dev = gpd.read_file(PACK / "04_validation" / "dev_examples.gpkg").to_crs(dc.CRS).rename(columns={"label": "suggested_label"})
    dev = dev[["point_id", "stratum", "suggested_label", "geometry"]].merge(dc.sample_check(dev, sites.geometry), on=["point_id", "suggested_label"])
    dev["baseline_category"] = None
    dev["set"] = "development"
    points = pd.concat([val, dev], ignore_index=True)
    points["distance_m"] = [round(float(sites.distance(g).min()), 1) for g in points.geometry]
    # why an unflagged point was not flagged: inside a rejected patch (filter) or simply below the change rule
    near_rej = [rejected[rejected.distance(g) <= 10] for g in points.geometry]
    points["rejected_reason"] = [r["reason"].iloc[0] if len(r) else None for r in near_rej]
    pts = gpd.GeoDataFrame(points, geometry="geometry", crs=dc.CRS).to_crs("EPSG:4326")
    feats = [{"type": "Feature", "properties": {k: (None if pd.isna(r[k]) else r[k]) for k in
                                                 ("point_id", "set", "stratum", "suggested_label", "model_output", "category", "baseline_category", "distance_m", "rejected_reason")},
              "geometry": {"type": "Point", "coordinates": [round(r.geometry.x, 6), round(r.geometry.y, 6)]}} for _, r in pts.iterrows()]
    (WEB / "points.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")), encoding="utf-8")

    # cut-outs: native 10 m grid, no reprojection
    rgbs = {"2023": to_rgb(A), "2025": to_rgb(B)}
    transform = profile["transform"]
    chips = {}
    for _, s in sites.head(TOP_CHIPS).iterrows():
        minx, miny, maxx, maxy = s.geometry.bounds
        half = max(maxx - minx, maxy - miny) * 0.65 + 60
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        near = sites.geometry[sites.geometry.intersects(s.geometry.buffer(half))]
        chips[s.site_id] = chip(rgbs, transform, (cx, cy), min(half, 2500), list(near), s.site_id, target=s.geometry)
    for _, p in points.iterrows():
        near = sites.geometry[sites.geometry.distance(p.geometry) < 400]
        chips[p.point_id] = chip(rgbs, transform, (p.geometry.x, p.geometry.y), 300, list(near), p.point_id, ring_m=10)

    run_summary = json.loads((OUT / "run_summary.json").read_text(encoding="utf-8"))
    meta = {
        "aoi": "New Tashkent (Yangi Toshkent), Eastern Perimeter of Tashkent", "aoi_km2": 527.0, "crs": dc.CRS,
        "period_1": dc.PERIOD_1, "period_2": dc.PERIOD_2,
        "scenes": ["S2B_MSIL2A_20230817T061639_R034_T42TWL_20241023T145543", "S2B_MSIL2A_20250816T061629_R034_T42TWL_20250816T083133"],
        "image_bounds": bounds, "stretch": STRETCH, "chips": chips, "chip_tops": TOP_CHIPS,
        "summary": run_summary,
        "metrics": pd.read_csv(OUT / "summary_metrics.csv").fillna("").to_dict(orient="records"),
    }
    (WEB / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in WEB.glob("*.*")}
    print(json.dumps(sizes), len(list((WEB / "chips").glob("*.jpg"))), "chips")


if __name__ == "__main__":
    run()
