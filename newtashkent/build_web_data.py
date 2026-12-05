"""Web-map data for the New Tashkent review queue page (web/index.html).

Reads the data pack and the files written by detect_changes.py, zones.py and ladder.py and writes data/newtashkent/:
  s2_2023.jpg, s2_2025.jpg   true-colour Sentinel-2 images reprojected to Web Mercator, same stretch for both dates
  s2_2023_x2.jpg, s2_2025_x2.jpg   the same at 5 m display pixels (Lanczos + light unsharp mask), loaded when zoomed in.
                             Display only: detection and outputs/ use the original 10 m pixels.
  ground_2023.png, ground_2025.png   ground cover per 10 m pixel for each date: the surface classes detect_changes.py
                             uses (bare soil, crop residue, green and sparse vegetation, built-like surface) plus SCL water,
                             same constants, nothing new tuned; class shares inside the AOI go to meta.json. Physical
                             surface only: not soil type, bearing capacity or permission to build.
  meta.json                  image bounds, run summary, parameters, sample-check rows, dev-point rows
  sites.geojson              site polygons (EPSG:4326) with queue fields; outlines smoothed for display (outline.py),
                             the exact 10 m pixel polygons stay in outputs/candidate_sites.gpkg
  zone_cells.geojson         start cells of the zones (outputs/zone_cells.csv) as points
  rejected.geojson           patches removed by the farm/soil filter, with the reason
  points.geojson             26 validation points and 8 development points with their categories
  chips/<id>_2023.jpg, chips/<id>_2025.jpg   before/after cut-outs for the top sites and every reference point

Run after ladder.py:  python newtashkent/build_web_data.py [path/to/pack]
"""
import json
import pathlib
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from PIL import Image, ImageDraw, ImageFilter
from rasterio import warp
from rasterio.windows import Window

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import detect_changes as dc  # noqa: E402  (same constants and the same sample-check function)
import outline  # noqa: E402

ROOT = dc.ROOT
PACK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else dc.PACK
OUT = dc.OUT
WEB = ROOT / "data" / "newtashkent"
TOP_CHIPS = 40            # cut-outs for the first sites of the queue
CHIP_PX = 240             # cut-out size on screen
THIN_M = 1.0              # display only: drops the extra points of the smoothed outlines (file size)
# Display only. A fixed stretch (reflectance / 0.3) clipped 5-7% of red over bright August soil and cast the image
# yellow. Per-band limits taken from both dates together remove the cast and keep the two dates comparable.
STRETCH_PCT = (0.5, 99.8)
GAMMA = 0.7
UPSCALE = 2               # zoomed-in images get 5 m display pixels (Lanczos) instead of the browser's bilinear blur
SHARPEN = ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2)
# Ground cover layer: (code, key, label, colour) in legend order; 0 = no data (cloud, shadow, NoData), drawn transparent.
GROUND = [(1, "bare", "Bare soil", (156, 90, 46)),
          (2, "residue", "Crop residue, stubble", (217, 194, 138)),
          (3, "sparse", "Sparse vegetation", (138, 166, 90)),
          (4, "green", "Green vegetation", (31, 107, 58)),
          (5, "built", "Built-like surface", (142, 124, 195)),
          (6, "water", "Water (SCL)", (43, 108, 176))]
SCL_WATER = 6


def stretch_limits(scenes, valid):
    """(low, high) reflectance per display band B04, B03, B02, from the valid pixels of all scenes."""
    return [tuple(float(v) for v in np.percentile(np.concatenate([s[b][valid] for s in scenes]), STRETCH_PCT)) for b in (2, 1, 0)]


def to_rgb(refl, limits):
    """True colour B04, B03, B02 with the shared per-band stretch and gamma."""
    rgb = np.stack([(refl[b] - lo) / (hi - lo) for b, (lo, hi) in zip((2, 1, 0), limits)])
    return (np.clip(rgb, 0, 1) ** GAMMA * 255).astype("uint8")


def read_scene(date):
    tag = date.replace("-", "")
    with rasterio.open(PACK / "02_sentinel2" / f"s2_{tag}_10m_6band.tif") as src:
        dn = src.read()
        profile = src.profile
    refl = dn.astype("float32") / 10000.0
    valid = ~(dn == 65535).any(axis=0)
    refl[:, ~valid] = 0
    return refl, profile, valid


def web_image(rgb, profile, path, upscale=1):
    """Reproject to EPSG:3857 so a Leaflet image overlay lines up; returns [[south, west], [north, east]].
    With upscale > 1 the same bounds get finer display pixels (Lanczos, then a light unsharp mask)."""
    src_crs, transform = profile["crs"], profile["transform"]
    h, w = rgb.shape[1:]
    bounds = rasterio.transform.array_bounds(h, w, transform)
    dst_transform, dw, dh = warp.calculate_default_transform(src_crs, "EPSG:3857", w, h, *bounds)
    dst_transform, dw, dh = dst_transform * Affine.scale(1 / upscale), dw * upscale, dh * upscale
    out = np.zeros((3, dh, dw), dtype="uint8")
    resampling = warp.Resampling.lanczos if upscale > 1 else warp.Resampling.bilinear
    for band in range(3):
        warp.reproject(rgb[band], out[band], src_transform=transform, src_crs=src_crs,
                       dst_transform=dst_transform, dst_crs="EPSG:3857", resampling=resampling)
    im = Image.fromarray(out.transpose(1, 2, 0))
    if upscale > 1:
        im = im.filter(SHARPEN)
    im.save(path, quality=86 if upscale == 1 else 80, optimize=True)
    west, south, east, north = warp.transform_bounds("EPSG:3857", "EPSG:4326",
                                                     *rasterio.transform.array_bounds(dh, dw, dst_transform))
    return [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]


def ground_classes(date):
    """Ground cover per pixel with the classes and constants of detect_changes.run() (period-2 rules applied to each
    date). Order of precedence: water, built-like, crop residue, bare soil, green, sparse vegetation."""
    refl, nodata, scl_ok, _ = dc.load_scene(date)
    with rasterio.open(PACK / "02_sentinel2" / f"s2_{date.replace('-', '')}_scl.tif") as src:
        water = src.read(1) == SCL_WATER
    i = dc.indices(refl)
    built = (i["swir_red"] < dc.BUILT_RATIO) & (i["ndvi"] < dc.BUILT_NDVI) & (i["ndti"] < dc.BUILT_NDTI)
    residue = (i["ndti"] > dc.RESIDUE_NDTI) & (i["ndvi"] < dc.RESIDUE_NDVI)
    cls = np.full(nodata.shape, 3, dtype="uint8")                     # sparse vegetation: everything in between
    cls[i["ndvi"] > dc.CROP_NDVI] = 4                                 # green crop canopy or trees
    cls[(i["ndvi"] < dc.BARE_NDVI) & ~built] = 1                      # bare or harvested ground (bare2)
    cls[residue] = 2                                                  # crop residue (residue2), never built-like
    cls[built] = 5                                                    # built-like (built2)
    cls[water] = 6
    cls[nodata | ~(scl_ok | water)] = 0
    return cls


def web_classes(cls, profile, path):
    """A class raster as a palette PNG in EPSG:3857 (nearest neighbour), on the bounds of the true-colour images."""
    src_crs, transform = profile["crs"], profile["transform"]
    h, w = cls.shape
    bounds = rasterio.transform.array_bounds(h, w, transform)
    dst_transform, dw, dh = warp.calculate_default_transform(src_crs, "EPSG:3857", w, h, *bounds)
    out = np.zeros((dh, dw), dtype="uint8")
    warp.reproject(cls, out, src_transform=transform, src_crs=src_crs, dst_transform=dst_transform, dst_crs="EPSG:3857",
                   resampling=warp.Resampling.nearest)
    palette = [0, 0, 0] + [v for _, _, _, rgb in GROUND for v in rgb]
    im = Image.fromarray(out, mode="P")
    im.putpalette(palette + [0] * (768 - len(palette)))
    im.save(path, optimize=True, transparency=0)
    west, south, east, north = warp.transform_bounds("EPSG:3857", "EPSG:4326",
                                                     *rasterio.transform.array_bounds(dh, dw, dst_transform))
    return [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]


def rounded(node):
    if isinstance(node, (int, float)):
        return round(node, 6)
    return [rounded(item) for item in node]


def write_geojson(frame, path, keep):
    frame = frame.copy()
    frame["geometry"] = [outline.smooth(g).simplify(THIN_M, preserve_topology=True) for g in frame.geometry]
    frame = frame.to_crs("EPSG:4326")
    feats = []
    for _, row in frame.iterrows():
        geom = row.geometry.__geo_interface__
        props = {}
        for k in keep:
            v = row[k]
            if isinstance(v, (float, np.floating)):
                v = None if np.isnan(v) else round(float(v), 6 if k == "mag" else 4)    # mag: the value the confidence rule used
            props[k] = int(v) if isinstance(v, np.integer) else v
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
        scale = CHIP_PX / (2 * half_px)
        im = Image.fromarray(tile).resize((CHIP_PX, CHIP_PX), Image.LANCZOS)
        if scale > 1:                                    # enlarged cut-out: same light sharpening as the map
            im = im.filter(ImageFilter.UnsharpMask(radius=0.6 * scale, percent=60, threshold=2))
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
    A, profile, valid_a = read_scene(dc.PERIOD_1)
    B, _, valid_b = read_scene(dc.PERIOD_2)
    limits = stretch_limits([A, B], valid_a & valid_b)
    rgbs = {"2023": to_rgb(A, limits), "2025": to_rgb(B, limits)}
    for year, rgb in rgbs.items():
        bounds = web_image(rgb, profile, WEB / f"s2_{year}.jpg")
        fine = web_image(rgb, profile, WEB / f"s2_{year}_x{UPSCALE}.jpg", UPSCALE)
        if fine != bounds:
            raise RuntimeError("the zoomed-in image must cover exactly the same bounds")

    # ground cover for both dates; shares among the valid pixels inside the AOI
    aoi = dc.aoi_mask(A.shape[1:], profile["transform"])
    ground = {"classes": [{"code": c, "key": k, "label": lab, "hex": "#%02x%02x%02x" % rgb} for c, k, lab, rgb in GROUND],
              "share": {}}
    for date in (dc.PERIOD_1, dc.PERIOD_2):
        cls = ground_classes(date)
        if web_classes(cls, profile, WEB / f"ground_{date[:4]}.png") != bounds:
            raise RuntimeError("the ground-cover image must cover exactly the same bounds")
        inside = cls[aoi & (cls > 0)]
        ground["share"][date[:4]] = {k: round(float((inside == c).mean()), 4) for c, k, _, _ in GROUND}
        ground["share"][date[:4]]["no_data"] = round(float((cls[aoi] == 0).mean()), 4)

    queue = pd.read_csv(OUT / "review_queue.csv")
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")
    sites = sites[["site_id", "geometry"]].merge(queue, on="site_id")
    sites["priority_terms"] = sites["priority_terms"].map(json.loads)
    keep = ["site_id", "priority_rank", "score", "area_m2", "change_type", "confidence", "lat", "lon", "priority_reason",
            "evidence_note", "priority_terms", "built_frac", "crop1_frac", "bare_frac", "mag", "d_ndvi", "d_ndbi", "d_bsi",
            "d_vis", "road_m", "status", "sensors_used", "scale", "s2_priority_rank", "s2_score", "s2_confidence",
            "hires_status", "hires_new_structures", "hires_before", "hires_after", "hires_first_seen_after",
            "hires_first_seen_before", "hires_scope"]
    write_geojson(sites, WEB / "sites.geojson", keep)
    cells = pd.read_csv(OUT / "zone_cells.csv")
    (WEB / "zone_cells.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items() if k not in ("lat", "lon")},
         "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]}} for c in cells.to_dict("records")]}, separators=(",", ":")),
        encoding="utf-8")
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
        "image_bounds": bounds, "chips": chips, "chip_tops": TOP_CHIPS, "ground": ground,
        "display": {"bands": "B04, B03, B02", "stretch_percentiles": STRETCH_PCT, "gamma": GAMMA, "upscale": UPSCALE,
                    "stretch_limits": [[round(lo, 4), round(hi, 4)] for lo, hi in limits]},
        "summary": run_summary,
        "ladder": json.loads((OUT / "ladder_summary.json").read_text(encoding="utf-8")),
        "filter_trial": json.loads((OUT / "filter_trial.json").read_text(encoding="utf-8")) if (OUT / "filter_trial.json").exists() else None,
        "metrics": pd.read_csv(OUT / "summary_metrics.csv").fillna("").to_dict(orient="records"),
    }
    (WEB / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in WEB.glob("*.*")}
    print(json.dumps(sizes), len(list((WEB / "chips").glob("*.jpg"))), "chips")


if __name__ == "__main__":
    run()
