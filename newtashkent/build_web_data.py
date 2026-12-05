"""Web-map data for the New Tashkent review queue page (web/index.html).

Reads the data pack and the files written by detect_changes.py, zones.py and ladder.py and writes data/newtashkent/:
  s2_2023.jpg, s2_2025.jpg   true-colour Sentinel-2 images reprojected to Web Mercator, same stretch for both dates
  s2_2023_x2.jpg, s2_2025_x2.jpg   the same at 5 m display pixels (Lanczos + light unsharp mask), loaded when zoomed in.
                             Display only: detection and outputs/ use the original 10 m pixels.
  ground_2023.png, ground_2025.png   ground cover for each date: the surface classes detect_changes.py uses (bare
                             ground, crop residue, green and sparse vegetation, built-like surface) plus SCL water, same
                             constants, nothing new tuned. Display: patches under the MMU merged, corners rounded on the
                             5 m display grid. Class shares inside the AOI go to meta.json and the share inside each site
                             (unsmoothed 10 m pixels) to sites.geojson. Physical surface only: not soil type, bearing
                             capacity or permission to build.
  meta.json                  image bounds, run summary, parameters, sample-check rows, dev-point rows
  sites.geojson              site polygons (EPSG:4326) with queue fields; outlines smoothed for display (outline.py) and
                             holes under the MMU filled; the exact 10 m pixel polygons stay in outputs/candidate_sites.gpkg. Where run_vlm.py left an
                             answer (outputs/vlm_sites.json), the site gets an AI note (local VLM, not evidence) and
                             meta.json its counts and benchmark; the note never changes confidence, rank or status
  zone_cells.geojson         start cells of the zones (outputs/zone_cells.csv) as points, each with its 250 m square
  rejected.geojson           patches removed by the farm/soil filter, with the reason
  points.geojson             26 validation points and 8 development points with their categories
  market_grid.geojson        growth per 0.01 degree cell (market.py, copied when present); its summary goes to meta.json
  chips/<id>_2023.jpg, chips/<id>_2025.jpg   before/after cut-outs for the top sites and every reference point

Run after ladder.py:  python newtashkent/build_web_data.py [path/to/pack]
"""
import hashlib
import json
import pathlib
import re
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from PIL import Image, ImageDraw, ImageFilter
from rasterio import features, warp
from rasterio.windows import Window
from shapely.geometry import box

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import detect_changes as dc  # noqa: E402  (same constants and the same sample-check function)
import outline  # noqa: E402
import vlm  # noqa: E402  (AI note: agrees_with_rules only; no model call)
from ground import GROUND, ground_classes  # noqa: E402  (ground cover: the rule's surface classes, shared with market.py)
from run_vlm import FROZEN  # noqa: E402
from zones import CELL_M  # noqa: E402  (the start-cell grid)

ROOT = dc.ROOT
PACK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else dc.PACK
OUT = dc.OUT
WEB = ROOT / "data" / "newtashkent"
TOP_CHIPS = 40            # cut-outs for the first sites of the queue
CHIP_PX = 240             # cut-out size on screen
HOLE_M2 = dc.MMU_PX * 10 * 10   # display only: holes under the minimum mapping unit (1,000 m2) are filled in drawn outlines
THIN_M = 1.0              # display only: drops the extra points of the smoothed outlines (file size)
# Display only. A fixed stretch (reflectance / 0.3) clipped 5-7% of red over bright August soil and cast the image
# yellow. Per-band limits taken from both dates together remove the cast and keep the two dates comparable.
STRETCH_PCT = (0.5, 99.8)
GAMMA = 0.7
UPSCALE = 2               # zoomed-in images get 5 m display pixels (Lanczos) instead of the browser's bilinear blur
SHARPEN = ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2)
GROUND_SMOOTH_PX = 1.6    # display only: blur radius, in 5 m display pixels, that rounds the corners of the ground-cover patches
GROUND_EDGE = 8           # display only: palette code + GROUND_EDGE = the boundary pixel of a patch, a darker shade of its class
GROUND_EDGE_SHADE = 0.55  # ... colour factor of that shade
GROUND_EDGE_ALPHA = 170   # ... at least this opaque, so the line also shows around sparse vegetation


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


def web_classes(cls, profile, path, upscale=UPSCALE):
    """A class raster as a palette PNG in EPSG:3857 on the bounds of the true-colour images. Display only: patches under
    the MMU (10 pixels, 1,000 m2) merge into their surroundings, then the 10 m staircase is rounded on the 5 m display
    grid (each class mask blurred, the strongest class kept). Shares and site figures use the unsmoothed classes."""
    src_crs, transform = profile["crs"], profile["transform"]
    cls = features.sieve(cls, size=dc.MMU_PX, connectivity=8, mask=cls > 0)
    h, w = cls.shape
    bounds = rasterio.transform.array_bounds(h, w, transform)
    dst_transform, dw, dh = warp.calculate_default_transform(src_crs, "EPSG:3857", w, h, *bounds)
    dst_transform, dw, dh = dst_transform * Affine.scale(1 / upscale), dw * upscale, dh * upscale
    out = np.zeros((dh, dw), dtype="uint8")
    warp.reproject(cls, out, src_transform=transform, src_crs=src_crs, dst_transform=dst_transform, dst_crs="EPSG:3857",
                   resampling=warp.Resampling.nearest)
    smooth, best = np.zeros_like(out), np.zeros_like(out)
    for code in np.unique(out):
        mask = np.asarray(Image.fromarray(np.where(out == code, 255, 0).astype("uint8")).filter(ImageFilter.GaussianBlur(GROUND_SMOOTH_PX)))
        take = mask > best
        smooth[take], best[take] = code, mask[take]
    # a thin line between neighbouring patches: the last display pixel of a patch before another class (to its right or
    # below, or no data) takes a darker shade of its own class, so the class stays readable under the cursor
    edge = np.zeros(smooth.shape, bool)
    edge[:, :-1] |= smooth[:, :-1] != smooth[:, 1:]
    edge[:-1, :] |= smooth[:-1, :] != smooth[1:, :]
    smooth = np.where(edge & (smooth > 0), smooth + GROUND_EDGE, smooth).astype("uint8")
    palette, alpha = [0] * 768, [0] * 256
    for code, _, _, rgb, a in GROUND:
        palette[3 * code:3 * code + 3], alpha[code] = rgb, a
        e = code + GROUND_EDGE
        palette[3 * e:3 * e + 3], alpha[e] = [round(v * GROUND_EDGE_SHADE) for v in rgb], max(a, GROUND_EDGE_ALPHA)
    im = Image.fromarray(smooth, mode="P")
    im.putpalette(palette)
    im.save(path, optimize=True, transparency=bytes(alpha[:1 + GROUND_EDGE + max(c for c, *_ in GROUND)]))
    west, south, east, north = warp.transform_bounds("EPSG:3857", "EPSG:4326",
                                                     *rasterio.transform.array_bounds(dh, dw, dst_transform))
    return [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]


def vlm_notes(sites):
    """AI note per site from run_vlm.py (outputs/vlm_sites.json), or None. Shown as "AI note (local VLM, not evidence)":
    it never changes confidence, rank or status. The model ran on the top 40 of the Sentinel-2 queue and later on the
    sites the re-ranked top 40 added, so agreement is recomputed against the current change_type; the file's own rank
    columns are not used. From the chip manifest (outputs/vlm_manifest_sites.csv): the cut-out side, and the site's span
    when the site is wider, because then the model saw only the centre."""
    path = OUT / "vlm_sites.json"
    if not path.exists():
        return [None] * len(sites)
    answers = {o["site_id"]: o for o in json.loads(path.read_text(encoding="utf-8"))}
    unknown = set(answers) - set(sites["site_id"])
    if unknown:
        raise RuntimeError(f"AI notes for sites not in the queue: {sorted(unknown)}")
    view = {}
    for r in pd.read_csv(OUT / "vlm_manifest_sites.csv", dtype=str, keep_default_na=False).itertuples():
        span = re.search(r"site spans (\d+) m", r.note)
        view[r.id] = {"chip_m": int(float(r.chip_m)), "span_m": int(span.group(1)) if span else None}
    notes = []
    for site_id, change_type in zip(sites["site_id"], sites["change_type"]):
        o = answers.get(site_id)
        frames = (o or {}).get("frames") or ""
        notes.append(None if o is None else {
            "change": o.get("vlm.change"), "visible": o.get("vlm.visible") or [],
            "quality": [o.get("vlm.quality_before"), o.get("vlm.quality")], "frames": frames.split("|") if frames else [],
            "agrees": vlm.agrees_with_rules(change_type, o.get("vlm.change")),
            "model": o.get("vlm.model"), "prompt": o.get("vlm.prompt_version"), "note": o.get("vlm.note"),
            **view.get(site_id, {"chip_m": None, "span_m": None})})
    return notes


def vlm_summary(sites):
    """Counts for the map: answers, disagreements, coverage of the current top 40, and the benchmark of the frozen
    prompt against the Sentinel-2 rule (outputs/vlm_benchmark.csv, written by run_vlm.py)."""
    notes = sites["vlm"]
    if not notes.notna().any():
        return None
    bench = pd.read_csv(OUT / "vlm_benchmark.csv")
    frozen = f"{FROZEN['prompt']}, {FROZEN['variant']}:"

    def score(part, variant):
        r = bench[bench["set"].str.startswith(part) & bench["variant"].str.contains(variant, regex=False)]
        if len(r) != 1:
            raise RuntimeError(f"vlm_benchmark.csv: expected one row for {part} / {variant}")
        return {"match": int(r["match"].iloc[0]), "n": int(r["n"].iloc[0])}
    top = sites.nsmallest(TOP_CHIPS, "priority_rank")
    first = next(n for n in notes if n is not None and n["prompt"])
    # the model's "demolition only" on sites where the roof model found new roofs (a known weakness, shown in the card)
    roofs = [n for n, h in zip(notes, sites["hires_status"]) if n is not None and n["change"] and h == "new_structures"]
    return {"model": first["model"], "prompt": first["prompt"], "sites": int(notes.notna().sum()),
            "demolition_on_new_roofs": [sum(n["change"] == "demolition_only" for n in roofs), len(roofs)],
            "ran": int(sum(n is not None and n["change"] is not None for n in notes)),
            "centre_only": int(sum(n is not None and n["change"] is not None and n["span_m"] is not None for n in notes)),
            "disagree": [s for s, n in zip(sites["site_id"], notes) if n is not None and n["agrees"] is False],
            "top": TOP_CHIPS, "top_covered": int(top["vlm"].notna().sum()),
            "top_missing": top.loc[top["vlm"].isna(), "site_id"].tolist(),
            "dev": {"vlm": score("dev_examples", frozen), "rule": score("dev_examples", "Sentinel-2 rule")},
            "val": {"vlm": score("validation_points", frozen), "rule": score("validation_points", "Sentinel-2 rule")}}


def rounded(node):
    if isinstance(node, (int, float)):
        return round(node, 6)
    return [rounded(item) for item in node]


def write_geojson(frame, path, keep):
    frame = frame.copy()
    frame["geometry"] = [outline.smooth(g, HOLE_M2).simplify(THIN_M, preserve_topology=True) for g in frame.geometry]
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
    ground = {"classes": [{"code": c, "key": k, "label": lab, "hex": "#%02x%02x%02x" % rgb, "alpha": round(a / 255, 2),
                           "edge_hex": "#%02x%02x%02x" % tuple(round(v * GROUND_EDGE_SHADE) for v in rgb),
                           "edge_alpha": round(max(a, GROUND_EDGE_ALPHA) / 255, 2)}
                          for c, k, lab, rgb, a in GROUND],
              "share": {}, "display": {"mmu_px": dc.MMU_PX, "display_px_m": 10 / UPSCALE, "smooth_px": GROUND_SMOOTH_PX}}
    classes = {}
    for date in (dc.PERIOD_1, dc.PERIOD_2):
        cls = classes[date] = ground_classes(date, PACK)
        if web_classes(cls, profile, WEB / f"ground_{date[:4]}.png") != bounds:
            raise RuntimeError("the ground-cover image must cover exactly the same bounds")
        inside = cls[aoi & (cls > 0)]
        ground["share"][date[:4]] = {k: round(float((inside == c).mean()), 4) for c, k, *_ in GROUND}
        ground["share"][date[:4]]["no_data"] = round(float((cls[aoi] == 0).mean()), 4)
    # content hash for the image URLs: the host caches images for hours, a new build must not be hidden behind the old one
    ground["v"] = hashlib.sha1(b"".join((WEB / f"ground_{d[:4]}.png").read_bytes() for d in (dc.PERIOD_1, dc.PERIOD_2))).hexdigest()[:10]

    queue = pd.read_csv(OUT / "review_queue.csv")
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")
    sites = sites[["site_id", "geometry"]].merge(queue, on="site_id")
    sites["priority_terms"] = sites["priority_terms"].map(json.loads)
    # ground cover inside each site on both dates: percent of its valid 10 m pixels per class code 1..6 (unsmoothed)
    if sites.crs.to_epsg() != profile["crs"].to_epsg():
        raise RuntimeError("sites and scene must share the 10 m grid's CRS")
    site_px = features.rasterize(((g, i + 1) for i, g in enumerate(sites.geometry)), out_shape=A.shape[1:],
                                 transform=profile["transform"], dtype="int32")
    n_codes = 1 + max(c for c, *_ in GROUND)
    for date, cls in classes.items():
        ok = (site_px > 0) & (cls > 0)
        counts = np.bincount(site_px[ok] * n_codes + cls[ok], minlength=(len(sites) + 1) * n_codes).reshape(-1, n_codes)[1:, 1:]
        total = counts.sum(axis=1, keepdims=True)
        sites[f"ground_{date[:4]}"] = [list(map(int, r)) if t else None
                                       for r, t in zip(np.rint(100 * counts / np.maximum(total, 1)).astype(int), total[:, 0])]
    keep = ["site_id", "priority_rank", "score", "area_m2", "change_type", "confidence", "lat", "lon", "priority_reason",
            "evidence_note", "priority_terms", "built_frac", "crop1_frac", "bare_frac", "mag", "d_ndvi", "d_ndbi", "d_bsi",
            "d_vis", "road_m", "status", "sensors_used", "scale", "s2_priority_rank", "s2_score", "s2_confidence",
            "hires_status", "hires_new_structures", "hires_before", "hires_after", "hires_first_seen_after",
            "hires_first_seen_before", "hires_scope", "s1_signal", "s1_groups", "s1_mean_dvv_db", "field_share", "ground_2023", "ground_2025",
            "vlm"]
    sites["vlm"] = vlm_notes(sites)
    write_geojson(sites, WEB / "sites.geojson", keep)
    cells = pd.read_csv(OUT / "zone_cells.csv")
    # the 250 m cell itself (zones.py grid, EPSG:32642), so the map can draw where to start, not only a point in it
    squares = gpd.GeoSeries([box(c.cell_x_m, c.cell_y_m, c.cell_x_m + CELL_M, c.cell_y_m + CELL_M) for c in cells.itertuples()],
                            crs=dc.CRS).to_crs("EPSG:4326")
    (WEB / "zone_cells.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {**{k: (v.item() if hasattr(v, "item") else v) for k, v in c.items() if k not in ("lat", "lon")},
                                           "square": [[round(x, 6), round(y, 6)] for x, y in sq.exterior.coords]},
         "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]}} for c, sq in zip(cells.to_dict("records"), squares)]},
        separators=(",", ":")), encoding="utf-8")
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
    shown = sites.geometry.map(lambda g: outline.smooth(g, HOLE_M2))   # drawn outlines, as on the map
    for _, s in sites.head(TOP_CHIPS).iterrows():
        minx, miny, maxx, maxy = s.geometry.bounds
        half = max(maxx - minx, maxy - miny) * 0.65 + 60
        cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
        near = shown[shown.intersects(s.geometry.buffer(half))]
        chips[s.site_id] = chip(rgbs, transform, (cx, cy), min(half, 2500), list(near), s.site_id, target=shown[s.name])
    for _, p in points.iterrows():
        near = shown[shown.distance(p.geometry) < 400]
        chips[p.point_id] = chip(rgbs, transform, (p.geometry.x, p.geometry.y), 300, list(near), p.point_id, ring_m=10)

    run_summary = json.loads((OUT / "run_summary.json").read_text(encoding="utf-8"))
    meta = {
        "aoi": "New Tashkent (Yangi Toshkent), Eastern Perimeter of Tashkent", "aoi_km2": 527.0, "crs": dc.CRS,
        "period_1": dc.PERIOD_1, "period_2": dc.PERIOD_2,
        "scenes": ["S2B_MSIL2A_20230817T061639_R034_T42TWL_20241023T145543", "S2B_MSIL2A_20250816T061629_R034_T42TWL_20250816T083133"],
        "image_bounds": bounds, "chips": chips, "chip_tops": TOP_CHIPS,
        # version in the cut-out URLs: the server and browsers cache images, a rebuilt cut-out must not show the old one
        "chips_v": hashlib.sha1(b"".join(f.read_bytes() for f in sorted((WEB / "chips").glob("*.jpg")))).hexdigest()[:10], "ground": ground, "vlm": vlm_summary(sites),
        "display": {"bands": "B04, B03, B02", "stretch_percentiles": STRETCH_PCT, "gamma": GAMMA, "upscale": UPSCALE,
                    "stretch_limits": [[round(lo, 4), round(hi, 4)] for lo, hi in limits]},
        "summary": run_summary,
        "ladder": json.loads((OUT / "ladder_summary.json").read_text(encoding="utf-8")),
        "s1": json.loads((OUT / "s1_protocol.json").read_text(encoding="utf-8")) if (OUT / "s1_protocol.json").exists() else None,
        "s1_check": json.loads((OUT / "s1_check.json").read_text(encoding="utf-8")) if (OUT / "s1_check.json").exists() else None,
        "seasons": json.loads((OUT / "seasons_protocol.json").read_text(encoding="utf-8")) if (OUT / "seasons_protocol.json").exists() else None,
        "reference_review": json.loads((OUT / "reference_review.json").read_text(encoding="utf-8")) if (OUT / "reference_review.json").exists() else None,
        "filter_trial": json.loads((OUT / "filter_trial.json").read_text(encoding="utf-8")) if (OUT / "filter_trial.json").exists() else None,
        "metrics": pd.read_csv(OUT / "summary_metrics.csv").fillna("").to_dict(orient="records"),
    }
    # market view (market.py, an extension): the grid for the map layer, the summary for the Market panel
    if (OUT / "market_summary.json").exists():
        (WEB / "market_grid.geojson").write_text((OUT / "market_grid.geojson").read_text(encoding="utf-8"), encoding="utf-8")
        meta["market"] = json.loads((OUT / "market_summary.json").read_text(encoding="utf-8"))
    (WEB / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in WEB.glob("*.*")}
    print(json.dumps(sizes), len(list((WEB / "chips").glob("*.jpg"))), "chips")


if __name__ == "__main__":
    run()
