"""How accurate is the ground-cover layer? Three checks of the per-pixel surface classes (ground.py), rules written before the run.

The classes are the detection rule's own (built-like, bare ground, crop residue, dense and sparse vegetation, plus water
from the scene classification), on the 10 m Sentinel-2 grid, unsmoothed (the map merges small patches for display only).
Nothing here is tuned and nothing here changes a class, a site, the queue or the sample check.

A. ESA WorldCover 2021 v200 (10 m, an independent global map, with errors of its own; Planetary Computer, collection
   esa-worldcover, anonymous token). Compared with our 2023-08-17 classes inside the AOI, valid pixels only.
     built-like  agrees with Built-up (50). Precision = our built-like pixels that WorldCover calls built-up;
                 recall = WorldCover built-up pixels that we call built-like.
     water       agrees with Permanent water (80) or Herbaceous wetland (90); precision and recall as above.
     dense veg.  agrees with Tree (10), Shrub (20), Grass (30), Cropland (40) or Wetland (90).
     bare, stubble, sparse veg.  agree with Cropland (40), Bare / sparse vegetation (60), Grass (30) or Shrub (20).
   Known in advance: WorldCover is two years older (2021), so real change 2021-2023 counts as disagreement; its
   Cropland is land use, so bare soil and stubble in August are expected to fall in it. The full cross-table is written.

B. OpenStreetMap buildings (the pack's 03_context/osm_buildings.gpkg): pixels whose whole 10 m square lies inside an
   OSM building of 100 m2 or more (the roof_check.py rule). Share of them called built-like on each date. Recall only:
   OSM is incomplete and paving, packed ground and gravel are built-like too, so it says nothing about precision.

C. Eye check on sub-metre photos (the coding agent looks; an AI-assisted first pass, to be confirmed by a team member).
   Stratified random sample, seed 20261206: our 2025-08-16 class, 15 pixels per class, inside the AOI, valid.
   Photo: Esri World Imagery Wayback release 10842 (2026-05-28), whose captures here include 2025-09-01, -09-10 and
   -09-12 at 0.34 m. A pixel is used only if the capture at it is within 30 days of 2025-08-16 (checked in a random
   candidate order per class until 15 are found); later captures (2025-11-02) are skipped: fields change by then.
   The sheets show a 50 m window with the 10 m pixel outlined and an id only, shuffled, so the label is given blind.
   Label = what covers most of the 10 m square: built (roof, paving, packed ground, gravel), bare (bare soil:
   ploughed, graded), residue (straw, stubble, dry harvested field), green (dense green plants), sparse (thin plants
   on soil), water, or unclear. Scored strictly (same class) and grouped: built | open ground (bare + residue) |
   vegetation (green + sparse) | water. Per class: share of our pixels the eye agrees with, with a 95% Wilson interval.

Run (two environments: the first needs GDAL and the pack, the second the hires.py packages and the network):
  python newtashkent/ground_check.py              A and B; draws the candidate pixels -> outputs/ground_check.json
  python newtashkent/ground_check.py --photos     C: capture dates, cut-outs, blind contact sheets (outputs/ground_check_sheet_*.jpg)
  python newtashkent/ground_check.py --score      C: scores outputs/ground_check_labels.csv (the eye labels) into the JSON
Writes: outputs/ground_check.json, outputs/ground_check_sample.csv, outputs/ground_check_labels.csv (by hand),
        outputs/ground_check_sheet_*.jpg (archive cut-outs: published on the site, not committed)
"""
import argparse
import json
import math
import os
import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
RESULT = OUT / "ground_check.json"
CANDIDATES = OUT / "ground_check_candidates.csv"
SAMPLE = OUT / "ground_check_sample.csv"
LABELS = OUT / "ground_check_labels.csv"
CUTS = ROOT / "data" / "_cache" / "ground_check"
SEED = 20261206
PER_CLASS = 15
CANDIDATES_PER_CLASS = 80
RELEASE = 10842
WITHIN_DAYS = 30
WINDOW_M = 50.0
MIN_BUILDING_M2 = 100.0
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/esa-worldcover"
WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "built-up", 60: "bare/sparse", 70: "snow",
            80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
AGREE = {"built": {50}, "water": {80, 90}, "green": {10, 20, 30, 40, 90},
         "bare": {40, 60, 30, 20}, "residue": {40, 60, 30, 20}, "sparse": {40, 60, 30, 20}}
KEYS = {5: "built", 1: "bare", 2: "residue", 4: "green", 3: "sparse", 6: "water"}
GROUP = {"built": "built", "bare": "open ground", "residue": "open ground", "green": "vegetation", "sparse": "vegetation",
         "water": "water"}


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


# ---- A and B, and the candidate pixels (GDAL environment) ---------------------------------------------------------
def worldcover(crs, transform, width, height):
    import time
    import urllib.request
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
    bbox = transform_bounds(crs, "EPSG:4326", transform.c, transform.f + transform.e * height, transform.c + transform.a * width, transform.f)
    body = {"collections": ["esa-worldcover"], "bbox": list(bbox), "datetime": "2021-01-01/2021-12-31", "limit": 20}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    items = json.load(urllib.request.urlopen(req, timeout=120))["features"]
    token = json.load(urllib.request.urlopen(TOKEN, timeout=60))["token"]
    out = np.zeros((height, width), "uint8")
    for item in items:
        href = item["assets"]["map"]["href"]
        for attempt in range(4):
            try:
                with rasterio.open(f"/vsicurl/{href}?{token}") as src, WarpedVRT(
                        src, crs=crs, transform=transform, width=width, height=height,
                        resampling=Resampling.nearest, src_nodata=0, nodata=0) as vrt:
                    part = vrt.read(1)
                break
            except rasterio.errors.RasterioIOError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        out[out == 0] = part[out == 0]
    return out, [it["id"] for it in items]


def inside_buildings(transform, shape_hw, pack):
    """Pixels whose whole 10 m square lies inside an OSM building of MIN_BUILDING_M2 or more."""
    import geopandas as gpd
    from rasterio.features import rasterize
    b = gpd.read_file(pack / "03_context" / "osm_buildings.gpkg")
    b = b[b.geometry.area >= MIN_BUILDING_M2]
    half = abs(transform.a) / 2
    # a square of side 10 m is inside the polygon if its centre is inside the polygon shrunk by half the diagonal
    core = b.geometry.buffer(-half * math.sqrt(2))
    core = core[~core.is_empty]
    return rasterize(((g, 1) for g in core), out_shape=shape_hw, transform=transform).astype(bool), int(len(b))


def run_ab():
    sys.path.insert(0, str(ROOT / "newtashkent"))
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    import detect_changes as dc
    from ground import GROUND, ground_classes
    with rasterio.open(dc.PACK / "02_sentinel2" / "s2_20230817_10m_6band.tif") as src:
        crs, transform, width, height = src.crs, src.transform, src.width, src.height
    aoi = dc.aoi_mask((height, width), transform)
    cls = {d[:4]: ground_classes(d, dc.PACK) for d in (dc.PERIOD_1, dc.PERIOD_2)}
    result = {"rules": __doc__, "classes": {k: lab for _, k, lab, *_ in GROUND}}

    # A. WorldCover against 2023
    wc, wc_items = worldcover(crs, transform, width, height)
    c23 = cls["2023"]
    ok = aoi & (c23 > 0) & (wc > 0)
    table = {}
    for code, key in KEYS.items():
        ours = ok & (c23 == code)
        n = int(ours.sum())
        table[key] = {WC_NAMES[w]: int((ours & (wc == w)).sum()) for w in sorted(WC_NAMES) if (ours & (wc == w)).any()}
        table[key]["_pixels"] = n
    agree = {}
    for code, key in KEYS.items():
        ours = ok & (c23 == code)
        theirs = np.isin(wc, list(AGREE[key])) & ok
        k = int((ours & theirs).sum())
        row = {"pixels": int(ours.sum()), "agree": k, "share": round(k / max(1, int(ours.sum())), 3)}
        if key in ("built", "water"):
            ref = ok & np.isin(wc, list(AGREE[key]))
            row["reference_pixels"] = int(ref.sum())
            row["recall"] = round(int((ref & (c23 == code)).sum()) / max(1, int(ref.sum())), 3)
        agree[key] = row
    total = int(ok.sum())
    overall = sum(agree[k]["agree"] for k in agree) / max(1, total)
    result["worldcover"] = {"source": "ESA WorldCover 2021 v200, Planetary Computer collection esa-worldcover", "items": wc_items,
                            "our_date": dc.PERIOD_1, "pixels_compared": total, "agreement_by_class": agree,
                            "overall_agreement": round(overall, 3), "cross_table": table,
                            "worldcover_share": {WC_NAMES[w]: round(float((wc[ok] == w).mean()), 4) for w in WC_NAMES if (wc[ok] == w).any()}}

    # B. OSM buildings
    inb, nb = inside_buildings(transform, (height, width), dc.PACK)
    osm = {"buildings_100m2": nb}
    for year, c in cls.items():
        m = inb & aoi & (c > 0)
        n = int(m.sum())
        osm[year] = {"pixels_inside_buildings": n, "called_built_like": int((m & (c == 5)).sum()),
                     "share": round(int((m & (c == 5)).sum()) / max(1, n), 3),
                     "called_instead": {KEYS[k]: int((m & (c == k)).sum()) for k in KEYS if k != 5 and (m & (c == k)).any()}}
    result["osm_buildings"] = osm

    # candidate pixels for C: per class of 2025, random order, seed fixed
    rng = np.random.default_rng(SEED)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    rows = []
    c25 = cls["2025"]
    for code, key in KEYS.items():
        rr, cc = np.nonzero(aoi & (c25 == code))
        pick = rng.permutation(len(rr))[:CANDIDATES_PER_CLASS]
        for order, i in enumerate(pick):
            r, c = int(rr[i]), int(cc[i])
            x0, y0 = transform * (c, r)
            x1, y1 = transform * (c + 1, r + 1)
            corners = [to_ll.transform(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            lon, lat = to_ll.transform((x0 + x1) / 2, (y0 + y1) / 2)
            rows.append({"cls": key, "order": order, "row": r, "col": c, "lon": round(lon, 7), "lat": round(lat, 7),
                         "class_2023": KEYS.get(int(c23[r, c]), "no_data"), "square": json.dumps([[round(a, 7), round(b, 7)] for a, b in corners])})
    pd.DataFrame(rows).to_csv(CANDIDATES, index=False)
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"worldcover": {k: v for k, v in result["worldcover"].items() if k != "cross_table"}, "osm": osm}, indent=1))


# ---- C: photos and blind sheets (hires.py environment) -----------------------------------------------------------
def run_photos():
    import datetime
    import cv2
    import pandas as pd
    sys.path.insert(0, str(ROOT / "newtashkent"))
    import hires
    rel = next(r for r in hires.releases() if r["num"] == RELEASE)
    version = {"release": RELEASE, "tiles": rel["tiles"].replace("{level}", "{z}").replace("{row}", "{y}").replace("{col}", "{x}")}
    target = datetime.date(2025, 8, 16)
    cand = pd.read_csv(CANDIDATES).sort_values(["cls", "order"])
    keep, looked = [], {}
    for key, group in cand.groupby("cls", sort=False):
        n = 0
        looked[key] = 0
        for _, p in group.iterrows():
            if n >= PER_CLASS:
                break
            looked[key] += 1
            meta = hires.acquisition(rel, p.lon, p.lat)
            day = meta.get("captured")
            if not day or abs((datetime.date.fromisoformat(day) - target).days) > WITHIN_DAYS:
                continue
            keep.append({**p.to_dict(), "captured": day, "resolution_m": meta.get("resolution_m")})
            n += 1
        print(key, n, "of", looked[key], "candidates", flush=True)
    random.Random(SEED).shuffle(keep)
    CUTS.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i, p in enumerate(keep, 1):
        p["id"] = f"G{i:02d}"
        local = hires.Local(p["lon"], p["lat"])
        (w, s), (e, n) = local.to_ll(-WINDOW_M / 2, -WINDOW_M / 2), local.to_ll(WINDOW_M / 2, WINDOW_M / 2)
        mosaic = hires.Mosaic(version, [w, s, e, n])
        (x0, y0), (x1, y1) = mosaic.px(w, n), mosaic.px(e, s)
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        crop = mosaic.image[max(0, y0):y1, max(0, x0):x1]
        size = 240
        img = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
        sx, sy = size / max(1, x1 - x0), size / max(1, y1 - y0)
        sq = np.array([[(mosaic.px(lo, la)[0] - x0) * sx, (mosaic.px(lo, la)[1] - y0) * sy] for lo, la in json.loads(p["square"])], np.int32)
        cv2.polylines(img, [sq], True, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.polylines(img, [sq], True, (0, 230, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (46, 18), (0, 0, 0), -1)
        cv2.putText(img, p["id"], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        p["enlarged_tiles"] = int(mosaic.enlarged)
        cv2.imwrite(str(CUTS / f"{p['id']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(img)
    cols, per_sheet = 6, 36
    for s in range(0, len(tiles), per_sheet):
        part = tiles[s:s + per_sheet]
        rows = math.ceil(len(part) / cols)
        sheet = np.full((rows * 244 + 4, cols * 244 + 4, 3), 20, np.uint8)
        for j, im in enumerate(part):
            r, c = divmod(j, cols)
            sheet[4 + r * 244:4 + r * 244 + 240, 4 + c * 244:4 + c * 244 + 240] = im
        cv2.imwrite(str(OUT / f"ground_check_sheet_{s // per_sheet + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    pd.DataFrame(keep).drop(columns=["square"]).to_csv(SAMPLE, index=False)
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    res["eye_check_sample"] = {"release": RELEASE, "release_date": rel["released"], "within_days": WITHIN_DAYS,
                               "per_class": PER_CLASS, "kept": len(keep), "candidates_looked_at": looked,
                               "captures": pd.Series([k["captured"] for k in keep]).value_counts().to_dict()}
    RESULT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(len(keep), "pixels,", math.ceil(len(tiles) / per_sheet), "sheets")


# ---- C: scoring the eye labels ------------------------------------------------------------------------------------
def run_score():
    import pandas as pd
    sample = pd.read_csv(SAMPLE)
    labels = pd.read_csv(LABELS)
    df = sample.merge(labels[["id", "eye", "note"]], on="id", how="left")
    if df["eye"].isna().any():
        raise SystemExit(f"labels missing for {list(df.loc[df['eye'].isna(), 'id'])}")
    clear = df[df["eye"] != "unclear"]
    per = {}
    for key in KEYS.values():
        d = df[df["cls"] == key]
        c = d[d["eye"] != "unclear"]
        k = int((c["eye"] == key).sum())
        kg = int((c["eye"].map(GROUP) == GROUP[key]).sum())
        per[key] = {"pixels": int(len(d)), "unclear": int((d["eye"] == "unclear").sum()), "agree": k, "share": round(k / max(1, len(c)), 3),
                    "ci95": wilson(k, len(c)), "agree_grouped": kg, "share_grouped": round(kg / max(1, len(c)), 3),
                    "ci95_grouped": wilson(kg, len(c)), "eye_says": c["eye"].value_counts().to_dict()}
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    # area-weighted overall: each class's agreement weighted by its share of the AOI in 2025 (stratified estimate)
    meta = json.loads((ROOT / "data" / "newtashkent" / "meta.json").read_text(encoding="utf-8"))
    share = meta["ground"]["share"]["2025"]
    w = {k: share[k] for k in KEYS.values()}
    tot = sum(w.values())
    res["eye_check"] = {"labelled_by": "the coding agent viewing the cut-outs blind (AI-assisted first pass, to be confirmed by a team member)",
                        "pixels": int(len(df)), "unclear": int((df["eye"] == "unclear").sum()), "by_class": per,
                        "overall_area_weighted": round(sum(w[k] * per[k]["share"] for k in w) / tot, 3),
                        "overall_area_weighted_grouped": round(sum(w[k] * per[k]["share_grouped"] for k in w) / tot, 3),
                        "overall_unweighted": round(float((clear["eye"] == clear["cls"]).mean()), 3),
                        "overall_unweighted_grouped": round(float((clear["eye"].map(GROUP) == clear["cls"].map(GROUP)).mean()), 3)}
    RESULT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["eye_check"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--photos", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    run_photos() if a.photos else run_score() if a.score else run_ab()
