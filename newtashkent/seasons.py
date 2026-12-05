"""Evidence ladder, seasons step: did the site turn green again, as a field does? Sentinel-2 beyond the two August dates.

Why: the core run compares two dates, 2023-08-17 and 2025-08-16. On those two dates a harvested field (green crop in
2023, stubble or bare soil in 2025) looks the same as ground cleared for building. The pack's Sentinel-2 scenes come from
Microsoft Planetary Computer; the same archive holds every other Sentinel-2 date. A field turns green again in the next
growing season; ground cleared for building does not.

Source: Sentinel-2 L2A, collection sentinel-2-l2a on Microsoft Planetary Computer (anonymous read token, no account),
tile 42TWL, scenes with eo:cloud_cover below MAX_CLOUD, bands B04, B08 and SCL read onto the pack's 10 m grid.
  - SEASONS: the growing season before the second pack date (Mar-Jul 2025) and the next one (Mar-Aug 2026)
  - per pixel and season: green if NDVI > CROP_NDVI on at least one clear date. CROP_NDVI and the clear SCL classes are the
    frozen run's own (detect_changes.py: 0.45, SCL 2, 4, 5, 7); processing baseline 04.00 and later: DN - 1000, as ESA says
  - per site: field_share = share of the site's pixels (clear in both seasons) green in both seasons
  - field_cycle = field_share >= FIELD_SHARE (half, the same "half or more of the site" rule the core run uses for
    earthworks)

What the step changes (ladder.py): nothing is removed, no polygon, change type, score or sample check changes. Sites with
field_cycle are placed after all other sites in the queue (review_tier "after") and their confidence is set to
uncertain, unless the sub-metre archive shows new roofs there (what the photo shows wins).

Checked on the 8 development points only, before any site or validation value is computed (outputs/seasons_protocol.json):
the rule must not mark a development construction point (DEV-01 to DEV-04) as a field. If it does, ladder.py does not use
it for the queue (field_cycle is then false everywhere) and field_share is kept for reference only: the map offers it as
a view filter, never as a change to the rank. The validation points are compared once afterwards
(outputs/seasons_points.csv), not used to set anything.

Outcome of the submitted run: the rule marks DEV-01 and DEV-03 as fields (both labelled construction in the pack, both
seen as fields on the sub-metre archive by reference_review.py), so it failed this check and is not used for the queue.

Run after detect_changes.py, before ladder.py:   python newtashkent/seasons.py
Needs: rasterio, geopandas (the core environment). Downloads about 1-2 GB of windowed reads, cached in data/_cache/seasons/.
"""
import concurrent.futures as cf
import datetime as dt
import json
import os
import pathlib
import time
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT

import detect_changes as dc

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PACK = ROOT / "pack" / "data" / "uzspace_ch2_new_tashkent_pack"
CACHE = ROOT / "data" / "_cache" / "seasons"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
BBOX = [69.34, 41.16, 69.62, 41.36]                 # the pack's WGS 84 bbox
SEASONS = {"2025": ("2025-03-01", "2025-07-31"), "2026": ("2026-03-01", "2026-08-31")}
MAX_CLOUD = 40
SCL_CLEAR = (2, 4, 5, 7)                             # detect_changes.load_scene()
FIELD_SHARE = 0.5

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")


def grid():
    with rasterio.open(PACK / "02_sentinel2" / "s2_20230817_10m_6band.tif") as src:
        return src.crs, src.transform, src.width, src.height


def search(season):
    start, end = SEASONS[season]
    body = {"collections": ["sentinel-2-l2a"], "bbox": BBOX, "datetime": f"{start}/{end}", "limit": 500,
            "query": {"eo:cloud_cover": {"lt": MAX_CLOUD}}}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))["features"]


_token = {"value": None, "at": 0.0}


def token():
    if not _token["value"] or time.time() - _token["at"] > 1800:
        _token["value"] = json.load(urllib.request.urlopen(TOKEN, timeout=60))["token"]
        _token["at"] = time.time()
    return _token["value"]


def read(item, band, crs, transform, width, height):
    href = item["assets"][band]["href"]
    for attempt in range(4):
        try:
            with rasterio.open(f"/vsicurl/{href}?{token()}") as src, WarpedVRT(
                    src, crs=crs, transform=transform, width=width, height=height,
                    resampling=Resampling.nearest, src_nodata=0, nodata=0) as vrt:
                return vrt.read(1)
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
            _token["value"] = None


def green(item, crs, transform, width, height):
    """Per pixel: 1 green, 0 clear and not green, 255 not clear. Cached."""
    path = CACHE / f"{item['id']}.npy"
    if path.exists():
        return np.load(path)
    red, nir, scl = (read(item, b, crs, transform, width, height) for b in ("B04", "B08", "SCL"))
    offset = 1000 if float(item["properties"].get("s2:processing_baseline", "0")) >= 4 else 0
    red = np.clip(red.astype("float32") - offset, 0, None) / 10000
    nir = np.clip(nir.astype("float32") - offset, 0, None) / 10000
    out = np.full(red.shape, 255, "uint8")
    clear = np.isin(scl, SCL_CLEAR) & (red > 0) & (nir > 0)
    out[clear] = (dc.ratio(nir, red)[clear] > dc.CROP_NDVI).astype("uint8")
    np.save(path, out)
    return out


def season_green(items, crs, transform, width, height):
    """(green on at least one clear date, clear on at least one date) for one season."""
    ever_green = np.zeros((height, width), bool)
    ever_clear = np.zeros((height, width), bool)
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        for i, g in enumerate(pool.map(lambda it: green(it, crs, transform, width, height), items)):
            ever_green |= g == 1
            ever_clear |= g != 255
            if i % 10 == 0:
                print(f"  {i + 1}/{len(items)} scenes")
    return ever_green, ever_clear


def sample(arr, transform, lon, lat, crs):
    xy = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(crs)
    rows, cols = rasterio.transform.rowcol(transform, xy.x.values, xy.y.values)
    return np.array([arr[r, c] for r, c in zip(rows, cols)])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    crs, transform, width, height = grid()
    items = {s: search(s) for s in SEASONS}
    print({s: len(v) for s, v in items.items()}, "Sentinel-2 scenes")
    g, c = {}, {}
    for s, its in items.items():
        g[s], c[s] = season_green(its, crs, transform, width, height)
    field = g["2025"] & g["2026"]
    both_clear = c["2025"] & c["2026"]

    # 1. development points only: the rule must not call a construction point a field
    dev = gpd.read_file(PACK / "04_validation" / "dev_examples.gpkg").to_crs("EPSG:4326")
    lon, lat = dev.geometry.x, dev.geometry.y
    dev["green_2025"] = sample(g["2025"], transform, lon, lat, crs)
    dev["green_2026"] = sample(g["2026"], transform, lon, lat, crs)
    dev["field_cycle"] = dev["green_2025"] & dev["green_2026"]
    construction = dev["label"] == "construction_change"
    passes = not bool(dev.loc[construction, "field_cycle"].any())
    protocol = {
        "written": dt.datetime.now().isoformat(timespec="seconds"),
        "source": "Microsoft Planetary Computer, collection sentinel-2-l2a, tile 42TWL",
        "seasons": SEASONS, "max_cloud_percent": MAX_CLOUD,
        "scenes": {s: sorted({it["properties"]["datetime"][:10] for it in its}) for s, its in items.items()},
        "pixel_rule": f"green in a season = NDVI > {dc.CROP_NDVI} (detect_changes.CROP_NDVI) on at least one clear date "
                      f"(SCL {SCL_CLEAR}); field = green in both seasons",
        "site_rule": f"field_cycle = share of the site's pixels (clear in both seasons) that are field >= {FIELD_SHARE}",
        "development_points": dev[["point_id", "stratum", "label", "green_2025", "green_2026", "field_cycle"]].to_dict("records"),
        "dev_rule": "no development construction point (DEV-01 to DEV-04) may be a field",
        "field_share_min": FIELD_SHARE,
        "passes_dev": passes,
        "validation_points": "not used to set anything; compared after this file was written (seasons_points.csv)",
    }
    (OUT / "seasons_protocol.json").write_text(json.dumps(protocol, indent=2, default=bool), encoding="utf-8")
    print(dev[["point_id", "stratum", "green_2025", "green_2026", "field_cycle"]].to_string(index=False))
    print("passes on dev:", passes)

    # 2. validation points, once, for the record
    val = pd.read_csv(PACK / "04_validation" / "validation_points.csv")
    val["green_2025"] = sample(g["2025"], transform, val["lon"], val["lat"], crs)
    val["green_2026"] = sample(g["2026"], transform, val["lon"], val["lat"], crs)
    val["field_cycle"] = val["green_2025"] & val["green_2026"]
    pts = pd.concat([dev.drop(columns="geometry").rename(columns={"label": "suggested_label"}).assign(set="development"),
                     val.assign(set="validation")])[["point_id", "set", "stratum", "suggested_label", "green_2025",
                                                       "green_2026", "field_cycle"]]
    pts.to_csv(OUT / "seasons_points.csv", index=False)
    v = pts[pts["set"] == "validation"]
    check = {s: f"{int(v[v['stratum'] == s]['field_cycle'].sum())} of {int((v['stratum'] == s).sum())} marked field"
             for s in v["stratum"].unique()}
    print("validation:", check)

    # 3. every site
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].to_crs(crs)
    ids = rasterize(((geom, i + 1) for i, geom in enumerate(sites.geometry)), out_shape=(height, width),
                    transform=transform, fill=0, dtype="int32")
    flat, k = ids.ravel(), np.arange(1, len(sites) + 1)
    n_clear = np.bincount(flat[both_clear.ravel()], minlength=len(sites) + 1)
    n_field = np.bincount(flat[(field & both_clear).ravel()], minlength=len(sites) + 1)
    n_g25 = np.bincount(flat[(g["2025"] & both_clear).ravel()], minlength=len(sites) + 1)
    n_g26 = np.bincount(flat[(g["2026"] & both_clear).ravel()], minlength=len(sites) + 1)
    out = pd.DataFrame({"site_id": sites["site_id"].values, "season_px_clear": n_clear[k],
                        "green_2025_share": np.round(n_g25[k] / np.maximum(n_clear[k], 1), 3),
                        "green_2026_share": np.round(n_g26[k] / np.maximum(n_clear[k], 1), 3),
                        "field_share": np.round(n_field[k] / np.maximum(n_clear[k], 1), 3)})
    out["field_cycle"] = (out["field_share"] >= FIELD_SHARE) & (out["season_px_clear"] > 0) & passes
    out.to_csv(OUT / "seasons_sites.csv", index=False)
    protocol["validation_check"] = check
    protocol["sites_field_cycle"] = int(out["field_cycle"].sum())
    green = out["field_share"] >= FIELD_SHARE
    protocol["sites_green_again_reference"] = int(green.sum())
    (OUT / "seasons_protocol.json").write_text(json.dumps(protocol, indent=2, default=bool), encoding="utf-8")
    print(int(out["field_cycle"].sum()), "of", len(out), "sites with a field cycle")


if __name__ == "__main__":
    main()
