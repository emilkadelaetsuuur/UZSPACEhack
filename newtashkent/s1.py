"""Evidence ladder, Sentinel-1 step: radar backscatter change per site (the pack's "optional open extension").

The pack README (section 4.4): "Sentinel-1 SAR (e.g., via Copernicus Data Space) can help separate vertical structural
double-bounce from bare agricultural soil." Its reference points carry s1_vv_diff_db from "S1A RTC QA". This step
computes the same quantity for every pixel and every site, and uses it only as one more confirming source in ladder.py:
it never removes a site, never changes a polygon, the change type or the sample check.

Source: Sentinel-1 RTC (radiometric terrain corrected gamma0, 10 m, UTM 42N) on Microsoft Planetary Computer, the
platform the pack's Sentinel-2 scenes were processed on (collection sentinel-1-rtc, anonymous read token, no account).
  - satellite: Sentinel-1A only, the satellite named in the pack's evidence_source (1C started in 2025; it is left out
    so both years come from the same instrument)
  - windows: WINDOW_DAYS before and after each Sentinel-2 date (2023-08-17, 2025-08-16)
  - per relative orbit and year the mean of linear gamma0, then change in dB = 10 log10(mean 2025 / mean 2023);
    one orbit is used, so every pixel is seen from one geometry in both years

Which orbit (chosen on the 8 development points only): the orbit whose change at the development points agrees best
(Pearson r) with the pack's own s1_vv_diff_db there, among orbits that cover the whole area. The pack's S1 values come
from one processing we do not have; matching them on the development points is how this step checks it measures the
same thing. All orbits' scores are written to the protocol.

Attempt 1, kept on record: the first run averaged the change over all four orbits. Its threshold (0.51 dB) did not
separate the development buildings from the unchanged points, so by its own rule it was not used. That run also
printed validation and site values before this second rule was written; the second rule uses development points only.

Threshold (pack rule: no tuning on the validation set): from the 8 development points only, written to
outputs/s1_protocol.json before any site or validation value is computed. THRESHOLD_DB = the midpoint between the
highest value at an "unchanged" development point and the lowest value at a "building_structure_change" one. The
earthworks points are left out on purpose: graded ground has no double bounce (the pack's own values there are below 0).
If the threshold does not separate those two groups on the development points, the step writes no site signal.

Site rule: a site has a radar structure signal when at least one connected group (8-connected, the core run's
connectivity) of MMU_PX pixels or more inside it has a VV change of THRESHOLD_DB or more: the brief's minimum mapping
unit (1,000 m2), so a site is not supported by scattered speckle. The count of such groups is written too.

Background control (no labels): the same rule is run outside every site. ladder.py uses the site signal for ranking only
if such groups are denser inside the sites than outside them (used_for_ranking in the protocol). If not, the rule mostly
counts the year-to-year change of fields, and the values stay in the outputs for reference only.

Run after hires.py, before ladder.py:   python newtashkent/s1.py
Needs: rasterio, geopandas, scipy (the core environment). Downloads about 1 GB of windowed reads, cached in data/_cache/s1/.
Writes outputs/s1_protocol.json (first), s1_points.csv and s1_check.json (reference points next to the pack's own
S1 values), s1_sites.csv, and data/_cache/s1/s1_dvv_db.tif.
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
from scipy import ndimage

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PACK = ROOT / "pack" / "data" / "uzspace_ch2_new_tashkent_pack"
CACHE = ROOT / "data" / "_cache" / "s1"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
BBOX = [69.34, 41.16, 69.62, 41.36]                 # the pack's WGS 84 bbox
DATES = {"2023": dt.date(2023, 8, 17), "2025": dt.date(2025, 8, 16)}
WINDOW_DAYS = 28
PLATFORM = "sentinel-1a"
POLS = ("vv", "vh")
MMU_PX = 10                                          # 1,000 m2 at 10 m, the core run's minimum mapping unit

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")


def grid():
    with rasterio.open(PACK / "02_sentinel2" / "s2_20230817_10m_6band.tif") as src:
        return src.crs, src.transform, src.width, src.height


def search(year):
    d = DATES[year]
    span = f"{d - dt.timedelta(days=WINDOW_DAYS)}/{d + dt.timedelta(days=WINDOW_DAYS)}"
    body = {"collections": ["sentinel-1-rtc"], "bbox": BBOX, "datetime": span, "limit": 200}
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    feats = json.load(urllib.request.urlopen(req, timeout=120))["features"]
    return [f for f in feats if str(f["properties"].get("platform", "")).lower() == PLATFORM]


_token = {"value": None, "at": 0.0}


def token():
    if not _token["value"] or time.time() - _token["at"] > 1800:
        _token["value"] = json.load(urllib.request.urlopen(TOKEN, timeout=60))["token"]
        _token["at"] = time.time()
    return _token["value"]


def fetch(item, pol, crs, transform, width, height):
    """One scene and polarisation, resampled onto the pack's 10 m grid; linear gamma0, NaN outside the scene."""
    path = CACHE / f"{item['id']}_{pol}.npy"
    if path.exists():
        return np.load(path)
    href = f"{item['assets'][pol]['href']}?{token()}"
    for attempt in range(4):
        try:
            with rasterio.open(f"/vsicurl/{href}") as src, WarpedVRT(
                    src, crs=crs, transform=transform, width=width, height=height,
                    resampling=Resampling.bilinear, src_nodata=src.nodata, nodata=np.nan, dtype="float32") as vrt:
                arr = vrt.read(1).astype("float32")
            break
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
            _token["value"] = None
            href = f"{item['assets'][pol]['href']}?{token()}"
    arr[~np.isfinite(arr) | (arr <= 0)] = np.nan
    np.save(path, arr)
    return arr


ATTEMPT_1 = {
    "processing": "mean over all four relative orbits (71, 78, 151, 173) of the per-orbit dB change",
    "threshold_db": 0.51, "separates_on_dev": False,
    "development_points_dvv_db": {"DEV-01": 0.94, "DEV-02": -0.11, "DEV-03": -0.29, "DEV-04": -3.24,
                                  "DEV-05": 1.13, "DEV-06": 0.40, "DEV-07": 1.03, "DEV-08": -0.86},
    "outcome": "failed its own development-point rule, not used; that run also printed validation and site values",
}


def per_orbit(items, pol, crs, transform, width, height):
    """{orbit: (dB change between the two windows' mean linear backscatter, dates used)} for orbits seen in both years."""
    by_orbit = {}
    for year, feats in items.items():
        for f in feats:
            by_orbit.setdefault(f["properties"]["sat:relative_orbit"], {}).setdefault(year, []).append(f)
    out = {}
    for orbit, years in sorted(by_orbit.items()):
        if set(years) != set(DATES):
            continue
        means = {}
        for year, feats in years.items():
            stack = np.stack([fetch(f, pol, crs, transform, width, height) for f in feats])
            with np.errstate(all="ignore"):
                means[year] = np.nanmean(stack, axis=0)
        with np.errstate(all="ignore"):
            delta = (10 * np.log10(means["2025"] / means["2023"])).astype("float32")
        out[int(orbit)] = (delta, {y: sorted(f["properties"]["datetime"][:10] for f in feats) for y, feats in years.items()})
    return out


def sample(arr, transform, lon, lat, crs):
    xy = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(crs)
    rows, cols = rasterio.transform.rowcol(transform, xy.x.values, xy.y.values)
    return np.array([arr[r, c] for r, c in zip(rows, cols)])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    crs, transform, width, height = grid()
    items = {y: search(y) for y in DATES}
    print({y: len(v) for y, v in items.items()}, "scenes of", PLATFORM)
    needed = [(f, p) for feats in items.values() for f in feats for p in POLS]
    with cf.ThreadPoolExecutor(max_workers=6) as pool:     # fill the cache in parallel
        for i, _ in enumerate(pool.map(lambda fp: fetch(fp[0], fp[1], crs, transform, width, height) is None, needed)):
            if i % 10 == 0:
                print(f"  {i + 1}/{len(needed)} reads")
    vv = per_orbit(items, "vv", crs, transform, width, height)

    # 1. development points only: which orbit, then the threshold, written down before anything else is computed
    dev = gpd.read_file(PACK / "04_validation" / "dev_examples.gpkg").to_crs("EPSG:4326")
    scores = {}
    for orbit, (delta, dates) in vv.items():
        vals = sample(delta, transform, dev.geometry.x, dev.geometry.y, crs)
        cover = float(np.isfinite(delta).mean())
        r = float(np.corrcoef(vals, dev["s1_vv_diff_db"])[0, 1]) if np.isfinite(vals).all() else None
        scores[orbit] = {"dates": dates, "area_covered": round(cover, 3), "dev_r_with_pack": None if r is None else round(r, 2),
                         "dev_dvv_db": {k: (round(float(v), 2) if np.isfinite(v) else None)   # None: outside the orbit
                                        for k, v in zip(dev["point_id"], vals)}}
    eligible = {o: v for o, v in scores.items() if v["area_covered"] >= 0.99 and v["dev_r_with_pack"] is not None}
    orbit = max(eligible, key=lambda o: eligible[o]["dev_r_with_pack"])
    dvv = vv[orbit][0]
    dvh = per_orbit(items, "vh", crs, transform, width, height)[orbit][0]
    profile = {"driver": "GTiff", "dtype": "float32", "count": 2, "crs": crs, "transform": transform, "width": width,
               "height": height, "nodata": np.nan, "compress": "deflate"}
    with rasterio.open(CACHE / "s1_dvv_db.tif", "w", **profile) as dst:
        dst.write(dvv, 1); dst.write(dvh, 2)
        dst.set_band_description(1, f"VV change dB 2025-2023, orbit {orbit}")
        dst.set_band_description(2, f"VH change dB 2025-2023, orbit {orbit}")

    dev["s1_dvv_db"] = sample(dvv, transform, dev.geometry.x, dev.geometry.y, crs)
    unchanged = dev[dev["label"] == "unchanged"]["s1_dvv_db"]
    built = dev[dev["stratum"] == "building_structure_change"]["s1_dvv_db"]
    threshold = round(float((unchanged.max() + built.min()) / 2), 2)
    separates = bool(built.min() > unchanged.max())
    protocol = {
        "written": dt.datetime.now().isoformat(timespec="seconds"),
        "source": "Microsoft Planetary Computer, collection sentinel-1-rtc (gamma0 RTC, 10 m)",
        "platform": PLATFORM, "window_days": WINDOW_DAYS,
        "attempt_1": ATTEMPT_1,
        "orbit_rule": ("the relative orbit whose VV change at the 8 development points agrees best (Pearson r) with the "
                       "pack's own s1_vv_diff_db there, among orbits covering the whole area"),
        "orbits_scored": {str(o): v for o, v in scores.items()},
        "orbit_used": orbit, "orbit_dates": vv[orbit][1],
        "rule": ("THRESHOLD_DB = midpoint between the highest VV change at an 'unchanged' development point and the "
                 "lowest at a 'building_structure_change' development point; earthworks points left out (no double bounce)"),
        "development_points": dev[["point_id", "stratum", "label", "s1_dvv_db", "s1_vv_diff_db"]].round(2).to_dict("records"),
        "threshold_db": threshold, "separates_on_dev": separates,
        "site_rule": f"radar structure signal = a connected group (8-conn) of {MMU_PX}+ pixels with VV change >= threshold inside the site",
        "validation_points": "not used for the orbit or the threshold; compared after both were written (s1_points.csv, s1_check.json)",
    }
    (OUT / "s1_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("orbit", orbit, {o: v["dev_r_with_pack"] for o, v in scores.items()})
    print("threshold", threshold, "dB; separates on dev:", separates)

    # 2. every reference point, next to the pack's own s1_vv_diff_db (a check of this processing, not a tuning step)
    val = pd.read_csv(PACK / "04_validation" / "validation_points.csv")
    val["s1_dvv_db"] = sample(dvv, transform, val["lon"], val["lat"], crs)
    pts = pd.concat([
        dev.drop(columns="geometry").rename(columns={"label": "suggested_label"}).assign(set="development"),
        val.assign(set="validation")])[["point_id", "set", "stratum", "suggested_label", "s1_vv_diff_db", "s1_dvv_db"]]
    pts["s1_dvv_db"] = pts["s1_dvv_db"].round(2)
    pts["above_threshold"] = pts["s1_dvv_db"] >= threshold
    pts.to_csv(OUT / "s1_points.csv", index=False)
    v = pts[pts["set"] == "validation"]
    above = lambda stratum: f"{int(v[v['stratum'] == stratum]['above_threshold'].sum())} of {int((v['stratum'] == stratum).sum())}"
    check = {
        "validation_r_with_pack": round(float(np.corrcoef(v["s1_vv_diff_db"], v["s1_dvv_db"])[0, 1]), 2),
        "validation_median_abs_diff_db": round(float((v["s1_vv_diff_db"] - v["s1_dvv_db"]).abs().median()), 2),
        "validation_above_threshold": {s: above(s) for s in v["stratum"].unique()},
        "orbit_used": orbit, "threshold_db": threshold,
    }
    (OUT / "s1_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print(check)

    # 3. every site
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].to_crs(crs)
    ids = rasterize(((g, i + 1) for i, g in enumerate(sites.geometry)), out_shape=(height, width), transform=transform,
                    fill=0, dtype="int32", all_touched=False)
    up = np.nan_to_num(dvv, nan=-99) >= threshold
    lab, n = ndimage.label(up & (ids > 0), structure=np.ones((3, 3), bool))   # groups cut at site borders
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    owner = ndimage.maximum(ids, lab, index=np.arange(1, n + 1)).astype(int)
    big = sizes >= MMU_PX
    groups = np.bincount(owner[big], minlength=len(sites) + 1)
    flat = ids.ravel()
    valid = np.isfinite(dvv).ravel()
    px = np.bincount(flat, minlength=len(sites) + 1)
    px_valid = np.bincount(flat[valid], minlength=len(sites) + 1)
    px_up = np.bincount(flat[up.ravel()], minlength=len(sites) + 1)
    sum_vv = np.bincount(flat[valid], weights=dvv.ravel()[valid], minlength=len(sites) + 1)
    sum_vh = np.bincount(flat[valid], weights=np.nan_to_num(dvh).ravel()[valid], minlength=len(sites) + 1)
    k = np.arange(1, len(sites) + 1)
    out = pd.DataFrame({
        "site_id": sites["site_id"].values, "s1_px": px[k], "s1_px_valid": px_valid[k], "s1_px_up": px_up[k],
        "s1_mean_dvv_db": np.round(sum_vv[k] / np.maximum(px_valid[k], 1), 2),
        "s1_mean_dvh_db": np.round(sum_vh[k] / np.maximum(px_valid[k], 1), 2),
        "s1_groups": groups[k]})
    out["s1_signal"] = (out["s1_groups"] > 0) & separates     # no signal at all if the rule failed on dev
    out.to_csv(OUT / "s1_sites.csv", index=False)
    print(out["s1_signal"].value_counts().to_dict(), "sites with a radar structure signal")

    # 4. background control (no labels): the same rule outside every site. A site-level radar signal is used for
    #    ranking only if groups are denser inside the sites than outside them; otherwise the rule mostly counts the
    #    year-to-year change of fields, and the values stay in the outputs for reference only.
    inside, outside = (ids > 0) & np.isfinite(dvv), (ids == 0) & np.isfinite(dvv)
    lab_o, n_o = ndimage.label(up & (ids == 0), structure=np.ones((3, 3), bool))
    groups_out = int((ndimage.sum(np.ones_like(lab_o), lab_o, index=np.arange(1, n_o + 1)) >= MMU_PX).sum())
    dens_in = float(groups[1:].sum() / (inside.sum() / 100) * 100)    # groups per 100 ha
    dens_out = float(groups_out / (outside.sum() / 100) * 100)
    control = {
        "share_of_pixels_up_inside_sites": round(float(up[inside].mean()), 3),
        "share_of_pixels_up_outside_sites": round(float(up[outside].mean()), 3),
        "groups_per_100ha_inside_sites": round(dens_in, 1), "groups_per_100ha_outside_sites": round(dens_out, 1),
        "rule": "use the site signal for ranking only if groups per 100 ha inside sites > outside sites",
    }
    used = bool(separates and dens_in > dens_out)
    protocol.update(background_control=control, used_for_ranking=used)
    (OUT / "s1_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    check.update(background_control=control, used_for_ranking=used)
    (OUT / "s1_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print("background control", control, "used for ranking:", used)
    print(pts.to_string(index=False))


if __name__ == "__main__":
    main()
