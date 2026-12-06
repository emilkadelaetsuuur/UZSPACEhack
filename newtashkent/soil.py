"""Soil from an open global model: SoilGrids 2.0 (ISRIC), 250 m, topsoil 0-30 cm. A reference layer, never in the score.

What it is: SoilGrids predicts soil properties worldwide from soil profiles and environmental covariates with machine
learning, on a 250 m grid. It is a model estimate, not a survey and not a laboratory analysis of New Tashkent; a site
of 1,000 m2 sits inside one 250 m cell or a few. SoilGrids leaves built-up areas and water without values.

Read (mean prediction at 0-5, 5-15 and 15-30 cm, averaged with weights 5:10:15, the layer thicknesses):
  clay, sand, silt   g/kg -> %
  soc                organic carbon, dg/kg -> %
  phh2o              pH in water, x10 -> pH
Uncertainty: the 5% and 95% quantiles of clay and sand, averaged the same way: a 90% prediction interval per cell.
Texture class: the USDA soil texture triangle on the mean sand, silt and clay (normalised to 100%).
Spread: the 5th and 95th percentile of each property over the cells of the area, to compare with the 90% interval.
Per site: the mean over the site's 10 m pixels (each takes the value of its 250 m cell), the texture class of those
means and the share of the site without a SoilGrids value. Nothing here is tuned; nothing changes a site or the queue.
It is not soil type in the engineering sense, bearing capacity, contamination or permission to build.

Run:  python newtashkent/soil.py      (GDAL environment; about 21 reads of the area from files.isric.org, cached)
Writes: data/newtashkent/soil.png (texture classes, EPSG:3857 on the bounds of the true-colour images),
        data/newtashkent/soil.json (classes, shares in the AOI, per-site values), outputs/soil_sites.csv,
        outputs/soil_summary.json
Licence: SoilGrids 2.0, ISRIC - World Soil Information, CC BY 4.0.
"""
import json
import os
import pathlib
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine  # noqa: F401  (rasterio dependency)
from PIL import Image
from rasterio import features, warp
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

import detect_changes as dc

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
WEB = ROOT / "data" / "newtashkent"
CACHE = ROOT / "data" / "_cache" / "soilgrids"
BASE = "https://files.isric.org/soilgrids/latest/data"
DEPTHS = [("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15)]
PROPS = {"clay": 10.0, "sand": 10.0, "silt": 10.0, "soc": 100.0, "phh2o": 10.0}    # stored value / factor = unit
NODATA = -32768
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff,.vrt")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "4")

# USDA texture classes: code, key, label, display colour (shades of the soil-survey convention, sand light, clay dark)
TEXTURE = [(1, "sand", "Sand", (236, 222, 170)), (2, "loamy_sand", "Loamy sand", (226, 205, 150)),
           (3, "sandy_loam", "Sandy loam", (214, 186, 128)), (4, "loam", "Loam", (196, 160, 104)),
           (5, "silt_loam", "Silt loam", (222, 196, 120)), (6, "silt", "Silt", (238, 220, 150)),
           (7, "sandy_clay_loam", "Sandy clay loam", (190, 140, 90)), (8, "clay_loam", "Clay loam", (168, 118, 80)),
           (9, "silty_clay_loam", "Silty clay loam", (184, 140, 96)), (10, "sandy_clay", "Sandy clay", (150, 100, 70)),
           (11, "silty_clay", "Silty clay", (140, 96, 72)), (12, "clay", "Clay", (118, 78, 60))]


def grid():
    with rasterio.open(dc.PACK / "02_sentinel2" / "s2_20230817_10m_6band.tif") as src:
        return src.crs, src.transform, src.width, src.height


def read(prop, depth, stat, crs, transform, width, height):
    """One SoilGrids layer on the pack grid (nearest: each 10 m pixel takes its 250 m cell), NaN where no value."""
    path = CACHE / f"{prop}_{depth}_{stat}.npy"
    if path.exists():
        return np.load(path)
    url = f"/vsicurl/{BASE}/{prop}/{prop}_{depth}_{stat}.vrt"
    for attempt in range(4):
        try:
            with rasterio.open(url) as src, WarpedVRT(src, crs=crs, transform=transform, width=width, height=height,
                                                      resampling=Resampling.nearest, src_nodata=NODATA, nodata=NODATA) as vrt:
                a = vrt.read(1).astype("float32")
            break
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    a[a == NODATA] = np.nan
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, a)
    return a


def topsoil(prop, stat, g):
    total = sum(w for _, w in DEPTHS)
    return sum(read(prop, d, stat, *g) * w for d, w in DEPTHS) / total / PROPS[prop]


def texture(sand, silt, clay):
    """USDA texture class code per element (0 where any input is missing)."""
    s = np.nan_to_num(sand + silt + clay, nan=0.0)
    ok = s > 0
    sand, silt, clay = (np.where(ok, v / np.where(ok, s, 1) * 100, np.nan) for v in (sand, silt, clay))
    out = np.zeros(sand.shape, "uint8")
    rules = [  # applied in order, later rules win where they overlap at a border
        (1, (silt + 1.5 * clay) < 15),
        (2, ((silt + 1.5 * clay) >= 15) & ((silt + 2 * clay) < 30)),
        (3, ((clay >= 7) & (clay < 20) & (sand > 52) & ((silt + 2 * clay) >= 30)) | ((clay < 7) & (silt < 50) & ((silt + 2 * clay) >= 30))),
        (4, (clay >= 7) & (clay < 27) & (silt >= 28) & (silt < 50) & (sand <= 52)),
        (5, ((silt >= 50) & (clay >= 12) & (clay < 27)) | ((silt >= 50) & (silt < 80) & (clay < 12))),
        (6, (silt >= 80) & (clay < 12)),
        (7, (clay >= 20) & (clay < 35) & (silt < 28) & (sand > 45)),
        (8, (clay >= 27) & (clay < 40) & (sand > 20) & (sand <= 45)),
        (9, (clay >= 27) & (clay < 40) & (sand <= 20)),
        (10, (clay >= 35) & (sand > 45)),
        (11, (clay >= 40) & (silt >= 40)),
        (12, (clay >= 40) & (sand <= 45) & (silt < 40)),
    ]
    with np.errstate(invalid="ignore"):
        for code, m in rules:
            out[np.nan_to_num(m, nan=0).astype(bool) & ok] = code
    return out


def web_png(cls, crs, transform, path):
    """Palette PNG in EPSG:3857 on the same bounds as the true-colour images (build_web_data.web_image)."""
    h, w = cls.shape
    bounds = rasterio.transform.array_bounds(h, w, transform)
    dst_transform, dw, dh = warp.calculate_default_transform(crs, "EPSG:3857", w, h, *bounds)
    out = np.zeros((dh, dw), "uint8")
    warp.reproject(cls, out, src_transform=transform, src_crs=crs, dst_transform=dst_transform, dst_crs="EPSG:3857",
                   resampling=warp.Resampling.nearest)
    rgba = np.zeros((dh, dw, 4), "uint8")
    for code, _, _, rgb in TEXTURE:
        rgba[out == code] = (*rgb, 255)
    Image.fromarray(rgba, "RGBA").save(path, optimize=True)
    west, south, east, north = warp.transform_bounds("EPSG:3857", "EPSG:4326", *rasterio.transform.array_bounds(dh, dw, dst_transform))
    return [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]


def main():
    g = grid()
    crs, transform, width, height = g
    v = {p: topsoil(p, "mean", g) for p in PROPS}
    q = {(p, s): topsoil(p, s, g) for p in ("clay", "sand") for s in ("Q0.05", "Q0.95")}
    cls = texture(v["sand"], v["silt"], v["clay"])
    aoi = dc.aoi_mask((height, width), transform)
    have = aoi & (cls > 0)

    # per site
    sites = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].to_crs(crs)
    idx = features.rasterize(((geom, i + 1) for i, geom in enumerate(sites.geometry)), out_shape=(height, width),
                             transform=transform, dtype="int32")
    n_all = np.bincount(idx.ravel(), minlength=len(sites) + 1)
    m = (idx > 0) & (cls > 0)
    n_ok = np.bincount(idx[m], minlength=len(sites) + 1)
    means = {}
    for name, arr in {**v, "clay_q05": q[("clay", "Q0.05")], "clay_q95": q[("clay", "Q0.95")],
                      "sand_q05": q[("sand", "Q0.05")], "sand_q95": q[("sand", "Q0.95")]}.items():
        s = np.bincount(idx[m], weights=arr[m], minlength=len(sites) + 1)
        means[name] = np.where(n_ok > 0, s / np.maximum(n_ok, 1), np.nan)
    site_cls = texture(means["sand"], means["silt"], means["clay"])
    label = {c: lab for c, _, lab, _ in TEXTURE}
    rows = []
    for i, sid in enumerate(sites["site_id"], start=1):
        ok = n_ok[i] > 0
        r = {"site_id": sid, "soil_texture": label.get(int(site_cls[i])) if ok else None,
             "soil_no_value_share": round(1 - n_ok[i] / max(1, n_all[i]), 3)}
        for name, digits in (("clay", 0), ("sand", 0), ("silt", 0), ("soc", 2), ("phh2o", 1),
                             ("clay_q05", 0), ("clay_q95", 0), ("sand_q05", 0), ("sand_q95", 0)):
            r[f"soil_{name}"] = round(float(means[name][i]), digits) if ok else None
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "soil_sites.csv", index=False)

    # the area as a whole
    share = {lab: round(float((cls[have] == c).mean()), 4) for c, _, lab, _ in TEXTURE if (cls[have] == c).any()}
    med = {p: round(float(np.nanmedian(v[p][have])), 2) for p in PROPS}
    width90 = {p: round(float(np.nanmedian((q[(p, "Q0.95")] - q[(p, "Q0.05")])[have])), 1) for p in ("clay", "sand")}
    # how much the estimate moves across the area (5th-95th percentile of cells), to set against the interval above
    spread = {p: [round(float(x), 2) for x in np.nanpercentile(v[p][have], [5, 95])] for p in PROPS}
    bounds = web_png(cls, crs, transform, WEB / "soil.png")
    meta = json.loads((WEB / "meta.json").read_text(encoding="utf-8"))
    if bounds != meta["image_bounds"]:
        raise RuntimeError(f"soil.png bounds {bounds} differ from the true-colour images {meta['image_bounds']}")
    summary = {
        "source": "SoilGrids 2.0, ISRIC - World Soil Information (files.isric.org/soilgrids/latest), CC BY 4.0",
        "what": "model estimate on a 250 m grid, topsoil 0-30 cm (0-5, 5-15, 15-30 cm weighted 5:10:15); not a survey or a lab analysis",
        "aoi_share_with_value": round(float(have.sum() / max(1, aoi.sum())), 3),
        "texture_share_of_aoi_with_value": share, "median": med,
        "median_90pct_interval_width_pct_points": width90,
        "aoi_range_5_95": spread,
        "sites": int(len(df)), "sites_with_value": int(df["soil_texture"].notna().sum()),
        "site_texture_counts": df["soil_texture"].value_counts().to_dict(),
        "used_for_ranking": False,
    }
    (OUT / "soil_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    present = [c for c in TEXTURE if c[2] in share]
    web = {**{k: summary[k] for k in ("source", "what", "aoi_share_with_value", "median", "median_90pct_interval_width_pct_points", "aoi_range_5_95", "used_for_ranking")},
           "classes": [{"code": c, "key": k, "label": lab, "hex": "#%02x%02x%02x" % rgb, "share": share[lab]} for c, k, lab, rgb in present],
           "v": str(int(time.time())),
           "sites": {r["site_id"]: [r["soil_texture"], r["soil_clay"], r["soil_sand"], r["soil_silt"], r["soil_soc"], r["soil_phh2o"],
                                    r["soil_clay_q05"], r["soil_clay_q95"], r["soil_no_value_share"]] for r in rows if r["soil_texture"]},
           "site_fields": ["texture", "clay_pct", "sand_pct", "silt_pct", "soc_pct", "ph", "clay_q05", "clay_q95", "no_value_share"]}
    (WEB / "soil.json").write_text(json.dumps(web, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
