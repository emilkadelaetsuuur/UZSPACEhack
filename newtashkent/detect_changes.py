"""New Tashkent construction change review queue (Challenge 2 core task).

Reads the official data pack, compares Sentinel-2 L2A 2023-08-17 and 2025-08-16, and writes:
  outputs/summary_metrics.csv     template metrics + sample-check counters
  outputs/review_queue.csv        every site after the MMU, ranked; status is always requires_review
  outputs/review_queue.geojson    the same rows as points (EPSG:4326), for the web map
  outputs/candidate_sites.gpkg    site polygons in EPSG:32642, same site_id
  outputs/rejected_candidates.gpkg  patches >= MMU removed by the farm/soil filter, with the reason
  outputs/validation_results.csv  26 validation points, five categories
  outputs/baseline_validation.csv the same check for a plain NDVI-drop rule (comparison row)

Run:  python newtashkent/detect_changes.py [path/to/uzspace_ch2_new_tashkent_pack]
No network access and no training: every threshold is a constant below with the reason it has that value.
Thresholds were set on the 8 development points (04_validation/dev_examples.gpkg) and by looking at the map,
then frozen before the single run on the 26 validation points.
"""
import json
import pathlib
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DEV_MODE = "--dev" in sys.argv          # tuning run: development points only, validation points untouched
PACK = pathlib.Path(ARGS[0]) if ARGS else ROOT / "pack" / "data" / "uzspace_ch2_new_tashkent_pack"
OUT = ROOT / "outputs"
PERIOD_1, PERIOD_2 = "2023-08-17", "2025-08-16"
CRS = "EPSG:32642"
PIXEL_M2 = 100.0

# ---- change rule (set on the 8 development points) -------------------------------------------------------------
# Change vector magnitude over the 6 bands. Dev points: changed 0.103-0.226, unchanged 0.027-0.073 -> between.
T_MAG = 0.09
# Rise of mean visible reflectance (B02-B04). New roofs, concrete and graded soil are brighter than what they replaced.
# Dev points: changed +0.033..+0.097, unchanged -0.000..+0.013 -> between.
T_VIS = 0.025
# Minimum mapping unit from the brief: 1,000 m2 = 10 pixels, 8-connected, no buffer merging.
MMU_PX = 10

# ---- baseline used only for the comparison row (plain NDVI drop) ------------------------------------------------
# Dev points: changed -0.24..-0.26 (one small building +0.02), unchanged -0.05..+0.02.
T_NDVI_BASELINE = 0.15

# ---- surface classes in period 2 -------------------------------------------------------------------------------
# SWIR1 / Red: roofs, concrete and asphalt read low, soil and stubble higher. 1.35 was set by inspecting the ratio map,
# where villages and new blocks are dark and bare fields bright (a map judgement, not a fitted value).
BUILT_RATIO = 1.35
BUILT_NDVI = 0.30          # a built-like pixel must also be mostly free of vegetation
# Tillage index NDTI = (B11 - B12) / (B11 + B12). Dry crop residue (straw) absorbs near 2.1 um and reads high;
# soil, concrete and roofs read low (village pixels inspected on the map: mostly below 0.09). Harvested wheat
# stubble is as bright in red as concrete, so without this test straw fields pass as "built".
BUILT_NDTI = 0.08          # built-like pixels must be below this
RESIDUE_NDTI = 0.12        # crop residue (straw, stubble) above this when the pixel is not green
RESIDUE_NDVI = 0.35
CROP_NDVI = 0.45           # green crop canopy in mid-August
BARE_NDVI = 0.25           # bare or harvested ground

# ---- farm / soil filter (patch level, set by looking at the map; see README) ------------------------------------
# A harvested field is a patch that is mostly crop residue in 2025 and has almost no built-like pixels.
# A ploughed field is a regular, uniform patch that is soil in both periods. Construction on former fields keeps
# roads, slabs and roofs inside the patch, so a patch with built-like pixels is never treated as farm.
FARM_RESIDUE_FRAC = 0.5    # share of the patch covered by crop residue in period 2
FARM_CROP_FRAC = 0.6       # share of the patch that was green crop in period 1 (crop -> bare field)
FARM_BUILT_FRAC = 0.10     # share of built-like pixels in period 2 above which the patch is never treated as farm
FARM_RECT = 0.75           # area / minimum rotated rectangle: fields are close to quadrilaterals
FARM_STD = 0.02            # std of visible reflectance inside the patch in period 2: fields are uniform
TILL_SOIL_RATIO = 1.7      # soil-like SWIR1/Red in both periods
TILL_SOIL_FRAC = 0.6       # share of the patch that is soil in both periods

# ---- priority (transparent sum, shown in the interface) --------------------------------------------------------
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link"}
ROAD_NEAR_M = 300          # a site this close to a major road gets the access bonus
CHANGE_TYPES = ("building_footprint", "paved_surface", "earthworks", "road", "other")


def ratio(a, b):
    """Normalised difference with a guard against division by zero."""
    return (a - b) / np.maximum(a + b, 1e-6)


def load_scene(date):
    tag = date.replace("-", "")
    with rasterio.open(PACK / "02_sentinel2" / f"s2_{tag}_10m_6band.tif") as src:
        dn = src.read()
        transform = src.transform
    with rasterio.open(PACK / "02_sentinel2" / f"s2_{tag}_scl.tif") as src:
        scl = src.read(1)
    nodata = (dn == 65535).any(axis=0)
    refl = dn.astype("float32") / 10000.0
    # SCL classes kept: 2 dark area, 4 vegetation, 5 not vegetated, 7 unclassified.
    # Dropped: 0 no data, 1 saturated, 3 cloud shadow, 6 water, 8-10 cloud and cirrus, 11 snow.
    scl_ok = np.isin(scl, (2, 4, 5, 7))
    return refl, nodata, scl_ok, transform


def indices(p):
    blue, green, red, nir, swir1, swir2 = p
    return {
        "ndvi": ratio(nir, red),
        "ndbi": ratio(swir1, nir),
        "bsi": ratio(swir1 + red, nir + blue),
        "vis": (blue + green + red) / 3.0,
        "swir_red": swir1 / np.maximum(red, 1e-4),
        "ndti": ratio(swir1, swir2),
    }


def aoi_mask(shape_hw, transform):
    aoi = gpd.read_file(PACK / "01_aoi" / "pilot_boundary.gpkg").to_crs(CRS)
    return features.rasterize(((g, 1) for g in aoi.geometry), out_shape=shape_hw, transform=transform).astype(bool)


def label(mask):
    """8-connected components, no buffer merging."""
    return ndimage.label(mask, structure=np.ones((3, 3)))


def polygons(labels, ids, transform):
    """One (Multi)Polygon per component id, in EPSG:32642."""
    keep = np.isin(labels, ids)
    geoms = {}
    for geom, value in features.shapes(labels.astype("int32"), mask=keep, transform=transform, connectivity=8):
        geoms.setdefault(int(value), []).append(shape(geom))
    out = {}
    for value, parts in geoms.items():
        out[value] = parts[0] if len(parts) == 1 else gpd.GeoSeries(parts).union_all()
    return out


def patch_stats(labels, n, layers):
    """Mean of each layer per component (index 1..n)."""
    index = np.arange(1, n + 1)
    return {name: ndimage.mean(layer, labels, index) for name, layer in layers.items()}


def rectangularity(geom):
    rect = geom.minimum_rotated_rectangle
    return geom.area / rect.area if rect.area else 0.0


def elongation(geom):
    rect = geom.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    sides = sorted({round(np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]), 1) for i in range(4)})
    return sides[-1] / max(sides[0], 1.0)


def change_type(s):
    """Physical class from the spectra of the patch; never a legal judgement."""
    if s["elong"] >= 8 and s["area_m2"] < 60000:
        return "road"
    if s["built_frac"] >= 0.35 and s["d_ndbi"] > -0.05:
        return "building_footprint" if s["bright2"] < 0.22 else "paved_surface"
    if s["bare_frac"] >= 0.5:
        return "earthworks"
    return "other"


def confidence(s):
    if s["mag"] >= 2 * T_MAG and s["built_frac"] >= 0.2:
        return "high"
    if s["mag"] >= 1.4 * T_MAG:
        return "medium"
    return "uncertain"


def priority(s):
    """Transparent additive score; every term is printed in priority_reason."""
    terms = {
        "area": round(min(np.log10(s["area_m2"] / 1000.0), 3.0), 2),            # 1,000 m2 -> 0 ... 1 km2+ -> 3
        "built_surface": round(3.0 * s["built_frac"], 2),                        # roofs, slabs, asphalt appeared
        "change_strength": round(min(s["mag"] / T_MAG - 1.0, 2.0), 2),          # how far above the change threshold
        "expansion_into_cropland": 1.0 if s["crop1_frac"] >= 0.5 else 0.0,       # new surface on former fields
        "near_major_road": 0.5 if s["road_m"] <= ROAD_NEAR_M else 0.0,          # serviced land develops first
    }
    return round(sum(terms.values()), 2), terms


def reason_text(s, terms):
    parts = [f"{s['area_m2'] / 10000:.2f} ha of {s['change_type'].replace('_', ' ')}"]
    if s["built_frac"] >= 0.05:
        parts.append(f"{s['built_frac']:.0%} of the site is built-like surface in {PERIOD_2[:4]} (SWIR1/Red < {BUILT_RATIO})")
    if terms["expansion_into_cropland"]:
        parts.append(f"{s['crop1_frac']:.0%} was green crop in {PERIOD_1[:4]}")
    parts.append(f"change magnitude {s['mag']:.2f} (threshold {T_MAG})")
    if terms["near_major_road"]:
        parts.append(f"{s['road_m']:.0f} m from a major road (OSM, context only)")
    return "; ".join(parts) + "."


def evidence_text(s):
    return (f"NDVI {s['d_ndvi']:+.2f}, NDBI {s['d_ndbi']:+.2f}, BSI {s['d_bsi']:+.2f}, "
            f"visible reflectance {s['d_vis']:+.3f}; bare ground {s['bare_frac']:.0%}, "
            f"built-like {s['built_frac']:.0%}. Physical change only, sensors S2.")


def run():
    A, nod_a, scl_a, T = load_scene(PERIOD_1)
    B, nod_b, scl_b, _ = load_scene(PERIOD_2)
    valid = ~nod_a & ~nod_b & scl_a & scl_b & aoi_mask(A.shape[1:], T)
    ia, ib = indices(A), indices(B)
    d = {k: ib[k] - ia[k] for k in ("ndvi", "ndbi", "bsi", "vis")}
    magnitude = np.sqrt(((B - A) ** 2).sum(axis=0))

    raw = valid & (magnitude > T_MAG) & (d["vis"] > T_VIS)
    baseline = valid & (d["ndvi"] < -T_NDVI_BASELINE)
    built2 = (ib["swir_red"] < BUILT_RATIO) & (ib["ndvi"] < BUILT_NDVI) & (ib["ndti"] < BUILT_NDTI)
    residue2 = (ib["ndti"] > RESIDUE_NDTI) & (ib["ndvi"] < RESIDUE_NDVI)
    crop1 = ia["ndvi"] > CROP_NDVI
    bare2 = (ib["ndvi"] < BARE_NDVI) & ~built2
    soil_both = (ia["ndvi"] < BARE_NDVI) & (ia["swir_red"] > TILL_SOIL_RATIO) & (ib["swir_red"] > TILL_SOIL_RATIO)

    labels, n = label(raw)
    sizes = ndimage.sum(raw, labels, np.arange(1, n + 1))
    big = 1 + np.flatnonzero(sizes >= MMU_PX)
    layers = {"mag": magnitude, "built": built2, "crop1": crop1, "bare2": bare2, "soil_both": soil_both, "residue2": residue2,
              "bright2": ib["vis"], "bright2_sq": ib["vis"] ** 2, "d_ndvi": d["ndvi"], "d_ndbi": d["ndbi"],
              "d_bsi": d["bsi"], "d_vis": d["vis"]}
    stats = patch_stats(labels, n, layers)
    geoms = polygons(labels, big, T)

    roads = gpd.read_file(PACK / "03_context" / "osm_roads.gpkg").to_crs(CRS)
    major = roads[roads["highway"].isin(MAJOR_ROADS)].geometry.union_all()

    kept, rejected = [], []
    for value in big:
        i = value - 1
        geom = geoms[value]
        s = {k: float(v[i]) for k, v in stats.items()}
        s.update(area_m2=float(geom.area), built_frac=s.pop("built"), crop1_frac=s.pop("crop1"),
                 bare_frac=s.pop("bare2"), soil_frac=s.pop("soil_both"), residue_frac=s.pop("residue2"), rect=rectangularity(geom), elong=elongation(geom))
        s["std2"] = float(np.sqrt(max(s.pop("bright2_sq") - s["bright2"] ** 2, 0.0)))
        s["road_m"] = float(geom.distance(major))
        no_structures = s["built_frac"] < FARM_BUILT_FRAC
        uniform_field = s["rect"] >= FARM_RECT and s["std2"] <= FARM_STD
        if no_structures and s["residue_frac"] >= FARM_RESIDUE_FRAC:
            rejected.append((geom, s, "agriculture: harvested field, crop residue in 2025 and no built-like surface"))
        elif no_structures and uniform_field and s["crop1_frac"] >= FARM_CROP_FRAC:
            rejected.append((geom, s, "agriculture: crop in 2023, uniform bare field in 2025 (fallow or ploughed)"))
        elif no_structures and uniform_field and s["soil_frac"] >= TILL_SOIL_FRAC:
            rejected.append((geom, s, "bare soil transition: ploughing or soil moisture, soil in both periods"))
        else:
            kept.append((geom, s))

    # queue
    rows = []
    for geom, s in kept:
        s["change_type"] = change_type(s)
        score, terms = priority(s)
        rows.append({"geometry": geom, "score": score, "terms": terms, **s})
    rows.sort(key=lambda r: (-r["score"], -r["area_m2"]))
    sites = gpd.GeoDataFrame(rows, geometry="geometry", crs=CRS)
    sites["site_id"] = [f"CHG-{k:03d}" if len(sites) < 1000 else f"CHG-{k:04d}" for k in range(1, len(sites) + 1)]
    sites["priority_rank"] = np.arange(1, len(sites) + 1)
    rep = sites.geometry.representative_point().to_crs("EPSG:4326")
    sites["lat"], sites["lon"] = rep.y.round(6), rep.x.round(6)
    sites["period_1"], sites["period_2"], sites["status"] = PERIOD_1, PERIOD_2, "requires_review"
    sites["confidence"] = [confidence(r) for _, r in sites.iterrows()]
    sites["sensors_used"] = "S2"
    sites["priority_reason"] = [reason_text(r, r["terms"]) for _, r in sites.iterrows()]
    sites["evidence_note"] = [evidence_text(r) for _, r in sites.iterrows()]
    sites["priority_terms"] = [json.dumps(t) for t in sites["terms"]]
    sites["area_m2"] = sites["area_m2"].round(0)

    OUT.mkdir(exist_ok=True)
    cols = ["site_id", "lat", "lon", "area_m2", "period_1", "period_2", "priority_rank", "priority_reason", "status",
            "evidence_note", "change_type", "confidence", "sensors_used"]
    extra = ["score", "priority_terms", "built_frac", "crop1_frac", "bare_frac", "mag", "d_ndvi", "d_ndbi", "d_bsi",
             "d_vis", "road_m"]
    sites[cols + extra].to_csv(OUT / "review_queue.csv", index=False, float_format="%.4f")
    gpd.GeoDataFrame(sites[cols + ["score", "priority_terms"]], geometry=gpd.points_from_xy(sites["lon"], sites["lat"]),
                     crs="EPSG:4326").to_file(OUT / "review_queue.geojson", driver="GeoJSON")
    sites[cols + ["score"] + ["geometry"]].to_file(OUT / "candidate_sites.gpkg", layer="candidate_sites", driver="GPKG")

    rej = gpd.GeoDataFrame([{"geometry": g, "reason": why, "area_m2": round(s["area_m2"]), "crop_2023_frac": round(s["crop1_frac"], 3),
                             "built_2025_frac": round(s["built_frac"], 3), "residue_2025_frac": round(s["residue_frac"], 3), "rectangularity": round(s["rect"], 3),
                             "brightness_std_2025": round(s["std2"], 4)} for g, s, why in rejected],
                           geometry="geometry", crs=CRS)
    rej.to_file(OUT / "rejected_candidates.gpkg", layer="rejected_candidates", driver="GPKG")

    if DEV_MODE:
        # tuning: only the 8 development points, plus a quicklook of kept (red) and rejected (blue) patches
        dev = gpd.read_file(PACK / "04_validation" / "dev_examples.gpkg").to_crs(CRS).rename(columns={"label": "suggested_label"})
        print(sample_check(dev, sites.geometry).to_string())
        print(sample_check(dev, baseline_sites(baseline, T).geometry).to_string())
        quicklook(B, sites, rej, T)
        print(f"sites {len(sites)}, {sites['area_m2'].sum() / 1e4:.0f} ha; rejected {len(rej)}, {rej.area.sum() / 1e4:.0f} ha; "
              f"largest {sites['area_m2'].max() / 1e4:.0f} ha")
        print(sites[["site_id", "area_m2", "change_type", "confidence", "score", "built_frac", "crop1_frac"]].head(15).to_string())
        return

    # sample check: flagged = inside a site polygon or within 10 m of one
    points = gpd.read_file(PACK / "04_validation" / "validation_points.gpkg").to_crs(CRS)
    results = sample_check(points, sites.geometry)
    results.to_csv(OUT / "validation_results.csv", index=False)
    base_sites = baseline_sites(baseline, T)
    base = sample_check(points, base_sites.geometry)
    base.to_csv(OUT / "baseline_validation.csv", index=False)

    counts = results["category"].value_counts()
    total_m2 = float(sites["area_m2"].sum())
    metrics = pd.read_csv(PACK / "05_templates" / "summary_metrics_template.csv")
    values = {"candidate_change_sites_count": len(sites), "candidate_change_total_area_m2": round(total_m2),
              "candidate_change_total_area_ha": round(total_m2 / 10000, 2)}
    for key, cat in (("diag_supported_detections", "supported_detection"), ("diag_false_positives", "false_positive"),
                     ("diag_missed_changes", "missed_change"), ("diag_correctly_unchanged", "correctly_unchanged"),
                     ("diag_uncertain_cases", "uncertain_case")):
        values[key] = int(counts.get(cat, 0))
    metrics["value"] = [str(values.get(m, "")) for m in metrics["metric"]]  # text, so counts stay integers
    metrics.to_csv(OUT / "summary_metrics.csv", index=False)

    summary = {
        "sites": len(sites), "area_m2": round(total_m2), "area_ha": round(total_m2 / 10000, 2),
        "rejected": len(rej), "rejected_area_ha": round(float(rej.area.sum()) / 10000, 2) if len(rej) else 0,
        "rejected_by_reason": rej["reason"].value_counts().to_dict() if len(rej) else {},
        "by_change_type": sites["change_type"].value_counts().to_dict(),
        "by_confidence": sites["confidence"].value_counts().to_dict(),
        "sample_check": {k: int(v) for k, v in counts.items()},
        "baseline_sample_check": {k: int(v) for k, v in base["category"].value_counts().items()},
        "baseline_sites": len(base_sites), "baseline_area_ha": round(float(base_sites.area.sum()) / 10000, 2),
        "largest_site_ha": round(float(sites["area_m2"].max()) / 10000, 2),
        "params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))},
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "params"}, indent=2))


def quicklook(B, sites, rej, transform):
    """Period-2 true colour with kept sites outlined red and rejected patches blue (outputs/dev_quicklook.png)."""
    from PIL import Image
    rgb = (np.clip(B[[2, 1, 0]] / 0.3, 0, 1) ** 0.8 * 255).transpose(1, 2, 0).astype("uint8")
    hw = B.shape[1:]
    for frame, color in ((sites, (255, 40, 40)), (rej, (60, 140, 255))):
        if len(frame):
            m = features.rasterize(((g.boundary, 1) for g in frame.geometry), out_shape=hw, transform=transform).astype(bool)
            rgb[m] = color
    OUT.mkdir(exist_ok=True)
    Image.fromarray(rgb).save(OUT / "dev_quicklook.png")


def baseline_sites(mask, transform):
    labels, n = label(mask)
    sizes = ndimage.sum(mask, labels, np.arange(1, n + 1))
    big = 1 + np.flatnonzero(sizes >= MMU_PX)
    geoms = polygons(labels, big, transform)
    return gpd.GeoDataFrame(geometry=list(geoms.values()), crs=CRS)


def sample_check(points, site_geoms):
    """Five mutually exclusive categories; only reference-uncertain points go to uncertain_case."""
    tree = gpd.GeoSeries(site_geoms, crs=CRS)
    rows = []
    for _, p in points.iterrows():
        flagged = bool(len(tree)) and float(tree.distance(p.geometry).min()) <= 10.0
        ref = p["suggested_label"]
        if ref == "uncertain":
            category = "uncertain_case"
        elif ref == "construction_change":
            category = "supported_detection" if flagged else "missed_change"
        else:
            category = "false_positive" if flagged else "correctly_unchanged"
        rows.append({"point_id": p["point_id"], "suggested_label": ref,
                     "model_output": "requires_review" if flagged else "not_flagged", "category": category})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
