"""Roof model check in New Tashkent, against the pack's own OpenStreetMap buildings (03_context/osm_buildings.gpkg).

hires.py uses a ResNet-18 building-presence model trained before the hackathon on other districts. This script measures
it here, on the imagery hires.py reads, with the pack's context layer as the reference. Nothing in the queue changes:
it only reports how often the model sees a roof where OSM maps a building, and where OSM maps none.

  positives  10 m cells lying fully inside an OSM building polygon of MIN_BUILDING_M2 or more (one cell per building)
  negatives  10 m cells with no OSM building within NEG_CLEAR_M

Sampling (seeded, SEED): the pack area is cut into STRATA x STRATA blocks. In each block one positive place and one
negative place are drawn: a PLACE_M square around a random OSM building (positives) or a random point (negatives),
redrawn until it holds at least MIN_PER_PLACE eligible cells; then up to PER_PLACE of them are drawn. Positives take up
to MAX_POS_PLACES places per block until POS_PER_STRATUM cells (one cell per building), since few houses hold a whole
10 m cell. A place is what
hires.py scores as one unit: one archive capture, one version list at its centre.

Scoring is hires.py's, unchanged: the capture closest to 2025-08-16 among those since 2022 (hires.py's "after"), the
same tile mosaic, model input, model and threshold (roof = p >= ROOF_P). A place is coarse by hires.coarse(): metadata
resolution coarser than COARSE_M, or more than COARSE_TILES_MAX of its tiles enlarged from zoom 17 (about 0.9 m).
hires.py does not use the model on coarse places; they are scored here anyway and reported apart.

Caveats, also written to the JSON: OSM is undated and incomplete, so a "no OSM building" cell can hold a real roof (for
example one built after the OSM mapping), and an OSM polygon can be on a plot that is empty on the capture; OSM and the
imagery can be offset by a few metres; the model's window (18 m) is wider than the cell, so a negative cell next to
open ground is easy and a positive cell on a small roof is hard. Cells of one place are not independent.

Run (project environment with torch; the GeoPackages are read with sqlite3, no GDAL needed):
    python newtashkent/roof_check.py            sample, score (cached per place in data/_cache/roof_check/), write
    python newtashkent/roof_check.py --sheet    also save cut-outs of the disagreements to data/_cache/roof_check_sheet.jpg
Writes outputs/roof_check.csv (one row per cell) and outputs/roof_check.json (parameters, counts, rates, caveats).
"""
import argparse
import datetime
import json
import math
import pathlib
import sqlite3
import sys

import cv2
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hires  # noqa: E402  (the scoring is hires.py's own)

ROOT = hires.ROOT
PACK = ROOT / "pack" / "data" / "uzspace_ch2_new_tashkent_pack"
CACHE = hires.CACHE / "roof_check"
SEED = 20261206
STRATA = 4                 # 4 x 4 blocks of about 6 x 5.6 km
PLACE_M = 240.0            # about one zoom-17 tile, the unit of hires.py's version lists
PER_PLACE = 20
MIN_PER_PLACE = 5
POS_PER_STRATUM = 24     # positives: more than one place per block, small houses rarely hold a whole 10 m cell
MAX_POS_PLACES = 4
TRIES = 60
MIN_BUILDING_M2 = 100.0
NEG_CLEAR_M = 50.0
LATTICE_M = 2.5            # search step for a 10 m square inside a building
# What the disagreements are, from looking at the cut-outs (--sheet and a sheet of the first 24 fine-imagery misses).
# A human reading, kept here so the JSON carries it; rerun the sheet and revise if the sample or the model changes.
REVIEW_NOTES = {
    "method": "40 m cut-outs of the capture scored, the cell outlined: 12 misses and both false roofs on the first sheet, "
              "then 24 misses on fine imagery only, plus all 5 cells of place S32-P3.",
    "misses_on_osm_buildings": [
        "Mostly real roofs that the model scores below 0.8: of the 24 fine-imagery misses viewed, about 19 are plainly roof "
        "under the cell. 30 of the 67 fine-imagery misses score 0.5 to 0.8, so they fail the threshold, not the detection.",
        "The roofs it misses are of a few kinds: large flat light-grey or beige roofs (industrial, commercial, big houses), "
        "cells deep inside a large roof where the 18 m window shows no edge, dark or black roofs and roofs in shade, "
        "and coloured metal roofs (teal, green, red).",
        "A few are reference errors, not model errors: the OSM outline offset from the roof so the cell sits on grass or a "
        "yard beside it (about 2 of 24), a building under construction with no roof yet (1), a roof cluttered with small objects (1).",
        "Place S32-P3 (capture 2024-06-25, 0 of 5): the OSM outlines cover a greenhouse block; the cells fall on plastic "
        "sheeting, bare soil and grass between the rows. The model is right that these are not built roofs; the reference is the problem.",
    ],
    "roofs_on_no_osm_cells": [
        "Fine imagery (1 of 165): a row of long sheds that are clearly roofs and are missing from OSM; the model is right.",
        "Coarse imagery (1 of 140): a light blurry patch on enlarged tiles, a false roof.",
    ],
    "reading": "On imagery that hires.py actually uses, the model rarely invents a roof (about 1 in 165 cells, and that one was real) "
               "and misses about 3 in 10 cells of mapped buildings, mostly real roofs scored just under 0.8 or large plain roofs. "
               "37 of 231 mapped-roof cells (16%) score below 0.5, the level hires.py reads as 'no roof' on a 'before' capture; "
               "on a before capture such a cell could make an old roof look new (this check scored the after capture only). "
               "On coarse imagery the model is not usable (recall 0.09), which is why hires.py skips it.",
}


# ---- reading the pack without GDAL ------------------------------------------------------------------------------
def read_gpkg(path):
    """Geometries of a GeoPackage's feature table (EPSG:32642): GeoPackage binary header, then WKB."""
    con = sqlite3.connect(path)
    table, = con.execute("select table_name from gpkg_contents where data_type = 'features'").fetchone()
    col, srs = con.execute("select column_name, srs_id from gpkg_geometry_columns where table_name = ?", (table,)).fetchone()
    if srs != 32642:
        raise RuntimeError(f"{path.name}: expected EPSG:32642, found {srs}")
    geoms = []
    for (blob,) in con.execute(f'select "{col}" from "{table}"'):
        if blob is None:
            continue
        envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
        geoms.append(shapely.from_wkb(bytes(blob[8 + envelope:])))
    con.close()
    return geoms


# ---- UTM 42N (EPSG:32642) to WGS 84: Krueger series, millimetre accuracy -----------------------------------------
_A, _F, _K0, _E0, _LON0 = 6378137.0, 1 / 298.257223563, 0.9996, 500000.0, 69.0
_N = _F / (2 - _F)
_AA = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96, _N ** 2 / 48 + _N ** 3 / 15, 17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3, 7 * _N ** 2 / 3 - 8 * _N ** 3 / 5, 56 * _N ** 3 / 15)


def utm_to_ll(x, y):
    xi, eta = np.asarray(y, float) / (_K0 * _AA), (np.asarray(x, float) - _E0) / (_K0 * _AA)
    xi1, eta1 = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, 1):
        xi1 -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta1 -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi1) / np.cosh(eta1))
    lat = chi + sum(d * np.sin(2 * j * chi) for j, d in enumerate(_DELTA, 1))
    lon = math.radians(_LON0) + np.arctan2(np.sinh(eta1), np.cos(xi1))
    return np.degrees(lon), np.degrees(lat)


# ---- sampling ---------------------------------------------------------------------------------------------------
def square(cx, cy, half=hires.CELL_M / 2):
    return shapely.box(cx - half, cy - half, cx + half, cy + half)


def cell_in_building(poly, rng):
    """Centre of a random 10 m square lying fully inside the polygon, or None."""
    minx, miny, maxx, maxy = poly.bounds
    half = hires.CELL_M / 2
    xs, ys = np.arange(minx + half, maxx - half + 1e-6, LATTICE_M), np.arange(miny + half, maxy - half + 1e-6, LATTICE_M)
    if not len(xs) or not len(ys):
        return None
    gx, gy = (a.ravel() for a in np.meshgrid(xs, ys))
    ok = shapely.contains(poly, square(gx, gy))
    if not ok.any():
        return None
    i = rng.choice(np.flatnonzero(ok))
    return float(gx[i]), float(gy[i])


def sample(rng):
    aoi = shapely.union_all(read_gpkg(PACK / "01_aoi" / "pilot_boundary.gpkg"))
    buildings = read_gpkg(PACK / "03_context" / "osm_buildings.gpkg")
    buildings = np.array(buildings, dtype=object)
    tree = shapely.STRtree(buildings)
    areas = shapely.area(buildings)
    big = np.flatnonzero(areas >= MIN_BUILDING_M2)
    cents = shapely.centroid(buildings[big])
    cx, cy = shapely.get_x(cents), shapely.get_y(cents)
    minx, miny, maxx, maxy = aoi.bounds
    sx, sy = (maxx - minx) / STRATA, (maxy - miny) / STRATA
    half = PLACE_M / 2
    cells = []
    for i in range(STRATA):
        for j in range(STRATA):
            block = shapely.intersection(aoi, box(minx + i * sx, miny + j * sy, minx + (i + 1) * sx, miny + (j + 1) * sy))
            if block.is_empty:
                continue
            stratum = f"S{i}{j}"
            # positives: places around random OSM buildings of the block, until POS_PER_STRATUM cells or MAX_POS_PLACES
            pool = big[shapely.contains_xy(block, cx, cy)]
            got, used = 0, set()
            for _ in range(TRIES if len(pool) else 0):
                if got >= POS_PER_STRATUM or len({c["place"] for c in cells if c["stratum"] == stratum and c["kind"] == "osm_building"}) >= MAX_POS_PLACES:
                    break
                c = buildings[rng.choice(pool)].centroid
                place = box(c.x - half, c.y - half, c.x + half, c.y + half)
                inside = [k for k in tree.query(place, predicate="contains") if areas[k] >= MIN_BUILDING_M2 and k not in used]
                found = []
                for k in rng.permutation(inside):
                    pt = cell_in_building(buildings[k], rng)
                    if pt is not None:
                        found.append((pt, int(k)))
                    if len(found) >= min(PER_PLACE, POS_PER_STRATUM - got):
                        break
                if len(found) >= MIN_PER_PLACE:
                    name = f"{stratum}-P{len({c['place'] for c in cells if c['stratum'] == stratum and c['kind'] == 'osm_building'}) + 1}"
                    cells += [dict(kind="osm_building", stratum=stratum, place=name, x=p[0], y=p[1], osm_fid=k) for p, k in found]
                    used.update(k for _, k in found)
                    got += len(found)
            # negatives: a place around a random point of the block, cells with no OSM building within NEG_CLEAR_M
            bx0, by0, bx1, by1 = block.bounds
            for _ in range(TRIES):
                px, py = rng.uniform(bx0, bx1), rng.uniform(by0, by1)
                if not block.contains(shapely.Point(px, py)):
                    continue
                xs = np.arange(px - half + 5, px + half - 4, hires.CELL_M)
                gx, gy = (a.ravel() for a in np.meshgrid(xs, np.arange(py - half + 5, py + half - 4, hires.CELL_M)))
                sq = square(gx, gy)
                near = np.zeros(len(sq), bool)
                hit = tree.query(sq, predicate="dwithin", distance=NEG_CLEAR_M)
                near[hit[0]] = True
                ok = np.flatnonzero(~near & shapely.contains(aoi, sq))
                if len(ok) >= MIN_PER_PLACE:
                    pick = rng.choice(ok, size=min(PER_PLACE, len(ok)), replace=False)
                    cells += [dict(kind="no_osm_building", stratum=stratum, place=f"{stratum}-N1", x=float(gx[k]), y=float(gy[k]), osm_fid=None)
                              for k in pick]
                    break
    df = pd.DataFrame(cells)
    df["lon"], df["lat"] = utm_to_ll(df["x"].values, df["y"].values)
    return df


# ---- scoring (hires.py) -----------------------------------------------------------------------------------------
def score_place(model, rows):
    path = CACHE / f"{rows['place'].iloc[0]}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    lon0, lat0 = float(rows["lon"].mean()), float(rows["lat"].mean())
    versions = [v for v in hires.versions_at(lon0, lat0) if hires.version_date(v) >= hires.SINCE]
    result = {"place": rows["place"].iloc[0], "capture": None, "resolution_m": None, "source": None,
              "coverage": None, "enlarged_share": None, "coarse": None, "p": [None] * len(rows)}
    if versions:
        after = hires.closest(versions, hires.PERIOD_2)
        local = hires.Local(lon0, lat0)
        gx = (rows["lon"].values - lon0) * local.kx
        gy = (rows["lat"].values - lat0) * local.ky
        probs, cov, enl = hires.look(model, after, local, gx, gy)
        result.update(capture=hires.version_date(after), resolution_m=after.get("resolution_m"), source=after.get("source"),
                      release=after["release"], coverage=round(cov, 3), enlarged_share=round(enl, 3),
                      coarse=bool(hires.coarse(after, enl)), p=[round(float(p), 4) for p in probs])
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def rates(df):
    pos, neg = df[df["kind"] == "osm_building"], df[df["kind"] == "no_osm_building"]
    return {"osm_building_cells": len(pos), "roof_on_osm_building": int(pos["roof"].sum()),
            "recall_on_osm_buildings": round(float(pos["roof"].mean()), 3) if len(pos) else None,
            "no_osm_building_cells": len(neg), "roof_on_no_osm_building": int(neg["roof"].sum()),
            "roof_rate_on_no_osm_cells": round(float(neg["roof"].mean()), 3) if len(neg) else None,
            "places": int(df["place"].nunique())}


def sheet(df, path, n=12):
    """Cut-outs (40 m, the capture scored) of the disagreements, the cell in yellow, p in the corner."""
    miss = df[(df["kind"] == "osm_building") & ~df["roof"]].head(n)
    extra = df[(df["kind"] == "no_osm_building") & df["roof"]].head(n)
    tiles = []
    for _, r in pd.concat([miss, extra]).iterrows():
        v = next(v for v in hires.versions_at(*r[["place_lon", "place_lat"]]) if v["release"] == r["release"])
        d = 20 / 111320.0
        bb = [r["lon"] - d / math.cos(math.radians(r["lat"])), r["lat"] - d, r["lon"] + d / math.cos(math.radians(r["lat"])), r["lat"] + d]
        m = hires.Mosaic(v, bb)
        (x0, y0), (x1, y1) = m.px(bb[0], bb[3]), m.px(bb[2], bb[1])
        crop = m.image[int(y0):int(y1), int(x0):int(x1)]
        img = cv2.resize(crop, (200, 200))
        k = 200 * hires.CELL_M / 40 / 2
        cv2.rectangle(img, (int(100 - k), int(100 - k)), (int(100 + k), int(100 + k)), (0, 230, 255), 1)
        cv2.putText(img, f"{'OSM' if r['kind'] == 'osm_building' else 'none'} p={r['p']:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(img)
    while len(tiles) % 6:
        tiles.append(np.zeros((200, 200, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    cells = sample(rng)
    print(cells.groupby("kind").size().to_dict(), "cells in", cells["place"].nunique(), "places", flush=True)
    model = hires.load_model()
    parts = []
    for place, rows in cells.groupby("place", sort=True):
        res = score_place(model, rows)
        rows = rows.copy()
        rows["place_lon"], rows["place_lat"] = float(rows["lon"].mean()), float(rows["lat"].mean())
        for k in ("capture", "resolution_m", "source", "release", "coverage", "enlarged_share", "coarse"):
            rows[k] = res.get(k)
        rows["p"] = res["p"]
        parts.append(rows)
        print(f"{place:7s} {res['capture']} {res['resolution_m']} coarse={res['coarse']} cov={res['coverage']} "
              f"roof {sum(p is not None and p >= hires.ROOF_P for p in res['p'])}/{len(rows)}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df = df[df["p"].notna() & (df["coverage"].fillna(0) >= hires.MIN_COVERAGE)].copy()
    df["p"] = df["p"].astype(float)
    df["roof"] = df["p"] >= hires.ROOF_P
    out = df[["kind", "stratum", "place", "lon", "lat", "capture", "resolution_m", "coarse", "enlarged_share", "p", "roof"]].copy()
    out["lon"], out["lat"] = out["lon"].round(6), out["lat"].round(6)
    out.rename(columns={"p": "roof_probability"}).to_csv(ROOT / "outputs" / "roof_check.csv", index=False)
    fine, coarse_ = df[~df["coarse"].astype(bool)], df[df["coarse"].astype(bool)]
    summary = {
        "generated": datetime.datetime.now().isoformat(timespec="minutes"),
        "what": "ResNet-18 roof model of hires.py on New Tashkent, against the pack's OSM buildings (03_context/osm_buildings.gpkg)",
        "params": {"SEED": SEED, "STRATA": STRATA, "PLACE_M": PLACE_M, "PER_PLACE": PER_PLACE, "MIN_PER_PLACE": MIN_PER_PLACE,
                   "MIN_BUILDING_M2": MIN_BUILDING_M2, "NEG_CLEAR_M": NEG_CLEAR_M, "CELL_M": hires.CELL_M,
                   "ROOF_P": hires.ROOF_P, "COARSE_M": hires.COARSE_M, "COARSE_TILES_MAX": hires.COARSE_TILES_MAX,
                   "MIN_COVERAGE": hires.MIN_COVERAGE, "capture": "closest to 2025-08-16 among captures since 2022 (hires.py's 'after')"},
        "captures": df.groupby("capture")["place"].nunique().to_dict(),
        "all": rates(df), "fine_imagery": rates(fine), "coarse_imagery": rates(coarse_),
        "used_by_hires": "hires.py applies the model only to fine imagery; the fine_imagery figures are the ones that apply to the queue",
        "caveats": [
            "OSM is undated and incomplete: a 'no OSM building' cell can hold a real roof (built after the mapping or never mapped), "
            "and an OSM polygon can stand on a plot that is empty or demolished on the capture.",
            "OSM outlines and the imagery can be offset by a few metres; a cell can be partly roof.",
            "Cells of one place share a capture and a neighbourhood: they are not independent. The counts describe this sample, "
            "not an accuracy for the whole area.",
            "Negatives are drawn at random, so most are open fields far from buildings: an easy case. The roof rate there is a floor "
            "for false roofs, not their rate next to buildings.",
        ],
        "disagreements_review": REVIEW_NOTES,
    }
    (ROOT / "outputs" / "roof_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("captures", "all", "fine_imagery", "coarse_imagery")}, indent=1))
    if args.sheet:
        sheet(df, hires.CACHE / "roof_check_sheet.jpg")
        print("sheet:", hires.CACHE / "roof_check_sheet.jpg")


if __name__ == "__main__":
    main()
