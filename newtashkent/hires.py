"""Evidence ladder, step 3: dated sub-metre pairs from the Esri World Imagery Wayback archive for the top of the queue.

For every place listed by zones.py (data/newtashkent_hires/units.geojson: the first 40 sites, the first start cells
of the zones among the first 40 rows, and the 8 development points for the local-VLM benchmark):

  1. archive snapshots at the place: every distinct capture date since SINCE, read from the SRC_DATE2 field of each
     release's metadata layer (capture date, not release date), with its resolution (SRC_RES);
  2. the pair: "before" = the capture closest to period 1 (2023-08-17), "after" = the capture closest to period 2
     (2025-08-16). Neither matches the Sentinel-2 dates; the pair refines what appeared, it does not replace the core;
  3. a grid of 10 m cells inside the outline (at most MAX_CELLS; large places get a coarser grid). A ResNet-18
     building-presence model answers for each cell whether a roof is visible (p >= ROOF_P);
  4. new roof = roof on "after" and p < NO_ROOF_P on "before". Neighbouring new-roof cells form one group; the number
     of groups is the structure count (approximate: on a coarse grid close buildings merge);
  5. dating: on every snapshot the new-roof cells are checked again. Present = at least half of them show a roof,
     absent = under ABSENT_MAX, otherwise unclear. first_seen_after / first_seen_before bracket the appearance;
  6. status, from a closed list: new_structures (n), earthworks_only, no_structure_visible, existing_structures,
     not_checked_coarse (the model was trained on 0.31-0.5 m imagery: a capture whose metadata resolution is coarser than
     COARSE_M, or for which the archive has only zoom-17 tiles, about 0.9 m per pixel, over most of the place), not_checked;
  7. before/after cut-outs at the archive's own resolution (CHIP_PX_MIN to CHIP_PX_MAX pixels square), outline in red
     with a dark edge: a site's outline smoothed for display (outline.py), a zone start cell's 250 m square
     (the same files go to the local VLM).

The model was trained before the hackathon (04.12.2026) on other parts of Tashkent, Kibray and Samarkand; its weights
are not in this repository (brief rule), so this step runs only where models/building_presence.pt exists.
Every threshold below was fixed before the first run on New Tashkent. ladder.py turns the results into queue fields.

Run:  python newtashkent/hires.py [--only site|zone_cell|dev_point] [--threads N]
      python newtashkent/hires.py --collect     (rebuild results.json and outputs/hires_sites.csv from the cache, no model)
      python newtashkent/hires.py --chips       (redraw the cut-outs of finished places from cached tiles, no model)
Writes: data/newtashkent_hires/units/<id>.json (cache: finished places are not recomputed),
        data/newtashkent_hires/chips/<id>_before.jpg, <id>_after.jpg, data/newtashkent_hires/results.json,
        outputs/hires_sites.csv
"""
import argparse
import datetime
import json
import math
import os
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import requests
import shapely
from scipy import ndimage
from shapely.geometry import Polygon, shape

import outline

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT / "data" / "newtashkent_hires"
CACHE = ROOT / "data" / "_cache"                 # downloaded tiles and version lists, not committed
MODEL_PATH = ROOT / "models" / "building_presence.pt"
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
import torch  # noqa: E402
import torchvision  # noqa: E402

PERIOD_1, PERIOD_2 = "2023-08-17", "2025-08-16"
SINCE = "2022-01-01"       # snapshots used: captures from this date on
CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
TILEMAP_URL = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tilemap/{num}/{z}/{y}/{x}"
METADATA_LAYERS = (6, 5, 7, 4, 8)
VERSION_ZOOM = 17          # version lists are keyed by the zoom-17 tile (about 240 m)
ZOOM = 18                  # about 0.45 m per pixel at Tashkent's latitude
TILE = 256

CELL_M = 10.0              # model window around each cell, as in the prototype scan
MIN_STEP_M = 7.0           # densest grid
MAX_CELLS = 1500           # per place
CHIP, CONTEXT, MIN_SIDE_M = 96, 1.6, 18.0   # model input: 96 px window, 1.6 x the cell, at least 18 m (training values)
ROOF_P = 0.8               # roof visible (the prototype scan's threshold)
NO_ROOF_P = 0.5            # a new roof must have been below this on "before"
BLOCK_M = 1200.0           # mosaics are built per block, so a 100 ha place needs no single huge image
MIN_COVERAGE = 0.7         # a snapshot is usable if at least this share of the needed tiles exists
COARSE_M = 0.6             # coarser imagery than the training data (0.31-0.5 m): the model is not used
COARSE_TILES_MAX = 0.5     # ... same if over half of the tiles had to be enlarged from the coarser zoom
NEW_MIN = 0.03             # new_structures: at least 3% of the cells show a new roof
NONE_MAX = 0.05            # no structure: roofs on under 5% of the cells on "after"
ABSENT_MAX = 0.2           # dating: a snapshot is "absent" if under 20% of the new-roof cells show a roof
CHIP_PX_MIN, CHIP_PX_MAX = 480, 1000   # cut-outs: native archive pixels, at least 448 px (brief)
CHIP_MAX_M, CHIP_MIN_M = 400.0, 120.0
STATUS_TEXT = {
    "new_structures": "new structures",
    "earthworks_only": "earthworks only",
    "no_structure_visible": "no structure visible",
    "existing_structures": "structures already on the before image, none new",
    "not_checked_coarse": "not checked (coarse imagery)",
    "not_checked": "not checked (no usable image pair)",
}

session = requests.Session()
session.headers["User-Agent"] = "godeye-review-queue/1.0 (research prototype)"
session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2))
coarse_lock = threading.Lock()


# ---- archive: releases, versions at a point, tiles -------------------------------------------------------------
def get_json(url, **params):
    resp = session.get(url, params=params or None, timeout=40)
    resp.raise_for_status()
    time.sleep(0.2)
    return resp.json()


def releases():
    path = CACHE / "waybackconfig.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(get_json(CONFIG_URL)), encoding="utf-8")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = [{"num": int(num), "released": item["itemTitle"][-11:-1], "tiles": item["itemURL"], "metadata": item["metadataLayerUrl"]}
             for num, item in raw.items()]
    return sorted(items, key=lambda r: r["released"], reverse=True)


def acquisition(release, lon, lat):
    """Capture date, resolution and source of the image at a point, from the release's metadata layer."""
    for layer_id in METADATA_LAYERS:
        try:
            data = get_json(f"{release['metadata']}/{layer_id}/query", f="json", where="1=1", outFields="SRC_DATE2,SRC_RES,NICE_DESC",
                            geometry=f"{lon},{lat}", geometryType="esriGeometryPoint", inSR=4326,
                            spatialRel="esriSpatialRelIntersects", returnGeometry="false")
        except requests.RequestException:
            continue
        for feature in data.get("features", []):
            attrs = feature["attributes"]
            if attrs.get("SRC_DATE2"):
                day = datetime.datetime.fromtimestamp(attrs["SRC_DATE2"] / 1000, datetime.timezone.utc).date()
                return {"captured": day.isoformat(), "resolution_m": attrs.get("SRC_RES"), "source": attrs.get("NICE_DESC")}
    return {}


def tile_xy(lon, lat, zoom):
    n = 2 ** zoom
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def versions_at(lon, lat):
    """Distinct images at a point, oldest first. Releases that reuse an older image are skipped via the tilemap."""
    x, y = tile_xy(lon, lat, VERSION_ZOOM)
    path = CACHE / "nt_versions" / f"{x}_{y}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rel = releases()
    by_num = {r["num"]: i for i, r in enumerate(rel)}
    found, i = [], 0
    while i < len(rel):
        info = get_json(TILEMAP_URL.format(num=rel[i]["num"], z=VERSION_ZOOM, y=y, x=x))
        if not info.get("data", [0])[0]:
            i += 1
            continue
        j = by_num.get(info.get("select", [rel[i]["num"]])[0], i)
        found.append(rel[j])
        i = max(i, j) + 1
    result, seen = [], set()
    for r in found:
        meta = acquisition(r, lon, lat)
        stamp = meta.get("captured") or r["released"]
        if stamp in seen:
            continue
        seen.add(stamp)
        result.append({"release": r["num"], "released": r["released"],
                       "tiles": r["tiles"].replace("{level}", "{z}").replace("{row}", "{y}").replace("{col}", "{x}"), **meta})
    result.sort(key=lambda v: v.get("captured") or v["released"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return result


def version_date(v):
    return v.get("captured") or v["released"]


def tile_path(release, x, y, zoom, enlarged=False):
    return CACHE / "tiles" / str(release) / str(zoom) / f"{x}_{y}{'_up' if enlarged else ''}.jpg"


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def download(template, release, x, y, zoom):
    path = tile_path(release, x, y, zoom)
    if path.exists():
        return True
    try:
        resp = session.get(template.replace("{z}", str(zoom)).replace("{y}", str(y)).replace("{x}", str(x)), timeout=40)
    except requests.RequestException:
        return False
    if resp.status_code != 200 or not resp.content:
        return False
    save(path, resp.content)
    return True


def read_tile(path):
    data = np.fromfile(path, np.uint8)
    tile = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    return tile if tile is not None and tile.shape[:2] == (TILE, TILE) else None


def fetch_tile(args):
    """The tile at ZOOM, or a quarter of the coarser tile enlarged when the archive has no finer one."""
    template, release, x, y, zoom = args
    if download(template, release, x, y, zoom):
        return tile_path(release, x, y, zoom), False
    enlarged = tile_path(release, x, y, zoom, enlarged=True)
    if enlarged.exists():
        return enlarged, True
    with coarse_lock:
        if not download(template, release, x // 2, y // 2, zoom - 1):
            return None, False
    parent = read_tile(tile_path(release, x // 2, y // 2, zoom - 1))
    if parent is None:
        return None, False
    half = TILE // 2
    r, c = (y % 2) * half, (x % 2) * half
    tile = cv2.resize(parent[r:r + half, c:c + half], (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    save(enlarged, cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    return enlarged, True


def world_px(lon, lat, zoom=ZOOM):
    size = TILE * 2 ** zoom
    return (lon + 180.0) / 360.0 * size, (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * size


class Mosaic:
    """One snapshot over a bounding box, assembled from tiles (BGR). only_rings limits the download to those windows."""

    def __init__(self, version, bbox, pad_m=0.0, only_rings=None):
        self.mpp = 156543.03392 * math.cos(math.radians((bbox[1] + bbox[3]) / 2)) / 2 ** ZOOM
        pad = pad_m / self.mpp
        x0, y0 = world_px(bbox[0], bbox[3])
        x1, y1 = world_px(bbox[2], bbox[1])
        self.tx0, self.ty0 = int((x0 - pad) // TILE), int((y0 - pad) // TILE)
        tx1, ty1 = int((x1 + pad) // TILE), int((y1 + pad) // TILE)
        wanted = None
        if only_rings is not None:
            wanted = set()
            for ring in only_rings:
                cx, cy, half, _ = self.window(ring)
                for tx in range(int((cx - half * 2) // TILE), int((cx + half * 2) // TILE) + 1):
                    for ty in range(int((cy - half * 2) // TILE), int((cy + half * 2) // TILE) + 1):
                        wanted.add((tx + self.tx0, ty + self.ty0))
        jobs = [(version["tiles"], version["release"], x, y, ZOOM) for x in range(self.tx0, tx1 + 1)
                for y in range(self.ty0, ty1 + 1) if wanted is None or (x, y) in wanted]
        with ThreadPoolExecutor(8) as pool:
            found = list(pool.map(fetch_tile, jobs))
        self.image = np.full(((ty1 - self.ty0 + 1) * TILE, (tx1 - self.tx0 + 1) * TILE, 3), 110, np.uint8)
        self.tiles, self.missing, self.enlarged = len(jobs), 0, 0
        for (_, _, x, y, _), (path, enlarged) in zip(jobs, found):
            tile = read_tile(path) if path is not None else None
            if tile is None:
                self.missing += 1
                continue
            self.enlarged += enlarged
            r, c = (y - self.ty0) * TILE, (x - self.tx0) * TILE
            self.image[r:r + TILE, c:c + TILE] = tile

    def px(self, lon, lat):
        x, y = world_px(lon, lat)
        return x - self.tx0 * TILE, y - self.ty0 * TILE

    def window(self, ring):
        pts = np.array([self.px(lon, lat) for lon, lat in ring], np.float32)
        (xa, ya), (xb, yb) = pts.min(0), pts.max(0)
        side = max(max(xb - xa, yb - ya) * CONTEXT, MIN_SIDE_M / self.mpp)
        return (xa + xb) / 2, (ya + yb) / 2, side / 2, pts

    def chip(self, ring):
        """Model input: CHIP x CHIP window around the cell plus a fourth channel with the filled cell outline."""
        cx, cy, half, pts = self.window(ring)
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        side = max(8, int(round(half * 2)))
        crop = np.full((side, side, 3), 110, np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.image.shape[1], x0 + side), min(self.image.shape[0], y0 + side)
        if sx1 > sx0 and sy1 > sy0:
            crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = self.image[sy0:sy1, sx0:sx1]
        out = cv2.resize(crop, (CHIP, CHIP), interpolation=cv2.INTER_AREA if side > CHIP else cv2.INTER_CUBIC)
        filled = np.zeros((CHIP, CHIP), np.uint8)
        cv2.fillPoly(filled, [np.round((pts - [x0, y0]) * (CHIP / side)).astype(np.int32)], 255)
        return np.dstack([out, filled])


# ---- model -----------------------------------------------------------------------------------------------------
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model():
    """ResNet-18 with one output and a fourth input channel for the outline mask."""
    if not MODEL_PATH.exists():
        raise SystemExit(f"model weights not found at {MODEL_PATH}: they are not part of the repository (see README)")
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    if state.get("mask"):
        old = model.conv1
        model.conv1 = torch.nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    model.load_state_dict(state["model"])
    model.uses_mask = bool(state.get("mask"))
    return model.eval().to(memory_format=torch.channels_last)


@torch.no_grad()
def predict(model, chips, batch=256):
    out = []
    for start in range(0, len(chips), batch):
        part = chips[start:start + batch]
        rgb = torch.from_numpy(np.ascontiguousarray(part[..., 2::-1])).permute(0, 3, 1, 2).float() / 255.0
        x = (rgb - MEAN) / STD
        if model.uses_mask:
            x = torch.cat([x, torch.from_numpy(np.ascontiguousarray(part[..., 3:4])).permute(0, 3, 1, 2).float() / 255.0], 1)
        out.append(torch.sigmoid(model(x.contiguous(memory_format=torch.channels_last))).squeeze(1).numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


# ---- one place -------------------------------------------------------------------------------------------------
class Local:
    """Local metric frame around a place (error well under 1% over a few km)."""

    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = lon0, lat0
        self.kx, self.ky = 111320.0 * math.cos(math.radians(lat0)), 110540.0

    def to_m(self, geom):
        return shapely.transform(geom, lambda c: np.column_stack([(c[:, 0] - self.lon0) * self.kx, (c[:, 1] - self.lat0) * self.ky]))

    def to_ll(self, x, y):
        return x / self.kx + self.lon0, y / self.ky + self.lat0


def grid(geom_m):
    """Cell centres inside the outline, with their row/column on the grid (for grouping neighbours)."""
    step = max(MIN_STEP_M, math.sqrt(geom_m.area / MAX_CELLS))
    minx, miny, maxx, maxy = geom_m.bounds
    xs, ys = np.arange(minx + step / 2, maxx, step), np.arange(miny + step / 2, maxy, step)
    gx, gy = np.meshgrid(xs, ys)
    col, row = np.meshgrid(np.arange(len(xs)), np.arange(len(ys)))
    gx, gy, col, row = gx.ravel(), gy.ravel(), col.ravel(), row.ravel()
    inside = shapely.contains_xy(geom_m, gx, gy)
    gx, gy, col, row = gx[inside], gy[inside], col[inside], row[inside]
    if len(gx) > MAX_CELLS:
        keep = np.linspace(0, len(gx) - 1, MAX_CELLS).round().astype(int)
        gx, gy, col, row = gx[keep], gy[keep], col[keep], row[keep]
    if len(gx) == 0:
        p = geom_m.representative_point()
        gx, gy, col, row = np.array([p.x]), np.array([p.y]), np.array([0]), np.array([0])
    return gx, gy, col, row, step


def look(model, version, local, gx, gy):
    """Roof probability per cell on one snapshot; share of the needed tiles found; share of enlarged tiles."""
    half = CELL_M / 2
    probs = np.full(len(gx), np.nan, np.float32)
    tiles = missing = enlarged = 0
    blocks = {}
    for i, key in enumerate(zip(np.floor(gx / BLOCK_M).astype(int), np.floor(gy / BLOCK_M).astype(int))):
        blocks.setdefault(key, []).append(i)
    for idx in blocks.values():
        rings = [[local.to_ll(gx[i] + dx, gy[i] + dy) for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half), (-half, -half))]
                 for i in idx]
        lons, lats = [c[0] for r in rings for c in r], [c[1] for r in rings for c in r]
        mosaic = Mosaic(version, [min(lons), min(lats), max(lons), max(lats)], pad_m=30, only_rings=rings)
        tiles, missing, enlarged = tiles + mosaic.tiles, missing + mosaic.missing, enlarged + mosaic.enlarged
        probs[idx] = predict(model, np.stack([mosaic.chip(r) for r in rings]))
    found = tiles - missing
    return probs, (found / tiles if tiles else 0.0), (enlarged / found if found else 0.0)


def cutout(version, geom_ll, window_ll, path):
    """Cut-out of the window with the outline in red over a dark edge; returns the Laplacian sharpness.
    Size: the archive's own pixels over the window, within CHIP_PX_MIN..CHIP_PX_MAX (no blur from resampling)."""
    mosaic = Mosaic(version, window_ll)
    (x0, y0), (x1, y1) = mosaic.px(window_ll[0], window_ll[3]), mosaic.px(window_ll[2], window_ll[1])
    x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
    crop = mosaic.image[max(0, y0):y1, max(0, x0):x1]
    size = int(min(max(crop.shape[0], CHIP_PX_MIN), CHIP_PX_MAX))
    out = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC)
    sx, sy = size / max(1, x1 - x0), size / max(1, y1 - y0)
    edge, line = max(3, round(size / 160)), max(2, round(size / 320))
    for poly in getattr(geom_ll, "geoms", [geom_ll]):
        for ring in [poly.exterior, *poly.interiors]:
            pts = np.array([[(mosaic.px(lon, lat)[0] - x0) * sx, (mosaic.px(lon, lat)[1] - y0) * sy] for lon, lat in ring.coords], np.int32)
            cv2.polylines(out, [pts], True, (20, 20, 20), edge + 2, cv2.LINE_AA)
            cv2.polylines(out, [pts], True, (40, 40, 255), line, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return round(float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)


def closest(versions, day):
    target = datetime.date.fromisoformat(day)
    return min(versions, key=lambda v: abs((datetime.date.fromisoformat(version_date(v)) - target).days))


def snapshot_row(v):
    return {"date": version_date(v), "release": v["release"], "resolution_m": v.get("resolution_m"), "source": v.get("source")}


def coarse(v, enlarged_share=0.0):
    return (v.get("resolution_m") or 0) > COARSE_M or enlarged_share > COARSE_TILES_MAX


def drawn_outline(unit, local, geom_m):
    """What the cut-outs show: a zone start cell's 250 m square, otherwise the outline smoothed for display."""
    ring = unit["properties"].get("cell_ring")
    if ring:
        return Polygon(json.loads(ring) if isinstance(ring, str) else ring)
    smooth = outline.smooth(geom_m)
    return shapely.transform(smooth, lambda c: np.column_stack(local.to_ll(c[:, 0], c[:, 1])))


def make_chips(unit, local, geom_m, before, after):
    """Before / after cut-outs: a square window around the outline (CHIP_MIN_M..CHIP_MAX_M); returns (chips, side)."""
    p = unit["properties"]
    minx, miny, maxx, maxy = geom_m.bounds
    side = min(max(max(maxx - minx, maxy - miny) * 1.25 + 30, CHIP_MIN_M), CHIP_MAX_M)
    cx, cy = ((minx + maxx) / 2, (miny + maxy) / 2) if side < CHIP_MAX_M else (0.0, 0.0)    # (0, 0) = reference point
    (w, s), (e, n) = local.to_ll(cx - side / 2, cy - side / 2), local.to_ll(cx + side / 2, cy + side / 2)
    drawn = drawn_outline(unit, local, geom_m)
    chips = {}
    for which, v in (("before", before), ("after", after)):
        name = f"chips/{p['unit_id']}_{which}.jpg"
        chips[which] = {"file": name, "date": version_date(v), "sharpness": cutout(v, drawn, [w, s, e, n], WORK / name)}
    return chips, round(side)


def check_unit(model, unit):
    p = unit["properties"]
    geom_ll = shape(unit["geometry"])
    local = Local(p["lon"], p["lat"])
    geom_m = local.to_m(geom_ll)
    gx, gy, col, row, step = grid(geom_m)
    versions = [v for v in versions_at(p["lon"], p["lat"]) if version_date(v) >= SINCE]
    record = {"unit_id": p["unit_id"], "kind": p["kind"], "site_id": p.get("site_id"), "priority_rank": p.get("priority_rank"),
              "cells": int(len(gx)), "cell_step_m": round(step, 1), "snapshots": [snapshot_row(v) for v in versions],
              "before": None, "after": None, "status": "not_checked", "new_structures": 0, "new_roof_share": None,
              "roof_share_before": None, "roof_share_after": None, "first_seen_after": None, "first_seen_before": None, "chips": {}}
    if len(versions) < 2:
        return record
    before, after = closest(versions, PERIOD_1), closest(versions, PERIOD_2)
    if version_date(after) <= version_date(before):
        return record
    record["before"], record["after"] = snapshot_row(before), snapshot_row(after)

    # cut-outs first: a reviewer can look even where the model is not used
    record["chips"], record["window_m"] = make_chips(unit, local, geom_m, before, after)

    if coarse(before) or coarse(after):
        record["status"] = "not_checked_coarse"
        return record
    pb, cov_b, enl_b = look(model, before, local, gx, gy)
    pa, cov_a, enl_a = look(model, after, local, gx, gy)
    if min(cov_b, cov_a) < MIN_COVERAGE:
        return record
    if coarse(before, enl_b) or coarse(after, enl_a):
        record["status"] = "not_checked_coarse"
        return record
    new = (pa >= ROOF_P) & (pb < NO_ROOF_P)
    plane = np.zeros((row.max() + 1, col.max() + 1), bool)
    plane[row[new], col[new]] = True
    groups = int(ndimage.label(plane, structure=np.ones((3, 3)))[1])
    record.update(roof_share_before=round(float(np.mean(pb >= ROOF_P)), 3), roof_share_after=round(float(np.mean(pa >= ROOF_P)), 3),
                  new_roof_share=round(float(np.mean(new)), 3))

    # dating: every snapshot, only the new-roof cells
    timeline = []
    for v in versions:
        entry = snapshot_row(v)
        if v is before:
            share, state = 0.0, "absent"                # by definition of a new roof
        elif v is after:
            share, state = 1.0, "present"
        elif not new.any() or coarse(v):
            share, state = None, "unclear"
        else:
            pv, cov, enl = look(model, v, local, gx[new], gy[new])
            share = round(float(np.mean(pv >= ROOF_P)), 3) if cov >= MIN_COVERAGE and not coarse(v, enl) else None
            state = "unclear" if share is None else "present" if share >= 0.5 else "absent" if share < ABSENT_MAX else "unclear"
        timeline.append({**entry, "share_of_new_roofs": share, "state": state})
    record["snapshots"] = timeline

    if record["new_roof_share"] >= NEW_MIN and groups >= 1:
        record["status"], record["new_structures"] = "new_structures", groups
        between = [t for t in timeline if version_date(before) <= t["date"] <= version_date(after)]
        first = next(i for i, t in enumerate(between) if t["state"] == "present")
        record["first_seen_before"] = between[first]["date"]
        record["first_seen_after"] = next((t["date"] for t in reversed(between[:first]) if t["state"] == "absent"), None)
    elif record["roof_share_after"] < NONE_MAX:
        record["status"] = "earthworks_only" if p.get("change_type") == "earthworks" else "no_structure_visible"
    else:
        record["status"] = "existing_structures"
    return record


def collect():
    records = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((WORK / "units").glob("*.json"))]
    order = {"site": 0, "zone_cell": 1, "dev_point": 2}
    records.sort(key=lambda r: (order[r["kind"]], r["priority_rank"] or 0, r["unit_id"]))
    params = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str)) and not k.endswith("_URL")}
    (WORK / "results.json").write_text(json.dumps({
        "generated": datetime.datetime.now().isoformat(timespec="minutes"),
        "imagery": "Esri World Imagery Wayback (Maxar, Vantor, Earthstar Geographics and the GIS User Community); capture dates from SRC_DATE2",
        "model": "ResNet-18 building-presence model (roof visible in a 10 m cell), trained before the hackathon on 0.31-0.5 m "
                 "imagery of other parts of Tashkent, Kibray and Samarkand; not trained on New Tashkent",
        "status_text": STATUS_TEXT, "params": params, "units": records}, indent=1), encoding="utf-8")
    rows = [{"unit_id": r["unit_id"], "kind": r["kind"], "site_id": r["site_id"], "status": r["status"], "new_structures": r["new_structures"],
             "before_date": (r["before"] or {}).get("date"), "before_resolution_m": (r["before"] or {}).get("resolution_m"),
             "after_date": (r["after"] or {}).get("date"), "after_resolution_m": (r["after"] or {}).get("resolution_m"),
             "first_seen_after": r["first_seen_after"], "first_seen_before": r["first_seen_before"],
             "roof_share_before": r["roof_share_before"], "roof_share_after": r["roof_share_after"], "new_roof_share": r["new_roof_share"],
             "cells": r["cells"], "cell_step_m": r["cell_step_m"], "snapshots": len(r["snapshots"])} for r in records]
    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "hires_sites.csv", index=False)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["site", "zone_cell", "dev_point"])
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--ids", help="comma-separated unit ids (a test run on a few places)")
    parser.add_argument("--collect", action="store_true", help="only rebuild the result files from the cache")
    parser.add_argument("--chips", action="store_true", help="only redraw the cut-outs of finished places (no model)")
    args = parser.parse_args()
    if args.collect:
        records = collect()
        print(json.dumps({k: sum(r["status"] == k for r in records) for k in STATUS_TEXT}))
        return
    if args.chips:
        for unit in json.loads((WORK / "units.geojson").read_text(encoding="utf-8"))["features"]:
            uid = unit["properties"]["unit_id"]
            cache = WORK / "units" / f"{uid}.json"
            if args.ids and uid not in args.ids.split(","):
                continue
            if not cache.exists():
                continue
            r = json.loads(cache.read_text(encoding="utf-8"))
            if not r["before"] or not r["after"]:
                continue
            p = unit["properties"]
            local = Local(p["lon"], p["lat"])
            by_release = {v["release"]: v for v in versions_at(p["lon"], p["lat"])}
            r["chips"], r["window_m"] = make_chips(unit, local, local.to_m(shape(unit["geometry"])),
                                                   by_release[r["before"]["release"]], by_release[r["after"]["release"]])
            cache.write_text(json.dumps(r), encoding="utf-8")
            print(uid, r["window_m"], "m", {k: c["sharpness"] for k, c in r["chips"].items()}, flush=True)
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    units = json.loads((WORK / "units.geojson").read_text(encoding="utf-8"))["features"]
    units = [u for u in units if not args.only or u["properties"]["kind"] == args.only]
    if args.ids:
        units = [u for u in units if u["properties"]["unit_id"] in args.ids.split(",")]
    model = load_model()
    (WORK / "units").mkdir(parents=True, exist_ok=True)
    for n, unit in enumerate(units, 1):
        uid = unit["properties"]["unit_id"]
        cache = WORK / "units" / f"{uid}.json"
        if not cache.exists():
            started = time.time()
            try:
                record = check_unit(model, unit)
            except Exception as exc:          # one place must not stop the run
                print(f"{n:3d} {uid}: failed ({type(exc).__name__}: {exc})", flush=True)
                continue
            record["seconds"] = round(time.time() - started)
            cache.write_text(json.dumps(record), encoding="utf-8")
        r = json.loads(cache.read_text(encoding="utf-8"))
        print(f"{n:3d} {uid:14s} {r['status']:21s} n={r['new_structures']:<3d} {(r['before'] or {}).get('date')} -> {(r['after'] or {}).get('date')}  "
              f"roofs {r['roof_share_before']} -> {r['roof_share_after']}  new {r['new_roof_share']}  seen {r['first_seen_after']}..{r['first_seen_before']}"
              f"  {r.get('seconds', '')}s", flush=True)
    records = collect()
    print(json.dumps({k: sum(r["status"] == k for r in records) for k in STATUS_TEXT}))


if __name__ == "__main__":
    main()
