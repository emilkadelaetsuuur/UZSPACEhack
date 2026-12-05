"""High-resolution chips from Esri World Imagery Wayback for GOD EYE / Qwen3-VL.

Frame date = capture date (SRC_DATE from the Wayback metadata layer), never the release date.
Chips: square, same pixel size for all (CHIP_PX), red outline 3 px, no fill.
Tiles, metadata cache and chips stay in data/ (not committed: Esri's terms apply to the imagery).
"""
from __future__ import annotations

import io
import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import requests
from PIL import Image

import vlm

ROOT = Path(__file__).resolve().parent.parent       # repository root
DATA = ROOT / "data"
TILES = DATA / "tiles"
CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"
META_CACHE = DATA / "wayback_meta_cache.json"

ZOOM = 18          # ~0.45 m/px at 41.3 N
CHIP_PX = 448      # one size for every chip (model minimum, see brief section 5)
SIZE_M = 150       # ground side of every chip, m (put into the prompt)
META_LAYERS = (3, 4, 5, 6)   # 15 cm, 30 cm, 60 cm, 1.2 m resolution metadata
R = 6378137.0

_S = requests.Session()
_S.headers["User-Agent"] = "godeye-vlm-chips/1.0"
_lock = threading.Lock()


# ---------------------------------------------------------------- releases
def releases() -> list[dict]:
    f = DATA / "waybackconfig.json"
    if not f.exists():
        f.write_bytes(_S.get(CONFIG_URL, timeout=60).content)
    cfg = json.loads(f.read_text())
    out = []
    for rid, v in cfg.items():
        m = re.search(r"(\d{4}-\d{2}-\d{2})", v["itemTitle"])
        out.append({"release": int(rid), "released": m.group(1),
                    "tiles": v["itemURL"].replace("{level}", "{z}").replace("{row}", "{y}").replace("{col}", "{x}"),
                    "meta": v["metadataLayerUrl"]})
    return sorted(out, key=lambda r: r["released"])


# ---------------------------------------------------------------- capture dates
_meta: dict | None = None


def _meta_cache() -> dict:
    global _meta
    if _meta is None:
        _meta = json.loads(META_CACHE.read_text()) if META_CACHE.exists() else {}
    return _meta


def _save_meta():
    with _lock:
        META_CACHE.write_text(json.dumps(_meta, indent=0))


def capture_info(rel: dict, lon: float, lat: float) -> dict | None:
    """Capture date / resolution / source of the release's imagery at a point."""
    key = f"{rel['release']}:{lon:.5f}:{lat:.5f}"
    cache = _meta_cache()
    if key in cache:
        return cache[key]
    info = None
    for layer in META_LAYERS:
        try:
            r = _S.get(f"{rel['meta']}/{layer}/query", params={
                "geometry": json.dumps({"x": lon, "y": lat}), "geometryType": "esriGeometryPoint",
                "inSR": 4326, "spatialRel": "esriSpatialRelIntersects", "outFields": "*",
                "returnGeometry": "false", "f": "json"}, timeout=30)
            feats = r.json().get("features", [])
        except (requests.RequestException, ValueError):
            continue
        if feats:
            a = {k.upper(): v for k, v in feats[0]["attributes"].items()}
            d = a.get("SRC_DATE2") or a.get("SRC_DATE")
            if isinstance(d, (int, float)) and d > 10**10:      # epoch ms
                cap = datetime.fromtimestamp(d / 1000, tz=timezone.utc).date().isoformat()
            elif d:                                               # yyyymmdd
                s = str(int(d))
                cap = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
            else:
                continue
            info = {"captured": cap, "resolution_m": a.get("SRC_RES"),
                    "source": a.get("NICE_DESC") or a.get("SRC_DESC"), "layer": layer}
            break
    with _lock:
        cache[key] = info
    return info


def frames(lon: float, lat: float, released_from: str = "2021-01-01") -> list[dict]:
    """Distinct imagery frames at a point (one per capture date), oldest first."""
    rels = [r for r in releases() if r["released"] >= released_from]
    with ThreadPoolExecutor(8) as ex:
        infos = list(ex.map(lambda r: capture_info(r, lon, lat), rels))
    _save_meta()
    seen = {}
    for rel, info in zip(rels, infos):
        if info and info["captured"] not in seen:
            seen[info["captured"]] = {**info, "release": rel["release"], "released": rel["released"],
                                      "tiles": rel["tiles"]}
    return sorted(seen.values(), key=lambda f: f["captured"])


def pick_pair(fr: list[dict], date_a: str, date_b: str):
    """BEFORE: latest capture <= date_a (else the oldest). AFTER: earliest capture >= date_b (else the newest)."""
    if len(fr) < 2:
        return None
    before = [f for f in fr if f["captured"] <= date_a]
    after = [f for f in fr if f["captured"] >= date_b]
    b = before[-1] if before else fr[0]
    a = after[0] if after else fr[-1]
    if a["captured"] <= b["captured"]:
        return None
    return b, a


# ---------------------------------------------------------------- tiles and pixels
def merc(lon: float, lat: float) -> tuple[float, float]:
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def _tile(tpl: str, z: int, x: int, y: int) -> Image.Image:
    rid = re.search(r"/tile/(\d+)/", tpl).group(1)
    f = TILES / rid / str(z) / str(y) / f"{x}.jpg"
    if not f.exists():
        r = _S.get(tpl.format(z=z, y=y, x=x), timeout=30)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(r.content)
    return Image.open(io.BytesIO(f.read_bytes())).convert("RGB")


def render(frame: dict, lon: float, lat: float, size_m: float = SIZE_M, zoom: int = ZOOM,
           outline_lonlat: list[tuple[float, float]] | None = None) -> Image.Image:
    """Square chip centred on (lon, lat), `size_m` metres on the ground, CHIP_PX px, optional red outline."""
    cx, cy = merc(lon, lat)
    half = size_m / 2 / math.cos(math.radians(lat))      # mercator metres
    world = 2 * math.pi * R
    res = world / (256 * 2 ** zoom)                        # mercator m per pixel
    px = lambda mx, my: ((mx + world / 2) / res, (world / 2 - my) / res)
    x0, y0 = px(cx - half, cy + half)
    x1, y1 = px(cx + half, cy - half)
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int(x1 // 256), int(y1 // 256)
    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            mosaic.paste(_tile(frame["tiles"], zoom, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    ox, oy = tx0 * 256, ty0 * 256
    chip = mosaic.crop((round(x0 - ox), round(y0 - oy), round(x1 - ox), round(y1 - oy)))
    k = CHIP_PX / chip.width
    chip = chip.resize((CHIP_PX, CHIP_PX), Image.LANCZOS)
    if outline_lonlat:
        pts = []
        for lo, la in outline_lonlat:
            mx, my = merc(lo, la)
            X, Y = px(mx, my)
            pts.append(((X - x0) * k, (Y - y0) * k))
        chip = vlm.draw_outline(chip, pts, width=3)
    return chip


def square_lonlat(lon: float, lat: float, side_m: float) -> list[tuple[float, float]]:
    """Square of side_m metres around a point (used when a site is only a point)."""
    dlat = side_m / 2 / 111320.0
    dlon = side_m / 2 / (111320.0 * math.cos(math.radians(lat)))
    return [(lon - dlon, lat - dlat), (lon + dlon, lat - dlat), (lon + dlon, lat + dlat), (lon - dlon, lat + dlat)]
