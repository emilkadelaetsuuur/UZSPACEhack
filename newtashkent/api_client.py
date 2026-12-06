"""Client for the static Arasaka Vision data API (api/v1): candidate sites near a point, for an exposure check.

Standard library only, so it runs anywhere Python 3 does. It reads the cells around the point (cell id =
floor(lat * 100)_floor(lon * 100)), keeps the sites whose bounding box can reach the radius, fetches those sites and
measures the distance to their polygons (0 = the point is inside).

  python newtashkent/api_client.py 41.3244 69.4289 500
  python newtashkent/api_client.py 41.3244 69.4289 500 --base http://127.0.0.1:8766/api/v1 --json

Every site returned has status requires_review: physical change only, not a statement about permits or ownership.
"""
import argparse
import json
import math
import urllib.error
import urllib.request

DEFAULT_BASE = "https://godeye.moddai.uz/api/v1"
EARTH_M = 6371008.8
# The site sits behind Cloudflare, which refuses the library-default "Python-urllib" agent (error 1010).
USER_AGENT = "godeye-api-client/1.0"


def get(base, path):
    req = urllib.request.Request(f"{base.rstrip('/')}/{path}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def local_xy(lat0, lon0):
    """Metres east / north of (lat0, lon0); equirectangular, good to well under 1% within 10 km."""
    kx, ky = math.radians(1) * EARTH_M * math.cos(math.radians(lat0)), math.radians(1) * EARTH_M
    return lambda lon, lat: ((lon - lon0) * kx, (lat - lat0) * ky)


def cell_ids(lat, lon, radius_m):
    dlat = radius_m / 111_000 + 1e-6
    dlon = radius_m / (111_000 * math.cos(math.radians(lat))) + 1e-6
    for i in range(math.floor((lat - dlat) * 100), math.floor((lat + dlat) * 100) + 1):
        for j in range(math.floor((lon - dlon) * 100), math.floor((lon + dlon) * 100) + 1):
            yield f"{i}_{j}"


def _segment(ax, ay, bx, by):
    """Distance from the origin to segment a-b."""
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / length))
    return math.hypot(ax + t * dx, ay + t * dy)


def _contains(ring):
    """Ray casting: is the origin inside the ring?"""
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (y1 > 0) != (y2 > 0) and x1 + (0 - y1) * (x2 - x1) / (y2 - y1) > 0:
            inside = not inside
    return inside


def distance_m(lat, lon, geometry):
    xy = local_xy(lat, lon)
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    best = math.inf
    for rings in polygons:
        rings = [[xy(x, y) for x, y in ring] for ring in rings]
        if _contains(rings[0]) and not any(_contains(h) for h in rings[1:]):
            return 0.0
        for ring in rings:
            best = min(best, min(_segment(*a, *b) for a, b in zip(ring, ring[1:])))
    return best


def bbox_distance_m(lat, lon, bbox):
    w, s, e, n = bbox
    xy = local_xy(lat, lon)
    x0, y0 = xy(w, s)
    x1, y1 = xy(e, n)
    return math.hypot(max(x0, 0, -x1), max(y0, 0, -y1))


def nearby(lat, lon, radius_m, base=DEFAULT_BASE):
    """Sites within radius_m of the point, nearest first. covered = False when no cell around the point is monitored."""
    candidates, covered = {}, False
    for cid in cell_ids(lat, lon, radius_m):
        cell = get(base, f"cells/{cid}.json")
        if cell is None:
            continue
        covered = True
        for s in cell["sites"]:
            if bbox_distance_m(lat, lon, s["bbox"]) <= radius_m:
                candidates[s["site_id"]] = s
    found = []
    for site_id in candidates:
        site = get(base, f"sites/{site_id}.json")
        d = distance_m(lat, lon, site["geometry"])
        if d <= radius_m:
            p = site["properties"]
            found.append({"site_id": site_id, "distance_m": round(d, 1), "priority_rank": p["priority_rank"],
                          "change_type": p["change_type"], "confidence": p["confidence"], "area_ha": round(p["area_m2"] / 1e4, 2),
                          "new_built_ha": p.get("new_built_ha"), "status": p["status"], "period_1": p["period_1"],
                          "period_2": p["period_2"], "priority_reason": p["priority_reason"]})
    return {"lat": lat, "lon": lon, "radius_m": radius_m, "covered": covered,
            "sites": sorted(found, key=lambda r: (r["distance_m"], r["priority_rank"]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lat", type=float)
    ap.add_argument("lon", type=float)
    ap.add_argument("radius_m", type=float)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args()
    res = nearby(a.lat, a.lon, a.radius_m, a.base)
    if a.json:
        print(json.dumps(res, indent=1, ensure_ascii=False))
        return
    if not res["covered"]:
        print("Outside the monitored area: no data for this point.")
        return
    print(f"{len(res['sites'])} candidate site(s) within {a.radius_m:g} m of {a.lat}, {a.lon} "
          f"(change between {res['sites'][0]['period_1'] if res['sites'] else '2023-08-17'} and "
          f"{res['sites'][0]['period_2'] if res['sites'] else '2025-08-16'}):")
    for s in res["sites"]:
        print(f"  {s['site_id']:9s} {s['distance_m']:7.1f} m  rank {s['priority_rank']:<5d} {s['change_type']:18s} "
              f"{s['confidence']:9s} {s['area_ha']:8.2f} ha  {s['status']}")


if __name__ == "__main__":
    main()
