"""Sub-metre before/after photos for more of the queue, without the roof model: for a reviewer to look, nothing else.

hires.py checks the places listed by zones.py (the first 40 sites and the start cells of the zones among them) with the
roof model, and ladder.py turns that result into queue fields. This script adds only the photos for the next sites of
the queue (scale = site, rank up to --top), with the same archive, pair rule and cut-outs as hires.py:

  archive   Esri World Imagery Wayback, every distinct capture since hires.SINCE at the site's reference point
  pair      before = the capture closest to period 1 (2023-08-17), after = the capture closest to period 2 (2025-08-16)
  cut-out   hires.make_chips: a square window around the outline, the archive's own pixels, outline in red

No model and no status: nothing written here changes the score, the confidence, the order or the sample check.
Zones (100 ha and more) are left out: a 400 m window shows only a corner of one; their start cells are hires.py's job.
Capture dates and resolutions are the archive metadata (SRC_DATE2, SRC_RES) at the reference point.

Run:  python newtashkent/photos.py [--top 100] [--workers 4]      (after build_web_data.py: it reads data/newtashkent/sites.geojson)
Writes: data/newtashkent_hires/chips/<site>_before.jpg, <site>_after.jpg (beside the hires.py cut-outs),
        data/newtashkent_hires/photos.json, outputs/photos_sites.csv
Cache:  data/_cache/photos/<site>.json (finished sites are not fetched again)
"""
import argparse
import datetime
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from shapely.geometry import shape

import hires
from hires import Local, closest, make_chips, snapshot_row, version_date, versions_at

ROOT = hires.ROOT
CACHE = hires.CACHE / "photos"
OUT = hires.WORK / "photos.json"


def site_unit(f):
    """The site (a sites.geojson feature, WGS 84) as a hires.py unit, with a reference point inside the outline."""
    s = f["properties"]
    rep = shape(f["geometry"]).representative_point()
    return {"properties": {"unit_id": s["site_id"], "kind": "site", "site_id": s["site_id"], "priority_rank": int(s["priority_rank"]),
                           "change_type": s["change_type"], "cell_ring": None, "lon": round(rep.x, 6), "lat": round(rep.y, 6)},
            "geometry": f["geometry"]}


def photo_pair(unit):
    p = unit["properties"]
    started = time.time()
    record = {"site_id": p["site_id"], "priority_rank": p["priority_rank"], "lat": p["lat"], "lon": p["lon"],
              "snapshots": 0, "before": None, "after": None, "chips": {}, "window_m": None}
    versions = [v for v in versions_at(p["lon"], p["lat"]) if version_date(v) >= hires.SINCE]
    record["snapshots"] = len(versions)
    if len(versions) >= 2:
        before, after = closest(versions, hires.PERIOD_1), closest(versions, hires.PERIOD_2)
        if version_date(after) > version_date(before):
            local = Local(p["lon"], p["lat"])
            record["before"], record["after"] = snapshot_row(before), snapshot_row(after)
            record["chips"], record["window_m"] = make_chips(unit, local, local.to_m(shape(unit["geometry"])), before, after)
    record["seconds"] = round(time.time() - started)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--top", type=int, default=100, help="sites ranked up to this in the queue (default 100)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # outlines: the site polygons as the map draws them (build_web_data.py; review_queue.geojson holds points only)
    queue = sorted(json.loads((ROOT / "data" / "newtashkent" / "sites.geojson").read_text(encoding="utf-8"))["features"],
                   key=lambda f: f["properties"]["priority_rank"])
    in_queue = {f["properties"]["site_id"] for f in queue}
    checked = {u["properties"]["site_id"] for u in json.loads((hires.WORK / "units.geojson").read_text(encoding="utf-8"))["features"]
               if u["properties"]["kind"] == "site"}
    todo = [f for f in queue if f["properties"]["priority_rank"] <= args.top and f["properties"]["scale"] == "site"
            and f["properties"]["site_id"] not in checked]
    CACHE.mkdir(parents=True, exist_ok=True)

    def run(f):
        sid = f["properties"]["site_id"]
        path = CACHE / f"{sid}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        try:
            record = photo_pair(site_unit(f))
        except Exception as exc:              # one place must not stop the run
            print(f"{sid}: failed ({type(exc).__name__}: {exc})", flush=True)
            return None
        path.write_text(json.dumps(record), encoding="utf-8")
        print(f"#{record['priority_rank']:<4d} {sid}  {(record['before'] or {}).get('date')} -> {(record['after'] or {}).get('date')}"
              f"  {record['seconds']}s", flush=True)
        return record

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, todo))
    # every cached site within --top, so a smaller --top after a larger run does not drop finished photos
    records = sorted((json.loads(f.read_text(encoding="utf-8")) for f in CACHE.glob("*.json")), key=lambda r: r["priority_rank"])
    records = [r for r in records if r["site_id"] in in_queue and r["site_id"] not in checked and r["priority_rank"] <= args.top]
    with_pair = [r for r in records if r["chips"]]
    OUT.write_text(json.dumps({
        "generated": datetime.datetime.now().isoformat(timespec="minutes"),
        "scope": f"sites (scale = site) ranked up to {args.top} that hires.py did not check; zones left out",
        "top": args.top, "imagery": "Esri World Imagery Wayback (Maxar, Vantor, Earthstar Geographics and the GIS User Community); capture dates from SRC_DATE2",
        "pair_rule": f"before = capture closest to {hires.PERIOD_1}, after = capture closest to {hires.PERIOD_2}, captures since {hires.SINCE}",
        "used_for_ranking": False, "sites": len(records), "with_pair": len(with_pair),
        "sites_list": records}, indent=1), encoding="utf-8")
    pd.DataFrame([{"site_id": r["site_id"], "priority_rank": r["priority_rank"], "snapshots": r["snapshots"],
                   "before_date": (r["before"] or {}).get("date"), "before_resolution_m": (r["before"] or {}).get("resolution_m"),
                   "after_date": (r["after"] or {}).get("date"), "after_resolution_m": (r["after"] or {}).get("resolution_m"),
                   "window_m": r["window_m"]} for r in records]).to_csv(ROOT / "outputs" / "photos_sites.csv", index=False)
    print(json.dumps({"sites": len(records), "with_pair": len(with_pair)}))


if __name__ == "__main__":
    main()
