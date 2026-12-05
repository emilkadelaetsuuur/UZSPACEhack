"""Display outlines: smooths the 10 m pixel staircase of a site polygon for drawing on maps and cut-outs.

Display only. The analysis, the areas and the files in outputs/ keep the exact pixel polygons.
Steps, in metres: Douglas-Peucker with SIMPLIFY_M turns the 10 m stairs into straight runs, then CHAIKIN_ITER rounds of
Chaikin corner cutting round the corners. A part that would lose more than half its area keeps its exact outline.
Optionally, holes smaller than a given area (the map passes the 1,000 m2 minimum mapping unit) are filled first: they are
a few 10 m pixels that missed the change rule, for example the shadow of a new building, and on sub-metre imagery
their outlines look like detections.
"""
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

SIMPLIFY_M = 5.0       # half a Sentinel-2 pixel
CHAIKIN_ITER = 3


def chaikin(ring, iterations=CHAIKIN_ITER):
    pts = np.asarray(ring, float)[:-1]
    for _ in range(iterations):
        nxt = np.roll(pts, -1, axis=0)
        out = np.empty((len(pts) * 2, 2))
        out[0::2], out[1::2] = 0.75 * pts + 0.25 * nxt, 0.25 * pts + 0.75 * nxt
        pts = out
    return np.vstack([pts, pts[:1]])


def smooth_polygon(poly):
    simple = poly.simplify(SIMPLIFY_M, preserve_topology=True)
    parts = [p for p in shapely.get_parts(simple) if p.geom_type == "Polygon" and len(p.exterior.coords) >= 4]
    out = []
    for p in parts:
        holes = [chaikin(h.coords) for h in p.interiors if len(h.coords) >= 4]
        out.append(Polygon(chaikin(p.exterior.coords), holes))
    smooth = shapely.make_valid(MultiPolygon(out) if len(out) > 1 else out[0]) if out else None
    if smooth is None or smooth.is_empty or smooth.area < 0.5 * poly.area:
        return poly
    return smooth


def fill_holes(geom, min_area):
    """Copy of a polygon or multipolygon (metres) without the holes smaller than min_area m2."""
    parts = [Polygon(p.exterior, [r for r in p.interiors if Polygon(r).area >= min_area])
             for p in shapely.get_parts(geom) if p.geom_type == "Polygon"]
    return shapely.union_all(parts) if parts else geom


def smooth(geom, min_hole_m2=0.0):
    """Smoothed copy of a polygon or multipolygon given in metres; holes under min_hole_m2 filled first."""
    if min_hole_m2:
        geom = fill_holes(geom, min_hole_m2)
    parts = [smooth_polygon(p) for p in shapely.get_parts(geom) if p.geom_type == "Polygon"]
    polys = [q for part in parts for q in shapely.get_parts(part) if q.geom_type == "Polygon"]
    if not polys:
        return geom
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)
