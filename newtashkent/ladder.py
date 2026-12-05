"""Evidence ladder: writes the results of zones.py, hires.py, s1.py and seasons.py into the required queue files.

The Sentinel-2 run (detect_changes.py) stays the core and is kept as outputs/review_queue_s2.csv. Ladder steps never
remove a site, never change a polygon, a site_id, the counts or the sample check, and status stays requires_review.
They change only these fields (brief v2, section 6):
  scale            site | zone (zones.py: 100 ha and more)
  priority_reason  the Sentinel-2 sentence, then one sentence per step
  priority_terms   a sixth term, confirmation: CONFIRMATION when the sub-metre archive shows new roofed structures;
                   a seventh, radar: RADAR when Sentinel-1 shows a structure signal (s1.py: a group of 1,000 m2 or more
                   whose VV backscatter rose by the threshold set on the development points), and only if s1.py's
                   background control passed (used_for_ranking); otherwise the radar values are written for reference
  review_tier      first | after, only if seasons.py passed its development-point check: "after" when it finds a field
                   cycle (the site turned green again in spring 2025 and spring 2026 on half or more of it) and the
                   sub-metre archive shows no new roofs there. In the submitted run the check failed: no review_tier
  field_share      seasons.py's share of the site green in both springs, for reference (written either way)
  score, priority_rank   the sum with the new terms; sorted by review_tier, then score, then area (the core run's
                   tie-break), so every "after" site comes after every "first" site and keeps its score
  confidence       one level up with new structures or a scored radar structure signal (once, even with both);
                   uncertain when no structure is visible on the "after" image, and for review_tier "after"
                   (sites only: a zone is checked at two start cells, and absence there says little about the zone;
                   and not for paved surfaces and roads, which have no roof)
  sensors_used     S2+S1 for every site once s1.py has run; S2+S1+VHR where a sub-metre pair was actually used
                   (VHR: very high resolution archive)
  hires_*          sub-metre status, number of new roof groups, the image dates and the appearance interval
  mag              written with 6 decimals: the value the confidence rule used (4 decimals made two sites look misclassified)
  lat, lon         written with 6 decimals. The core run wrote 4 (about 10 m), which put the point of 64 thin sites just
                   outside their polygon; the brief asks for a point inside it. Same representative point, same values.
  evidence_note    earthworks sites say in words that they are recorded as ground work, not as a new build (brief:
                   document regrading or demolition in evidence_note); sub-metre sites say where that check is

Run after zones.py, hires.py, s1.py and seasons.py:  python newtashkent/ladder.py
Writes outputs/review_queue.csv, review_queue.geojson, candidate_sites.gpkg, ladder_summary.json; keeps review_queue_s2.csv.
"""
import json
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
CONFIRMATION = 1.0         # one confirming source: the sub-metre archive
RADAR = 1.0                # the other confirming source: Sentinel-1 (s1.py), same weight
LEVELS = ["uncertain", "medium", "high"]
NO_ROOF_TYPES = ("paved_surface", "road")   # new pavement or a road has no roof: no roof is no argument against them
REQUIRED = ["site_id", "lat", "lon", "area_m2", "period_1", "period_2", "priority_rank", "priority_reason", "status",
            "evidence_note", "change_type", "confidence", "sensors_used"]
S1_COLS = ["s1_signal", "s1_groups", "s1_mean_dvv_db"]
SEASON_COLS = ["field_share"]                 # + review_tier when seasons.py passed its development-point check
HIRES_COLS = ["hires_status", "hires_new_structures", "hires_before", "hires_after", "hires_first_seen_after",
              "hires_first_seen_before", "hires_scope"]
# detect_changes.change_type(): earthworks = half or more of the site is bare ground in 2025 and the built-surface rule
# does not apply. At 10 m a cleared (demolished) plot looks the same, so the note covers both.
EARTHWORKS_NOTE = ("Earthworks or regrading: 50% or more bare ground in 2025 and not enough built-like surface for a "
                   "building class, so it is recorded as ground work, not as a new build. It can be site preparation, "
                   "a cleared plot, a quarry or a harvested field.")


def inside_points(site_ids):
    """lat / lon of each site's representative point with 6 decimals, from the polygons in candidate_sites.gpkg.
    The same point detect_changes.py computed (it rounded to 6 and its CSV kept 4); checked against the 4-decimal values."""
    polys = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]].set_index("site_id")
    rep = polys.geometry.representative_point().to_crs("EPSG:4326")
    pts = pd.DataFrame({"lat": rep.y.round(6), "lon": rep.x.round(6)}).loc[site_ids]
    inside = polys.geometry.loc[site_ids].contains(
        gpd.GeoSeries(gpd.points_from_xy(pts["lon"], pts["lat"]), index=pts.index, crs="EPSG:4326").to_crs(polys.crs))
    if not inside.all():
        raise RuntimeError(f"points outside their polygon: {list(inside[~inside].index[:5])}")
    return pts


def s2_queue():
    """The core run's queue. The first ladder run after detect_changes.py saves it as review_queue_s2.csv."""
    queue = pd.read_csv(OUT / "review_queue.csv")
    if "scale" in queue.columns:
        return pd.read_csv(OUT / "review_queue_s2.csv")
    queue.to_csv(OUT / "review_queue_s2.csv", index=False, float_format="%.4f")
    return queue


def hires_by_site():
    """One record per queue site: a checked site, or a zone summarised over its checked start cells."""
    path = OUT / "hires_sites.csv"
    if not path.exists():
        return {}
    rows = pd.read_csv(path).replace({np.nan: None})
    out = {}
    for r in rows[rows["kind"] == "site"].to_dict("records"):
        out[r["site_id"]] = {**r, "scope": "site"}
    for site_id, cells in rows[rows["kind"] == "zone_cell"].groupby("site_id"):
        cells = cells.to_dict("records")
        hits = [c for c in cells if c["status"] == "new_structures"]
        pick = dict(hits[0] if hits else cells[0])
        if hits:
            pick["new_structures"] = int(sum(c["new_structures"] for c in hits))
            pick["first_seen_before"] = min(c["first_seen_before"] for c in hits)
            after = [c["first_seen_after"] for c in hits if c["first_seen_after"]]
            pick["first_seen_after"] = min(after) if after else None
        pick["scope"] = f"zone start cells {', '.join(c['unit_id'].rsplit('-', 1)[1] for c in cells)}"
        out[site_id] = pick
    return out


def hires_sentence(h):
    where = "Sub-metre archive" if h["scope"] == "site" else f"Sub-metre archive ({h['scope']})"
    status, before, after = h["status"], h["before_date"], h["after_date"]
    if status == "new_structures":
        n = int(h["new_structures"])
        seen = (f"first seen between {h['first_seen_after']} and {h['first_seen_before']}" if h["first_seen_after"]
                else f"first seen by {h['first_seen_before']}")
        return f"{where}: {n} new roofed structure{'s' if n != 1 else ''} (groups of 10 m cells) absent on {before}, present on {after}; {seen}."
    if status == "no_structure_visible":
        return f"{where}: no roofed structure visible on {after} (open ground or work below roof level)."
    if status == "earthworks_only":
        return f"{where}: no roofs on {after}; open ground only (earthworks, a quarry and a harvested field look alike here)."
    if status == "existing_structures":
        return f"{where}: roofs already on {before}, none new by {after}."
    if status == "not_checked_coarse":
        return (f"{where}: not checked (coarse imagery: archive tiles here are coarser than the 0.31-0.5 m imagery "
                f"the roof model was trained on); pair {before} / {after} shown for review.")
    return f"{where}: not checked (no usable image pair)."


def s1_by_site():
    """s1.py results and its protocol, or nothing when the step has not run."""
    path = OUT / "s1_sites.csv"
    if not path.exists():
        return {}, None
    protocol = json.loads((OUT / "s1_protocol.json").read_text(encoding="utf-8"))
    return pd.read_csv(path).set_index("site_id").to_dict("index"), protocol


def s1_sentence(s, threshold, used):
    if not used:
        return (f"Sentinel-1 radar, for reference only (not scored: fields outside the sites show as many radar changes, "
                f"see s1_check.json): site mean VV change {s['s1_mean_dvv_db']:+.2f} dB, Aug 2023 vs Aug 2025.")
    if s["s1_groups"]:
        n = int(s["s1_groups"])
        return (f"Sentinel-1 radar (VV, Aug 2023 vs Aug 2025): {n} group{'s' if n != 1 else ''} of 1,000 m2 or more with "
                f"backscatter up {threshold} dB or more, a sign of new vertical structures; site mean {s['s1_mean_dvv_db']:+.2f} dB.")
    return (f"Sentinel-1 radar (VV, Aug 2023 vs Aug 2025): no group of 1,000 m2 with backscatter up {threshold} dB; "
            f"site mean {s['s1_mean_dvv_db']:+.2f} dB (ground work and paving give no radar signal).")


def seasons_by_site():
    """seasons.py results (field_cycle is false everywhere when it failed its development-point rule), or nothing."""
    path = OUT / "seasons_sites.csv"
    if not path.exists():
        return {}, None
    protocol = json.loads((OUT / "seasons_protocol.json").read_text(encoding="utf-8"))
    return pd.read_csv(path).set_index("site_id").to_dict("index"), protocol


def main():
    queue = s2_queue()
    scale = pd.read_csv(OUT / "site_scale.csv", dtype={"mag": str})
    sites = queue.merge(scale, on="site_id", suffixes=("", "_exact"))
    if len(sites) != len(queue):
        raise RuntimeError("site_scale.csv does not match the queue: run zones.py again")
    hires = hires_by_site()
    s1, protocol = s1_by_site()
    seasons, season_protocol = seasons_by_site()
    tiers = bool(season_protocol and season_protocol.get("passes_dev"))
    season_cols = SEASON_COLS + (["review_tier"] if tiers else [])

    sites["s2_priority_rank"], sites["s2_score"], sites["s2_confidence"] = sites["priority_rank"], sites["score"], sites["confidence"]
    rows = []
    for r in sites.to_dict("records"):
        terms = {k: v for k, v in json.loads(r["priority_terms"]).items() if k != "confirmation"}
        reason = [r["priority_reason"]]
        if r["scale"] == "zone":
            reason.append("Large connected zone of change (100 ha or more): review it by parts, starting at the cells in zone_cells.csv.")
        h = hires.get(r["site_id"])
        rs = s1.get(r["site_id"])
        confidence, sensors, confirm, radar = r["confidence"], "S2", 0.0, 0.0
        if rs:
            used = bool(protocol.get("used_for_ranking"))
            reason.append(s1_sentence(rs, protocol["threshold_db"], used))
            sensors = "S2+S1"
            radar = RADAR if rs["s1_signal"] and used else 0.0
        if h:
            reason.append(hires_sentence(h))
            if h["status"] == "new_structures":
                confirm = CONFIRMATION
            if not h["status"].startswith("not_checked"):
                sensors += "+VHR"
        fs, tier = seasons.get(r["site_id"]), "first"
        if tiers and fs and fs["field_cycle"] and not confirm:
            tier = "after"
            reason.append(f"Seasons (Sentinel-2, Mar-Jul 2025 and Mar-Aug 2026): {fs['field_share']:.0%} of the site turned green "
                          "again in both springs, as a field does; placed after all other sites, score unchanged.")
        if confirm or radar:                     # one level up for confirmation, once even with two sources
            confidence = LEVELS[min(LEVELS.index(confidence) + 1, len(LEVELS) - 1)]
        if h and h["status"] == "no_structure_visible" and h["scope"] == "site" and r["change_type"] not in NO_ROOF_TYPES:
            confidence = "uncertain"             # what the sub-metre image shows wins; a zone's two start cells prove little
        if tier == "after":
            confidence = "uncertain"
        terms["confirmation"] = confirm
        if rs and protocol.get("used_for_ranking"):
            terms["radar"] = radar
        if sensors != "S2":                      # the note holds the Sentinel-2 values only; say where the rest is
            r["evidence_note"] = r["evidence_note"].replace("sensors S2.", "Sentinel-2 values; Sentinel-1 and the sub-metre check are in priority_reason."
                                                            if "VHR" in sensors else "Sentinel-2 values; Sentinel-1 is in priority_reason.")
        if r["change_type"] == "earthworks":
            r["evidence_note"] = f"{r['evidence_note']} {EARTHWORKS_NOTE}"
        r.update(priority_terms=json.dumps(terms), score=round(sum(terms.values()), 2), confidence=confidence, sensors_used=sensors,
                 priority_reason=" ".join(reason), mag=r["mag_exact"],
                 hires_status=h and h["status"], hires_new_structures=h and int(h["new_structures"] or 0),
                 hires_before=h and h["before_date"], hires_after=h and h["after_date"],
                 hires_first_seen_after=h and h["first_seen_after"], hires_first_seen_before=h and h["first_seen_before"],
                 hires_scope=h and h["scope"],
                 s1_signal=bool(rs["s1_signal"]) if rs and protocol.get("used_for_ranking") else None,  # empty: not scored
                 s1_groups=rs and int(rs["s1_groups"]),
                 s1_mean_dvv_db=rs and rs["s1_mean_dvv_db"],
                 review_tier=tier, field_share=fs["field_share"] if fs else None)
        rows.append(r)
    sites = pd.DataFrame(rows)
    sites["_after"] = sites["review_tier"] == "after"
    sites = sites.sort_values(["_after", "score", "area_m2"], ascending=[True, False, False]).drop(columns="_after").reset_index(drop=True)
    sites["priority_rank"] = np.arange(1, len(sites) + 1)
    pts = inside_points(sites["site_id"])
    if (np.abs(pts["lat"].values - sites["lat"].values).max() > 5.1e-5
            or np.abs(pts["lon"].values - sites["lon"].values).max() > 5.1e-5):
        raise RuntimeError("representative points differ from the core run's")
    sites["lat"], sites["lon"] = pts["lat"].values, pts["lon"].values

    extra = ["scale", "score", "priority_terms", "s2_priority_rank", "s2_score", "s2_confidence", *HIRES_COLS, *S1_COLS, *season_cols,
             "built_frac", "crop1_frac", "bare_frac", "mag", "d_ndvi", "d_ndbi", "d_bsi", "d_vis", "road_m"]
    table = sites[REQUIRED + extra].copy()
    table["lat"], table["lon"] = table["lat"].map("{:.6f}".format), table["lon"].map("{:.6f}".format)
    table.to_csv(OUT / "review_queue.csv", index=False, float_format="%.4f")
    point_cols = REQUIRED + ["scale", "score", "priority_terms", "s2_priority_rank", *HIRES_COLS, *S1_COLS, *season_cols]
    gpd.GeoDataFrame(sites[point_cols], geometry=gpd.points_from_xy(sites["lon"], sites["lat"]), crs="EPSG:4326").to_file(
        OUT / "review_queue.geojson", driver="GeoJSON")
    polys = gpd.read_file(OUT / "candidate_sites.gpkg")[["site_id", "geometry"]]
    polys = polys.merge(sites[REQUIRED + ["scale", "score"] + HIRES_COLS + S1_COLS + season_cols], on="site_id").sort_values("priority_rank")
    if len(polys) != len(sites):
        raise RuntimeError("candidate_sites.gpkg and the queue have different site_ids")
    polys.to_file(OUT / "candidate_sites.gpkg", layer="candidate_sites", driver="GPKG")

    checked = sites[sites["hires_status"].notna()]
    zones = sites[sites["scale"] == "zone"]
    moved = sites[sites["priority_rank"] != sites["s2_priority_rank"]]
    summary = {
        "sites": len(sites), "area_ha": round(float(sites["area_m2"].sum()) / 1e4, 2),
        "zones": len(zones), "zone_area_ha": round(float(zones["area_m2"].sum()) / 1e4, 2),
        "zone_ranks_s2": zones["s2_priority_rank"].tolist(),
        "hires_checked_sites": len(checked), "hires_status": checked["hires_status"].value_counts().to_dict(),
        "hires_new_structures_total": int(checked["hires_new_structures"].fillna(0).sum()),
        "sensors_used": sites["sensors_used"].value_counts().to_dict(),
        "confidence_s2": sites["s2_confidence"].value_counts().to_dict(),
        "confidence": sites["confidence"].value_counts().to_dict(),
        "confidence_changed": int((sites["confidence"] != sites["s2_confidence"]).sum()),
        "rank_changed": len(moved), "confirmation_value": CONFIRMATION, "radar_value": RADAR,
        "top20_sites_only_max_ha": round(float(sites[sites["scale"] == "site"].head(20)["area_m2"].max()) / 1e4, 2),
    }
    if s1:
        raw = sites[sites["s1_groups"].fillna(0) > 0]        # the site rule, whether or not it is scored
        conf = sites[(sites["s1_signal"] == True) | (sites["hires_status"] == "new_structures")]  # noqa: E712
        summary["s1"] = {
            "used_for_ranking": bool(protocol.get("used_for_ranking")), "threshold_db": protocol["threshold_db"],
            "sites_meeting_site_rule": len(raw), "area_ha_meeting_site_rule": round(float(raw["area_m2"].sum()) / 1e4, 2),
            "background_control": protocol.get("background_control"),
            "confirmed_sites": len(conf), "confirmed_area_ha": round(float(conf["area_m2"].sum()) / 1e4, 2),
        }
    if season_protocol:
        after = sites[sites["review_tier"] == "after"]
        first = sites[sites["review_tier"] == "first"]
        green = sites[sites["field_share"].fillna(0) >= season_protocol["field_share_min"]]
        summary["seasons"] = {
            "passes_dev": tiers, "used_for_queue": tiers,
            "first_sites": len(first), "first_area_ha": round(float(first["area_m2"].sum()) / 1e4, 2),
            "after_sites": len(after), "after_area_ha": round(float(after["area_m2"].sum()) / 1e4, 2),
            "green_again_sites": len(green), "green_again_area_ha": round(float(green["area_m2"].sum()) / 1e4, 2),
            "green_again_by_change_type": green["change_type"].value_counts().to_dict(),
            "green_again_in_top": {n: int((green["priority_rank"] <= n).sum()) for n in (20, 100, 500)},
            "green_again_with_new_roofs": int((green["hires_status"] == "new_structures").sum()),
        }
    (OUT / "ladder_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
