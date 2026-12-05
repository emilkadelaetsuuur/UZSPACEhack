"""Independent look at the pack's 34 reference points (8 development, 26 validation) with dated sub-metre imagery.

The pack labels its points from the same Sentinel-2 pair the method uses (plus an S1A value) and marks every one
expert_verified = False, "Pending expert visual review against contact sheet". This script builds that contact sheet
from a source independent of Sentinel-2, the Esri World Imagery Wayback archive (the same lookup as hires.py: capture
date from the metadata layer, not the release date), and records a first-pass visual review of it.

  1. --images: for every point, every archive capture since 2022 at the point; the pair = the captures closest to
     the two Sentinel-2 dates; a 150 m cut-out of each, centred on the point, with a solid ring of 10 m (the sample
     check's tolerance) and a dashed ring of 30 m (the area reviewed). Next to them the 10 m Sentinel-2 cut-outs of
     build_web_data.py. Writes the contact sheet (outputs/reference_contact_sheet_1.jpg, _2.jpg) and review panels.
  2. --report (default): joins the review below with the pairs and writes outputs/reference_review.csv and
     outputs/reference_review.json.

REVIEW is a first pass done by eye on the contact sheet with an AI assistant, to be confirmed by a team member. It is
not expert or field verification. The label covers what is visible within about 30 m of the point between the two
captures: construction_change (new building, foundations, paved yard or access road, grading tied to construction),
unchanged (the same surface on both dates; a field harvested or ploughed in one of them stays unchanged, as in the
pack's rule 3), unclear (coarse or mismatched imagery, or a change that cannot be told at this scale).

The report never replaces the sample check: outputs/validation_results.csv (the frozen method's output on the 26 points)
is read, not written, and nothing here feeds a threshold or a site. The category table under the visual labels is
reported for comparison only.

Run:  python newtashkent/reference_review.py --images     (network: archive metadata and tiles, cached in data/_cache)
      python newtashkent/reference_review.py              (report only, no network)
Writes: data/_review/reference/<point>_before.jpg, _after.jpg, pairs.json, panel_<n>.jpg (local, not committed:
        the archive's terms apply to the imagery), outputs/reference_contact_sheet_1.jpg, _2.jpg,
        outputs/reference_review.csv, outputs/reference_review.json
"""
import argparse
import json
import pathlib
import sqlite3
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hires  # noqa: E402  (archive lookup, tiles and mosaics; the roof model is not used here)

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
PACK = ROOT / "pack" / "data" / "uzspace_ch2_new_tashkent_pack" / "04_validation"
S2_CHIPS = ROOT / "data" / "newtashkent" / "chips"
WORK = ROOT / "data" / "_review" / "reference"
HALF_M = 75.0            # cut-out: 150 m square centred on the point
SIDE_PX = 400            # about 0.38 m per pixel, close to the archive's own 0.31-0.5 m
RING_M, REVIEW_M = 10.0, 30.0
REVIEWER = "AI-assisted first pass, to be confirmed by a team member"

# point_id: (visual label, what is seen within about 30 m of the point). Filled in from the contact sheet.
REVIEW = {
    "DEV-01": ("unchanged", "orchard or field edge and a tree line on both captures; no structure within 30 m (enlarged ~0.9 m tiles)"),
    "DEV-02": ("construction_change", "industrial yard cleared: a dark surface and a pink-roof shed gone, ground regraded; demolition and regrading, no new building"),
    "DEV-03": ("unchanged", "field: green crop in 03/2023, harvested with regular furrow lines in 09/2025; no grading visible (coarse)"),
    "DEV-04": ("construction_change", "grassy field replaced by a wide graded and compacted strip (road or boulevard bed) with young trees planted along it"),
    "DEV-05": ("unchanged", "trees and the same buildings on both captures"),
    "DEV-06": ("unchanged", "the same houses on both captures; roof colours differ (coarse)"),
    "DEV-07": ("unchanged", "field on both captures: ploughed in 10/2023, green crop in 09/2025"),
    "DEV-08": ("unclear", "the same yard and buildings on 03/2023 and 06/2024; no archive capture after 06/2024, so the 2025 state is not seen"),
    "VAL-01": ("construction_change", "large excavation and earth moving replace a bank and field; no building visible yet"),
    "VAL-02": ("unchanged", "fenced yard with small sheds, the same layout on both captures; a new large roof about 100 m north is outside the area reviewed (coarse)"),
    "VAL-03": ("construction_change", "new paved carriageway with barriers built along the existing road, replacing a vegetated strip"),
    "VAL-04": ("unclear", "green open plot in 03/2023, bare levelled plot in 09/2025; no building; seasons differ and the imagery is coarse"),
    "VAL-05": ("construction_change", "field replaced by a large building under construction: crane, foundations, fenced site"),
    "VAL-06": ("unchanged", "crop field with tree rows, harvested in the after capture; no building or grading"),
    "VAL-07": ("unchanged", "field on both captures (stubble, then ploughed) with farm tracks; no grading"),
    "VAL-08": ("unchanged", "tree line and ditch between fields on both captures"),
    "VAL-09": ("unchanged", "field: crop in 10/2023, harvested with bale rows in 09/2025"),
    "VAL-10": ("unchanged", "field: green crop in 10/2023, ploughed and bare in 09/2025"),
    "VAL-11": ("unchanged", "dry field or pasture on both captures (coarse)"),
    "VAL-12": ("unchanged", "trees along a road, the same on both captures"),
    "VAL-13": ("unclear", "residential block: a garden plot north-west of the point cleared to bare ground and roofs renewed; small, no new building of scale"),
    "VAL-14": ("unchanged", "pasture with a ditch and a track, drier in 2025; a new linear feature only at the edge of the area reviewed"),
    "VAL-15": ("unchanged", "houses at a street junction; the same buildings on both captures"),
    "VAL-16": ("unchanged", "rainfed field with a dirt track on both captures (coarse)"),
    "VAL-17": ("unchanged", "grassland with shrub and tree lines on both captures (coarse)"),
    "VAL-18": ("unchanged", "young orchard or vineyard rows beside a field; rows grown denser; no structure"),
    "VAL-19": ("unchanged", "orchard and grass; an open patch regrown; the same small shed outside 30 m (coarse)"),
    "VAL-20": ("unchanged", "field beside a tree-lined road: bare in 03/2023, green crop in 09/2025; road and trees the same (coarse)"),
    "VAL-21": ("unchanged", "dark ground (burnt or wet vegetation) in 10/2023, dry grass in 09/2025; the same small shed about 20 m north and round patches at the point on both; no new structure (coarse)"),
    "VAL-22": ("unchanged", "field south of a highway: stubble in 10/2023, newly planted vineyard or orchard rows in 09/2025; highway the same; no structure"),
    "VAL-23": ("unchanged", "hillside grassland, a greener patch in 10/2023 and dry in 09/2025; no structure or grading (coarse)"),
    "VAL-24": ("unclear", "dense residential block, the same houses around the point; small roof changes within 30 m on captures that do not align exactly; a large new roof about 60 m north-east is outside the area reviewed"),
    "VAL-25": ("unchanged", "orchard rows with farm tracks on both captures; trees grown; no structure"),
    "VAL-26": ("unclear", "riverbed: channel and sand bars rearranged, vehicle tracks on the sand in 09/2025; no building; flood reworking and sand extraction cannot be told apart"),
}


def points():
    """The 34 points as the pack gives them: dev_examples.gpkg (lon/lat columns) and validation_points.csv."""
    con = sqlite3.connect(PACK / "dev_examples.gpkg")
    dev = pd.read_sql("select point_id, stratum, label as suggested_label, s1_vv_diff_db, lon, lat from dev_examples", con)
    con.close()
    val = pd.read_csv(PACK / "validation_points.csv")[["point_id", "stratum", "suggested_label", "s1_vv_diff_db", "lon", "lat"]]
    return pd.concat([dev.assign(set="development"), val.assign(set="validation")], ignore_index=True)


def dashed_circle(img, centre, radius, colour, width, dash_deg=12):
    for a in range(0, 360, dash_deg * 2):
        cv2.ellipse(img, centre, (radius, radius), 0, a, a + dash_deg, colour, width, cv2.LINE_AA)


def cut(version, lon, lat, path):
    """150 m cut-out at the archive's tiles, with the 10 m and 30 m rings. Returns the share of enlarged tiles."""
    local = hires.Local(lon, lat)
    (w, s), (e, n) = local.to_ll(-HALF_M, -HALF_M), local.to_ll(HALF_M, HALF_M)
    mosaic = hires.Mosaic(version, [w, s, e, n])
    (x0, y0), (x1, y1) = mosaic.px(w, n), mosaic.px(e, s)
    crop = mosaic.image[max(0, int(round(y0))):int(round(y1)), max(0, int(round(x0))):int(round(x1))]
    out = cv2.resize(crop, (SIDE_PX, SIDE_PX), interpolation=cv2.INTER_AREA if crop.shape[0] > SIDE_PX else cv2.INTER_CUBIC)
    c, k = (SIDE_PX // 2, SIDE_PX // 2), SIDE_PX / (2 * HALF_M)
    cv2.circle(out, c, round(RING_M * k), (20, 20, 20), 5, cv2.LINE_AA)
    cv2.circle(out, c, round(RING_M * k), (40, 40, 255), 2, cv2.LINE_AA)
    dashed_circle(out, c, round(REVIEW_M * k), (20, 20, 20), 4)
    dashed_circle(out, c, round(REVIEW_M * k), (40, 220, 255), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    found = mosaic.tiles - mosaic.missing
    return round(mosaic.enlarged / found, 2) if found else None, round(mosaic.missing / mosaic.tiles, 2) if mosaic.tiles else None


def pair(p):
    versions = [v for v in hires.versions_at(p.lon, p.lat) if hires.version_date(v) >= hires.SINCE]
    rec = {"point_id": p.point_id, "captures_since_2022": [hires.snapshot_row(v) for v in versions], "before": None, "after": None}
    if len(versions) < 2:
        return rec
    before, after = hires.closest(versions, hires.PERIOD_1), hires.closest(versions, hires.PERIOD_2)
    if hires.version_date(after) <= hires.version_date(before):
        return rec
    for which, v in (("before", before), ("after", after)):
        enlarged, missing = cut(v, p.lon, p.lat, WORK / f"{p.point_id}_{which}.jpg")
        rec[which] = {**hires.snapshot_row(v), "enlarged_tiles": enlarged, "missing_tiles": missing}
    return rec


def label_cell(text_lines, h, w):
    cell = np.full((h, w, 3), 18, np.uint8)
    y = 26
    for i, t in enumerate(text_lines):
        scale, colour, thick = (0.62, (255, 255, 255), 2) if i == 0 else (0.45, (215, 215, 215), 1)
        cv2.putText(cell, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
        y += 24 if i == 0 else 20
    return cell


def tile(path, size, caption):
    img = cv2.imread(str(path)) if path and pathlib.Path(path).exists() else None
    if img is None:
        img = np.full((size, size, 3), 60, np.uint8)
        cv2.putText(img, "no image", (size // 2 - 45, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, size - 24), (size, size), (0, 0, 0), -1)
    cv2.putText(img, caption, (6, size - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def res_text(side):
    if not side:
        return "no capture"
    coarse = " coarse" if hires.coarse(side, side.get("enlarged_tiles") or 0) else ""
    return f"{side['date']} {side.get('resolution_m') or '?'} m{coarse}"


def row(p, rec, size):
    lines = [p.point_id, p.stratum.replace("_", " ")[:30], f"pack label: {p.suggested_label}",
             f"pack S1 VV change: {p.s1_vv_diff_db:+.2f} dB", f"before {res_text(rec['before'])}", f"after  {res_text(rec['after'])}"]
    imgs = [tile(S2_CHIPS / f"{p.point_id}_2023.jpg", size, f"Sentinel-2 {hires.PERIOD_1}"),
            tile(S2_CHIPS / f"{p.point_id}_2025.jpg", size, f"Sentinel-2 {hires.PERIOD_2}"),
            tile(WORK / f"{p.point_id}_before.jpg" if rec["before"] else None, size, f"archive {rec['before']['date'] if rec['before'] else '-'}"),
            tile(WORK / f"{p.point_id}_after.jpg" if rec["after"] else None, size, f"archive {rec['after']['date'] if rec['after'] else '-'}")]
    out = np.hstack([label_cell(lines, size, 300), *imgs])
    cv2.line(out, (0, size - 1), (out.shape[1], size - 1), (90, 90, 90), 1)
    return out


def sheets(pts, pairs):
    """Contact sheet in two files (development + VAL-01..09, VAL-10..26) and 3-point panels for the review."""
    size = 300
    head = label_cell([f"Reference points: Sentinel-2 (10 m, yellow ring 10 m) and Esri Wayback archive (150 m, red ring {RING_M:.0f} m, dashed {REVIEW_M:.0f} m)",
                       "Archive pair = captures closest to the Sentinel-2 dates; capture date and resolution from the archive metadata. 'coarse' = coarser than 0.6 m or enlarged tiles."],
                      70, 300 + 4 * size)
    rows = [row(p, pairs[p.point_id], size) for p in pts.itertuples()]
    halves = [rows[:17], rows[17:]]
    for i, part in enumerate(halves, 1):
        img = np.vstack([head, *part])
        cv2.imwrite(str(OUT / f"reference_contact_sheet_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    for i in range(0, len(rows), 3):
        big = [row(p, pairs[p.point_id], 380) for p in list(pts.itertuples())[i:i + 3]]
        cv2.imwrite(str(WORK / f"panel_{i // 3 + 1:02d}.jpg"), np.vstack(big), [cv2.IMWRITE_JPEG_QUALITY, 85])


def images():
    pts = points()
    WORK.mkdir(parents=True, exist_ok=True)
    pairs = {}
    for p in pts.itertuples():
        pairs[p.point_id] = pair(p)
        rec = pairs[p.point_id]
        print(p.point_id, res_text(rec["before"]), "|", res_text(rec["after"]), "|", len(rec["captures_since_2022"]), "captures")
    (WORK / "pairs.json").write_text(json.dumps(pairs, indent=1), encoding="utf-8")
    sheets(pts, pairs)


def category(label, flagged):
    """The sample check's five categories (detect_changes.py), applied to a label."""
    if label == "construction_change":
        return "supported_detection" if flagged else "missed_change"
    if label == "unchanged":
        return "false_positive" if flagged else "correctly_unchanged"
    return "uncertain_case"


def report():
    pts = points()
    pairs = json.loads((WORK / "pairs.json").read_text(encoding="utf-8"))
    missing = [p for p in pts["point_id"] if p not in REVIEW]
    if missing:
        raise SystemExit(f"no review for {missing}")
    rows = []
    for p in pts.itertuples():
        rec, (visual, seen) = pairs[p.point_id], REVIEW[p.point_id]
        b, a = rec["before"] or {}, rec["after"] or {}
        rows.append({"point_id": p.point_id, "set": p.set, "stratum": p.stratum, "suggested_label": p.suggested_label,
                     "s1_vv_diff_db": p.s1_vv_diff_db, "before_date": b.get("date"), "after_date": a.get("date"),
                     "before_res_m": b.get("resolution_m"), "after_res_m": a.get("resolution_m"),
                     "coarse": bool(b and a and (hires.coarse(b, b.get("enlarged_tiles") or 0) or hires.coarse(a, a.get("enlarged_tiles") or 0))),
                     "captures_since_2022": len(rec["captures_since_2022"]),
                     "visual_label": visual, "seen": seen,
                     "agrees_with_suggested": (visual == p.suggested_label) if "unclear" != visual and p.suggested_label != "uncertain" else None,
                     "reviewer": REVIEWER})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "reference_review.csv", index=False)

    val = table[table["set"] == "validation"].merge(pd.read_csv(OUT / "validation_results.csv")[["point_id", "model_output", "category"]], on="point_id")
    flagged = val["model_output"] == "requires_review"
    val["category_visual"] = [category(v, f) for v, f in zip(val["visual_label"], flagged)]
    cats = ["supported_detection", "false_positive", "missed_change", "correctly_unchanged", "uncertain_case"]
    sure = table[table["visual_label"] != "unclear"]
    unc = table[table["suggested_label"] == "uncertain"]
    out = {
        "note": ("Report only. The official sample check (outputs/validation_results.csv) is unchanged. Visual labels are "
                 "a first pass on dated sub-metre archive imagery, " + REVIEWER + "; not expert or field verification."),
        "points": len(table), "coarse_pairs": int(table["coarse"].sum()),
        "visual_labels": table["visual_label"].value_counts().to_dict(),
        "agreement": {"compared": len(sure[sure["suggested_label"] != "uncertain"]),
                      "agree": int(((sure["visual_label"] == sure["suggested_label"]) & (sure["suggested_label"] != "uncertain")).sum()),
                      "disagree": sure[(sure["suggested_label"] != "uncertain") & (sure["visual_label"] != sure["suggested_label"])][
                          ["point_id", "suggested_label", "visual_label", "seen"]].to_dict("records"),
                      "unclear_on_imagery": table[(table["visual_label"] == "unclear") & (table["suggested_label"] != "uncertain")]["point_id"].tolist()},
        "pack_uncertain_points": {"total": len(unc), "resolved": unc[unc["visual_label"] != "unclear"][["point_id", "set", "visual_label", "seen"]].to_dict("records"),
                                  "still_unclear": unc[unc["visual_label"] == "unclear"]["point_id"].tolist()},
        "validation_categories": {
            "pack_labels_official": {c: int((val["category"] == c).sum()) for c in cats},
            "visual_labels_report_only": {c: int((val["category_visual"] == c).sum()) for c in cats},
            "changed_points": val[val["category"] != val["category_visual"]][["point_id", "suggested_label", "visual_label", "category", "category_visual"]].to_dict("records"),
        },
    }
    s1 = OUT / "s1_points.csv"
    if s1.exists():
        ours = pd.read_csv(s1)[["point_id", "s1_dvv_db"]]
        both = table.merge(ours, on="point_id")
        out["s1_vv_change_ours_vs_pack"] = {
            "points": len(both), "correlation": round(float(both["s1_vv_diff_db"].corr(both["s1_dvv_db"])), 3),
            "mean_abs_difference_db": round(float((both["s1_vv_diff_db"] - both["s1_dvv_db"]).abs().mean()), 2)}
    (OUT / "reference_review.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", action="store_true")
    args = ap.parse_args()
    images() if args.images else report()
