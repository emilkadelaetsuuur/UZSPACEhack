"""GOD EYE x Qwen3-VL-2B: V1 benchmark (dev), V2 triage + V3 quality (sites), one frozen run on val.

Data: data/qwen_dataset/<dev|sites|val>/ (chips from vlm_chips.py and a manifest.csv per part; built by the team,
not committed: the images are Esri World Imagery Wayback). The sites manifest used for the submitted run is
outputs/vlm_manifest_sites.csv. The model runs locally (llama.cpp server, VLM_BASE_URL); no cloud API.
Defaults are the frozen settings (prompt triage_v2, variant A: two images).
Usage:
  python newtashkent/run_vlm.py dev --prompt triage_v1   # V1: variants A and B on the 8 development points
  python newtashkent/run_vlm.py dev                      # the same with the frozen prompt
  python newtashkent/run_vlm.py sites                    # V2 + V3 on the sites of the manifest (top 40 at run time)
  python newtashkent/run_vlm.py val                      # once, after the method is frozen; never used for choices
  python newtashkent/run_vlm.py sites --offline          # rebuild fields from the cache (needs the chips), no model
Then build_web_data.py joins outputs/vlm_sites.json to the current queue by site_id ("AI note", not evidence).
"""
import argparse
import csv
import json
from pathlib import Path

import vlm

ROOT = Path(__file__).resolve().parent.parent       # repository root
DS = ROOT / "data" / "qwen_dataset"
OUT = ROOT / "outputs"
TRIAGE = "triage_v2"
QUALITY = "quality_v1"

CONSTRUCTION = {"building_footprint", "paved_surface", "earthworks", "road"}
NO_CONSTRUCTION = {"agriculture_or_bare_soil", "demolition_only", "vegetation_only", "no_visible_change"}
VARIANT_NAME = {"A": "A: two images", "B": "B: one stitched image"}
# Frozen after V1 on the 8 dev points (outputs/vlm_benchmark.csv): triage_v2, variant A, 7/7 vs the S2 rule 6/7.
# Team decision (5 Dec 2026): answers are shown only as "AI note (local VLM, not evidence)" and never change
# confidence or priority. The 7 dev points are too few to trust the model over the rule.
# vlm.agrees_with_rules is still filled, so the "Rules and VLM disagree" filter works.
FROZEN = {"prompt": "triage_v2", "variant": "A"}
AFFECT_CONFIDENCE = False


def manifest(part: str) -> list[dict]:
    with open(DS / part / "manifest.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def triage(part: str, r: dict, variant: str, offline: bool) -> dict:
    d = DS / part
    imgs = [d / f"{r['id']}_before.jpg", d / f"{r['id']}_after.jpg"] if variant == "A" else [d / f"{r['id']}_pair.jpg"]
    return vlm.ask(imgs, TRIAGE, site_id=r["id"], frames=[r["before_date"], r["after_date"]], offline=offline,
                   date_a=r["before_date"], date_b=r["after_date"], size_m=r["chip_m"])


def quality(part: str, r: dict, which: str, offline: bool) -> dict:
    return vlm.ask([DS / part / f"{r['id']}_{which}_raw.jpg"], QUALITY, site_id=r["id"],
                   frames=[r[f"{which}_date"]], offline=offline)


def to_label(change: str | None) -> str:
    if change in CONSTRUCTION:
        return "construction_change"
    if change in NO_CONSTRUCTION:
        return "unchanged"
    return "unclear"


def score(rows: list[dict], pred_key: str) -> dict:
    """Agreement on points labelled construction_change / unchanged; 'uncertain' labels are not scored."""
    s = [r for r in rows if r["reference_label"] in ("construction_change", "unchanged")]
    return {"n": len(s),
            "match": sum(r[pred_key] == r["reference_label"] for r in s),
            "mismatch": sum(r[pred_key] not in ("unclear", r["reference_label"]) for r in s),
            "unclear": sum(r[pred_key] == "unclear" for r in s)}


def rule_label(r: dict) -> str:
    return "construction_change" if r["s2_rule_output"] == "requires_review" else "unchanged"


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def update_benchmark(new_rows: list[dict]):
    """Merge rows by (set, task, variant); a rerun replaces its own rows only."""
    path = OUT / "vlm_benchmark.csv"
    rows = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[(r["set"], r["task"], r["variant"])] = r
    for r in new_rows:
        rows[(r["set"], r["task"], r["variant"])] = r
    write_csv(path, list(rows.values()))


def run_points(part: str, variants: list[str], offline: bool):
    rows = []
    for r in manifest(part):
        row = {k: r[k] for k in ("id", "stratum", "reference_label", "s2_rule_output", "s2_category",
                                 "before_date", "after_date", "before_res_m", "after_res_m")}
        row["rule_label"] = rule_label(r)
        for v in variants:
            a = triage(part, r, v, offline)
            row[f"{v}_change"] = a.get("change", "unclear")
            row[f"{v}_visible_after"] = "|".join(a.get("visible_after", []))
            row[f"{v}_label"] = to_label(a.get("change"))
        row["quality_before"] = quality(part, r, "before", offline).get("quality", "unclear")
        row["quality_after"] = quality(part, r, "after", offline).get("quality", "unclear")
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    write_csv(OUT / f"vlm_{part}_{TRIAGE}_details.csv", rows)

    n_pts = len(rows)
    tag = ("dev_examples" if part == "dev" else "validation_points (after freeze, not used for any choice)")
    bench = []
    for v in variants:
        bench.append({"set": f"{tag}, {n_pts} points", "task": "V2 triage",
                      "variant": f"Qwen3-VL-2B {TRIAGE}, {VARIANT_NAME[v]}", **score(rows, f"{v}_label")})
    bench.append({"set": f"{tag}, {n_pts} points", "task": "V2 triage", "variant": "Sentinel-2 rule (s2_rule_output)",
                  **score(rows, "rule_label")})
    update_benchmark(bench)
    print(json.dumps(bench, ensure_ascii=False, indent=1))


def run_sites(variant: str, offline: bool):
    out = []
    for r in manifest("sites"):
        if not all((DS / "sites" / f"{r['id']}_{w}.jpg").exists() for w in ("before", "after")):
            out.append({"site_id": r["id"], "priority_rank": int(r["priority_rank"]), "change_type": r["change_type"],
                        "rule_confidence": r["confidence"], "status": "requires_review", "frames": "",
                        "vlm.change": None, "vlm.visible": [], "vlm.quality": None, "vlm.agrees_with_rules": None,
                        "vlm.model": f"{vlm.MODEL} {vlm.QUANT}", "vlm.prompt_version": None,
                        "vlm.note": "no high-resolution before/after pair; model not run"})
            print(json.dumps(out[-1], ensure_ascii=False), flush=True)
            continue
        t = triage("sites", r, variant, offline)
        qa = quality("sites", r, "after", offline)
        qb = quality("sites", r, "before", offline)
        f = vlm.site_fields(r["change_type"], t, qa, f"{TRIAGE}+{QUALITY}, variant {variant}",
                            affect_confidence=AFFECT_CONFIDENCE)
        f["vlm.quality_before"] = qb.get("quality", "unclear")
        out.append({"site_id": r["id"], "priority_rank": int(r["priority_rank"]), "change_type": r["change_type"],
                    "rule_confidence": r["confidence"], "status": "requires_review",
                    "frames": f"{r['before_date']}|{r['after_date']}", **f})
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    write_csv(OUT / "vlm_sites.csv", [{k: ("|".join(v) if isinstance(v, list) else v) for k, v in o.items()} for o in out])
    (OUT / "vlm_sites.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    dis = [o["site_id"] for o in out if o["vlm.agrees_with_rules"] is False]
    print(f"sites: {len(out)}; Rules and VLM disagree: {len(dis)} {dis}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "sites", "val"])
    ap.add_argument("--variant", choices=["A", "B"], default=FROZEN["variant"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--prompt", default=FROZEN["prompt"], choices=[p for p in vlm.PROMPTS if p.startswith("triage")])
    a = ap.parse_args()
    global TRIAGE
    TRIAGE = a.prompt
    if a.stage == "dev":
        run_points("dev", ["A", "B"], a.offline)
    elif a.stage == "val":
        run_points("val", [a.variant], a.offline)
    else:
        run_sites(a.variant, a.offline)


if __name__ == "__main__":
    main()
