"""Trial of one change to the farm filter on the 8 development points (DEV-03 case); writes outputs/filter_trial.json.

DEV-03 is a development point labelled construction_change whose patch the first farm rule removes
("crop residue in 2025 and no built-like surface"). Rules 2 and 3 also ask for a regular, uniform field
(rectangularity >= FARM_RECT, brightness std <= FARM_STD); rule 1 does not. The trial adds those two conditions
to rule 1 and compares the development points and the size of the queue with the frozen rule.

The acceptance criterion was written down before the trial was run (CRITERION below). The frozen script is not
edited: both variants are run from copies in a temporary folder with --dev, so only development points are read
and outputs/ is not touched apart from filter_trial.json. Validation points are not used.

Run:  python newtashkent/filter_trial.py [path/to/uzspace_ch2_new_tashkent_pack]
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "newtashkent" / "detect_changes.py"
PACK = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "pack" / "data" / "uzspace_ch2_new_tashkent_pack"

RULE_1 = '        if no_structures and s["residue_frac"] >= FARM_RESIDUE_FRAC:'
RULE_1_TRIAL = '        if no_structures and uniform_field and s["residue_frac"] >= FARM_RESIDUE_FRAC:'
OUT_LINE = 'OUT = ROOT / "outputs"'
MAX_GROWTH = 0.10          # written before the trial: at most +10% sites and +10% area
CRITERION = ("Written before the trial (2026-12-05 15:26 UTC+5). Accept only if: (a) DEV-03 becomes flagged; "
             "(b) the other 7 development points keep their category; (c) the queue grows by at most 10% in sites "
             "and at most 10% in area. Otherwise keep the frozen rule.")


def run_variant(source, folder):
    """Run one copy of the script on the development points; return dev categories, sites and area."""
    out = folder / "out"
    out.mkdir()
    script = folder / "detect_changes.py"
    script.write_text(source.replace(OUT_LINE, f"OUT = pathlib.Path(r'{out}')"), encoding="utf-8")
    log = subprocess.run([sys.executable, "-I", str(script), str(PACK), "--dev"], capture_output=True, text=True, check=True).stdout
    dev = {}
    for line in log.splitlines():                       # first table printed in --dev mode: the method on dev points
        parts = line.split()
        if len(parts) == 5 and parts[1].startswith("DEV-") and parts[1] not in dev:
            dev[parts[1]] = parts[4]
    queue = pd.read_csv(out / "review_queue.csv")
    return {"dev_points": dev, "sites": int(len(queue)), "area_ha": round(float(queue["area_m2"].sum()) / 10000, 2)}


def main():
    source = SCRIPT.read_text(encoding="utf-8")
    if source.count(RULE_1) != 1 or source.count(OUT_LINE) != 1:
        raise RuntimeError("detect_changes.py no longer has the expected rule line")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "frozen").mkdir()
        (tmp / "trial").mkdir()
        frozen = run_variant(source, tmp / "frozen")
        trial = run_variant(source.replace(RULE_1, RULE_1_TRIAL), tmp / "trial")

    others_same = all(trial["dev_points"][p] == c for p, c in frozen["dev_points"].items() if p != "DEV-03")
    growth_sites = trial["sites"] / frozen["sites"] - 1
    growth_area = trial["area_ha"] / frozen["area_ha"] - 1
    checks = {
        "a_dev03_flagged": trial["dev_points"].get("DEV-03") == "supported_detection",
        "b_other_dev_points_unchanged": others_same,
        "c_growth_within_limit": growth_sites <= MAX_GROWTH and growth_area <= MAX_GROWTH,
    }
    result = {
        "what": "Trial: farm-filter rule 1 also requires a regular, uniform field (as rules 2 and 3 do)",
        "criterion": CRITERION,
        "frozen_rule": frozen,
        "trial_rule": trial,
        "growth": {"sites": round(growth_sites, 4), "area": round(growth_area, 4)},
        "checks": checks,
        "decision": "accepted: rerun required" if all(checks.values()) else "rejected: frozen rule kept, DEV-03 stays a miss",
    }
    (ROOT / "outputs" / "filter_trial.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
