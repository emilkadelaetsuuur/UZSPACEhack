# Arasaka Vision · Construction Change Review Queue

**Live map:** https://godeye.moddai.uz · **Concept demo:** https://godeye.moddai.uz/web/concept.html · **Code:** https://github.com/emilkadelaetsuuur/UZSPACEhack

A ranked queue of physical construction changes in New Tashkent between two Copernicus Sentinel-2 dates. Every site comes with a reason for its rank, the spectral evidence and one status: `requires_review`. The system shows where something changed on the ground. It does not decide whether anything is permitted.

Sentinel-2 shows where something changed. Arasaka Vision then climbs an **evidence ladder** for the top of the queue:
- large connected zones get start cells;
- the top sites get dated sub-metre image pairs from the Esri Wayback archive, with a count of new roofed structures and the interval in which they appeared.

The reviewer gets a site with a reason and a date, not a blob of pixels.

- Live map: https://godeye.moddai.uz/web/ (open a site directly: `https://godeye.moddai.uz/web/#site=CHG-0004`)
- Required files: [`outputs/`](outputs/)
- Core script: [`newtashkent/detect_changes.py`](newtashkent/detect_changes.py); evidence ladder: [`zones.py`](newtashkent/zones.py), [`hires.py`](newtashkent/hires.py), [`ladder.py`](newtashkent/ladder.py)

Contents:
1. [Team and track](#1-team-and-track)
2. [Participants and roles](#2-participants-and-roles)
3. [Problem and solution](#3-problem-and-solution)
4. [Method and data sources](#4-method-and-data-sources)
5. [Dependencies and installation](#5-dependencies-and-installation)
6. [Run and reproduce](#6-run-and-reproduce)
7. [Use of AI](#7-use-of-ai)

Also: [What existed before the start](#what-existed-before-the-start) · [Repository layout](#repository-layout)

---

## 1. Team and track

| | |
|---|---|
| Team | **Arasaka Vision** (earlier working name: GOD EYE) |
| Live demo | **https://godeye.moddai.uz** (map and review queue) · concept demo: https://godeye.moddai.uz/web/concept.html |
| Code | https://github.com/emilkadelaetsuuur/UZSPACEhack |
| Event | Uzspace Hackathon, 5–6 December 2026 |
| Track | Challenge 2: Illegal Construction Monitoring (official track name) |
| Pilot area | New Tashkent (Yangi Toshkent), Eastern Perimeter of Tashkent: Yuqorichirchiq and Urtachirchiq districts, 527 km² |

## 2. Participants and roles

| Name | Role | What they did |
|---|---|---|
| Bobur Arifbaev | Product Lead | Defined the challenge, user needs and product scope |
| Yuriy Alaverdyan | DevOps Engineer | Responsible for deployment and infrastructure |
| Emil Abduraxmanov | AI/ML Engineer | Developed the change screening logic, selected thresholds, reviewed model outputs and analysed errors |
| Shaxriyor Axmedov | Data Engineer | Handled data ingestion, processing services, APIs, storage and reliability of the application workflow |
| Behruz Baxromjonov | Designer | Designed the web interface, interactive map experience, layer controls and presentation |

## 3. Problem and solution

**User.** A reviewer in a construction monitoring unit, who has to decide where to look first over 527 km² of farmland, villages and a new city under construction.

**Problem.** Comparing two satellite images gives thousands of changed patches. In August most of them are harvested or ploughed fields. A raw change mask is not a work list.

**Solution.** The system turns the change mask into a work list:

- **Same-season pair.** It compares Sentinel-2 L2A images from 2023-08-17 and 2025-08-16.
- **Detection.** It keeps patches whose surface became brighter and changed strongly, at least 1,000 m² (10 pixels).
- **Field filter.** It moves harvested and ploughed fields to a separate *rejected candidates* layer and records the reason. Nothing is dropped silently.
- **Ranking.** Each remaining site gets a transparent additive priority score: area, built-like surface, change strength, former cropland, access to a major road and, after the evidence ladder, confirmation. Every term is printed in `priority_reason`.
- **Zones.** Connected patches of 100 ha or more stay one site (brief rule) but are marked `scale = zone` and get five 250 m start cells each, so the top of the queue can actually be visited.
- **Two more open sources, checked and reported even where they failed.** Sentinel-1 radar (the pack's optional extension) and later Sentinel-2 springs, both from Microsoft Planetary Computer. Each had its acceptance test written before the run. Radar separates buildings from unchanged ground at the reference points, but not sites from fields, so it is not scored. "Green again next spring" failed its development-point check, so it is a view filter on the map, not a change to the rank (section 4.7).
- **Evidence ladder, sub-metre step.** For the first 40 sites and the start cells of the zones among them, dated pairs from the Esri World Imagery Wayback archive. The pair is the capture closest to each Sentinel-2 date. A roof model counts new roofed structures, and every capture since 2022 brackets when they appeared. The result changes `confidence`, `priority_rank`, `priority_reason` and `sensors_used`, never the site list or the sample check. Further down the queue, up to rank 200, [`photos.py`](newtashkent/photos.py) adds the same archive pair without the model: photos to look at, not in the score.
- **Output.** It writes the files required by the brief and a static web map. The map has:
  - a swipe between the two dates;
  - the queue, with a "Hide big zones" switch, and a site card (facts first, the numbers under Details);
  - for checked sites: the sub-metre pair with dates and a date bracket;
  - the sample check on 26 points;
  - export of the same files.

**What is different.** Arasaka Vision is a review layer on top of change detection and of state monitoring, not a replacement for either:

- **A work list, not a mask.** Every site has a rank and a printed reason. Nothing is dropped silently: patches the field filter moves out stay on the map, with the reason.
- **Evidence in steps.** Sentinel-2 at 10 m covers all 527 km²; dated sub-metre archive pairs are added where the queue starts. A roof model counts new roofed structures and brackets when they appeared. The ladder can move a site up or down, but never removes it and never touches the sample check.
- **It says what it did not check.** Coarse archive imagery and missing pairs have their own statuses (`not_checked_coarse`, `not_checked`) instead of passing silently. The AI note is labelled "not evidence", its benchmark against the rule is published (section 6.2), and it never moves a site.
- **Large zones can be visited.** A 1,483 ha zone stays one site, as the brief asks, but gets ranked 250 m start cells.
- **Auditable.** A deterministic rule, a frozen script with a saved hash, detection thresholds from the 8 development points and a single pass on the 26 validation points. On 2026-12-05 the steps of section 6 were rerun on a clean clone with the official pack: the CSV and JSON files in `outputs/` came out with the same content, and the GeoPackages with the same polygons and attributes.
- **Safe by construction.** One status, `requires_review`; physical terms only; no names, addresses, cadastral numbers or owners.

**Results of the submitted run** (numbers from [`outputs/run_summary.json`](outputs/run_summary.json), [`outputs/summary_metrics.csv`](outputs/summary_metrics.csv) and [`outputs/ladder_summary.json`](outputs/ladder_summary.json)):

| | |
|---|---|
| Candidate sites after MMU | **5,587** |
| Total area | **93,670,100 m² = 9,367.01 ha** |
| Moved to rejected candidates by the field filter | 1,486 patches, 4,605.41 ha |
| Change type (from spectra) | other 3,115 · earthworks 1,438 · building footprint 630 · paved surface 385 · road 19 |
| Zones (`scale = zone`, 100 ha or more) | 10 sites, 3,511.14 ha; Sentinel-2 ranks 5, 9, 10, 11, 26, 28, 31, 43, 258, 313 |
| Sub-metre check (evidence ladder) | 40 sites and 14 zone start cells. Sites: new structures 11 · structures already there 1 · no structure visible 11 · earthworks only 3 · not checked (coarse imagery) 13 · not checked (no pair) 1; 141 new roofed structures in all. Start cells: new structures 1 · no structure visible 2 · earthworks only 3 · not checked (coarse imagery) 7 · not checked (no pair) 1 |
| Sub-metre photos only (`photos.py`) | 152 more sites up to rank 200 (`scale = site`, not checked by `hires.py`); a before/after pair for 142, none usable for 10. No model and no status: not in the score, the confidence or the order |
| Ground cover accuracy (`ground_check.py`, section 4.11) | Eye check of 90 random pixels: 49% in the exact class, 76% in the right group; ESA WorldCover agrees on 80%; 57% of pixels inside OSM buildings read built-like. Bare ground is often a village roof or yard |
| Soil (`soil.py`, SoilGrids 2.0 model, section 4.11) | Topsoil 0–30 cm: clay loam on 99.9% of the area with a value; median clay 32%, sand 22%, silt 46%, pH 7.35, organic carbon 1.5%. Across the area the clay estimate moves only from 30% to 34%, while its 90% interval at one point is 72 points wide, so it cannot tell plots apart. 85% of the area has a value (none on built-up land or water); 4,327 of 5,587 sites. Reference only, not in the score |
| Confidence, Sentinel-2 alone | high 501 · medium 3,120 · uncertain 1,966 |
| Confidence after the ladder | high 495 · medium 3,117 · uncertain 1,975 (11 values changed, 42 ranks moved) |
| Sample check, 26 points | 9 supported · 1 false positive · 1 missed · 9 correctly unchanged · 6 uncertain |
| Roof model against OSM buildings (fine imagery) | 164 of 231 mapped-building cells read as roof (0.71); 1 of 165 empty cells (a shed OSM lacks) |
| Reference labels on the sub-metre archive (AI-assisted first pass) | 17 of 25 firm labels agree; all 8 disagreements are pack "construction" points that look like fields or unchanged yards |
| Sentinel-1 (orbit 71, threshold 2.13 dB from the development points) | Validation points above the threshold: building 4 of 6, unchanged 1 of 10. Not scored: the site rule fires as often outside the sites (26.5 vs 20.1 groups per 100 ha) |
| Green again in spring 2025 and 2026 | 3,273 sites, 7,463.59 ha; failed its development-point check (DEV-01, DEV-03), so a view filter only |

The flagged area is 17.8% of the territory. It is the area of candidates for review, not an estimate of how much was built: 3,511 ha of it are the ten zones, 7,740 ha of the Sentinel-2 queue are `medium` confidence, and some harvested fields remain. That is why the order matters more than the count. Section 4.8 lists the limitations.

## 4. Method and data sources

### 4.1 Data

| Item | Value |
|---|---|
| Images | Copernicus Sentinel-2B L2A, `S2B_MSIL2A_20230817T061639_R034_T42TWL_20241023T145543` and `S2B_MSIL2A_20250816T061629_R034_T42TWL_20250816T083133`. Six bands B02, B03, B04, B08, B11, B12 on the pack's 10 m grid |
| Scaling | reflectance = DN / 10,000 (the +1,000 offset is already removed in the pack); NoData = 65535 |
| Valid pixels | both dates valid, and the Scene Classification Layer is 2 dark area, 4 vegetation, 5 not vegetated or 7 unclassified in both dates. Cloud, cloud shadow, water, cirrus and snow are dropped |
| Grid and areas | EPSG:32642 (UTM 42N). Areas come from polygon geometry in this CRS |
| Context | OSM roads, used only for the "near a major road" priority term. A building missing from OSM is never used as evidence |
| Sub-metre archive (evidence ladder) | Esri World Imagery Wayback: every distinct capture since 2022 at each checked place, capture date from the `SRC_DATE2` field of each release's metadata layer (not the release date), zoom-18 tiles (about 0.45 m per pixel) |
| Map display (not analysis) | True colour B04/B03/B02, one per-band stretch for both dates (0.5–99.8 percentile, gamma 0.7). Zoomed in, the map loads copies resampled to 5 m display pixels (Lanczos) with a light unsharp mask; cut-outs are enlarged the same way. This adds no detail. Past zoom 16 the map shows the current Esri World Imagery instead, with a note that it is not a before/after. Site outlines on the map and on all cut-outs are smoothed for display ([`outline.py`](newtashkent/outline.py)); a zone start cell is drawn as its 250 m square. Holes smaller than the 1,000 m² minimum mapping unit are filled in drawn outlines: they are a few pixels the change rule did not flag, for example the shadow of a new building, which is darker in 2025. Detection, areas and `outputs/` use the original 10 m reflectance and the exact pixel polygons. The **Image → Ground cover** button lays the surface classes the rule already uses, with the same thresholds (built-like, crop residue, bare soil, green and sparse vegetation) plus water from the scene classification, over the photo of each date (`ground_2023.png`, `ground_2025.png`). For display only, patches under the MMU are merged into their surroundings and corners are rounded on the 5 m display grid; the share of each class in the AOI (`meta.json`, the legend) and inside each site (the site card, `sites.geojson`) use every 10 m pixel, and the class under the cursor is read out for both dates. Nothing was tuned for it. It is the physical surface only: not soil type, bearing capacity or permission to build |

### 4.2 Detection rule

For each valid pixel the script computes two values:
- the change-vector magnitude over the six bands, `sqrt(Σ (B_2025 − B_2023)²)`;
- the change in mean visible reflectance (B02, B03, B04).

A pixel is a candidate when **both** exceed their threshold. New roofs, concrete and graded soil are brighter than the crops or soil they replace, and the magnitude ignores small radiometric differences.

Candidates are grouped **8-connected without buffer merging**. Groups smaller than **10 pixels = 1,000 m²** (the brief's default MMU) are dropped.

| Parameter | Value | Why this value |
|---|---|---|
| `T_MAG` change magnitude | 0.09 | Development points: changed 0.103–0.226, unchanged 0.027–0.073. Threshold placed between the two |
| `T_VIS` visible brightening | +0.025 | Development points: changed +0.033…+0.097, unchanged −0.000…+0.013 |
| `MMU_PX` | 10 px = 1,000 m² | Brief default; suppresses co-registration jitter and single-pixel noise |

### 4.3 False-positive filter (patch level, never silent)

At 10 m in August, a graded construction plot and a harvested field look alike pixel by pixel. The filter therefore judges whole patches. A patch where **≥ 10% of pixels are built-like in 2025** is always kept. A pixel is built-like when SWIR1/Red < 1.35, NDVI < 0.30 and NDTI < 0.08. On the SWIR1/Red map villages and new blocks are dark and bare fields bright; the cut-offs were set by inspecting that map. Any other patch is moved to *rejected candidates* in three cases:

| Reason recorded | Condition | Patches |
|---|---|---|
| agriculture: harvested field | ≥ 50% of the patch is crop residue in 2025: NDTI = (B11 − B12)/(B11 + B12) > 0.12 and NDVI < 0.35. Straw is as bright in red as concrete; it absorbs near 2.1 µm, so NDTI separates them | 1,323 |
| agriculture: crop → bare field | ≥ 60% green crop in 2023 (NDVI > 0.45), uniform in 2025 (brightness std ≤ 0.02), field-shaped (area / minimum rotated rectangle ≥ 0.75) | 162 |
| bare soil transition | ≥ 60% soil in both periods (SWIR1/Red > 1.7, NDVI < 0.25), uniform and field-shaped: ploughing or soil moisture | 1 |

These thresholds were set by looking at the map: harvested fields, village pixels and the new-city construction zone. Each one has a comment in the code saying why it has that value.

### 4.4 Priority, change type and confidence

`score` = sum of six terms. The queue is sorted by score, then by area. `priority_reason` is assembled from the same fields by a template for every site, not written by hand.

| Term | Computation | Max |
|---|---|---|
| area | log10(area / 1,000 m²) | 3 |
| built-like surface | 3 × share of built-like pixels in 2025 | 3 |
| change strength | mean magnitude / 0.09 − 1 | 2 |
| former cropland | +1 if ≥ 50% of the site was green crop (NDVI > 0.45) in 2023 | 1 |
| near a major road | +0.5 within 300 m of an OSM motorway, trunk, primary or secondary road (context only) | 0.5 |
| confirmation | +1 when the sub-metre archive shows new roofed structures (section 4.7); 0 for all other sites | 1 |

- **`change_type`** is a physical class only:
  - `road`: elongated ≥ 8:1 and under 6 ha;
  - `building_footprint` or `paved_surface`: ≥ 35% built-like pixels and NDBI not falling; brighter surfaces (mean visible ≥ 0.22) are paved;
  - `earthworks`: ≥ 50% bare ground;
  - otherwise `other`: a change where neither built-like surface nor bare ground dominates (mixed surfaces, vegetation loss).

  A site of tens of hectares can be `building_footprint`: at 10 m that means "surface that reads like buildings", not a count of buildings. The sub-metre step gives the count.
- **Regrading and demolition** (the brief asks to document them in `evidence_note` rather than present them as a new build). The `evidence_note` of every `earthworks` site says in words that it is recorded as ground work, not as a new build, and that it can be site preparation, a cleared plot, a quarry or a harvested field. Demolition is not a class of its own: at 10 m a cleared plot reads as bare ground, so it falls under `earthworks` and carries the same note.
- **`confidence`** (Sentinel-2):
  - `high`: magnitude ≥ 2 × threshold and ≥ 20% built-like;
  - `medium`: magnitude ≥ 1.4 × threshold (0.126);
  - otherwise `uncertain`.

  The ladder then moves it (section 4.7). The frozen run wrote `mag` with 4 decimals, so CHG-1826 (0.125989) and CHG-5303 (0.125999) printed as 0.1260 and looked misclassified. The final queue writes `mag` with 6 decimals, the value the rule used (`zones.py` recomputes it from the same pixels and checks it against the frozen file).
- **`sensors_used`**: `S2+S1` for every site (Sentinel-1 values are computed for all and printed in `priority_reason`, for reference, section 4.7), or `S2+S1+VHR` where a sub-metre pair was actually used (VHR: very high resolution archive).

### 4.5 How thresholds were chosen

1. **Development points only.** The detection thresholds were set on the 8 development points (`04_validation/dev_examples.gpkg`, run with `--dev`). The filter thresholds were set by looking at the map. On the development points the final rule gives:
   - 3 of 4 changes found;
   - 3 of 3 unchanged correct;
   - 1 uncertain point.
2. **One run on the 26 points.** The script's SHA-256 was saved to [`outputs/frozen_script.sha256`](outputs/frozen_script.sha256), and then the 26 validation points were run once.
3. **Edits after freezing,** so the current file has a different hash:
   - the line that writes `summary_metrics.csv` now prints counts as integers (`5587` instead of `5587.0`);
   - two code comments were corrected to say that the SWIR1/Red and NDTI cut-offs came from map inspection.

   The method did not change. After each edit the run was repeated, and the output files were compared byte for byte: identical. Undoing exactly these three edits in the current file (Windows line endings) gives back the hash in `frozen_script.sha256`. The evidence-ladder scripts were added as separate files; `detect_changes.py` was not edited for them.
4. **Filter trial for DEV-03** ([`newtashkent/filter_trial.py`](newtashkent/filter_trial.py), result in [`outputs/filter_trial.json`](outputs/filter_trial.json)). DEV-03 is a development point labelled construction change. The first farm rule removes its patch, and that rule, unlike the other two, does not ask for a regular, uniform field.
   - **The trial.** Add those two conditions to rule 1 and run on the development points only.
   - **The acceptance criterion, written down before the run:** DEV-03 flagged, the other 7 points unchanged, and the queue growing by at most 10% in sites and in area.
   - **Result.** DEV-03 was recovered and the other points were unchanged, but the queue grew from 5,587 sites / 9,367.01 ha to 6,841 sites / 13,882.99 ha (+22% sites, +48% area).
   - **Decision.** The frozen rule was kept. The 26 points were not rerun and nothing was tuned on VAL-07 or VAL-19.
5. **Disclosure.** Before tuning, the validation table was opened once to read its column names, and its per-point summary columns were displayed in that step. No threshold was set from them.

### 4.6 Sample check (26 validation points)

A point is flagged when it lies inside a site polygon or within 10 m of one. Only points whose reference label is `uncertain` are counted as uncertain.

| Method | Supported | False positives | Missed | Correctly unchanged | Uncertain | Sites | Area |
|---|---|---|---|---|---|---|---|
| **Final rule** | **9** | **1** | **1** | **9** | **6** | 5,587 | 9,367 ha |
| Baseline: NDVI drop > 0.15, same MMU | 9 | 2 | 1 | 8 | 6 | 7,221 | 11,013 ha |

Per-point results: [`outputs/validation_results.csv`](outputs/validation_results.csv), baseline: [`outputs/baseline_validation.csv`](outputs/baseline_validation.csv). The evidence ladder does not change these numbers: it never adds, removes or reshapes a site.

**Errors of the final rule**
- **VAL-19, false positive** (reference: unchanged, vegetated). It is 5 m from CHG-4944:
  - a 1,000 m² patch, exactly the MMU;
  - type `other`, confidence `uncertain`, rank 4,944 of 5,587 in the Sentinel-2 queue;
  - a corner of a field that lost its crop; too small and irregular for the field filter to recognise.
- **VAL-07, missed change** (reference: major earthworks). The point lies inside a patch moved to *rejected candidates* as a harvested field (crop residue in 2025, no built-like surface). The same failure as DEV-03: at 10 m some earthworks are indistinguishable from stubble.

**Against the baseline.** Both methods have 9 supported detections, but not the same nine:
- the baseline misses VAL-01, a building change with a small NDVI drop;
- the baseline catches VAL-07;
- the baseline adds one more false positive (VAL-18);
- the baseline produces 1,634 more sites.

The gain is real but small.

**What these numbers are.** The reference labels come from the same Sentinel-2 pair with a Sentinel-1A check, and the pack marks every one `expert_verified = False`, "Pending expert visual review against contact sheet". This is agreement with image-based labels, not field verification. The counts describe these 26 points only and are not an accuracy estimate for the territory.

**An independent look at the labels** ([`reference_review.py`](newtashkent/reference_review.py), [`outputs/reference_review.csv`](outputs/reference_review.csv), [`.json`](outputs/reference_review.json), contact sheets [`1`](https://godeye.moddai.uz/outputs/reference_contact_sheet_1.jpg) and [`2`](https://godeye.moddai.uz/outputs/reference_contact_sheet_2.jpg) on the site; they hold archive cut-outs, so like the other cut-outs they are not committed and `reference_review.py` rebuilds them). The pack asks for a review against a contact sheet; we built one from a source independent of Sentinel-2: for all 34 reference points, the dated sub-metre pair from the Esri Wayback archive (the same lookup as `hires.py`), next to the two Sentinel-2 cut-outs. Each pair was then labelled by eye within 30 m of the point. **This is an AI-assisted first pass, to be confirmed by a team member; it is not expert or field verification, and it does not change the official sample check above.**
- **Agreement.** On the 25 points where both labels are firm, 17 agree and 8 disagree. All 8 disagreements go the same way: the pack says `construction_change`, the archive shows no construction (DEV-01, DEV-03, VAL-02, VAL-06, VAL-07, VAL-08, VAL-09, VAL-10).
- **Earthworks points.** All four validation earthworks points (VAL-07 to VAL-10) and DEV-03 look like ordinary fields on the archive: crop, then harvested or ploughed ground. At 10 m and on two August dates this is the hardest case (section 4.8), and the reference labels share it.
- **Clear construction** on the archive: DEV-02 (yard cleared and regraded), DEV-04 (road bed), VAL-01 (excavation), VAL-03 (new carriageway), VAL-05 (building under construction, crane).
- **The pack's uncertain points.** VAL-21, VAL-22, VAL-23 and VAL-25 look unchanged; DEV-08, VAL-24 and VAL-26 stay unclear.
- **With these labels** the 26 points would read 3 supported · 8 false positives · 0 missed · 11 correctly unchanged · 4 uncertain (report only). We publish this because it says where both the method and the reference labels are weak: fields that change between two August dates.
- **Limits of this look.** 14 of the 34 pairs are coarse (about 0.9 m tiles). Archive dates do not match the Sentinel-2 dates: "before" is 03/2023 or 10/2023, "after" 09–11/2025, so a change inside those gaps can be seen by one source and not the other.

### 4.7 Evidence ladder: zones, the sub-metre archive, seasons and radar

The ladder runs after the frozen Sentinel-2 run.
- **What it never changes:** it never removes a site and never changes a polygon, a `site_id`, the counts or the sample check; the status stays `requires_review`.
- **What it changes:** only `scale`, `priority_reason`, the `confirmation` term, `score`, `priority_rank`, `review_tier`, `confidence`, `sensors_used` and the `hires_*`, `s1_*` and `field_share` fields. For two rules of the brief it also writes:
  - `lat` / `lon` with 6 decimals. The frozen run wrote 4 decimals (about 10 m), which put the point of 64 narrow sites just outside their polygon. It is the same representative point; `ladder.py` checks that every point lies inside its polygon and within the rounding of the frozen values;
  - the regrading sentence in the `evidence_note` of `earthworks` sites (section 4.4).
- **The Sentinel-2-only queue** is kept as [`outputs/review_queue_s2.csv`](outputs/review_queue_s2.csv); every row of the final queue also carries `s2_priority_rank`, `s2_score` and `s2_confidence`.

**Zones** ([`zones.py`](newtashkent/zones.py)):
- **Threshold.** From 100 ha on, the area term is already at its maximum of 3, so a site of 100 ha or more is `scale = zone`. This threshold is a choice of the team, not of the brief.
- **Start cells.** Inside each zone, a 250 m grid ranks where to start, with the site formulas applied to the zone's own pixels in the cell: area of the zone in the cell + built-like surface + change strength.
- **Files and map.** The top five cells of each zone are in [`outputs/zone_cells.csv`](outputs/zone_cells.csv) and on the map.
- **Reason and list.** A zone's `priority_reason` says to review it by parts. On the map, "Hide big zones" hides zones from the list: then the largest of the first 20 rows is 66.27 ha.

**Sub-metre archive** ([`hires.py`](newtashkent/hires.py), results in [`outputs/hires_sites.csv`](outputs/hires_sites.csv)):

| Step | Rule (fixed before the first run) |
|---|---|
| Places | first 40 sites with `scale = site`; start cells 1–2 of each zone among the first 40 rows; the 8 development points as a benchmark for a local VLM (not used in the queue) |
| Pair | `before` = capture closest to 2023-08-17, `after` = capture closest to 2025-08-16. They do not match the Sentinel-2 dates and this is said on the map: they refine what appeared, they do not replace the detection |
| Roof model | ResNet-18 with a mask channel, trained before the hackathon on 0.31–0.5 m imagery of other districts (section "What existed before the start"). Grid of 10 m cells inside the outline, at most 1,500; roof if p ≥ 0.8 |
| New structures | cells with a roof on `after` and p < 0.5 on `before`; status `new_structures` if they are ≥ 3% of the cells; the count is the number of groups of neighbouring new-roof cells |
| Date bracket | the new-roof cells are checked on every capture: roof on ≥ 50% = present, < 20% = absent, otherwise unclear. `hires_first_seen_after` / `hires_first_seen_before` bracket the appearance |
| Other statuses | `no_structure_visible` (roofs on < 5% of cells on `after`), `earthworks_only` (the same on a site whose Sentinel-2 type is earthworks; on the image this can also be a harvested field), `existing_structures` (roofs already on `before`, none new), `not_checked_coarse`, `not_checked` (no usable pair) |
| Coarse imagery | not checked if a capture's metadata resolution is coarser than 0.6 m or the archive has only zoom-17 tiles there (about 0.9 m per pixel) over most of the place. This happens with the 2023-03-17 capture in the east |
| Effect on the queue ([`ladder.py`](newtashkent/ladder.py)) | `new_structures`: confirmation +1 and confidence one level up. `no_structure_visible` on a site: confidence `uncertain`, except on zones (two start cells say little about the rest) and on paved surfaces and roads, which have no roof (development point DEV-04, a new paved lot, shows why). `sensors_used = S2+S1+VHR` where a pair was used |

**Results:** of the 40 sites, new structures 11 · structures already there 1 · no structure visible 11 · earthworks only 3 · not checked (coarse imagery) 13 · not checked (no pair) 1. Start cells of 7 zones: new structures 1 · no structure visible 2 · earthworks only 3 · not checked (coarse imagery) 7 · not checked (no pair) 1; new structures in 1 cell of CHG-0005. The ladder changed 42 ranks and 11 confidence values. For example, CHG-0001 was rank 1 from Sentinel-2 alone (18.57 ha, `building_footprint` from the spectra); its archive pair shows open ground and excavation and no roofs, so it is now rank 10 with confidence `uncertain`. The first ten rows now are CHG-0004, CHG-0005, CHG-0006, CHG-0007, CHG-0008, CHG-0012, CHG-0014, CHG-0015, CHG-0022, CHG-0001. In the east many places are not checked: the archive has the 2023-03-17 capture there only at about 0.9 m per pixel.

**Eye check of the pairs.** Every pair that the model checked was also looked at on the map; the rules were not changed after this look. It found two model errors among the 40 sites. On CHG-0039 a new building with a bright white roof appears on the `after` image, the model misses it, and the site's confidence goes down to `uncertain`. On CHG-0037, a quarry, the model reads spoil heaps as new roofs. This is why the pair stays on the map next to the status.

**Photos only, up to rank 200** ([`photos.py`](newtashkent/photos.py), [`outputs/photos_sites.csv`](outputs/photos_sites.csv), `data/newtashkent_hires/photos.json`). The roof model ran on the first 40 sites. So that a reviewer can still look further down the queue, the same archive lookup, pair rule and cut-out were run, without the model, for the 152 sites with `scale = site` up to rank 200 that `hires.py` did not check (zones are left out: a 400 m window shows only a corner of one). A pair was found for 142; for 10 the archive has no capture pair around the two dates. Of the `before` photos, 32 are the 2023-03-17 capture, which in the east exists only at about 0.9 m per pixel. There is no status: these photos change no score, confidence, rank or sample-check figure, and the card labels them "photos only". Every site card also shows the Sentinel-2 before/after: `build_web_data.py` writes cut-out files for the first 40 sites and the reference points, and the page cuts the same view for any other site from the map's own images.

**Roof model check in New Tashkent** ([`roof_check.py`](newtashkent/roof_check.py), [`outputs/roof_check.json`](outputs/roof_check.json), [`roof_check.csv`](outputs/roof_check.csv)). The model was trained on other districts, so it was measured here against the pack's own OpenStreetMap buildings (`03_context/osm_buildings.gpkg`), with `hires.py`'s capture choice, mosaic, model and threshold unchanged. Seeded sample (seed 20261206) over a 4 × 4 grid of the area: 276 cells fully inside OSM buildings of 100 m² or more and 305 cells with no OSM building within 50 m, in 55 places.

| Imagery | Places | Mapped-building cells read as roof | Empty cells read as roof |
|---|---|---|---|
| Fine (what `hires.py` uses) | 40 | 164 of 231 = **0.71** | 1 of 165 = **0.006** |
| Coarse (`hires.py` skips it) | 15 | 4 of 45 = 0.09 | 1 of 140 = 0.007 |

- **Reading.** On the imagery it is used on, the model rarely invents a roof (the one hit on fine imagery is a row of sheds that OSM lacks) and misses about 3 in 10 mapped-roof cells. Of the 67 misses, 30 score 0.5–0.8, just under the threshold. A look at 24 of them: mostly real roofs, large flat light roofs, cells deep inside a big roof, dark or shaded roofs and coloured metal roofs; about 4 are OSM errors (offset outlines, a building without a roof yet, a greenhouse block). On coarse imagery the model is not usable (0.09), which is why `hires.py` does not use it there.
- **What it means for the queue.** `new_structures` is unlikely to be a false roof on fine imagery; `no_structure_visible` can miss large plain roofs. 37 of 231 mapped-roof cells (16%) score below 0.5, the level read as "no roof" on a `before` capture, so an old plain roof can occasionally look new. This check scored the `after` capture only.
- **Limits.** OSM is undated and incomplete, outlines can be offset by a few metres, and the empty cells are mostly open fields, an easy case: their rate is a floor for false roofs, not the rate next to buildings. Cells of one place are not independent.

**Development points (benchmark only, not in the queue):** DEV-01 (construction_change): not checked (coarse imagery); DEV-02 (construction_change): not checked (coarse imagery); DEV-03 (construction_change): not checked (coarse imagery); DEV-04 (construction_change): no structure visible; DEV-05 (unchanged): new structures 2; DEV-06 (unchanged): not checked (coarse imagery); DEV-07 (unchanged): no structure visible; DEV-08 (uncertain): structures already there. Two cases show the limits: DEV-04, a new paved lot, has no roof, so the roof model cannot confirm it; on DEV-05, labelled unchanged, the model reports new roofs where tree cover changed around existing roofs, a model error. 4 of the 8 points sit on coarse captures in the east.

**Sentinel-1 radar: computed, not scored** ([`s1.py`](newtashkent/s1.py), [`outputs/s1_protocol.json`](outputs/s1_protocol.json), [`s1_check.json`](outputs/s1_check.json), [`s1_points.csv`](outputs/s1_points.csv), [`s1_sites.csv`](outputs/s1_sites.csv)). The pack names Sentinel-1 as the optional extension "to separate vertical structural double-bounce from bare agricultural soil" and gives an S1A VV change for every reference point.
- **Source.** Sentinel-1A RTC (gamma0, 10 m) from Microsoft Planetary Computer, the platform of the pack's Sentinel-2, read with its anonymous token. Scenes within 28 days of each Sentinel-2 date; mean backscatter per window; change in dB. Sentinel-1C (from 2025) is left out so both years come from one instrument.
- **Attempt 1, failed by its own rule.** The mean over all four relative orbits gave a threshold of 0.51 dB that did not separate the development buildings from the unchanged points, so it was not used. That run also printed validation and site values; everything after it was chosen on the development points only.
- **Attempt 2.** One orbit, chosen on the 8 development points: the one whose values agree best with the pack's own there. Orbit 71 (ascending) r = 0.80; 151: 0.48; 173: −0.24; 78 covers 36% of the area. Threshold = midpoint between the highest change at an unchanged development point (DEV-06, 1.33 dB) and the lowest at a building one (DEV-01, 2.93 dB) = **2.13 dB**; earthworks points left out (graded ground has no double bounce).
- **At the 26 validation points** (compared once): r = 0.79 with the pack's own values. Above the threshold: building points 4 of 6, unchanged 1 of 10, earthworks 0 of 4, uncertain 2 of 6. At a point, radar does tell new buildings from unchanged ground.
- **Background control, set before it was run:** the site rule (a group of 1,000 m² or more inside the site with a change of 2.13 dB or more) is scored only if such groups are denser inside the sites than outside them. They are not: 26.5 groups per 100 ha outside the sites against 20.1 inside; 13.8% of pixels outside rise past the threshold, 11.9% inside. Fields change their radar return between two Augusts as much as a new building does, so a site signal would mostly reward large sites (744 sites met the site rule, 6,649 ha). **Radar adds nothing to the score or the confidence**; `s1_signal` is left empty, and `s1_mean_dvv_db` and `s1_groups` stay in the queue and on the card for reference.

**Seasons: green again next spring, a hint that failed its check** ([`seasons.py`](newtashkent/seasons.py), [`outputs/seasons_protocol.json`](outputs/seasons_protocol.json), [`seasons_points.csv`](outputs/seasons_points.csv), [`seasons_sites.csv`](outputs/seasons_sites.csv)). On two August dates a harvested field (green crop in 2023, stubble in 2025) looks like ground cleared for building, and such fields sit near the top of the queue (CHG-0009, CHG-0010, CHG-0016 were 85–97% green crop in 2023 and are not built-like in 2025). The pack's Sentinel-2 comes from Microsoft Planetary Computer, which holds every other date; a field turns green again the next spring, a building site does not.
- **Rule, written before the run.** Every scene under 40% cloud on tile 42TWL: 58 scenes on 53 dates from March to July 2025 and 58 on 52 dates from March to August 2026. A pixel is green in a season if NDVI > 0.45 (the frozen run's own crop threshold) on any clear date; a site reads like a field when half or more of it was green in both springs. Such sites would go after all others, keeping their score, unless the sub-metre archive shows new roofs.
- **Check, also written before the run:** no development point labelled construction may come out as a field. **It failed:** the rule calls DEV-01 and DEV-03 fields. By its own rule the step does not change the rank, the confidence or `review_tier` (no site has one).
- **What the failure says.** The pack labels DEV-01 and DEV-03 construction; the independent look at the sub-metre archive (section 4.6) sees a field edge and a field at both. At the validation points the rule calls fields: earthworks 4 of 4 (all four look like fields on the archive), building 3 of 6, unchanged vegetated 7 of 8, unchanged urban 0 of 2, uncertain 3 of 6. Of the 5 points where the archive shows construction, it calls 1 a field (VAL-03, a new road).
- **What is kept, as a hint.** `field_share` per site, in the queue files and on the card, and a **Hide green again** view filter on the map, labelled like the AI note: it never changes the rank or the files. 3,273 sites (7,463.59 ha) read like fields, 7 of the first 20 and 44 of the first 100. The filter keeps the 2 of them with new roofs on the sharp photos (CHG-0004 and the 1,483 ha zone CHG-0005, about half field by area). The rule is broad: a site that is half field and half building site counts too.

### 4.8 Limitations

- **Fields remain in the queue.** The filter removes 1,486 field patches, but many sites are still agricultural, some near the top. 3,273 sites (7,464 ha) were green again in both springs after the period on half or more of their area (section 4.7). That test failed its own check on the development points, so it is a view filter, not a change to the rank.
- **Earthworks can be filtered out.** Some construction earthworks look like crop residue and land in *rejected candidates* (DEV-03, VAL-07). A stricter filter rule would have recovered DEV-03 but grew the queue by almost half (section 4.5). The rejected layer is shown on the map for that reason.
- **Large connected zones.** The new-city earthworks form one site of 1,483 ha. It is not split or merged with buffers; start cells show where to begin.
- **Size and time.** Changes smaller than about 1,000 m² are below the MMU. Changes that appeared and disappeared between the two August dates are invisible.
- **Sensors.** Sentinel-1 is computed but not scored: at a point it separates new buildings from unchanged ground, but over whole sites fields change their radar return as much (section 4.7). No pre-2023 baseline layers (WorldCover, GHSL).
- **Sub-metre step.** The roof model was checked in New Tashkent only against OpenStreetMap buildings (section 4.7): on the imagery it is used on, it finds about 7 in 10 mapped-roof cells and rarely invents a roof; it misses large plain roofs. The pairs stay on the map so a reviewer can check it by eye. Archive dates do not match the Sentinel-2 dates. A structure count groups neighbouring 10 m cells, so close buildings merge. Earthworks, foundations and quarries have no roof. Coarse captures in the east are not checked.
- **Spectral classes.** `change_type` and the Sentinel-2 `confidence` come from spectra, not from ground truth.

### 4.9 Brief guardrails

| Guardrail | How it is met |
|---|---|
| Status | `requires_review` for every site, in files, on the map and in exports. No other status exists in the code; the evidence ladder never changes it |
| Wording | Only physical terms. The official track name above is the only exception |
| People and owners | Sites are physical places. No names, addresses, cadastral numbers or owner links in the data or on the map. Sub-metre cut-outs show the place, never people |
| Permit records | None used; the absence of a record never changes a status |
| OSM | Context only (road distance term); "not in OSM" is never evidence |
| AI note | The local vision-language model (section 6.2) is shown as "AI note (local VLM, not evidence)" and never changes confidence, rank or status |

### 4.10 Data sources and licences

| Source | Used for | Licence / attribution |
|---|---|---|
| Copernicus Sentinel-2 L2A, official data pack `uzspace_ch2_new_tashkent_pack` | Detection, web images, cut-outs | Copernicus Data Policy, free and open. "Contains modified Copernicus Sentinel data [2023, 2025]", processed via Microsoft Planetary Computer (pack README) |
| OpenStreetMap roads and buildings (in the pack) | Distance-to-major-road priority term; buildings only as the reference of the roof model check (`roof_check.py`) | © OpenStreetMap contributors, ODbL 1.0 |
| Copernicus Sentinel-1 RTC (gamma0), Microsoft Planetary Computer, collection `sentinel-1-rtc` | `s1.py`: radar change per pixel and site, for reference (the pack's optional extension) | Copernicus Data Policy, free and open. "Contains modified Copernicus Sentinel data [2023, 2025]". Read with Planetary Computer's anonymous token, no account |
| Copernicus Sentinel-2 L2A, Microsoft Planetary Computer, collection `sentinel-2-l2a` (dates beyond the pack) | `seasons.py`: green in spring 2025 and spring 2026 | Copernicus Data Policy. "Contains modified Copernicus Sentinel data [2025, 2026]" |
| Esri World Imagery Wayback | Sub-metre pairs and dates (`hires.py`, `photos.py`, `reference_review.py`, `roof_check.py`); cut-outs on the live map | Esri, Maxar, Vantor, Earthstar Geographics and the GIS User Community. The cut-outs are not committed. *TODO: confirm the terms of use for this purpose* |
| ESA WorldCover 2021 v200, Microsoft Planetary Computer, collection `esa-worldcover` | `ground_check.py`: an independent reference for the ground-cover classes | © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium, CC BY 4.0 |
| SoilGrids 2.0, ISRIC – World Soil Information (files.isric.org) | `soil.py`: modelled topsoil texture, pH, organic carbon (reference layer) | CC BY 4.0 |
| Esri World Imagery (current) | Optional "sub-metre reference" layer on the map, visual context only | as above |
| torchvision ResNet-18, ImageNet weights | Starting point of the roof model (trained before the hackathon) | BSD-3-Clause |
| Leaflet 1.9.4 | Web map | BSD-2-Clause |
| IBM Plex Sans, JetBrains Mono | Web fonts | SIL Open Font License 1.1 |
| NumPy, SciPy, pandas, Shapely, rasterio, GeoPandas, pyogrio, PyTorch, OpenCV, requests | Processing | BSD-3-Clause, except pyogrio and pyproj (MIT), Pillow (MIT-CMU), OpenCV and requests (Apache-2.0) |

### 4.11 How accurate the ground cover is, and the soil layer

**Ground cover accuracy** ([`ground_check.py`](newtashkent/ground_check.py), [`outputs/ground_check.json`](outputs/ground_check.json), the sample and the labels in [`ground_check_sample.csv`](outputs/ground_check_sample.csv) and [`ground_check_labels.csv`](outputs/ground_check_labels.csv); contact sheets [`1`](https://godeye.moddai.uz/outputs/ground_check_sheet_1.jpg), [`2`](https://godeye.moddai.uz/outputs/ground_check_sheet_2.jpg), [`3`](https://godeye.moddai.uz/outputs/ground_check_sheet_3.jpg) on the site, not committed: archive cut-outs). The **Ground cover** layer shows the detection rule's own surface classes. Their accuracy had not been measured; three checks were written into the script before it ran. Each uses the 10 m pixels as classified, not the smoothed map.

| Class | Share of the AOI, 2025 | ESA WorldCover 2021 agrees (2023 pixels) | Eye check: same class | Eye check: same group |
|---|---|---|---|---|
| Built-like surface | 7% | 71% | 9 of 13 | 9 of 13 |
| Bare ground | 24% | 54% | 4 of 15 | 7 of 15 |
| Harvested field, stubble | 19% | 93% | 3 of 13 | 10 of 13 |
| Vegetation, dense | 34% | 94% | 12 of 15 | 14 of 15 |
| Vegetation, sparse | 16% | 61% | 5 of 14 | 12 of 14 |
| Water | 0% | 78% | 7 of 10 | 7 of 10 |

- **ESA WorldCover 2021 v200** (10 m, an independent global map with errors of its own, two years older; Planetary Computer, anonymous). Agreement: built-like = built-up; water = water or wetland; dense vegetation = tree, shrub, grass, cropland or wetland; bare ground, stubble and sparse vegetation = cropland, bare/sparse, grass or shrub. Over 5,269,995 pixels, **80%** agree. Built-like is built-up in WorldCover 71% of the time, but covers only 20% of WorldCover's built-up: **44% of our bare-ground pixels are built-up there.**
- **OpenStreetMap buildings** (the pack's, 100 m² or more, pixels wholly inside): 57% read built-like in 2025 (50% in 2023); most of the rest read bare ground. Light flat roofs look like bare loess to these thresholds (the roof model check in 4.7 found the same kind of roof hard).
- **Eye check.** 15 random pixels per 2025 class (seed 20261206) on Esri Wayback captures of 2025-09-01 to 2025-09-12, within 30 days of the Sentinel-2 date (later captures were skipped: fields change). The cut-outs show a 50 m window with the 10 m pixel outlined and an id only, so the label was given blind. 10 of 90 were mixed and left out. Weighted by each class's share of the area: **49% in the exact class, 76% in the right group** (built · open ground = bare and stubble · vegetation = dense and sparse · water). With 15 pixels per class each figure is uncertain by about ±20 points (Wilson intervals in the JSON). **The labels were made by the coding agent viewing the cut-outs: an AI-assisted first pass, to be confirmed by a team member.**
- **Reading.** Dense vegetation and built-like are mostly right. Bare ground and stubble are confused with each other, sparse vegetation is often a green field, and the photos are a few weeks after the Sentinel-2 date, after more harvest. The weakness that matters here: a third or more of the bare-ground class is village roofs and yards. Detection itself is the change between the two dates; the classes set the change type and the field filter, so a roof read as bare ground makes a site look like earthworks or other change rather than a building footprint. Nothing was re-tuned after this check.

**Soil layer** ([`soil.py`](newtashkent/soil.py), [`outputs/soil_summary.json`](outputs/soil_summary.json), [`outputs/soil_sites.csv`](outputs/soil_sites.csv), `data/newtashkent/soil.json` and `soil.png`). There is no soil survey in the pack, and no soil sample was taken. The only open source that covers the area is **SoilGrids 2.0** (ISRIC): a global machine-learning model that predicts soil properties on a 250 m grid from soil profiles elsewhere and environmental covariates. `soil.py` reads its mean prediction at 0–5, 5–15 and 15–30 cm, averages them with weights 5:10:15 (the layer thicknesses) and converts the units (clay, sand and silt g/kg to %, organic carbon dg/kg to %, pH ×10 to pH). The 5% and 95% quantiles of clay and sand, averaged the same way, give a 90% prediction interval per cell. The texture class comes from the USDA texture triangle on the mean sand, silt and clay. Each site gets the mean over its 10 m pixels (each takes the value of its 250 m cell) and the share of the site with no value.

| | Value |
|---|---|
| Area with a SoilGrids value | 85% (built-up land and water have none) |
| Texture class | clay loam 99.9%, silty clay loam 0.1% of the area with a value; sites: clay loam 4,320, silty clay loam 7 |
| Median, topsoil 0–30 cm | clay 32% · sand 22% · silt 46% · pH 7.35 · organic carbon 1.5% |
| Spread across the area (5th–95th percentile of cells) | clay 30–34% · sand 21–23% · silt 44–49% · pH 7.2–7.4 · organic carbon 1.3–1.7% |
| Width of the 90% interval at one cell (median) | clay 72 points · sand 37 points |

- **Reading.** The model sees one soil across New Tashkent. Its clay estimate changes by about 4 points over the whole area, but at any single point it is unsure by tens of points. It cannot tell one plot from another, so the map has one colour and nearly every card shows the same numbers.
- **What it is not.** It is not a soil survey or a laboratory analysis. It also gives no bearing capacity, subsidence risk (loess) or contamination, and no permission to build. A real soil analysis needs samples on the ground.
- **Kept apart from the score.** The layer is reference only: it changes no site, score, confidence, rank or sample-check figure. On the map it is a third background next to the photo and the ground cover, with the uncertainty in its legend; the card shows the site's values marked "model". The data API carries the same values per site (`soil_*` in `sites/{site_id}.json`, with the 90% range) and the area summary (`soil/summary.json`), each with this caveat.

## 5. Dependencies and installation

- Python 3. The submitted run used Python 3.14.6 on Windows 11; other versions were not tested.
- The core task and the zones need no network access, GPU or paid service.
- The sub-metre step needs network access to the Esri Wayback archive, PyTorch (CPU is enough) and the roof-model weights `models/building_presence.pt`. The weights are not in the repository (brief rule).

```bash
python -m venv .venv-core
.venv-core/Scripts/python -m pip install -r newtashkent/requirements.txt          # Windows
# .venv-core/bin/python -m pip install -r newtashkent/requirements.txt            # Linux / macOS
python -m venv .venv-hires                                                         # sub-metre step only
.venv-hires/Scripts/python -m pip install -r newtashkent/requirements-hires.txt
```

**Windows note.** rasterio and pyogrio ship GDAL as DLLs. If the environment folder sits under a very long path, Windows fails to load them ("file name too long"). Create the environment in a short path, for example `C:\venvs\godeye`.

## 6. Run and reproduce

1. **Download the official data pack** (about 97 MB, 114 MB unpacked; not committed): `uzspace_ch2_new_tashkent_pack.zip` from the organisers' folder https://drive.google.com/drive/folders/1KKhV4coDRQB4NyWbzpXTvN5AMxkt22zZ, also distributed via https://hackathon.uzspace.uz/.
2. **Unpack** it so that this path exists: `pack/data/uzspace_ch2_new_tashkent_pack/02_sentinel2/`. Another location can be passed as the first argument.
3. **Run the core task** (about 20 seconds):

   ```bash
   python newtashkent/detect_changes.py
   # or: python newtashkent/detect_changes.py path/to/uzspace_ch2_new_tashkent_pack
   ```

   It writes the files required by the brief, plus three more:

   | File | Content |
   |---|---|
   | `outputs/summary_metrics.csv` | Template metrics: site count, area in m² and ha, five sample-check counters |
   | `outputs/review_queue.csv` | All 5,587 sites with the brief's columns (`site_id`, `lat`, `lon`, `area_m2`, `period_1`, `period_2`, `priority_rank`, `priority_reason`, `status`, `evidence_note`) plus `change_type`, `confidence`, `sensors_used`, and the numbers behind the score |
   | `outputs/candidate_sites.gpkg` | Site polygons, EPSG:32642, same `site_id` |
   | `outputs/validation_results.csv` | 26 rows: `point_id`, `suggested_label`, `model_output`, `category` |
   | `outputs/review_queue.geojson` | Queue as points, EPSG:4326 |
   | `outputs/rejected_candidates.gpkg` | Patches moved out by the field filter, with reason |
   | `outputs/baseline_validation.csv` | Sample check of the NDVI-drop baseline |
   | `outputs/run_summary.json` | Counts and every parameter |

   The method is deterministic: no training and no random sampling.

4. **Evidence ladder** (after step 3; each step can be rerun, and the ladder always starts again from the Sentinel-2 queue):

   ```bash
   python newtashkent/zones.py      # scale, outputs/zone_cells.csv, site_scale.csv, the places to check (seconds)
   python newtashkent/hires.py      # sub-metre pairs: network + weights, about 1 minute per place, cached
   python newtashkent/s1.py         # Sentinel-1 from Planetary Computer, no account: about 1 GB of reads, cached
   python newtashkent/seasons.py    # Sentinel-2 springs 2025 and 2026, Planetary Computer: about 116 scenes, cached
   python newtashkent/ladder.py     # writes the ladder into review_queue.csv/.geojson and candidate_sites.gpkg
   ```

   | File | Content |
   |---|---|
   | `outputs/review_queue_s2.csv` | The queue from Sentinel-2 alone, as `detect_changes.py` wrote it |
   | `outputs/zone_cells.csv` | `site_id`, `cell_rank`, `lat`, `lon`, `built_frac`, `mag` and the cell score: five start cells per zone |
   | `outputs/site_scale.csv` | `scale` and the 6-decimal `mag` per site |
   | `outputs/hires_sites.csv` | Sub-metre status, new structures, image dates and resolution, appearance interval per checked place |
   | `outputs/s1_protocol.json`, `s1_check.json`, `s1_points.csv`, `s1_sites.csv` | Sentinel-1: both attempts, orbit choice and threshold from the development points, the check at the reference points, the background control, values per site |
   | `outputs/seasons_protocol.json`, `seasons_points.csv`, `seasons_sites.csv` | Seasons: scene dates, the rule, the development-point check, values per point and per site |
   | `outputs/ladder_summary.json` | Zones, statuses, how many ranks and confidence values changed |

   Without the weights or network access, `python newtashkent/hires.py --collect` rebuilds `outputs/hires_sites.csv` and `data/newtashkent_hires/results.json` from the committed per-place records in `data/newtashkent_hires/units/` (it still needs the packages from `requirements-hires.txt`).

5. **Independent look at the reference labels** (optional, section 4.6): `python newtashkent/reference_review.py --images` fetches the archive pairs (network, cached in `data/_review/`, not committed); `python newtashkent/reference_review.py` writes the contact sheets and `outputs/reference_review.csv`/`.json` from the recorded labels. **Roof model check** (optional, section 4.7): `python newtashkent/roof_check.py`.
   **Ground cover accuracy** (optional, section 4.11; two environments, rules fixed in the script before the run):

   ```bash
   python newtashkent/ground_check.py           # core environment + GDAL: WorldCover and OSM checks, draws the candidates (Planetary Computer, no account)
   python newtashkent/ground_check.py --photos  # hires environment: capture dates, blind cut-outs and contact sheets (Esri Wayback, cached)
   python newtashkent/ground_check.py --score   # scores outputs/ground_check_labels.csv (the eye labels) into outputs/ground_check.json
   ```

   **Soil layer** (optional, section 4.11): `python newtashkent/soil.py` (core environment + GDAL; reads SoilGrids from files.isric.org, cached in `data/_cache/soilgrids/`) writes `data/newtashkent/soil.png`, `soil.json`, `outputs/soil_sites.csv` and `soil_summary.json`. Run it before `build_api.py`, which adds the soil fields to the API.
6. **Filter trial for DEV-03** (development points only, about a minute): `python newtashkent/filter_trial.py` writes `outputs/filter_trial.json`.
7. **Tuning mode** (development points only; the 26 validation points are not read):

   ```bash
   python newtashkent/detect_changes.py --dev    # also writes outputs/dev_quicklook.png
   ```

8. **Web map** (static, no server code). `data/newtashkent/` and `data/newtashkent_hires/results.json` are committed, so this step is only needed after a new run:

   ```bash
   python newtashkent/build_web_data.py   # images, polygons, zone cells, cut-outs -> data/newtashkent/
   python newtashkent/photos.py --top 200 # optional: sub-metre photos only (no model) for the sites up to rank 200, cached
   ```

   To open the map locally, serve the repository root with any static web server and open `web/index.html`:

   ```bash
   python -m http.server 8000             # then http://localhost:8000/web/index.html
   ```

   The page loads Leaflet and the fonts from public CDNs, and the optional reference layer from Esri. The sub-metre cut-outs are not committed: locally the card shows the statuses and dates without the images, unless `hires.py` (and `photos.py`) was run. Every site card shows a Sentinel-2 before/after: `build_web_data.py` writes cut-out files for the first 40 sites and the reference points, and the page cuts the same view for any other site from the map's own images.
9. **Market view and data API** (extensions, section 6.1; after step 4, about 15 seconds each):

   ```bash
   python newtashkent/market.py           # outputs/market_grid.csv, market_grid.geojson, market_sites.csv, market_summary.json
   python newtashkent/build_web_data.py   # copies the grid to the map and the summary to meta.json
   python newtashkent/build_api.py        # api/v1/ (generated, not committed)
   ```

10. **AI note** (optional, section 6.2; needs the sub-metre chips, which are not committed, and a local model server):

   ```bash
   python newtashkent/run_vlm.py sites    # outputs/vlm_sites.json and .csv; the defaults are the frozen settings
   python newtashkent/build_web_data.py   # joins the answers to the current queue by site_id
   ```

   `build_web_data.py` only reads `outputs/vlm_sites.json` and `outputs/vlm_benchmark.csv`; without them the map simply has no AI notes.

### 6.1 Extensions: market view and data API

These two are built on top of the core task for developers, investors, GIS companies and insurers. They are not part of the brief's deliverables, they never change the queue, the sites or the sample check, and every site keeps `status = requires_review`.

**Market view** ([`newtashkent/market.py`](newtashkent/market.py), map: *Growth grid* layer and *Market view* panel):
- **Grid.** 0.01° cells (about 1.11 × 0.84 km, 93 ha). The cell id is `floor(lat × 100)_floor(lon × 100)`, so any client can compute it without a projection library. Areas are counted on the 10 m pixels in EPSG:32642, inside the AOI, where both dates are valid.
- **Growth figure.** `new_built_ha` = pixels that are built-like surface in 2025 and not in 2023, **inside candidate sites** (change rule, MMU and farm filter), so built-like noise outside the sites is left out. Built-like surface is the rule's own class (roofs, concrete, asphalt; [`ground.py`](newtashkent/ground.py)).
- **Leading indicator.** `earthworks_ha` = area of sites typed `earthworks`: ground being prepared.
- **Result.** 680 ha of new built-like surface in candidate sites between 2023-08-17 and 2025-08-16 (340 ha per year); built-like surface in the AOI 3,029 → 3,724 ha; 4,968 ha of earthworks sites. Growth is concentrated: the first 10 of 657 cells hold 19% of it; the first cell, `4129_6942`, gained 21.3 ha (built-like share 21% → 42%). Among the zones, CHG-0005 (1,483 ha) gained 102.2 ha.
- **Limits.** Two dates, so each rate is an average over the period. Built-like surface is a spectral class: not buildings, floor area or flats. Where the sub-metre archive disagrees (CHG-0001: open ground and excavation, no roofs), the spectral figure stays as computed. Nothing here is a statement about permits, ownership or value.

**Data API v1** ([`newtashkent/build_api.py`](newtashkent/build_api.py), map: *Data API* panel). Static JSON and GeoJSON files, no server code and no keys, so the site stays static:

| Path under `api/v1/` | Content |
|---|---|
| `index.json`, `openapi.json` | catalogue (endpoints, fields, rules, licences) and an OpenAPI 3.0 description |
| `sites.geojson` | all sites, exact 10 m pixel polygons in EPSG:4326, core fields |
| `sites/{site_id}.json` | one site: polygon, every queue field, growth inside the site, topsoil reference (`soil_*`) |
| `cells/{cell_id}.json` | one cell: growth figures and the sites touching it, with bounding boxes (point lookup without a database) |
| `market/summary.json`, `market/grid.geojson`, `ground/summary.json` | market view and ground-cover shares |
| `soil/summary.json` | topsoil reference for the area from SoilGrids 2.0 (section 4.11); not in the score |

[`newtashkent/api_client.py`](newtashkent/api_client.py) (standard library only) answers the insurer's question "which candidate sites lie within R metres of this point?": `python newtashkent/api_client.py 41.3244 69.4289 500`. On that example it returns 19 sites within 500 m, nearest first; the point lies inside CHG-0006. The `hires_*` fields derive from Esri World Imagery Wayback, whose terms apply to their use.

**Trip links for inspectors** ([`web/index.html`](web/index.html)). Above the queue, *Route: top 10* opens the first 10 sites of the list as it is filtered as one route in Google Maps (*Yandex* in Yandex Maps). The route starts at the first site and always goes on to the nearest site not yet in it. Every card has *Google Maps* and *Yandex Maps* links to the site's point (`lat`, `lon`, inside the polygon). They plan a trip only: the queue order, the sites and every figure stay the same, and only the sites' coordinates go to the map service.

**Concept demo: a planned building on the ground** ([`web/concept.html`](web/concept.html), linked from the map and from every site card). A sketch of how the project could be paid for, not part of the analysis. It puts a building plan in 3D (five made-up plans with windows, roofs, yard and trees, and a dimensioned plan drawing) on the current Esri imagery of a chosen site (MapLibre GL, Turf), with floors and rotation. It then reports the footprint and how much of it lies inside the change Arasaka Vision found. The five plans are made up for the demo; there is no real project, permit, developer or owner. A plan can also be uploaded as a GeoJSON polygon. The idea behind it:
- a developer shows buyers the planned building on the real plot;
- a city uploads the approved outline once, and construction outside it on later images goes to the review queue.

Nothing on that page changes a site, the queue or any figure.

### 6.2 AI note: local vision-language model (not evidence)

A second opinion on the sub-metre pair, built and run by the team, shown in the site card as **AI note (local VLM, not evidence)** and as an **AI disagrees** filter above the queue. It never detects changes, never removes a site and never changes `confidence`, `priority_rank` or `status = requires_review`.

- **Model.** Qwen3-VL-2B 8-bit (GGUF Q8_0 with an F16 vision projector), run offline with llama.cpp `llama-server`; no cloud API, weights not in the repository. Temperature 0, seed 42, at most 64 new tokens.
- **Question.** Closed-set answers on the before/after chips of a site (Esri World Imagery Wayback, capture dates per chip, [`newtashkent/vlm_chips.py`](newtashkent/vlm_chips.py)): the main change inside the red outline (`building_footprint`, `paved_surface`, `earthworks`, `road`, `agriculture_or_bare_soil`, `demolition_only`, `vegetation_only`, `no_visible_change` or `unclear`), what is visible afterwards, and whether the ground is clearly visible. Prompts: [`newtashkent/vlm.py`](newtashkent/vlm.py); every answer is cached in `outputs/vlm_cache.jsonl`.
- **Check.** The first four answers count as `construction_change`, the next four as `unchanged`; points labelled uncertain are not scored ([`outputs/vlm_benchmark.csv`](outputs/vlm_benchmark.csv), per point in `outputs/vlm_*_details.csv`):

  | Points | Answers by | Scored | Match | Mismatch | Unclear |
  |---|---|---|---|---|---|
  | development (8) | Qwen3-VL-2B triage_v1, A: two images | 7 | 4 | 3 | 0 |
  | development (8) | Qwen3-VL-2B triage_v1, B: one stitched image | 7 | 4 | 3 | 0 |
  | development (8) | **Sentinel-2 rule** | 7 | 6 | 1 | 0 |
  | development (8) | Qwen3-VL-2B triage_v2, A: two images **(frozen)** | 7 | 7 | 0 | 0 |
  | development (8) | Qwen3-VL-2B triage_v2, B: one stitched image | 7 | 5 | 2 | 0 |
  | validation (26), once after the freeze | Qwen3-VL-2B triage_v2, A: two images **(frozen)** | 20 | 8 | 12 | 0 |
  | validation (26), once after the freeze | **Sentinel-2 rule** | 20 | 18 | 2 | 0 |

  The prompt was chosen on the development points (`triage_v2` replaced `triage_v1`, which made the model copy the answer template), so that score is optimistic. The validation run was made once, after the choice. Seven and twenty points are very few: none of these is an accuracy for the area.
- **Decision.** The model is far below the rule on the validation points, so it stays a note and touches nothing in the queue.
- **Coverage.** The model ran on the first 40 sites of the Sentinel-2 queue, then on the 7 sites that entered the first 40 when the evidence ladder re-ranked it (CHG-0005, CHG-0009, CHG-0010, CHG-0011, CHG-0026, CHG-0028, CHG-0031): 47 sites have a note, 46 with an answer (1 without a before/after pair; 5 answers `unclear`, no valid answer after one retry). All of the current first 40 have a note. A cut-out is at most 900 m wide: 28 of the 46 answered sites are wider, so the model saw only their centre, and the card says so. The rank and confidence columns of `outputs/vlm_sites.csv` are those at each run; the map joins the answers to the current queue by `site_id` and recomputes the agreement against the current change type.
- **Disagreements.** 10 sites (CHG-0011, CHG-0017, CHG-0025, CHG-0027, CHG-0028, CHG-0033, CHG-0038, CHG-0045, CHG-0046, CHG-0048). The rule types them `earthworks` (10); the model answers `agriculture_or_bare_soil` (10). 3 of them (CHG-0027, CHG-0033, CHG-0045) are *earthworks only* in the sub-metre check (section 4.7): at a glance, earthworks, a quarry and a harvested field look alike, the same confusion as DEV-03 and VAL-07.
- **Known weakness.** `demolition_only` came on 6 of the 12 answered sites where the roof model found new roofs, and on the unchanged development points DEV-05 and DEV-06 (scored as matches by the mapping, with a wrong description). The card says so next to that answer.

## 7. Use of AI

- **Code and text.** Almost all code and text in this repository was written by **Claude (Anthropic), used as a coding agent** from the team's instructions, the organisers' brief and the team's task brief. That includes:
  - the detection script and the evidence-ladder scripts;
  - the web-data builder;
  - the web page;
  - this README.

  The agent also:
  - chose the thresholds on the development points and by inspecting the map, with the reasoning recorded in code comments and section 4;
  - ran the single validation pass and the DEV-03 filter trial;
  - wrote the error analysis above.

  *TODO: the team adds what it reviewed or changed by hand.*
- **The core method uses no machine learning.** It is spectral indices, fixed thresholds and geometry, so every number in the Sentinel-2 queue can be traced to a line of code.
- **The sub-metre step uses one neural network:** the ResNet-18 roof model. It was fine-tuned before the hackathon by an agent-written pipeline on sub-metre imagery of other districts (section "What existed before the start"). In this repository it only answers "is there a roof in this 10 m cell" on archive images; every count and date is computed from those answers by geometry and fixed rules.
- **The AI note uses a local vision-language model** (section 6.2). The team built the chips, ran the model and took the decision to keep it out of the queue. Its scripts came to this repository from the team on 2026-12-05; the agent changed only the paths, the defaults (the frozen settings) and an import, and joined the answers to the map. The run on the 7 sites that entered the first 40 after the re-ranking was done by the team on its machine the same day, with the same frozen prompt; the agent copied its answers, chip list and cache in, leaving out the team's construction-stage answers, which the team has not checked yet.
- **The visual labels of the reference review** (section 4.6) and the look at the roof model's disagreements (section 4.7) were made by the coding agent viewing the archive cut-outs, not by a person. They are marked "AI-assisted first pass, to be confirmed by a team member" in every row and never change the official sample check, the queue or the rank.
- **The eye labels of the ground-cover check** (section 4.11, `outputs/ground_check_labels.csv`) were also made by the coding agent viewing blind cut-outs. They measure the accuracy of the classes only and are marked as a first pass to be confirmed by a team member.
- **No AI-generated text or image is used as evidence** for any site.

---

## What existed before the start

The hackathon platform opened on 2026-12-05 at 12:00 (UTC+5). Everything in the first table was built before that time. *TODO: the team asks the organisers whether these count as reused components.*

| Existed before the start | Dates (UTC+5) | In this repository? |
|---|---|---|
| Sub-metre prototype for four sectors in Tashkent and Samarkand: pipeline, configuration and a prototype web page (Russian UI) | 2026-12-04 to 2026-12-05 morning | No. Not linked from the map; its data includes third-party layers whose terms of use are not yet verified |
| ResNet-18 roof (building-presence) model and its training pipeline | trained 2026-12-04 22:00 | Weights and training code: no. `hires.py` reuses the model architecture, the Wayback version lookup and the tile mosaic from the prototype, rewritten in English |
| Manual review of 10 prototype sites | 2026-12-04 | No |
| The logo (made under the earlier name GOD EYE), hosting scripts | 2026-12-04 | Logo: yes (`web/logo-mark.svg`) |

| Built during the hackathon | |
|---|---|
| Core task: `newtashkent/detect_changes.py` and the files it writes in `outputs/` | data pack downloaded 14:00, validation run 14:12 |
| Web map for the core task: `newtashkent/build_web_data.py`, `web/index.html`, `data/newtashkent/` | |
| Evidence ladder: `zones.py`, `hires.py`, `ladder.py`, `filter_trial.py` and their files in `outputs/` and `data/newtashkent_hires/` | 2026-12-05 evening |
| Ground cover, market view and data API: `ground.py`, `market.py`, `build_api.py`, `api_client.py`, `outputs/market_*` | 2026-12-05 evening |
| AI note (local VLM): `vlm.py`, `run_vlm.py`, `vlm_chips.py`, `outputs/vlm_*` | 2026-12-05, by the team |
| This README, `.gitignore`, `newtashkent/requirements*.txt` | |

## Repository layout

```
newtashkent/             core task, evidence ladder (zones, hires, s1, seasons), checks (roof_check, reference_review, ground_check), soil (reference layer),
                         market view, data API and AI note: scripts and requirements
outputs/                 required files, run summaries, ladder, market and AI-note files (written by the scripts)
api/v1/                  static data API, generated by build_api.py (not committed)
web/                     index.html: the review queue map; concept.html: the 3D concept demo; logo-mark.svg
data/newtashkent/        web-map data generated from the pack and outputs/
data/newtashkent_hires/  sub-metre results: results.json, per-place records (units/), the checked places, photos.json (photos only); cut-outs are not committed
pack/                    the official data pack goes here (not committed)
models/                  roof-model weights for hires.py (not committed)
```

The `.gitignore` is a whitelist: only the folders above are committed.

## What is not in this repository, and why

Everything needed to read, check and rerun the method is committed: code, `outputs/`, the map data and this README. The following is left out on purpose.

| Left out | Size | Why | How to get it back |
|---|---|---|---|
| The official data pack (`pack/`: Sentinel-2 scenes, reference points, OSM layers) | 211 MB | It is distributed by the organisers, and the brief keeps it out of the repository | Put the pack in `pack/data/uzspace_ch2_new_tashkent_pack`, or pass its path to `detect_changes.py` |
| Roof-model weights (`models/`) | 137 MB | Trained before the hackathon (see "What existed before the start"); the brief keeps weights out | `hires.py --collect` rebuilds the sub-metre results from the committed per-place records without the weights |
| Esri World Imagery Wayback cut-outs (`data/newtashkent_hires/chips/`, contact sheets, `review/`) | about 70 MB | Esri terms of use: shown on the live site, not redistributed in a repository | `hires.py`, `photos.py`, `reference_review.py --images` and `ground_check.py --photos` fetch them again |
| Download caches (`data/_cache/`: SoilGrids, Sentinel-1, spring scenes, Wayback lookups) | 4.6 GB | Copies of public services, far too large for Git | The scripts download them again on the first run |
| The local vision-language model (Qwen3-VL-2B) | | Public weights, run on the team's machine | Its answers are committed (`outputs/vlm_*`, section 6.2) |
| Generated files: `api/v1/` and the site build | | Rebuilt from the committed data | `python newtashkent/build_api.py`; the site is `web/` and `data/` served as static files |
| Deployment scripts (`pipeline/`, `deploy/`) and the prototype configuration (`config/`) | | Specific to our server; the prototype predates the hackathon | Not needed to reproduce the results |

