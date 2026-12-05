# GOD EYE · Construction Change Review Queue

A ranked queue of physical construction changes in New Tashkent between two Copernicus Sentinel-2 dates. Every site comes with a reason for its rank, the spectral evidence and one status: `requires_review`. The system shows where something changed on the ground. It does not decide whether anything is permitted.

- Live map: https://godeye.moddai.uz/web/ (open a site directly: `https://godeye.moddai.uz/web/#site=CHG-0001`)
- Required files: [`outputs/`](outputs/)
- Core script: [`newtashkent/detect_changes.py`](newtashkent/detect_changes.py)
- Extension, built before the hackathon and not part of this repository: sub-metre prototype for four sectors, https://godeye.moddai.uz/web/submetre.html (Russian UI)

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
| Team | **GOD EYE** *(TODO: official team name as registered)* |
| Event | Uzspace Hackathon, 5–6 December 2026 |
| Track | Challenge 2: Illegal Construction Monitoring (official track name) |
| Pilot area | New Tashkent (Yangi Toshkent), Eastern Perimeter of Tashkent: Yuqorichirchiq and Urtachirchiq districts, 527 km² |

## 2. Participants and roles

*TODO: the team fills this table. Do not leave it empty in the submission.*

| Name | Role | What they did |
|---|---|---|
| TODO | TODO | TODO |

## 3. Problem and solution

**User.** A reviewer in a construction monitoring unit, who has to decide where to look first over 527 km² of farmland, villages and a new city under construction.

**Problem.** Comparing two satellite images gives thousands of changed patches. In August most of them are harvested or ploughed fields. A raw change mask is not a work list.

**Solution.** The system turns the change mask into a work list:

- **Same-season pair.** It compares Sentinel-2 L2A images from 2023-08-17 and 2025-08-16.
- **Detection.** It keeps patches whose surface became brighter and changed strongly, at least 1,000 m² (10 pixels).
- **Field filter.** It moves harvested and ploughed fields to a separate *rejected candidates* layer and records the reason. Nothing is dropped silently.
- **Ranking.** Each remaining site gets a transparent additive priority score: area, built-like surface, change strength, former cropland and access to a major road. Every term is printed in `priority_reason`.
- **Output.** It writes the four files required by the brief and a static web map. The map has:
  - a swipe between the two dates;
  - the queue and a site card;
  - the sample check on 26 points;
  - export of the same files.

**Results of the submitted run** (all numbers are written by the script to [`outputs/run_summary.json`](outputs/run_summary.json) and [`outputs/summary_metrics.csv`](outputs/summary_metrics.csv)):

| | |
|---|---|
| Candidate sites after MMU | **5,587** |
| Total area | **93,670,100 m² = 9,367.01 ha** |
| Moved to rejected candidates by the field filter | 1,486 patches, 4,605.41 ha |
| Change type (from spectra) | other 3,115 · earthworks 1,438 · building footprint 630 · paved surface 385 · road 19 |
| Confidence | high 501 · medium 3,120 · uncertain 1,966 |
| Largest site | 1,483.04 ha: one connected earthworks zone of the new city |
| Sample check, 26 points | 9 supported · 1 false positive · 1 missed · 9 correctly unchanged · 6 uncertain |

The queue is long. Many low-ranked sites are still field changes that the filter did not catch, which is why the order matters more than the count. Section 4.7 lists the limitations.

## 4. Method and data sources

### 4.1 Data

| Item | Value |
|---|---|
| Images | Copernicus Sentinel-2B L2A, `S2B_MSIL2A_20230817T061639_R034_T42TWL_20241023T145543` and `S2B_MSIL2A_20250816T061629_R034_T42TWL_20250816T083133`. Six bands B02, B03, B04, B08, B11, B12 on the pack's 10 m grid |
| Scaling | reflectance = DN / 10,000 (the +1,000 offset is already removed in the pack); NoData = 65535 |
| Valid pixels | both dates valid, and the Scene Classification Layer is 2 dark area, 4 vegetation, 5 not vegetated or 7 unclassified in both dates. Cloud, cloud shadow, water, cirrus and snow are dropped |
| Grid and areas | EPSG:32642 (UTM 42N). Areas come from polygon geometry in this CRS |
| Context | OSM roads, used only for the "near a major road" priority term. A building missing from OSM is never used as evidence |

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

`score` = sum of five terms. The queue is sorted by score, then by area. `priority_reason` is assembled from the same fields by a template for every site, not written by hand.

| Term | Computation | Max |
|---|---|---|
| area | log10(area / 1,000 m²) | 3 |
| built-like surface | 3 × share of built-like pixels in 2025 | 3 |
| change strength | mean magnitude / 0.09 − 1 | 2 |
| former cropland | +1 if ≥ 50% of the site was green crop (NDVI > 0.45) in 2023 | 1 |
| near a major road | +0.5 within 300 m of an OSM motorway, trunk, primary or secondary road (context only) | 0.5 |

- **`change_type`** is a physical class only:
  - `road`: elongated ≥ 8:1 and under 6 ha;
  - `building_footprint` or `paved_surface`: ≥ 35% built-like pixels and NDBI not falling; brighter surfaces (mean visible ≥ 0.22) are paved;
  - `earthworks`: ≥ 50% bare ground;
  - otherwise `other`.
- **`confidence`**:
  - `high`: magnitude ≥ 2 × threshold and ≥ 20% built-like;
  - `medium`: magnitude ≥ 1.4 × threshold;
  - otherwise `uncertain`.
- **`sensors_used`** is `S2` for every site: Sentinel-1 was not added.

### 4.5 How thresholds were chosen

1. **Development points only.** The detection thresholds were set on the 8 development points (`04_validation/dev_examples.gpkg`, run with `--dev`). The filter thresholds were set by looking at the map. On the development points the final rule gives:
   - 3 of 4 changes found;
   - 3 of 3 unchanged correct;
   - 1 uncertain point.

   The miss, DEV-03 (major earthworks), sits in a patch that reads as a harvested field. It was not tuned away: adjusting the filter to one point would be overfitting.
2. **One run on the 26 points.** The script's SHA-256 was saved to [`outputs/frozen_script.sha256`](outputs/frozen_script.sha256), and then the 26 validation points were run once.
3. **Edits after freezing,** so the current file has a different hash:
   - the line that writes `summary_metrics.csv` now prints counts as integers (`5587` instead of `5587.0`);
   - two code comments were corrected to say that the SWIR1/Red and NDTI cut-offs came from map inspection.

   The method did not change. After each edit the run was repeated, and the output files were compared byte for byte: identical.
4. **Disclosure.** Before tuning, the validation table was opened once to read its column names, and its per-point summary columns were displayed in that step. No threshold was set from them.

### 4.6 Sample check (26 validation points)

A point is flagged when it lies inside a site polygon or within 10 m of one. Only points whose reference label is `uncertain` are counted as uncertain.

| Method | Supported | False positives | Missed | Correctly unchanged | Uncertain | Sites | Area |
|---|---|---|---|---|---|---|---|
| **Final rule** | **9** | **1** | **1** | **9** | **6** | 5,587 | 9,367 ha |
| Baseline: NDVI drop > 0.15, same MMU | 9 | 2 | 1 | 8 | 6 | 7,221 | 11,013 ha |

Per-point results: [`outputs/validation_results.csv`](outputs/validation_results.csv), baseline: [`outputs/baseline_validation.csv`](outputs/baseline_validation.csv).

**Errors of the final rule**
- **VAL-19, false positive** (reference: unchanged, vegetated). It is 5 m from CHG-4944:
  - a 1,000 m² patch, exactly the MMU;
  - type `other`, confidence `uncertain`, rank 4,944 of 5,587;
  - a corner of a field that lost its crop; too small and irregular for the field filter to recognise.
- **VAL-07, missed change** (reference: major earthworks). The point lies inside a patch moved to *rejected candidates* as a harvested field (crop residue in 2025, no built-like surface). The same failure as DEV-03: at 10 m some earthworks are indistinguishable from stubble.

**Against the baseline.** Both methods have 9 supported detections, but not the same nine:
- the baseline misses VAL-01, a building change with a small NDVI drop;
- the baseline catches VAL-07;
- the baseline adds one more false positive (VAL-18);
- the baseline produces 1,634 more sites.

**What these numbers are.** The reference labels come from the same Sentinel-2 pair with a Sentinel-1A check. This is agreement with image-based labels, not field verification. The counts describe these 26 points only and are not an accuracy estimate for the territory.

### 4.7 Limitations

- **Fields remain in the queue.** The filter removes 1,486 field patches, but many low-ranked `other` and `uncertain` sites are still agricultural.
- **Earthworks can be filtered out.** Some construction earthworks look like crop residue and land in *rejected candidates* (DEV-03, VAL-07). The rejected layer is shown on the map for that reason.
- **Large connected zones.** The new-city earthworks form one site of 1,483 ha. It is not split or merged with buffers.
- **Size and time.** Changes smaller than about 1,000 m² are below the MMU. Changes that appeared and disappeared between the two August dates are invisible.
- **Optical only.** No Sentinel-1 radar and no pre-2023 baseline layers (WorldCover, GHSL) yet. `sensors_used` is `S2` for every site.
- **Spectral classes.** `change_type` and `confidence` come from spectra, not from ground truth.

### 4.8 Brief guardrails

| Guardrail | How it is met |
|---|---|
| Status | `requires_review` for every site, in files, on the map and in exports. No other status exists in the code |
| Wording | Only physical terms. The official track name above is the only exception |
| People and owners | Sites are physical places. No names, addresses, cadastral numbers or owner links in the core data or the map. The live prototype page is published through a filter that strips addresses and cadastral fields from its files (prototype code, not in this repository) |
| Permit records | None used; the absence of a record never changes a status |
| OSM | Context only (road distance term); "not in OSM" is never evidence |

### 4.9 Data sources and licences

| Source | Used for | Licence / attribution |
|---|---|---|
| Copernicus Sentinel-2 L2A, official data pack `uzspace_ch2_new_tashkent_pack` | Detection, web images, cut-outs | Copernicus Data Policy, free and open. "Contains modified Copernicus Sentinel data [2023, 2025]", processed via Microsoft Planetary Computer (pack README) |
| OpenStreetMap roads (in the pack) | Distance-to-major-road priority term | © OpenStreetMap contributors, ODbL 1.0 |
| Esri World Imagery | Optional "sub-metre reference" layer on the map, visual context only | Esri, Maxar, Earthstar Geographics and the GIS User Community; Esri terms of use *(TODO: confirm terms)* |
| Leaflet 1.9.4 | Web map | BSD-2-Clause |
| IBM Plex Sans, JetBrains Mono | Web fonts | SIL Open Font License 1.1 |
| NumPy, SciPy, pandas, Shapely, rasterio, GeoPandas, pyogrio | Processing | BSD-3-Clause, except pyogrio and pyproj (MIT), Pillow (MIT-CMU) |
| *Prototype extension only:* Esri World Imagery Wayback, Microsoft Global ML Building Footprints (ODbL), OpenStreetMap, open.ngis.uz cadastre layers, Shaffof Qurilish open registry, torchvision ResNet-18 ImageNet weights (BSD-3-Clause) | Sub-metre analysis, built before the hackathon | *TODO: terms of use of Esri Wayback, open.ngis.uz and Shaffof Qurilish are not yet verified* |

## 5. Dependencies and installation

- Python 3. The submitted run used Python 3.14.6 on Windows 11; other versions were not tested.
- No network access, GPU or paid service is needed for the core task.

```bash
python -m venv .venv-core
.venv-core/Scripts/python -m pip install -r newtashkent/requirements.txt   # Windows
# .venv-core/bin/python -m pip install -r newtashkent/requirements.txt     # Linux / macOS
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

   It writes:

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

   The expected result is the numbers in section 3. The method is deterministic: no training and no random sampling.

4. **Tuning mode** (development points only; the 26 validation points are not read):

   ```bash
   python newtashkent/detect_changes.py --dev    # also writes outputs/dev_quicklook.png
   ```

5. **Web map** (static, no server code). `data/newtashkent/` is committed, so this step is only needed after a new run:

   ```bash
   python newtashkent/build_web_data.py   # images, polygons, cut-outs -> data/newtashkent/
   ```

   To open the map locally, serve the repository root with any static web server and open `web/index.html`:

   ```bash
   python -m http.server 8000             # then http://localhost:8000/web/index.html
   ```

   The page loads Leaflet and the fonts from public CDNs, and the optional sub-metre layer from Esri.

## 7. Use of AI

- **Code and text.** Almost all code and text in this repository was written by **Claude (Anthropic), used as a coding agent** from the team's instructions and the organisers' brief. That includes:
  - the detection script;
  - the web-data builder;
  - the web page;
  - this README.

  The agent also:
  - chose the thresholds on the development points and by inspecting the map, with the reasoning recorded in code comments and section 4;
  - ran the single validation pass;
  - wrote the error analysis above.

  *TODO: the team adds what it reviewed or changed by hand.*
- **The core method uses no machine learning.** It is spectral indices, fixed thresholds and geometry, so every number in `outputs/` can be traced to a line of code.
- **No AI-generated text or image is used as evidence** for any site.
- **The prototype extension** (not in this repository) contains a ResNet-18 building-presence model trained by the same agent-written pipeline on sub-metre imagery (see below). It is not used in the core task.

---

## What existed before the start

The hackathon platform opened on 2026-12-05 at 12:00 (UTC+5). Everything listed in the first table was built before that time. It is shown only as an **extension** on the live site (https://godeye.moddai.uz/web/submetre.html) and **is not part of this repository**: its data includes third-party layers whose terms of use are not yet verified. *TODO: the team asks the organisers whether these count as reused components.*

| Existed before the start (not in this repository) | Dates (UTC+5) |
|---|---|
| Sub-metre prototype for four sectors in Tashkent and Samarkand: pipeline and configuration | 2026-12-04 to 2026-12-05 morning |
| ResNet-18 building-presence model | trained 2026-12-04 22:00 |
| Manual review of 10 prototype sites | 2026-12-04 |
| Prototype web page (Russian UI), the GOD EYE logo, hosting scripts | 2026-12-04 |
| Run of the open Shaffof Qurilish registry through the prototype | finished 2026-12-05 12:34, shortly after the start; prototype only |

| Built during the hackathon (this repository) | |
|---|---|
| Core task: `newtashkent/detect_changes.py` and all files in `outputs/` | data pack downloaded 14:00, validation run 14:12 |
| Web map for the core task: `newtashkent/build_web_data.py`, `web/index.html`, `data/newtashkent/` | |
| Publication filter that strips addresses, cadastral fields and legal wording from the prototype's live files (prototype code) | |
| This README, `.gitignore`, `newtashkent/requirements.txt` | |

## Repository layout

```
newtashkent/          core task: detection script, web-data builder, requirements
outputs/              required files and run summary (written by the script)
web/index.html        review queue map
data/newtashkent/     web-map data generated from the pack and outputs/
pack/                 the official data pack goes here (not committed)
```

The `.gitignore` is a whitelist: only the folders above are committed.
