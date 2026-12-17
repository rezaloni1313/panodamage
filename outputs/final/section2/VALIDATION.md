# Section 2 - validation of the AI workflow

Reference: the traditional workflow (LiDAR MMS + LiDAR360, expert), 127 cracks and 3 potholes; manholes not mapped.
AI: 170 cracks, 0 potholes, 23 manholes (damages_clean.geojson, main road). Values in brackets are the chance
level (the same AI damages moved 12 m and 25 m along the road); a score only means something above it.
Made with `python scripts/validate_section.py outputs/final/section2 --dist 0.25 0.5 1.0` -> `validation.json`.

## 1. Damage detection against the LiDAR reference (map level)

| Class | Tolerance | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|
| Cracks | 0.25 m | 0.93 (0.50) | 0.92 (0.55) | 0.93 (0.52) | 0.89 (0.36) |
| Cracks | 0.5 m | 0.95 (0.55) | 0.94 (0.60) | 0.94 (0.57) | 0.92 (0.41) |
| Cracks | 1.0 m | 0.98 (0.63) | 0.95 (0.66) | 0.96 (0.64) | 0.94 (0.51) |
| Potholes | any | - (0 detected) | 0.00 (0 / 3) | - | 0.00 |
| Manholes | - | no reference | - | - | - |

mAP over the classes with a reference (cracks, potholes): 0.45 at 0.25 m, 0.46 at 0.5 m, 0.47 at 1.0 m.
mAP is pulled down by the 3 potholes, which the AI did not find; for cracks alone AP = 0.92 at 0.5 m.
The damage polygons are large on this densely cracked road, so the chance level is high (0.57 F1): the gain
above chance (+0.37 F1, +0.51 AP at 0.5 m) is the meaningful number.

## 2. Repeatability (no reference needed)

| AI damages | Seen in >= 2 panoramas | Seen in >= 3 panoramas | Median panoramas |
|---|---|---|---|
| 193 | 69 % | 50 % | 2 |

## 3. PCI (ASTM D6433, AI crack severity from the AI workflow) against LiDAR360

| | AI severity (used) | Every AI crack medium |
|---|---|---|
| Section mean (area weighted) | LiDAR 46.8, AI 47.7 | LiDAR 46.8, AI 54.7 |
| Whole units: bias / MAE | -0.3 / 6.1 | +7.0 / 10.3 |
| Same class | 6 / 6 whole units | 4 / 6 |

Crack severity, AI vs expert, 117 matched cracks: same level 57 %, within one level 98 %, Cohen's kappa 0.08
(`damages/ai/severity_vs_expert.json`). The AI rates far less crack length high (32 m vs 170 m) and more low
(107 m vs 33 m); the PCI agrees because the unit totals balance, not because every crack matches.

## 4. Road mask on the rated carriageway (expert's sample units, 101 panoramas, 3-15 m)

The LiDAR ground of the section also holds sidewalks, the plaza and parking bays, so the road mask is scored on the
expert's PCI sample units (`scripts/eval_carriageway.py`, `road_mask_scores.json`):

| Mask | Carriageway covered | Road off the carriageway (sidewalk / parking / plaza) |
|---|---|---|
| damage_pipeline.py (Grounded-SAM) | 90.8 % | 16.5 % |
| Mask2Former + parked-side rules (before) | 97.3 % | 5.3 % |
| Mask2Former + parked-side rules + curb line (used) | 97.3 % | 1.5 % (0.6 % away from the junctions) |

Hold-out, section 1 (129 panoramas, nothing tuned on it): carriageway covered 86.4 %, off the carriageway 5.7 %
(Grounded-SAM 90.0 % / 12.6 %); section 1 has curb-separated bus lanes that the curb rule leaves out
(`--lane-separators` brings the cover to 89.6 % with the same 5.7 %).

## 5. The models themselves (RDD2022 validation set, not section 2)

| Detector YOLO11s | Images | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| all | 1145 | 0.59 | 0.54 | 0.556 | 0.261 |
| longitudinal crack | 402 | 0.55 | 0.53 | 0.517 | 0.245 |
| transverse crack | 195 | 0.55 | 0.42 | 0.421 | 0.167 |
| alligator crack | 161 | 0.59 | 0.57 | 0.604 | 0.311 |
| pothole | 76 | 0.47 | 0.36 | 0.345 | 0.149 |
| manhole | 55 | 0.77 | 0.84 | 0.893 | 0.435 |

ML verifier (HistGradientBoosting) on RDD2022 validation crops: accuracy 0.74, weighted F1 0.75, background F1 0.82.
