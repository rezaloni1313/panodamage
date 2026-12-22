# Section 2 - validation of the AI workflow

Reference: the traditional workflow (LiDAR MMS + LiDAR360, expert), 127 cracks and 3 potholes; manholes not mapped.
AI: 170 cracks, 0 potholes, 23 manholes (damages_clean.geojson, main road).
Made with `python scripts/validate_section.py outputs/final/section2 --dist 0.25 0.5 1.0` -> `validation.json`.

## 1. Damage detection against the LiDAR reference (map level)

An AI damage is correct when it lies within the given distance of an expert damage of the same class.

| Class | Distance allowed | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|
| Cracks | 0.25 m | 0.93 | 0.92 | 0.93 | 0.89 |
| **Cracks (main result)** | **0.5 m** | **0.95** | **0.94** | **0.94** | **0.92** |
| Cracks | 1.0 m | 0.98 | 0.95 | 0.96 | 0.94 |
| Potholes | any | none detected | 0.00 (0 of 3 found) | - | 0.00 |
| Manholes | - | no reference | - | - | - |

* **Precision**: the share of the AI cracks that the expert also has.
* **Recall**: the share of the expert's cracks that the AI found (119 of 127 at 0.5 m).
* **F1**: precision and recall combined in one number.
* **AP**: average precision, which also takes the confidence score of each AI crack into account.

mAP over the classes with a reference (cracks, potholes): 0.45 at 0.25 m, 0.46 at 0.5 m, 0.47 at 1.0 m. It is
pulled down by the 3 potholes, which the AI did not find; for cracks alone AP = 0.92 at 0.5 m.

### Could the crack matches be luck?

This road has cracks almost everywhere, so even a crack drawn in a wrong place can lie close to an expert crack. To
measure this, all AI cracks were moved 12 m and 25 m along the road, to places where they are wrong, and scored again:

| Cracks, 0.5 m | AI cracks in their real place | AI cracks moved to a wrong place |
|---|---|---|
| Precision | **0.95** | 0.55 |
| Recall | **0.94** | 0.60 |
| F1 | **0.94** | 0.57 |
| AP | **0.92** | 0.41 |

The scores drop strongly when the cracks are moved, so the result is not luck: the AI finds the cracks where they
really are. The scores of the moved cracks are called the chance level (F1 0.52 at 0.25 m and 0.64 at 1.0 m).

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
