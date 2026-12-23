# Section 2 - validation of the AI workflow

Reference: the traditional workflow (LiDAR MMS + LiDAR360, expert), 127 cracks and 3 potholes; manholes not mapped.
AI: 215 cracks, 5 potholes confirmed by a person, 23 manholes (damages_clean.geojson, main road).
Made with `python scripts/validate_section.py outputs/final/section2 --dist 0.25 0.5 1.0` -> `validation.json`.

## 1. Damage detection against the LiDAR reference (map level)

An AI damage is correct when it lies within the given distance of an expert damage of the same class.

| Class | Distance allowed | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|
| Cracks | 0.25 m | 0.89 | 0.94 | 0.91 | 0.91 |
| **Cracks (main result)** | **0.5 m** | **0.93** | **0.95** | **0.94** | **0.93** |
| Cracks | 1.0 m | 0.96 | 0.98 | 0.97 | 0.96 |
| Potholes (confirmed by a person) | 0.5 m | 0.40 (2 of 5) | 0.67 (2 of 3) | 0.50 | - |
| Manholes | - | no reference | - | - | - |

* **Precision**: the share of the AI cracks that the expert also has.
* **Recall**: the share of the expert's cracks that the AI found (121 of 127 at 0.5 m).
* **F1**: precision and recall combined in one number.
* **AP**: average precision, which also takes the confidence score of each AI crack into account.

The potholes were proposed by LiDAR depth and YOLO and kept by a person, so their scores, and any mAP that includes
them (`validation.json`), do not measure the AI alone. The automatic pothole rules alone found 0 of 3. For cracks
AP = 0.93 at 0.5 m.

## 2. Multi-view consistency (same survey, no reference needed)

| AI cracks and manholes | Seen in >= 2 panoramas | Seen in >= 3 panoramas | Median panoramas |
|---|---|---|---|
| 238 | 71 % | 48 % | 2 |

## 3. PCI (ASTM D6433, AI crack severity from the AI workflow) against LiDAR360

| | AI severity (used) | Every AI damage medium |
|---|---|---|
| Section mean (area weighted) | LiDAR 46.8, AI 42.2 | LiDAR 46.8, AI 49.6 |
| Whole units: bias / MAE | -6.1 / 10.7 | +1.6 / 9.6 |
| Same class | 3 / 6 whole units | 4 / 6 |

Crack severity, AI vs expert, 119 matched cracks: same level 50 %, within one level 96 %, Cohen's kappa -0.03
(`damages/ai/severity_vs_expert.json`). The AI rates far less crack length high (22 m vs 170 m) and more low
(138 m vs 33 m).

Without the confirmed potholes the AI section mean is 47.2 (bias -0.9, MAE 6.5, same class 5 / 6). That closer match
comes from unit totals that balance, not from every damage matching.

With the expert's damages rated by the same PCI code as the AI (`pci_lidar_astm`), the section gets 27.9 against the
AI's 42.2: same class 4 / 6, MAE 16.3.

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
