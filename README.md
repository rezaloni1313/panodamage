# panodamage — Road damage detection in panorama images

Detects **cracks**, **potholes** and **manholes** in 360° equirectangular panoramas
(vehicle-mounted cameras such as Insta360, Ladybug, GoPro MAX, Mosaic) and in wide flat
panoramas. It combines **deep learning** (YOLO detection / instance segmentation) with
**classical machine learning** (a gradient-boosted verifier on hand-crafted texture features),
then measures every defect in metres and rates its severity.

```
 360° panorama
      │  1. re-project into 16 undistorted perspective views looking at the road
      ▼     (8 yaw directions × 2 downward pitches, 50 % overlap)
 perspective tiles ──► 2. YOLO11 detector / segmenter          (deep learning)
      │
      ▼  3. ML verifier: HOG + LBP + GLCM + Gabor + Hessian-ridge features
      │     → HistGradientBoosting, trained with detector hard negatives
      │     fused score = 0.65·p_DL + 0.35·p_ML; confident background rejected
      ▼
 4. map back to panorama coordinates; seam-aware Weighted Box Fusion
    (the 0°/360° seam is handled; crack fragments are merged by IoMin)
      ▼
 5. ground-plane measurement (flat road + camera height):
      crack   → length m, width mm, pattern (longitudinal / transverse / diagonal / alligator)
      pothole → area m², equivalent diameter
      manhole → diameter, damage of the surrounding pavement ring
      ▼
 6. severity (low / medium / high), GPS position of every defect
      ▼
 JSON per image · CSV inventory · GeoJSON layer (QGIS / ArcGIS) · annotated images
```

## Results: three road sections in Turin

The AI workflow (panoramas + YOLO11s trained only on RDD2022) against the traditional workflow (LiDAR MMS, expert
mapping in LiDAR360) on the same roads. A crack counts as found when the other workflow has one within 0.5 m.

| | Section 1 (254 m) | Section 2 (200 m) | Section 6_10_1 (393 m) |
|---|---|---|---|
| Expert cracks found | **129 of 130** | **121 of 127** | **110 of 140** |
| Precision / recall | 0.84 / 0.99 | 0.93 / 0.95 | 0.79 / 0.79 |
| **F1** / AP | **0.91** / 0.94 | **0.94** / 0.93 | **0.79** / 0.74 |
| Potholes confirmed by a person (LiDAR + YOLO) | 1 | 5 | 11 |
| Expert potholes among them | none to find | 2 of 3 | 2 of 4 |
| Section PCI, AI (LiDAR360) | 51.4 (63.0) | 42.2 (46.8) | no LiDAR360 PCI |
| PCI per whole unit: mean difference | 11.3 | 10.7 | - |
| PCI per whole unit: same class | 3 of 10 | 3 of 6 | - |

Cracks agree well on sections 1 and 2 and less on 6_10_1, a very degraded road with a photo every 4 m instead of 2 m.
The cracks are fully automatic; the potholes are not: LiDAR depth and YOLO propose places (34 in the three sections) and a
person kept 17 ([how it works](#potholes-lidar-depth-severity-and-a-check-by-a-person)). Without them the section 2 PCI is
47.2 (mean difference 6.5, same class 5 of 6): the closer match was partly there because potholes were missing. The settings were chosen on these three sections, so none of them is an independent test.

**Section 2, PCI per sample unit**, traditional above AI (U7 is a 53 m² end piece and is not in the PCI scores):

![PCI per sample unit, traditional and AI workflow](outputs/final/section2/figures/fig3_pci_map.png)

**Section 2, damage maps**, traditional above AI:

![Damage maps of section 2, traditional and AI workflow](outputs/final/section2/figures/fig2_damage_maps.png)

**Section 1, damage maps**, traditional above AI:

![Damage maps of section 1, traditional and AI workflow](outputs/final/section1/figures/fig2_damage_maps.png)

**Section 6_10_1, damage maps**, traditional above AI:

![Damage maps of section 6_10_1, traditional and AI workflow](outputs/final/section6_10_1/figures/fig2_damage_maps.png)

**Damages found by the AI workflow (section 2):**

![Example detections](outputs/final/section2/figures/fig5_damage_photos.png)

Full results: [section 1](outputs/final/section1/RESULTS.md) · [section 2](outputs/final/section2/RESULTS.md)
([all scores](outputs/final/section2/VALIDATION.md)) · [section 6_10_1](outputs/final/section6_10_1/RESULTS.md) ·
GeoPackage for QGIS (PCI units and AI damages): [section 1](outputs/final/section1/pci/pci_ai.gpkg),
[section 2](outputs/final/section2/pci/pci_ai.gpkg) · [alternatives tested](#alternatives-tested-options-off-by-default)

## Why this design

| Problem | Solution |
|---|---|
| Equirectangular distortion: road objects stretch sideways, so detectors trained on normal photos fail | Detection runs on **gnomonic perspective views**, the same geometry as standard datasets (e.g. RDD2022) |
| Objects cut by view borders | Views overlap by 50 %. Boxes touching a border are down-weighted, and fusion keeps the complete one |
| Objects across the 360° seam | IoU is computed with ±W shifts, and boxes are unwrapped |
| False positives (shadows, tar sealing, lane paint, wet patches, drain grates) | Independent ML verifier on texture features, trained on the detector's own mistakes |
| Long cracks split across views | Crack fragments are merged by intersection-over-minimum |
| "How bad is it?" | Metric measurement on the ground plane, configurable severity thresholds |
| Train/test leakage from near-identical consecutive frames | The dataset is split **by capture sequence** (`--group-regex`) |

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt     # for a GPU, install the CUDA build of torch first
pip install -e .
pytest                               # 80 tests, no model weights needed
```

## 1. Annotate

Annotate the **panoramas** directly in CVAT, Roboflow or Label Studio and export in YOLO format.
Use polygons (YOLO-segment) for the best results: crack masks enable width and length measurement.

```
data/raw/images/seqA_0001.jpg ...
data/raw/labels/seqA_0001.txt          # "cls cx cy w h"  or  "cls x1 y1 x2 y2 ... xn yn"
```

Class ids follow `classes:` in `configs/default.yaml` (0 crack, 1 pothole, 2 manhole). You can add
sub-classes such as `alligator_crack` with `type: crack`.

> Tip: to bootstrap with little panorama data, first train on a public perspective road-damage
> dataset (for example RDD2022 for cracks and potholes), then fine-tune on your panorama tiles.

### Starting from RDD2022 (no panorama labels needed)

[RDD2022](https://github.com/sekilab/RoadDamageDetector) gives a strong starting model. Its labels
cover all three targets: D00/D01 longitudinal, D10/D11 transverse and D20 alligator cracks,
D40 potholes and D50 manhole covers (mostly in the Japan set). `configs/rdd2022.yaml` keeps the
crack sub-types as separate classes.

```powershell
python -m panodamage import-rdd --root D:/data/RDD2022 --out data/rdd2022_8k --max-per-country 1600
python -m panodamage train-detector --data data/rdd2022_8k/data.yaml --model yolo11s.pt --imgsz 640 --epochs 60 --export-to models/rdd2022_detector.pt
python -m panodamage train-verifier -c configs/rdd2022.yaml --dataset data/rdd2022_8k --out models/rdd2022_verifier.joblib
python -m panodamage evaluate -c configs/rdd2022.yaml --projection flat --images data/rdd2022_8k/holdout/test/images --labels data/rdd2022_8k/holdout/test/labels
python -m panodamage infer -c configs/rdd2022.yaml path/to/panoramas -o outputs
```

The importer splits the labelled `train` images (the released `test` sets have no labels) by blocks
of consecutive frames. It drops D43/D44 (faded paint), tiles Norway's 3650×2044 images, and writes
whole held-out images to `holdout/` for full-pipeline evaluation. Fine-tune on your own panorama
tiles afterwards (`prepare` + `train-detector --model models/rdd2022_detector.pt`).

## 2. Build the tile dataset

```powershell
python -m panodamage prepare --images data/raw/images --labels data/raw/labels --out data/tiles --task segment --group-regex "^(.+)_\d+$" --copies 2 --jitter 10
```

This re-projects every panorama into the inference views, transfers the labels geometrically
(clipped to each view, with a visibility threshold), adds jittered views for augmentation,
keeps 15 % of empty tiles as negatives, and writes `data.yaml`, `split_manifest.json` and `stats.json`.

## 3. Train the deep-learning detector

```powershell
python -m panodamage train-detector --data data/tiles/data.yaml --model yolo11m-seg.pt --epochs 150 --imgsz 1024
```

The best weights are copied to `models/detector.pt`. The augmentations are tuned for roads:
horizontal flip only, mild rotation, strong brightness/colour jitter, and copy-paste for segmentation.
Use `yolo11m.pt` (no `-seg`) for box-only training. Cracks are then segmented classically for measurement.
Pass any other Ultralytics argument with `--extra '{"workers": 8}'`.

## 4. Train the machine-learning verifier

```powershell
python -m panodamage train-verifier --dataset data/tiles --kind hgb
```

Positives are ground-truth crops. Negatives are random road crops plus **hard negatives**: the
detector's false positives on the training tiles. The model is saved to `models/verifier.joblib`,
with a validation classification report next to it.

## 5. Run inference

```powershell
python -m panodamage infer data/new_run -o outputs --poses data/new_run/poses.csv
```

`poses.csv` is optional: `image,lat,lon,heading[,camera_height]`, where `heading` is the compass
bearing of the panorama's centre column. Outputs:

| File | Content |
|---|---|
| `outputs/json/<image>.json` | all detections with scores, boxes, polygons, metrics, severity and GPS |
| `outputs/vis/<image>.jpg` | annotated panorama, colour-coded by type and severity |
| `outputs/detections.csv` | flat inventory for Excel / pandas |
| `outputs/detections.geojson` | point layer for GIS (needs poses) |
| `outputs/summary.json` | counts and the exact config used |

Useful flags: `--conf`, `--device 0`, `--no-verifier`, `--projection flat`, `--weights`, `-c myconfig.yaml`.

From Python:

```python
from panodamage import load_config, DamagePipeline
pipe = DamagePipeline(load_config("configs/default.yaml"))
res = pipe.process_file("pano.jpg", pose={"lat": 45.06, "lon": 7.66, "heading": 90})
for d in res.detections:
    print(d.cls_name, d.score, d.severity, d.metrics)
```

## 6. Evaluate the whole pipeline (panorama level)

```powershell
python -m panodamage evaluate --images data/raw/images --labels data/raw/labels --manifest data/tiles/split_manifest.json --split test --iou 0.5 0.75 --out outputs/eval.json
```

This reports per-class AP, precision, recall and F1, measured on the final fused panorama
detections with seam-aware IoU. That makes it a fairer number than tile-level YOLO mAP.

## 7. Mobile-mapping runs with a GIS reference (e.g. Torino)

For a mobile-mapping system with a trajectory export (`Timestamp, Filename, Origin(E,N,H), Direction(E,N,H), …`),
a vehicle mask, LiDAR and a reference damage shapefile (`configs/torino_mms.yaml`):

```powershell
# camera height above the road, from the LiDAR of the same run
python -c "from panodamage.geo import PoseTable; from panodamage.lidar import camera_heights; import numpy as np; pt=PoseTable('Export1_2_1.csv'); print(np.nanmedian(camera_heights('Export1_2_1.las', list(pt.rows.values())[::10])))"

python -m panodamage infer -c configs/torino_mms.yaml "panorama images/section 1" -o outputs/section1 --poses "panorama images/section 1/Export1_2_1.csv" --only-posed --camera-height 3.06
python -m panodamage compare-gis --run outputs/section1 --reference "reference/DamageRegion.shp" --poses "panorama images/section 1/Export1_2_1.csv" --crs EPSG:25832
```

`infer` writes points and ground-footprint polygons in the trajectory's CRS (`detections.geojson`,
`detections_footprints.geojson`). `compare-gis` merges detections of the same defect seen from
consecutive panoramas, then scores recall (reference polygons found) and precision (detections on a
reference polygon) per damage type inside the surveyed corridor. It writes `comparison/report.json`
plus `merged_detections.geojson` and `reference_scored.geojson` (with `matched` / `found` flags) to
inspect in QGIS. Crack width is reported only where the view resolution is at most 5 mm per pixel;
crack length is capped by the crack's ground footprint.

## 8. Paper workflow: traditional (LiDAR MMS + expert) vs AI (panoramas + YOLO)

The traditional workflow (LiDAR360 / LiMMP, expert check) is the reference. The AI workflow finds
cracks in the panoramas only: the RDD2022 YOLO detector + the machine-learning verifier (not the Torino fine-tuned
model) and the photo road mask; manholes follow the rules of `third_party/damage_pipeline.py`. LiDAR gives it the road
height (crack severity) and the depth of potholes, which a person confirms.

One command builds every result of a section (damage maps of both workflows, PCI, figures); the paths are
variables at the top of the script (default: section 2):

```bash
bash scripts/run_section_final.sh
```

| Step | Code | Output (`outputs/final/<section>/`) |
|---|---|---|
| Damages of both workflows, one crack class | `scripts/export_dp_damages.py` | `damages/{traditional,ai}/damages_clean.geojson` |
| Damage maps (style of `damage_pipeline.py damage-map`, `--paper`) | `third_party/damage_pipeline.py` | `map_{traditional,ai}/map_schematic-light_single.png` |
| PCI per sample unit (ASTM D6433) | `panodamage/pci.py`, `scripts/pci_section.py` | `pci/pci_units.csv`, `.geojson`, `pci_details.json`, `pci_summary.json` |
| Figures: road mask, damage maps, PCI map of the sample units, crack severity map, damage photos | `scripts/section_figures.py` | `figures/fig1..fig6*.png` |
| Validation against the LiDAR damages: precision, recall, F1, AP / mAP | `scripts/validate_section.py` | `validation.json` |
| Other PCI figure styles | `scripts/pci_styles.py` | `figures/pci_options/` |
| Severity of every AI crack from the AI workflow only (crack opening in the full-resolution panoramas + the detector's alligator class, ASTM D6433 rules, medium by default) | `scripts/crack_severity.py` | `damages/ai/crack_severity.json` |
| Road masks: Mask2Former (Vistas) + the parked-car rule of damage_pipeline.py + curb line carried across gaps, road connected to the van | `scripts/road_mask_vistas.py` | `<stem>_road.png` (255 road / 0 not / 128 unseen) |
| Road mask scored on the rated carriageway (expert's sample units): carriageway covered, road put on sidewalk / parking | `scripts/eval_carriageway.py` | `carriageway_scores.json`, comparison figures |
| Every crack line cut to the road point by point in its own panorama; potholes / manholes checked on the road masks | `panodamage/roadclip.py` (used by `scripts/export_dp_damages.py --camera-height`) | `damages/export_summary.json` (`road_clip`) |
| The final damages drawn on every panorama (not road greyed out) | `scripts/draw_final_panos.py` | `panoramas/*.jpg`, `panoramas/index.json` |

**Cracks.** Every crack type (alligator, longitudinal, transverse) is one class on the maps, in the counts and in the
PCI, as in LiDAR360 v8 (all cracks stored as "Crack", only the severity matters). In the PCI each crack is rated by
its length on the ASTM longitudinal & transverse curve, for both workflows (`--crack-curve by_type` restores the
ASTM split, alligator by area, where the type is known).

**Map layout (`--paper`).** Title = section and workflow, one line "Road length: N m" (path length of the vehicle
trajectory without gaps, the same for both workflows), legend with full names. Without `--paper` the map is exactly
the original `damage-map` output.

### PCI (ASTM D6433)

ASTM D6433, *Standard Practice for Roads and Parking Lots Pavement Condition Index Surveys*. `panodamage/pci.py`
implements the procedure for asphalt roads: density per sample unit, deduct value per distress and severity, the
allowed number of deducts m = 1 + 9/98 (100 - HDV), the iterative corrected deduct value (CDV, q curves), and
PCI = 100 - max CDV. The standard publishes the curves only as graphs; the tables in `pci.py` are the digitised
points of `brandnewbox/pavement_condition_index`, cross-checked with Wu (2015, Arizona State University,
Appendix A); past the last digitised point a curve continues with its last slope. They reproduce the deduct values
written by LiDAR360 v6 (LiMMP) within about 1 DV. A licensed digitisation can be loaded with `--curves file.json`.

Condition classes (paper): **0-40 more degraded** (red), **40-65 degraded** (orange), **65-80 moderate** (yellow),
**80-100 good** (green) - `pci.condition_class`, `pci.CONDITION_CLASSES`.

Both workflows are rated on the same LiDAR360 sample units (225 m2 in v8, 255 m2 in v6), so differences come only
from the damages. Three PCI values per unit:

* `pci_lidar360`: the PCI computed by LiDAR360 (traditional workflow, as delivered);
* `pci_lidar_astm`: the expert's distresses and severities through `pci.py` (same method as the AI);
* `pci_ai`: the AI damages through `pci.py`, each crack with the severity the AI workflow gave it
  (`scripts/crack_severity.py`, `--ai-severity measured`). The expert's labels are not used: every crack is
  resampled from the full-resolution panoramas onto the road (its height comes from the LiDAR surface) at 2 mm/px (native pixel ~3.4 mm at the crack) and
  its opening measured. As in LiDAR360, medium is the default; **low** = really thin (opening below 2 panorama
  pixels: a line with no visible opening), **high** = in network cracking (>= half of the detector's boxes in the
  crack are alligator_crack: ASTM "surrounded by medium / high random cracking"), opening > 75 mm or severely
  broken edges. Cracks too far from every camera to measure stay medium. `pci_ai_low` / `pci_ai_medium` /
  `pci_ai_high` give the PCI with every AI crack at one severity (the range the severity can move it).


### Road masks

`scripts/road_mask_vistas.py` makes the road masks with Mask2Former (Swin-L, Mapillary Vistas; needs `torch` with CUDA
and `transformers`, the model is downloaded on first use, ~0.9 GB): 8 perspective views per panorama, the class
probabilities of the views blended back into the panorama, `<stem>_road.png` in the damage_pipeline.py format
(255 road / 0 not road / 128 unseen). The parked side is not road, as in damage_pipeline.py: parking bays, the ground
beyond a parked car (its `_msk_beyond_parked_cars` rule is called) and the ground beyond the curb, to the side of the van
(`--with-parking`, `--no-beyond-cars` switch these off).
`scripts/eval_road_masks.py` scores any set of masks against the LiDAR road-surface cloud of the section (projected into
every panorama), with `--units` for the coverage of the rated carriageway and `--figure-pano` for a comparison figure.
On section 2 these masks cover 97 % of the rated carriageway (Grounded-SAM masks of damage_pipeline.py: 91-93 %) with a
higher precision (0.97-0.98 against 0.94-0.96), so they are the default (`ROAD_MASKS` in `run_section_final.sh`).

### Alternatives tested (options, off by default)

Each was run on section 2 and scored against the expert (cracks within 0.5 m; PCI against LiDAR360 on the 6 whole
sample units). All rows except the final one used the earlier detector limit (`conf: 0.10`). The final limit
(`conf: 0.03`) lets the verifier judge faint detections too: it finds more of the expert's cracks on all three sections
(section 1: 122 to 129 of 130, section 2: 119 to 121 of 127, section 6_10_1: 94 to 110 of 140) with nearly the same PCI.
The whole table is without the confirmed potholes.

| Option | How to use it | Cracks found (127) / F1 | PCI MAE / same class |
|---|---|---|---|
| **Final**: YOLO11s + hand-crafted-feature verifier (HGB), `conf: 0.03` | `configs/torino_mms.yaml` | 121 / 0.939 | 6.5 / 5 of 6 |
| The same with `conf: 0.10` (earlier results) | `--conf 0.10` | 119 / 0.942 | 6.6 / 6 of 6 |
| Sharper views (1600 px instead of 960) | `configs/torino_mms_hr.yaml` | 119 / 0.932 | 7.6 / 5 of 6 |
| VLM verifier: Qwen2.5-VL-3B-Instruct, zero-shot (`panodamage/vlm_verifier.py`) | `configs/torino_mms_vlm.yaml` (`verifier.kind: vlm`) | 119 / 0.932 | 8.3 / 4 of 6 |
| DINOv2-base features + classifier trained on RDD2022 (`panodamage/deep_verifier.py`) | `scripts/train_deep_verifier.py`, `configs/torino_mms_dino.yaml` (`kind: dino`) | 121 / 0.941 | 7.0 / 5 of 6 |
| HGB + DINOv2, mean of both verifiers (`verifier.AverageVerifier`) | `configs/torino_mms_combo.yaml` (`kind: hgb+dino`) | **123 / 0.955** | 6.7 / 5 of 6 |
| Confirmed YOLO potholes added to damage_pipeline.py's | `export_dp_damages.py --yolo-potholes 3` (`EXPORT_ARGS` in `run_section_final.sh`) | 119 / 0.942 | 5.5 / 6 of 6 |

* The PCI figures of the other options were made before a severity fix (some cracks were measured on stored images of an
  older outline; it moved the `conf: 0.10` row from 6.1 to 6.6), so they can be off by a few tenths.
* The DINOv2 verifier is the better classifier on the RDD2022 validation split (macro F1 0.73 against 0.63; it was
  trained on all RDD2022 training tiles, the HGB verifier on a subset), but its extra cracks do not bring the PCI closer.
* Qwen answers "crack" to almost every crack-like box, so it filters few false cracks; it is strict on potholes.
* Pothole rule: a YOLO pothole is added when >= 3 panoramas see it (detections within 1 m are one), it is farther than
  0.5 m from every manhole and half of it is on the road. Section 2: 3 added, 2 of them the expert's 3 potholes.
  Section 1 (no expert potholes): none added (9 candidates removed: on manholes or off the road). Section 6_10_1:
  1 added, a false one (patches); the expert's 4 potholes were detected by YOLO as cracks, not potholes. Patches are
  its weak point (RDD2022 has no patch class), so it stays off.

## Tuning guide

| Goal | Change |
|---|---|
| Higher recall | lower `fusion.min_score` / `per_class_min_score`; `detector.augment: true` |
| Fewer false positives | raise `verifier.weight` or lower `verifier.reject_background_prob` |
| Defects further away | add a pitch around `-15`; raise `views.size` to 1280 |
| Speed | `views.size: 640`, `detector.half: true` on a GPU, or fewer yaws (6 × 60°) |
| Different camera rig | set `geometry.camera_height_m` (or per image in `poses.csv`) |
| Top-down / orthographic images | `projection.mode: flat` and `geometry.pixels_per_meter` |

## Project layout

```
panodamage/
  panorama.py    equirectangular <-> perspective geometry, ground-plane intersection
  tiling.py      perspective-view and sliding-window tilers
  detector.py    YOLO wrapper (detect / segment), border-aware scoring
  features.py    HOG, LBP, GLCM, Gabor, Hessian ridge, intensity, shape features
  verifier.py    gradient-boosting / random-forest verifier
  fusion.py      seam-aware WBF / NMS
  measure.py     crack skeleton analysis, area metrics, severity
  pci.py         Pavement Condition Index, ASTM D6433 (asphalt)
  gis.py / gridscore.py / rules.py   GIS loading, grid scoring against the reference, pothole/manhole rules
  pipeline.py    end-to-end inference
  dataset.py     label reading and projection into views, grouped split
  training.py    prepare / train-detector / train-verifier
  evaluation.py  panorama-level AP / P / R / F1
  geo.py         GPS geo-referencing
  report.py      JSON / CSV / GeoJSON writers
  visualize.py   seam-aware drawing
  cli.py         command line
configs/default.yaml
scripts/         section runs, export to the damage_pipeline format, PCI, figures, scoring
third_party/damage_pipeline.py   the author's MMS pipeline (maps, pothole/manhole rules); adds --paper
tests/           geometry, fusion, measurement, verifier, end-to-end on synthetic panoramas
```

## Limitations

* Metric values assume a locally flat road and a level camera. Accuracy drops beyond about 20–30 m
  and on steep slopes. Pothole **depth** cannot be measured from a single monocular image.
* Crack width below about 1 px in the view cannot be resolved. Use higher `views.size` for hairline cracks.
* Detection quality depends on your labelled data. Train and evaluate on imagery from your own
  camera, season and road type.

## Potholes: LiDAR depth, severity and a check by a person

`scripts/lidar_potholes.py` (step 1c of `run_section_final.sh`) looks for hollows in the LiDAR road surface, adds the
potholes YOLO sees in at least 3 panoramas, and leaves out manholes, curbs and places off the road. Depth is measured
below a plane fitted to the road around the hole, and the severity follows the PCI table
([FAA PAVEAIR guide](https://faapaveair.faa.gov/Help/Documents/levelsofseverityforpotholes.htm)):

| Depth | 100-200 mm wide | 200-450 mm | 450-750 mm |
|---|---|---|---|
| 13-25 mm | low | low | medium |
| 25-50 mm | low | medium | high |
| over 50 mm | medium | medium | high |

Wider than 750 mm: medium up to 25 mm deep, high if deeper, counted as area / 0.5 m2. Many places found this way are
not potholes, so nothing counts until a person writes `yes` in `potholes/review.csv` (photos: `sheet_*.jpg`) and runs
the section again. In the published results 17 of the 34 places found were kept: 1 in section
1 (just outside the PCI units), 5 in section 2 and 11 in section 6_10_1. A confirmed place that is flat in the LiDAR is
rated low (2 in section 2, possibly filled patches). The rules were set on these three sections.

## Published results

`outputs/final/` holds the final results of three sections of the survey, traditional workflow (LiDAR MMS + expert,
LiDAR360) against the AI workflow: `section1`, `section2` and `section6_10_1`, each with a `RESULTS.md`, the scores
(`validation.json`), the figures and the damages of both workflows as GeoJSON (EPSG:25832). Sections 1 and 2 also have
the crack severity and the PCI (GeoPackage / GeoJSON / CSV); section 6_10_1 has no LiDAR360 PCI to compare with. The
panoramas and point clouds themselves are not published.
