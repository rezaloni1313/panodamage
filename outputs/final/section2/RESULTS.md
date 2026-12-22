# Section 2 - traditional vs AI workflow

Road length (vehicle trajectory): 200 m. 7 LiDAR360 sample units (6 whole units of 225 m2, 1 end piece of 53 m2).

## Road mask

Road masks from Mask2Former (Swin-L, Mapillary Vistas): 8 views per panorama, class probabilities of the views blended.
Road = road surface, lane markings, crosswalks, manholes, potholes, catch basins, bike lanes. As in damage_pipeline.py
the parked side is not road: parking bays, to the side of the van the ground beyond a parked car (the
_msk_beyond_parked_cars rule of damage_pipeline.py), and the ground beyond the curb, with the curb line carried across
gaps in the curb (side-street mouths, plazas, entrances). Only the road connected to the road under the van is kept.

Scored on the rated carriageway, the expert's PCI sample units, 3-15 m from the camera, 101 panoramas (the LiDAR
ground of the section also holds the sidewalks, the plaza and the parking bays, so it is not used as the road):

| Road mask | Carriageway covered | Road put on sidewalk / parking / plaza |
|---|---|---|
| damage_pipeline.py (Grounded-SAM) | 90.8 % | 16.5 % |
| Mask2Former + parked-side rules (before) | 97.3 % | 5.3 % |
| **Mask2Former + parked-side rules + curb line (final)** | **97.3 %** | **1.5 %** |

Away from the two junctions the final mask puts 0.6 % of its road off the carriageway; most of the rest is the mouths
of the side streets at the junctions, which are asphalt but outside the expert's units.

Every crack line is then cut to the road point by point in its own panorama (`panodamage/roadclip.py`), and the
potholes / manholes of damage_pipeline.py are kept only when at least half of them is road: 44 m of crack line, 8
cracks and 1 manhole off the road were removed. 3 cracks remain outside the expert's units, on the road just before
the first unit.

## Damages on the main road (5 m from the trajectory)

| | Traditional (LiDAR MMS + expert) | AI (panoramas + YOLO) |
|---|---|---|
| Cracks (alligator, longitudinal, transverse) | 123 | 163 |
| Potholes | 3 | 0 |
| Manholes | not mapped | 22 |

## Crack severity (AI workflow only)

Every AI crack gets its severity from the AI workflow's own data (`scripts/crack_severity.py`); the expert's labels
are not used. As in LiDAR360, medium is the default:

* low: really thin - the opening measured in the full-resolution panorama (resampled on the road at 2 mm/px, native
  pixel 3.4 mm) is below 2 panorama pixels: a line with no visible opening;
* high: the crack lies in network cracking (at least half of the detector's boxes in it are alligator_crack, ASTM
  "surrounded by medium / high random cracking"), or opening > 75 mm, or severely broken edges;
* medium: every other crack, also those no panorama sees close enough (2.5-7 m) to measure (73 of 170).

| | Low | Medium | High |
|---|---|---|---|
| AI cracks (number) | 28 | 133 | 9 |
| AI crack length (m) | 107 | 350 | 32 |
| Expert crack length (m) | 33 | 253 | 170 |

Crack by crack the two still differ (same level 57 %, within one level 98 %); the AI rates fewer cracks high.

## PCI per sample unit

| Unit | Traditional (LiDAR360) | AI (ASTM D6433, AI severity) |
|---|---|---|
| U1 | 63.9 Degraded | 54.6 Degraded |
| U2 | 57.0 Degraded | 64.0 Degraded |
| U3 | 47.7 Degraded | 53.5 Degraded |
| U4 | 36.3 More degraded | 30.4 More degraded |
| U5 | 31.4 More degraded | 36.2 More degraded |
| U6 | 50.0 Degraded | 46.1 Degraded |
| U7 (53 m2) | 22.2 More degraded | 55.4 Degraded |

Section mean (area weighted): traditional 46.8, AI 47.7 (every AI crack medium: 54.7; all low ... all high:
70.5 ... 11.8). Whole units: same class 6 / 6, mean difference -0.3, mean absolute difference 6.1
(every AI crack medium: 4 / 6, +7.0, 10.3).

Classes: 0-40 more degraded (red), 40-65 degraded (orange), 65-80 moderate (yellow), 80-100 good (green).

## Files

* `figures/fig1_road_mask.png` - panorama and its road mask
* `figures/fig2_damage_maps.png` - damage maps, traditional above AI
* `figures/fig3_pci_map.png` - PCI per sample unit on the road, traditional above AI, coloured by class
* `figures/fig4_severity_map.png` - severity of every crack on the road, expert above, AI workflow below
* `figures/pci_options/` - other PCI styles (dumbbell, ribbon, gauges, agreement plot)
* `damages/ai/crack_severity.json`, `damages/ai/severity_vs_expert.json` - AI crack severities, and their comparison with the expert's
* `VALIDATION.md`, `validation.json` - precision, recall, F1, AP / mAP against the LiDAR damages
* `figures/fig5_damage_photos.png` - damages found by the AI workflow (article figure)
* `figures/fig6_road_mask_comparison.png` - Grounded-SAM, the earlier and the final road mask on the rated carriageway (one panorama at a junction); `road_mask_scores.json`
* `panoramas/` - the final AI damages drawn on all 101 panoramas (crack red with its severity and length, manhole cyan, pothole orange; not-road greyed out); `index.json` lists the damages in each (not on GitHub: street imagery)
* `map_traditional/`, `map_ai/` - damage-map outputs; `damages/` - damages of both workflows (GeoJSON, EPSG:25832)
* `pci/` - `pci_ai.gpkg` (GeoPackage: layers `pci_units`, `ai_damages`), `pci_units.csv` / `.geojson` (QGIS), `pci_details.json` (every deduct value), `pci_summary.json`
