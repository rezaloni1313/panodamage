# Section 2 - traditional vs AI workflow

Road length (vehicle trajectory): 200 m. 7 LiDAR360 sample units (6 whole units of 225 m2, 1 end piece of 53 m2).

## Road mask

Road masks from Mask2Former (Swin-L, Mapillary Vistas): 8 views per panorama, class probabilities of the views blended.
Road = road surface, lane markings, crosswalks, manholes, potholes, catch basins. As in damage_pipeline.py the parked
side is not road: parking bays are not road, to the side of the van the ground beyond a parked car is not road (the
_msk_beyond_parked_cars rule of damage_pipeline.py), and neither is the ground beyond the curb.

Scored against the LiDAR road surface of the section (LiDAR360 class 11 cloud projected into every panorama; cars and
people left out; 101 panoramas). The LiDAR road includes the parking bays, so the recall against it is lower for the
mask that leaves them out; the coverage of the rated carriageway (PCI sample units) is the fair measure:

| Road mask | Ring | Precision | Rated carriageway covered | IoU vs LiDAR road | Unseen |
|---|---|---|---|---|---|
| damage_pipeline.py (Grounded-SAM) | 3-10 m | 0.96 | 93 % | 0.76 | 9 % |
| Mask2Former + parked-side rules | 3-10 m | 0.98 | 97 % | 0.68 | 0 % |
| damage_pipeline.py (Grounded-SAM) | 3-15 m | 0.94 | 91 % | 0.67 | 17 % |
| Mask2Former + parked-side rules | 3-15 m | 0.97 | 97 % | 0.64 | 0 % |

The AI damages in the sample units are the same with both masks (192 vs 196 damages in total), so the PCI below
does not change.

## Damages on the main road (5 m from the trajectory)

| | Traditional (LiDAR MMS + expert) | AI (panoramas + YOLO) |
|---|---|---|
| Cracks (alligator, longitudinal, transverse) | 123 | 164 |
| Potholes | 3 | 0 |
| Manholes | not mapped | 23 |

## Crack severity (AI workflow only)

Every AI crack gets its severity from the AI workflow's own data (`scripts/crack_severity.py`); the expert's labels
are not used. As in LiDAR360, medium is the default:

* low: really thin - the opening measured in the full-resolution panorama (resampled on the road at 2 mm/px, native
  pixel 3.4 mm) is below 2 panorama pixels: a line with no visible opening;
* high: the crack lies in network cracking (at least half of the detector's boxes in it are alligator_crack, ASTM
  "surrounded by medium / high random cracking"), or opening > 75 mm, or severely broken edges;
* medium: every other crack, also those no panorama sees close enough (2.5-7 m) to measure (73 of 168).

| | Low | Medium | High |
|---|---|---|---|
| AI cracks (number) | 29 | 130 | 9 |
| AI crack length (m) | 115 | 341 | 32 |
| Expert crack length (m) | 33 | 253 | 170 |

Crack by crack the two still differ (same level 57 %, within one level 98 %); the AI rates fewer cracks high.

## PCI per sample unit

| Unit | Traditional (LiDAR360) | AI (ASTM D6433, AI severity) |
|---|---|---|
| U1 | 63.9 Degraded | 55.6 Degraded |
| U2 | 57.0 Degraded | 64.0 Degraded |
| U3 | 47.7 Degraded | 54.0 Degraded |
| U4 | 36.3 More degraded | 30.2 More degraded |
| U5 | 31.4 More degraded | 36.1 More degraded |
| U6 | 50.0 Degraded | 45.5 Degraded |
| U7 (53 m2) | 22.2 More degraded | 55.5 Degraded |

Section mean (area weighted): traditional 46.8, AI 47.9 (every AI crack medium: 54.8; all low ... all high:
70.6 ... 11.9). Whole units: same class 6 / 6, mean difference -0.1, mean absolute difference 6.2
(every AI crack medium: 4 / 6, +7.1, 10.3).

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
* `figures/fig6_road_mask_comparison.png` - both road masks against the LiDAR road on one panorama; `road_mask_scores.json`
* `map_traditional/`, `map_ai/` - damage-map outputs; `damages/` - damages of both workflows (GeoJSON, EPSG:25832)
* `pci/` - `pci_units.csv` / `.geojson` (QGIS), `pci_details.json` (every deduct value), `pci_summary.json`
