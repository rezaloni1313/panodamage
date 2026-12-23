# Section 6_10_1 - traditional vs AI workflow

Road length (vehicle trajectory): 393 m, a very degraded road, one panorama every 4 m (sections 1 and 2: every 2 m).
Same settings as section 2. There is no LiDAR360 PCI for this section, so no PCI and no crack severity are given.

## Damages against the expert

140 expert cracks, 179 AI cracks; manholes (AI: 23) were not mapped.

Potholes: LiDAR depth and YOLO proposed 18 places, a person kept 11 (6 high, 5 medium; 34-59 mm deep). Within 0.5 m they
reach 2 of the expert's 4 potholes, within 1 m all 4. The automatic pothole rules alone found none.

| Distance allowed | Expert cracks found | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|
| 0.25 m | 104 of 140 | 0.74 | 0.74 | 0.74 | 0.67 |
| **0.5 m** | **110 of 140** | **0.79** | **0.79** | **0.79** | **0.74** |
| 1.0 m | 115 of 140 | 0.83 | 0.82 | 0.83 | 0.80 |

Multi-view consistency: 28 % of the AI
cracks and manholes are seen in at least 2 panoramas, 7 % in at least 3.

The cracks still missed are mostly thin cracks on rough asphalt, damages far to the side of the vehicle, and the
crumbling joint between old and new asphalt (about 100-160 m along the section).

![Damage maps](figures/fig2_damage_maps.png)

![Damages found by the AI workflow](figures/fig5_damage_photos.png)

## Files

`figures/`, `damages/` (both workflows, GeoJSON, EPSG:25832), `map_traditional/`, `map_ai/`, `validation.json`. The
panoramas are not published.
