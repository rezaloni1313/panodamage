# Section 1 - traditional vs AI workflow

Road length (vehicle trajectory): 254 m. 12 LiDAR360 sample units, 10 of them whole (225 m2). Same settings as section 2.

## Cracks against the expert

130 expert cracks, 293 AI cracks. The expert mapped no potholes; LiDAR depth and YOLO proposed 7
places and a person kept 1 (34 mm deep, 0.30 m wide, medium). It lies 0.25 m outside the PCI units, so it does not count
in the PCI. Manholes (AI: 24) were not mapped.

| Distance allowed | Expert cracks found | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|
| 0.25 m | 125 of 130 | 0.80 | 0.96 | 0.87 | 0.88 |
| **0.5 m** | **129 of 130** | **0.84** | **0.99** | **0.91** | **0.94** |
| 1.0 m | 129 of 130 | 0.88 | 0.99 | 0.93 | 0.98 |

Multi-view consistency: 67 % of the AI damages are seen in at least 2 panoramas, 45 % in at least 3.

![Damage maps](figures/fig2_damage_maps.png)

## PCI per sample unit

| Unit | Traditional (LiDAR360) | AI (ASTM D6433, AI severity) |
|---|---|---|
| U1 | 60.4 Degraded | 45.3 Degraded |
| U2 | 68.3 Moderate | 50.1 Degraded |
| U3 | 67.8 Moderate | 55.6 Degraded |
| U4 | 65.4 Moderate | 52.2 Degraded |
| U5 | 65.9 Moderate | 59.8 Degraded |
| U6 (17 m2) | 82.2 Good | 85.7 Good |
| U7 | 61.6 Degraded | 53.8 Degraded |
| U8 | 67.2 Moderate | 58.2 Degraded |
| U9 | 66.4 Moderate | 56.9 Degraded |
| U10 | 57.2 Degraded | 55.8 Degraded |
| U11 | 54.2 Degraded | 34.0 More degraded |
| U12 (132 m2) | 53.4 Degraded | 33.9 More degraded |

Section mean (area weighted): traditional 63.0, AI 51.4. Whole units: same class 3 / 10, mean difference -11.3, mean
absolute difference 11.3. With the expert's damages rated by the same PCI code as the AI: 57.1, same class 8 / 10, mean
absolute difference 8.9.

Crack severity does not agree with the expert better than by luck (129 matched cracks: same level 64 %, Cohen's kappa
-0.07).

![PCI per sample unit](figures/fig3_pci_map.png)

## Files

`figures/`, `damages/` (both workflows, GeoJSON, EPSG:25832), `pci/` (GeoPackage, GeoJSON, CSV), `map_traditional/`,
`map_ai/`, `validation.json`. The panoramas are not published.
