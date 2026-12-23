#!/usr/bin/env bash
# Final results of one section: damage maps of both workflows, PCI (ASTM D6433) per sample unit, figures.
# Edit the variables below (defaults: section 2 of the Torino survey), then run:  bash scripts/run_section_final.sh
# Needs the AI run of the section first (python -m panodamage infer ..., README section 7) in $RUN.
set -euo pipefail
export MSYS_NO_PATHCONV=1      # Git Bash on Windows: keep //server/share paths as they are

SHARE="${SHARE:-/path/to/ResultR}"                     # folder that holds the survey data (set SHARE=...)
D="$SHARE/damage detection (AI workflow)"
NAME="${NAME:-section2}"                                   # name used for the outputs
TITLE="${TITLE:-Section 2}"
PANOS="${PANOS:-$D/panorama images/section 2}"             # panoramas + trajectory csv
TRAJ="${TRAJ:-$PANOS/Export1_2_2.csv}"
LAS="${LAS:-$D/Lidar data/Export1_2_2.las}"
DP_RUN="${DP_RUN:-$D/run_section2(circoscrizione 1)}"      # damage_pipeline.py run: road_masks/, clean/
PCI_DIR="${PCI_DIR:-$SHARE/damage detection and pci(circoscrizione 1)/export2/2}"   # LiDAR360 PCI export
REF="${REF:-$PCI_DIR/DamageRegion.shp}"                    # traditional distresses (v6: Distress*.shp)
UNITS="${UNITS:-$PCI_DIR/DamageBlock.shp}"                 # sample units with PCI (v6: SampleUnit*.shp)
RUN="${RUN:-outputs/final_runs/$NAME}"                    # panodamage infer run of the section
PANO="${PANO:-260116_082847707.jpg}"                       # panorama for the road-mask figure
PY="${PY:-python}"
GPU_PY="${GPU_PY:-$PY}"                                    # python with CUDA torch + transformers (road masks)
VEH="${VEH:-$D/vehicle_mask4/vehicle_mask.png}"            # survey vehicle in the panoramas
ROAD_MASKS="${ROAD_MASKS:-outputs/road_masks_best/$NAME}"    # road masks used for the AI damages
CAM_H="${CAM_H:-3.055}"                                    # camera height above the road (m), data/camera_heights.json
EXPORT_ARGS="${EXPORT_ARGS:-}"                             # extra export options, e.g. "--yolo-potholes 3" (off: final results)
OUT="outputs/final/$NAME"

# 0. road masks: Mask2Former (Mapillary Vistas) + the parked-car / curb rules, scored on the expert's
#    carriageway units (scripts/eval_carriageway.py): sidewalks, parking, plazas, the parked side = not road
#    set ROAD_MASKS="$DP_RUN/road_masks" to use the Grounded-SAM masks of damage_pipeline.py instead
if [ ! -d "$ROAD_MASKS" ]; then
    "$GPU_PY" scripts/road_mask_vistas.py --pano-dir "$PANOS" --out-dir "$ROAD_MASKS" --vehicle-mask "$VEH" --save-manholes
fi

# 1. damages of both workflows in the damage_pipeline.py format, every crack type = one crack class;
#    cracks cut to the road point by point, potholes/manholes (damage_pipeline.py) checked on the road mask
"$PY" scripts/export_dp_damages.py --run "$RUN" --road-masks "$ROAD_MASKS" --dp-clean "$DP_RUN/clean" --camera-height "$CAM_H" ${EXPORT_ARGS:-} \
    --reference "$REF" --traj "$TRAJ" --out-dir "$OUT/damages"

# 1b. severity of every AI crack from the AI workflow only (crack opening in the panoramas, alligator class),
#     compared with the expert's afterwards (severity_vs_expert.json); set SEV_CACHE to keep the crack images
"$PY" scripts/crack_severity.py --damages "$OUT/damages/ai/damages_clean.geojson" --detections "$RUN/detections.csv" \
    --pano-dir "$PANOS" --traj "$TRAJ" --lidar-grid "${LIDAR_GRID:-$LAS}" --vehicle-mask "$VEH" --reference "$REF" \
    ${SEV_CACHE:+--cache-dir "$SEV_CACHE"}

# 1c. potholes from the LiDAR depth and YOLO, low / medium / high by depth and diameter. They count only after a person
#     wrote "yes" in $OUT/potholes/review.csv (photos: sheet_*.jpg); then run this script again. LIDAR_POTHOLES=0: off
if [ "${LIDAR_POTHOLES:-1}" != 0 ]; then
    "$PY" scripts/lidar_potholes.py --las "$LAS" --run "$RUN" --road-masks "$ROAD_MASKS" --camera-height "$CAM_H" \
        --damages "$OUT/damages/ai/damages_clean.geojson" --pano-dir "$PANOS" --out-dir "$OUT/potholes" ${POT_GRID:+--grid "$POT_GRID"}
    "$PY" scripts/lidar_potholes.py --apply --damages "$OUT/damages/ai/damages_clean.geojson" --out-dir "$OUT/potholes"
fi

# 2. damage maps (style of damage_pipeline.py damage-map, --paper legend and header)
for w in traditional ai; do
  if [ $w = ai ]; then T="$TITLE - AI workflow (panoramas + YOLO)"; else T="$TITLE - Traditional workflow (LiDAR MMS + expert)"; fi
  "$PY" third_party/damage_pipeline.py damage-map --damages "$OUT/damages/$w/damages_clean.geojson" --cloud "$LAS" \
      --traj "$TRAJ" --out-dir "$OUT/map_$w" --style schematic-light --title "$T" \
      --main-road --main-halfwidth 5 --no-tiles --no-numbers --paper
done

# 3. PCI per sample unit (ASTM D6433), both workflows on the LiDAR360 sample units
"$PY" scripts/pci_section.py --units "$UNITS" --distress "$REF" --ai "$OUT/damages/ai/damages_clean.geojson" \
    --ai-severity measured --out-dir "$OUT/pci"

# 4. figures
"$PY" scripts/section_figures.py --pano "$PANOS/$PANO" --mask "$ROAD_MASKS/${PANO%.*}_road.png" \
    --detections "$RUN/detections.csv" --pano-dir "$PANOS" --damages "$OUT/damages/ai/damages_clean.geojson" \
    --map-trad "$OUT/map_traditional/map_schematic-light_single.png" --map-ai "$OUT/map_ai/map_schematic-light_single.png" \
    --pci-units "$OUT/pci/pci_units.geojson" --out-dir "$OUT/figures"
# 5. validation against the traditional damages
"$PY" scripts/validate_section.py "$OUT" --dist 0.25 0.5 1.0 > /dev/null
# 6. the final damages drawn on every panorama (road mask: not road greyed out)
"$PY" scripts/draw_final_panos.py --damages "$OUT/damages/ai/damages_clean.geojson" --run "$RUN" --pano-dir "$PANOS" \
    --road-masks "$ROAD_MASKS" --camera-height "$CAM_H" --out-dir "$OUT/panoramas"
echo "results in $OUT"
