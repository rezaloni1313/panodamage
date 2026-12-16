#!/usr/bin/env bash
# Usage: [CFG=configs/x.yaml] scripts/run_torino_sections.sh <python> <out_root> [extra infer args...]
# Runs infer + compare-gis on the three Torino sections from the project share.
PY="$1"; OUT="$2"; shift 2
D="${SHARE:-/path/to/ResultR}/damage detection (AI workflow)"   # set SHARE to the folder with the survey data
run() {  # name, image dir, pose csv, reference shp, camera height, road-mask run folder
  "$PY" -m panodamage infer -c "${CFG:-configs/torino_mms.yaml}" "$D/panorama images/$2" -o "$OUT/$1" \
      --poses "$D/panorama images/$2/$3" --only-posed --camera-height "$5" --road-masks "$D/$6/road_masks" --device 0 --vis-width 3072 "${@:7}" 2>&1 | grep -E "summary|\"images\"|Error|Traceback" 
  "$PY" -m panodamage compare-gis --run "$OUT/$1" --reference "$D/$4" --poses "$D/panorama images/$2/$3" --crs EPSG:25832 > /dev/null 2>&1
  echo "== $1"; "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(json.dumps({k:r[k] for k in ('raw_detections','merged_detections','per_type')}, indent=1))" "$OUT/$1/comparison/report.json"
}
EXTRA=("$@")
run section1      "section 1"     Export1_2_1.csv  "reference/DamageRegion.shp"            3.06 "run_section1(circoscricione 1)" "${EXTRA[@]}"
run section2      "section 2"     Export1_2_2.csv  "reference section 2/DamageRegion.shp"  3.06 "run_section2(circoscrizione 1)" "${EXTRA[@]}"
run section6_10_1 "section6_10_1" Export6_10_1.csv "reference section 10/Distress10_1.shp" 2.72 "run_section6_10_1" "${EXTRA[@]}"
