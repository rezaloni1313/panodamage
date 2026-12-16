"""Write the AI and the traditional (reference) damages of one section as ``damages_clean.geojson``
files of the project's damage_pipeline.py, so that its own ``damage-map`` command draws both
workflows in exactly the same style.

AI layer
  * cracks (linear, alligator): this package's run (crack lines, alligator areas), road-mask
    filtered, then "each damage once" exactly as damage_pipeline.py's ``clean`` step 6 in
    greedy mode: same group, footprints merge when intersection >= 0.30 x the smaller area,
    highest score first; plus its distance limits dmin 3 m / dmax 12 m. A crack line counts as a
    1 m wide band (0.5 m each side) when joining, about the width of the box footprints there.
  * potholes and manholes: taken unchanged from damage_pipeline.py's own clean output
    (its model and its rules: D40 >= 0.60, pothole on manhole, pothole in crack, static filter).

Crack types: by default every crack type (longitudinal, transverse, alligator / "Crack") is ONE
crack class, written in damage_pipeline.py's ``linear`` group (red dot) in both layers: PCI rates
cracks by severity and extent, not by type, and the expert maps of LiDAR360 v8 store one "Crack"
class. ``--crack-types`` keeps alligator apart.

Traditional layer
  * the reference shapefile (LiDAR MMS + expert), one feature per polygon, groups mapped as
    Crack / Longitudinal / Transverse -> linear, Alligator -> alligator, Pothole -> pothole.
    Length = long side of the minimum rotated rectangle (the diagonal if long < 2 x short), as
    damage_pipeline.py's ``_cln_size_of``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panodamage.gis import load_reference, load_run_detections  # noqa: E402

CRS = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25832"}}


def size_of(ring: np.ndarray):
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(ring, np.float32)[:, :2])
    lo, hi = sorted((w, h))
    return float(hi if hi >= 2 * lo else np.hypot(w, h))


def ref_group(label: str, crack_types: bool = False):
    lab = label.lower()
    if "alligator" in lab:
        return "alligator" if crack_types else "linear"
    if "crack" in lab or "fessur" in lab:
        return "linear"
    if "pothole" in lab or "buca" in lab:
        return "pothole"
    if "manhole" in lab or "tombino" in lab or "chiusino" in lab:
        return "manhole"
    return None


def feature(num, group, poly: Polygon, length, area, score, n_panos, **extra):
    ring = [list(map(float, p)) for p in np.asarray(poly.exterior.coords)]
    props = {"num": num, "group": group, "length_m": round(float(length), 2), "area_m2": round(float(area), 3),
             "score": round(float(score), 4), "n_panos": n_panos}
    props.update(extra)
    return {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def ai_cracks(run, road_masks, dmin=3.0, dmax=12.0, overlap=0.30, line_buffer=0.5, crack_types=False):
    dets, _ = load_run_detections(run, road_masks)
    items = []
    for d in dets:
        if d["damage_type"] != "crack" or d["distance_m"] is None or not (dmin <= d["distance_m"] <= dmax):
            continue
        alligator = "alligator" in d["class_name"]
        group = "alligator" if alligator and crack_types else "linear"
        if not alligator and d["lines"]:
            lines = [LineString(ln) for ln in d["lines"] if len(ln) >= 2]
            geom = lines[0].buffer(line_buffer, cap_style=2)
            for ln in lines[1:]:
                geom = geom.union(ln.buffer(line_buffer, cap_style=2))
            length = sum(ln.length for ln in lines)
        elif d["footprint"] is not None and len(d["footprint"]) >= 3:
            geom = Polygon(d["footprint"]).buffer(0)
            length = size_of(d["footprint"])
        else:
            continue
        if geom.is_empty:
            continue
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        items.append(dict(group=group, geom=geom, length=length, score=d["score"], pano=d["image"]))
    # damage_pipeline.py clean step 6, greedy: seed = best remaining score, join same-group overlaps
    tree = STRtree([it["geom"] for it in items])
    used = np.zeros(len(items), bool)
    out = []
    for i in sorted(range(len(items)), key=lambda k: -items[k]["score"]):
        if used[i]:
            continue
        it = items[i]
        members = [i]
        for j in tree.query(it["geom"]):
            j = int(j)
            if used[j] or j == i or items[j]["group"] != it["group"]:
                continue
            inter = it["geom"].intersection(items[j]["geom"]).area
            if inter >= overlap * min(it["geom"].area, items[j]["geom"].area):
                members.append(j)
        used[members] = True
        out.append(dict(it, n_panos=len({items[m]["pano"] for m in members})))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="this package's infer run folder of the section")
    ap.add_argument("--road-masks", required=True)
    ap.add_argument("--dp-clean", required=True, help="damage_pipeline.py clean folder of the section (potholes, manholes)")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--traj", default=None, help="trajectory csv: reference features farther than --max-dist from it are left out")
    ap.add_argument("--max-dist", type=float, default=15.0)
    ap.add_argument("--crack-types", action="store_true",
                    help="keep alligator apart; default: every crack type is one 'crack' class (drawn in the linear group), as for PCI")
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "ai").mkdir(parents=True, exist_ok=True); (out / "traditional").mkdir(parents=True, exist_ok=True)

    feats = []
    for k, c in enumerate(sorted(ai_cracks(a.run, a.road_masks, crack_types=a.crack_types), key=lambda c: -c["score"]), 1):
        feats.append(feature(k, c["group"], c["geom"], c["length"], c["geom"].area, c["score"], c["n_panos"]))
    dp = json.loads(Path(a.dp_clean, "damages_clean.geojson").read_text(encoding="utf-8-sig"))
    n_dp = 0
    for f in dp["features"]:
        if (f.get("properties") or {}).get("group") in ("pothole", "manhole"):
            f = json.loads(json.dumps(f)); f["properties"]["num"] = len(feats) + 1; f["properties"]["source"] = "damage_pipeline.py"
            feats.append(f); n_dp += 1
    (out / "ai" / "damages_clean.geojson").write_text(json.dumps({"type": "FeatureCollection", "crs": CRS, "features": feats}), encoding="utf-8")

    cams = None
    if a.traj:
        from panodamage.geo import PoseTable
        cams = np.array([[r["x"], r["y"]] for r in PoseTable(a.traj).rows.values()])
    rf, skipped = [], 0
    for r in load_reference(a.reference):
        g = ref_group(r["label"], a.crack_types)
        ring = np.asarray(r["rings"][0], float)[:, :2]
        if g is None or len(ring) < 3:
            skipped += 1
            continue
        if cams is not None and np.hypot(*(cams[:, None, :] - ring[None]).transpose(2, 0, 1)).min() > a.max_dist:
            skipped += 1
            continue
        poly = Polygon(ring).buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)
        sev = str(r["attrs"].get("Severity") or "").strip().lower()
        rf.append(feature(len(rf) + 1, g, poly, size_of(ring), poly.area, 1.0, "", label=r["label"],
                          severity=sev if sev in ("low", "medium", "high") else None))
    (out / "traditional" / "damages_clean.geojson").write_text(json.dumps({"type": "FeatureCollection", "crs": CRS, "features": rf}), encoding="utf-8")

    from collections import Counter
    summ = {"ai": dict(Counter(f["properties"]["group"] for f in feats)), "ai_from_damage_pipeline": n_dp,
            "traditional": dict(Counter(f["properties"]["group"] for f in rf)), "reference_skipped": skipped}
    (out / "export_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
