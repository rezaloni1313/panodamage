"""Comparison of geo-referenced detections with a GIS reference layer.

The reference is a polygon shapefile of surveyed damage (e.g. from a LiDAR /
mobile-mapping workstation) in the same projected CRS as the camera poses.

Matching works on *physical defects*, not frames: detections of the same
defect from consecutive panoramas are merged first, then

* a reference polygon counts as **found** if a merged detection of a
  compatible type lies within ``match_buffer_m`` of it (recall);
* a merged detection counts as **correct** if it lies within
  ``match_buffer_m`` of a compatible reference polygon (precision).

Only the surveyed corridor is scored: references and detections farther
than ``max_range_m`` from the processed camera positions are ignored.
"""
from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geo import merge_world_detections

# --------------------------------------------------------------------------
# Minimal shapefile reader (polygons + attributes); no GDAL / pyshp needed.
# --------------------------------------------------------------------------


def read_dbf(path: str | Path) -> List[Dict[str, str]]:
    b = Path(path).read_bytes()
    n = struct.unpack("<I", b[4:8])[0]
    header_len, rec_len = struct.unpack("<HH", b[8:12])
    fields, i = [], 32
    while b[i] != 0x0D:
        name = b[i : i + 11].split(b"\0")[0].decode("latin1")
        fields.append((name, chr(b[i + 11]), b[i + 16]))
        i += 32
    rows = []
    for r in range(n):
        rec = b[header_len + r * rec_len : header_len + (r + 1) * rec_len]
        if not rec or rec[0:1] == b"*":  # deleted record
            continue
        o, row = 1, {}
        for name, typ, length in fields:
            row[name] = rec[o : o + length].decode("latin1").strip()
            o += length
        rows.append(row)
    return rows


def read_shp_polygons(path: str | Path, with_z: bool = False) -> list:
    """Each record -> list of rings (N, 2); with ``with_z`` -> (rings, z-per-ring or None).

    Supports Polygon, PolygonZ, PolygonM."""
    b = Path(path).read_bytes()
    pos, out = 100, []
    while pos + 8 <= len(b):
        _, content_len = struct.unpack(">ii", b[pos : pos + 8])
        content = b[pos + 8 : pos + 8 + content_len * 2]
        pos += 8 + content_len * 2
        shape_type = struct.unpack("<i", content[:4])[0]
        if shape_type == 0:
            out.append(([], None) if with_z else [])
            continue
        if shape_type not in (5, 15, 25):
            raise ValueError(f"{path}: shape type {shape_type} is not a polygon")
        n_parts, n_points = struct.unpack("<ii", content[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", content[44 : 44 + 4 * n_parts])) + [n_points]
        pts_off = 44 + 4 * n_parts
        pts = np.frombuffer(content, "<f8", 2 * n_points, pts_off).reshape(-1, 2)
        z = None
        if shape_type == 15:  # PolygonZ: z range (2 doubles) then one z per point
            z_off = pts_off + 16 * n_points + 16
            z = np.frombuffer(content, "<f8", n_points, z_off)
        rings = [pts[parts[k] : parts[k + 1]].copy() for k in range(n_parts)]
        if with_z:
            out.append((rings, None if z is None else [z[parts[k] : parts[k + 1]].copy() for k in range(n_parts)]))
        else:
            out.append(rings)
    return out


def load_reference(shp: str | Path, type_field: Optional[str] = None) -> List[Dict]:
    shp = Path(shp)
    polys = read_shp_polygons(shp, with_z=True)
    attrs = read_dbf(shp.with_suffix(".dbf"))
    if len(polys) != len(attrs):
        raise ValueError(f"{shp}: {len(polys)} shapes but {len(attrs)} attribute rows")
    if type_field is None:
        cands = [k for k in (attrs[0] if attrs else {}) if any(w in k.lower() for w in ("damage", "distress", "type"))]
        cands = [k for k in cands if k.lower() != "type"] or cands
        type_field = cands[0] if cands else None
    refs = []
    for (rings, zs), a in zip(polys, attrs):
        if not rings:
            continue
        refs.append({"rings": rings, "z": zs, "label": a.get(type_field, "") if type_field else "", "attrs": a})
    return refs


def reference_damage_type(label: str) -> Optional[str]:
    """Map free-text reference labels onto crack / pothole / manhole (None = not scored)."""
    lab = label.lower()
    if "crack" in lab or "fessur" in lab:
        return "crack"
    if "pothole" in lab or "buca" in lab:
        return "pothole"
    if "manhole" in lab or "tombino" in lab or "chiusino" in lab:
        return "manhole"
    return None  # repair, patching, …


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def _point_in_ring(pts: np.ndarray, ring: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0:1], pts[:, 1:2]
    x1, y1 = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    cond = (y1 > y) != (y2 > y)
    xin = x1 + (y - y1) * (x2 - x1) / np.where(y2 - y1 == 0, 1e-12, y2 - y1)
    return (cond & (x < xin)).sum(1) % 2 == 1


def _dist_points_to_ring(pts: np.ndarray, ring: np.ndarray) -> np.ndarray:
    a = ring
    b = np.roll(ring, -1, axis=0)
    ab = b - a
    ap = pts[:, None, :] - a[None]
    t = np.clip((ap * ab).sum(-1) / np.maximum((ab**2).sum(-1), 1e-12), 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=-1).min(1)
    return np.where(_point_in_ring(pts, ring), 0.0, d)


def polygon_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Distance between two simple polygons (0 if they overlap). p may be a single point."""
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    q = np.asarray(q, dtype=np.float64).reshape(-1, 2)
    d = _dist_points_to_ring(p, q).min()
    if len(p) >= 3:
        d = min(d, _dist_points_to_ring(q, p).min())
    return float(d)


# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------


def load_detections(geojson_points: str | Path) -> List[Dict]:
    """Read points (and footprints if present) written by ``panodamage infer``."""
    path = Path(geojson_points)
    pts = json.loads(path.read_text(encoding="utf-8"))["features"]
    fp_path = path.with_name(path.stem + "_footprints.geojson")
    footprints = {}
    if fp_path.exists():
        for f in json.loads(fp_path.read_text(encoding="utf-8"))["features"]:
            key = (f["properties"]["image"], f["properties"]["box"], f["properties"]["class_name"])
            footprints[key] = np.array(f["geometry"]["coordinates"][0][:-1])
    dets = []
    for f in pts:
        p = f["properties"]
        dets.append({
            "x": f["geometry"]["coordinates"][0], "y": f["geometry"]["coordinates"][1],
            "score": p["score"], "damage_type": p["damage_type"], "class_name": p["class_name"],
            "image": p["image"], "distance_m": p.get("m_distance_m"), "severity": p.get("severity"),
            "footprint": footprints.get((p["image"], p["box"], p["class_name"])),
        })
    return dets


def compare_with_reference(
    detections: List[Dict],
    references: List[Dict],
    camera_xy: np.ndarray,
    merge_radius_m: float = 0.5,
    match_buffer_m: float = 0.5,
    max_range_m: float = 10.0,
    min_score: float = 0.0,
    types: Sequence[str] = ("crack", "pothole", "manhole"),
    match_on: str = "point",
) -> Tuple[Dict, List[Dict], List[Dict]]:
    """Returns (report, merged detections with ``matched``, references with ``found``)."""
    camera_xy = np.asarray(camera_xy, dtype=np.float64).reshape(-1, 2)

    def near_track(xy) -> bool:
        return bool(len(camera_xy)) and float(np.hypot(*(camera_xy - xy).T).min()) <= max_range_m

    dets = [d for d in detections if d["score"] >= min_score and (d.get("distance_m") is None or d["distance_m"] <= max_range_m)]
    merged = merge_world_detections(dets, merge_radius_m)
    def densify(lines, step=0.1):
        pts = []
        for ln in lines:
            for a, b in zip(ln[:-1], ln[1:]):
                n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
                pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
            pts.append(ln[-1:])
        return np.concatenate(pts) if pts else np.zeros((0, 2))

    for m in merged:
        # "line": crack centre lines; matched if >= half of the line lies within the
        # buffer of a same-type reference (falls back to the point without lines).
        if match_on == "line" and m.get("lines"):
            m["geometry"] = densify(m["lines"])
            m["line_points"] = True
            continue
        # "point": the merged centre must lie on/near a reference (strict, default).
        # "footprint": any overlap of the detection's ground footprint counts (lenient;
        # large crack boxes then match by chance on densely cracked roads).
        use_fp = match_on == "footprint" and m.get("footprint") is not None
        m["geometry"] = m["footprint"] if use_fp else np.array([[m["x"], m["y"]]])

    refs = []
    for r in references:
        t = reference_damage_type(r["label"])
        ring = r["rings"][0]
        if t is None or not near_track(ring.mean(0)):
            continue
        refs.append({**r, "damage_type": t, "found": False})

    for m in merged:
        m["matched"] = False
        same = [r for r in refs if r["damage_type"] == m["damage_type"]]
        if m.get("line_points"):
            pts = m["geometry"]
            near = np.zeros(len(pts), bool)
            for r in same:
                hit = _dist_points_to_ring(pts, r["rings"][0]) <= match_buffer_m
                if hit.any():
                    r["_hit"] = True
                near |= hit
            m["line_fraction_on_reference"] = float(near.mean()) if len(pts) else 0.0
            m["matched"] = m["line_fraction_on_reference"] >= 0.5
            for r in same:
                if r.pop("_hit", False) and m["matched"]:
                    r["found"] = True
            continue
        for r in same:
            if polygon_distance(m["geometry"], r["rings"][0]) <= match_buffer_m:
                m["matched"] = True
                r["found"] = True

    report: Dict = {"params": {"merge_radius_m": merge_radius_m, "match_buffer_m": match_buffer_m, "match_on": match_on,
                               "max_range_m": max_range_m, "min_score": min_score},
                    "raw_detections": len(dets), "merged_detections": len(merged), "per_type": {}}
    for t in types:
        md = [m for m in merged if m["damage_type"] == t]
        rf = [r for r in refs if r["damage_type"] == t]
        tp_d = sum(m["matched"] for m in md)
        found = sum(r["found"] for r in rf)
        prec = tp_d / len(md) if md else None
        rec = found / len(rf) if rf else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if (prec is not None and rec is not None) else None)
        report["per_type"][t] = {
            "reference": len(rf), "found": found, "recall": None if rec is None else round(rec, 3),
            "detections": len(md), "correct": tp_d, "precision": None if prec is None else round(prec, 3),
            "F1": None if f1 is None else round(f1, 3),
        }
    report["reference_labels_in_corridor"] = dict(Counter(r["label"] for r in refs))
    return report, merged, refs


def write_comparison_layers(out_dir: str | Path, merged: List[Dict], refs: List[Dict], crs: Optional[str]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def fc(features):
        d = {"type": "FeatureCollection", "features": features}
        if crs:
            d["crs"] = {"type": "name", "properties": {"name": "urn:ogc:def:crs:" + crs.replace(":", "::")}}
        return d

    det_f = []
    for m in merged:
        g = np.asarray(m["geometry"])
        geom = ({"type": "Polygon", "coordinates": [g.tolist() + [g[0].tolist()]]} if len(g) >= 3
                else {"type": "Point", "coordinates": [m["x"], m["y"]]})
        det_f.append({"type": "Feature", "geometry": geom, "properties": {
            "class_name": m["class_name"], "damage_type": m["damage_type"], "score": m["score"],
            "severity": m.get("severity"), "n_frames": m["n_frames"], "matched": m["matched"],
            "images": ",".join(m["images"])}})
    ref_f = [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [r["rings"][0].tolist()]},
              "properties": {"label": r["label"], "damage_type": r["damage_type"], "found": r["found"]}} for r in refs]
    (out_dir / "merged_detections.geojson").write_text(json.dumps(fc(det_f), default=float), encoding="utf-8")
    (out_dir / "reference_scored.geojson").write_text(json.dumps(fc(ref_f), default=float), encoding="utf-8")


def road_fraction_pano_box(road: np.ndarray, box: Sequence[float], width: int, height: int, n: int = 7) -> float:
    """Share of a panorama box (x may exceed the width at the seam) that lies on road (bool mask, any size)."""
    xs, ys = np.meshgrid(np.linspace(box[0], box[2], n), np.linspace(box[1], box[3], n))
    mh, mw = road.shape
    mu = np.clip(((xs.ravel() % width) / width * mw).astype(int), 0, mw - 1)
    mv = np.clip((ys.ravel() / height * mh).astype(int), 0, mh - 1)
    return float(road[mv, mu].mean())


def load_run_detections(
    run_dir: str | Path,
    road_mask_dir: Optional[str | Path] = None,
    road_pattern: str = "{stem}_road.png",
    road_min_fraction: float = 0.5,
    images: Optional[set] = None,
    rules: bool = False,
) -> Tuple[List[Dict], Dict[str, int]]:
    """World detections from the per-image JSON files of an ``infer`` run, optionally
    re-filtered with per-panorama road masks (255 road / 0 not / 128 unseen).
    Returns (detections in ``load_detections`` format, counters)."""
    import cv2

    stats = Counter()
    out: List[Dict] = []
    files = [f for f in sorted(Path(run_dir, "json").glob("*.json")) if images is None or f.stem in images]
    frames = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if rules:  # pothole/manhole rules of the earlier damage_pipeline.py
        from .rules import apply_rules
        frames, rs = apply_rules(frames)
        stats.update({"rule_" + k: v for k, v in rs.items()})
    for f, r in zip(files, frames):
        road = None
        if road_mask_dir is not None:
            mf = Path(road_mask_dir) / road_pattern.format(stem=f.stem)
            if mf.exists():
                road = cv2.imdecode(np.fromfile(str(mf), np.uint8), cv2.IMREAD_GRAYSCALE) > 191
            else:
                stats["no_road_mask"] += 1
        W, H = r.get("width"), r.get("height")
        for d in r["detections"]:
            g = d.get("geo") or {}
            if "x" not in g:
                continue
            stats["detections"] += 1
            if road is not None:
                frac = road_fraction_pano_box(road, d["box"], W, H)
                if frac < road_min_fraction:
                    stats["off_road"] += 1
                    continue
            fp = g.get("footprint")
            out.append({"x": g["x"], "y": g["y"], "score": d["score"], "damage_type": d["damage_type"],
                        "class_name": d["class_name"], "severity": d.get("severity"),
                        "distance_m": (d.get("metrics") or {}).get("distance_m"),
                        "footprint": None if fp is None else np.asarray(fp, float)[:, :2],
                        "lines": [np.asarray(ln, float)[:, :2] for ln in g.get("lines", []) if len(ln) >= 2],
                        "image": f.stem, "box": d["box"]})
    return out, dict(stats)


def _det_points(d: Dict, step: float = 0.25) -> np.ndarray:
    """Points standing for a detection on the map: its crack line(s) densified, else its centre."""
    pts = []
    for ln in d.get("lines") or []:
        ln = np.asarray(ln, float)
        for a, b in zip(ln[:-1], ln[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[:, None])
    return np.vstack(pts) if pts else np.array([[d["x"], d["y"]]], float)


def require_repeat(dets: List[Dict], min_panos: int = 2, radius_m: float = 1.0,
                   max_frame_gap: int = 3, same_type: bool = True) -> Tuple[List[Dict], Dict[str, int]]:
    """Keep a detection only if the same damage is also detected in neighbouring panoramas.

    Consecutive panoramas overlap (2-4 m apart, damage visible up to ~10 m), so a
    real damage on the road is seen in several frames; one seen in a single frame
    is more likely a glare, a shadow or a texture artefact. Two detections are the
    same damage when they are of the same type, come from different panoramas at
    most ``max_frame_gap`` frames apart (file order), and lie within ``radius_m``
    of each other on the map (crack lines: closest points). Each kept detection
    gets ``n_panos`` (including its own panorama).
    """
    order = {s: i for i, s in enumerate(sorted({d["image"] for d in dets}))}
    pts = [_det_points(d) for d in dets]
    centres = np.array([[d["x"], d["y"]] for d in dets]) if dets else np.zeros((0, 2))
    reach = np.array([np.hypot(*(p - c).T).max() for p, c in zip(pts, centres)]) if dets else np.zeros(0)
    kept, stats = [], Counter()
    for i, d in enumerate(dets):
        seen = {d["image"]}
        near = np.nonzero(np.hypot(*(centres - centres[i]).T) <= reach + reach[i] + radius_m)[0]
        for j in near:
            e = dets[j]
            if e["image"] in seen or abs(order[e["image"]] - order[d["image"]]) > max_frame_gap:
                continue
            if same_type and e["damage_type"] != d["damage_type"]:
                continue
            dd = np.hypot(*(pts[i][:, None, :] - pts[j][None, :, :]).transpose(2, 0, 1)).min()
            if dd <= radius_m:
                seen.add(e["image"])
        stats[f"n_panos_{min(len(seen), 5)}"] += 1
        if len(seen) >= min_panos:
            kept.append(dict(d, n_panos=len(seen)))
        else:
            stats["dropped_" + d["damage_type"]] += 1
    return kept, dict(stats)
