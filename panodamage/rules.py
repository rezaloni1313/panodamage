"""Pothole / manhole rules, adapted from the project's earlier damage_pipeline.py (merge step).

They work on the per-panorama detections of an ``infer`` run (boxes in panorama pixels):

* pothole on a manhole: a pothole whose centre is within ``manhole_deg`` (great-circle) of a
  manhole box, or overlaps it with IoU >= ``manhole_iou``, is the manhole cover -> relabelled.
* pothole inside a crack: a pothole box lying >= ``in_crack_ioa`` inside a crack box is part of
  that crack (dark spalling of the crack) -> dropped.
* static position (potholes and manholes only): boxes that come back at the same place in the
  panorama (2 degree cells, 3x3 neighbourhood) in many panoramas are fixed to the vehicle or the
  camera (bonnet, mount, mask edge) -> dropped. Cracks are left alone: real wheel-path cracks
  also stay at the same place relative to the vehicle.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np


def _centre_deg(box, W, H):
    return (((box[0] + box[2]) / 2) % W) / W * 360.0 - 180.0, 90.0 - (box[1] + box[3]) / 2 / H * 180.0


def _great_circle_deg(a, b):
    lo1, la1, lo2, la2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    c = np.sin(la1) * np.sin(la2) + np.cos(la1) * np.cos(la2) * np.cos(lo1 - lo2)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _unwrap(box, ref, W):
    """Shift ``box`` by +-W so that it lies next to ``ref`` across the panorama seam."""
    x1, y1, x2, y2 = box
    cx, rx = (x1 + x2) / 2, (ref[0] + ref[2]) / 2
    k = np.round((rx - cx) / W)
    return [x1 + k * W, y1, x2 + k * W, y2]


def _iou_ioa(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; aa = (a[2] - a[0]) * (a[3] - a[1]); ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9), inter / max(aa, 1e-9)


def apply_rules(frames: List[Dict], manhole_deg: float = 3.0, manhole_iou: float = 0.20,
                in_crack_ioa: float = 0.80, static_cell_deg: float = 2.0, static_share: float = 0.15,
                static_min: int = 3, static_types=("pothole", "manhole")) -> Tuple[List[Dict], Dict[str, int]]:
    """``frames``: [{"image", "width", "height", "detections": [...]}] as written by ``infer``.
    Returns new frames (detections relabelled / dropped, each with ``rule`` when changed) and counters."""
    stats = Counter()
    out = []
    for fr in frames:
        W, H = fr["width"], fr["height"]
        dets = [dict(d) for d in fr["detections"]]
        manholes = [d for d in dets if d["damage_type"] == "manhole"]
        cracks = [d for d in dets if d["damage_type"] == "crack"]
        keep = []
        for d in dets:
            if d["damage_type"] == "pothole":
                c = _centre_deg(d["box"], W, H)
                hit = next((m for m in manholes if _great_circle_deg(c, _centre_deg(m["box"], W, H)) <= manhole_deg
                            or _iou_ioa(d["box"], _unwrap(m["box"], d["box"], W))[0] >= manhole_iou), None)
                if hit is not None:
                    d.update(damage_type="manhole", class_name="manhole", rule="pothole_on_manhole")
                    stats["pothole_on_manhole"] += 1
                elif any(_iou_ioa(d["box"], _unwrap(k["box"], d["box"], W))[1] >= in_crack_ioa for k in cracks):
                    stats["pothole_in_crack"] += 1
                    continue
            keep.append(d)
        out.append(dict(fr, detections=keep))
    # static position, across panoramas
    n = len(out)
    need = max(static_min, int(np.ceil(static_share * n)))
    cells = defaultdict(set)
    key = lambda d, W, H: tuple(int(np.floor(v / static_cell_deg)) for v in _centre_deg(d["box"], W, H))  # noqa: E731
    for i, fr in enumerate(out):
        for d in fr["detections"]:
            if d["damage_type"] in static_types:
                cells[(d["damage_type"],) + key(d, fr["width"], fr["height"])].add(i)
    ncol = int(round(360 / static_cell_deg))
    for fr in out:
        kept = []
        for d in fr["detections"]:
            if d["damage_type"] in static_types:
                t, cx, cy = (d["damage_type"],) + key(d, fr["width"], fr["height"])
                panos = set().union(*[cells.get((t, (cx + a + ncol // 2) % ncol - ncol // 2, cy + b), set())
                                      for a in (-1, 0, 1) for b in (-1, 0, 1)])
                if len(panos) >= need:
                    stats["static_" + t] += 1
                    continue
            kept.append(d)
        fr["detections"] = kept
    stats["static_min_panos"] = need
    return out, dict(stats)
