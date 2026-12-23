"""Validate the AI damages of one section against the traditional (LiDAR MMS + expert) damages.

Both inputs are the cleaned GeoJSON files written by export_dp_damages.py (EPSG:25832).
A damage counts as matched when it lies within ``d`` metres of a damage of the same group
in the other layer (polygon to polygon distance).

* precision  = AI damages near a reference damage / AI damages
* recall     = reference damages near an AI damage / reference damages
* F1         = harmonic mean of the two
* AP         = map-level average precision: the AI damages ranked by detector score,
               area under the precision-recall curve (all-point interpolation, as in VOC/COCO)
* mAP        = mean AP over the groups that have reference damages
* chance     = the same scores after moving the AI damages 12 m and 25 m along the road
               (both ways); a score is only meaningful above its chance value

Usage:
    python scripts/validate_section.py outputs/final/section2 [--dist 0.5 1.0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import shape
from shapely.strtree import STRtree

GROUPS = {"linear": "Cracks", "pothole": "Potholes", "manhole": "Manholes"}


def load(path: Path):
    feats = json.loads(path.read_text(encoding="utf-8"))["features"]
    out = []
    for f in feats:
        p = f["properties"]
        out.append((p["group"], shape(f["geometry"]), float(p.get("score") or 1.0), p.get("n_panos")))
    return out


def near(a, b, d):
    """For every geometry in a: is any geometry of b within d metres."""
    if not a:
        return np.zeros(0, bool)
    if not b:
        return np.zeros(len(a), bool)
    tree = STRtree(b)
    return np.array([len(tree.query(g, predicate="dwithin", distance=d)) > 0 for g in a])


def average_precision(det, scores, ref, d):
    if not ref:
        return None
    if not det:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    det = [det[i] for i in order]
    tp = near(det, ref, d)
    tree = STRtree(det)
    # rank at which every reference is first reached
    first = np.full(len(ref), np.inf)
    for j, g in enumerate(ref):
        hit = tree.query(g, predicate="dwithin", distance=d)
        if len(hit):
            first[j] = hit.min()
    k = np.arange(1, len(det) + 1)
    prec = np.cumsum(tp) / k
    rec = np.array([(first <= i).sum() for i in range(len(det))]) / len(ref)
    # all-point interpolation
    mrec = np.concatenate([[0], rec, [rec[-1]]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def scores(det, sc, ref, d):
    p_hit, r_hit = near(det, ref, d), near(ref, det, d)
    P = float(p_hit.mean()) if len(det) else None
    R = float(r_hit.mean()) if len(ref) else None
    F = 2 * P * R / (P + R) if P and R else (0.0 if P is not None and R is not None else None)
    return {"reference": len(ref), "ai": len(det), "ref_found": int(r_hit.sum()), "ai_correct": int(p_hit.sum()),
            "precision": P, "recall": R, "F1": F, "AP": average_precision(det, sc, ref, d)}


def road_axis(geoms):
    c = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    c = c - c.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return vt[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("section_dir", type=Path)
    ap.add_argument("--dist", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    ai = load(a.section_dir / "damages/ai/damages_clean.geojson")
    ref = load(a.section_dir / "damages/traditional/damages_clean.geojson")
    axis = road_axis([g for _, g, _, _ in ai + ref])
    shifts = [s * axis for s in (-25, -12, 12, 25)]

    result = {"distances_m": a.dist, "groups": {}, "multi_view_consistency": {}}
    for grp in GROUPS:
        det = [g for k, g, _, _ in ai if k == grp]
        sc = [s for k, _, s, _ in ai if k == grp]
        rg = [g for k, g, _, _ in ref if k == grp]
        result["groups"][grp] = {}
        for d in a.dist:
            real = scores(det, sc, rg, d)
            chance = [scores([affinity.translate(g, *v) for g in det], sc, rg, d) for v in shifts]
            for key in ("precision", "recall", "F1", "AP"):
                vals = [c[key] for c in chance if c[key] is not None]
                real[key + "_chance"] = float(np.mean(vals)) if vals else None
            result["groups"][grp][str(d)] = real
    for d in a.dist:
        aps = [result["groups"][g][str(d)]["AP"] for g in GROUPS if result["groups"][g][str(d)]["AP"] is not None]
        result.setdefault("mAP", {})[str(d)] = float(np.mean(aps)) if aps else None

    n = np.array([int(x) for _, _, _, x in ai if str(x).isdigit()])
    result["multi_view_consistency"] = {"ai_damages": len(n), "seen_in_2plus_panoramas": float((n >= 2).mean()),
                               "seen_in_3plus_panoramas": float((n >= 3).mean()), "median_panoramas": float(np.median(n))}
    out = a.out or a.section_dir / "validation.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
