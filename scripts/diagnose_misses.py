"""Why are reference damages missed? Recall broken down by distance, size, class; near-misses.

Usage: python scripts/diagnose_misses.py <run_dir> <pose_csv> <reference_shp> [--road-masks DIR] [--out f.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panodamage.geo import PoseTable  # noqa: E402
from panodamage.gis import compare_with_reference, load_reference, load_run_detections, polygon_distance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("poses"); ap.add_argument("reference")
    ap.add_argument("--road-masks"); ap.add_argument("--out"); ap.add_argument("--buffer", type=float, default=0.5)
    a = ap.parse_args()
    dets, st = load_run_detections(a.run, a.road_masks)
    done = {Path(p).stem for p in Path(a.run, "json").glob("*.json")}
    pt = PoseTable(a.poses)
    cams = np.array([[r["x"], r["y"]] for k, r in pt.rows.items() if Path(k).stem in done])
    refs = load_reference(a.reference)
    rep, merged, rs = compare_with_reference(dets, refs, cams, match_buffer_m=a.buffer, match_on="point")
    crack_det = np.array([[m["x"], m["y"]] for m in merged if m["damage_type"] == "crack"]).reshape(-1, 2)
    any_det = np.array([[d["x"], d["y"]] for d in dets]).reshape(-1, 2)  # unmerged, all classes, all scores
    rows = []
    for r in rs:
        ring = r["rings"][0]
        c = ring.mean(0)
        ev = np.linalg.eigvalsh(np.cov((ring - c).T)) if len(ring) > 2 else np.array([0, 0])
        length = 4 * np.sqrt(max(ev[-1], 0))  # ~ extent along the major axis
        x = ring[:, 0]; y = ring[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        lateral = float(np.hypot(*(cams - c).T).min())
        near_same = min((polygon_distance(np.array([p]), ring) for p in crack_det), default=99) if r["damage_type"] == "crack" else None
        near_any = min((polygon_distance(np.array([p]), ring) for p in any_det), default=99)
        rows.append({"label": r["label"], "type": r["damage_type"], "found": r["found"], "lateral_m": lateral,
                     "length_m": float(length), "area_m2": float(area), "nearest_merged_same_m": near_same,
                     "nearest_any_raw_m": float(near_any)})

    def table(key, bins, title):
        print(f"\n  recall by {title}")
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = [r for r in rows if r["type"] == "crack" and lo <= r[key] < hi]
            if sel:
                print(f"    {lo:>5}-{hi:<5} n={len(sel):3d} recall={np.mean([r['found'] for r in sel]):.2f}")

    print(f"{Path(a.run).name}: road filter {st}; crack {rep['per_type']['crack']}")
    table("lateral_m", [0, 2, 3, 4, 6, 10.01], "distance from track (m)")
    table("length_m", [0, 0.5, 1, 2, 4, 1000], "reference length (m)")
    labs = defaultdict(list)
    for r in rows:
        labs[r["label"]].append(r["found"])
    print("  recall by reference label:", {k: f"{np.mean(v):.2f} (n={len(v)})" for k, v in labs.items()})
    miss = [r for r in rows if r["type"] == "crack" and not r["found"]]
    if miss:
        ns = np.array([r["nearest_merged_same_m"] for r in miss]); na = np.array([r["nearest_any_raw_m"] for r in miss])
        print(f"  missed cracks: {len(miss)}; merged crack detection within 0.5-1.0 m: {int(((ns > 0.5) & (ns <= 1.0)).sum())}, "
              f"1-2 m: {int(((ns > 1) & (ns <= 2)).sum())}; any raw detection (any class/frame) within 0.5 m: {int((na <= 0.5).sum())}; "
              f"nothing within 2 m: {int((na > 2).sum())}")
    if a.out:
        Path(a.out).write_text(json.dumps({"report": rep, "road_filter": st, "references": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
