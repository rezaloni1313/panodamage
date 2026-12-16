"""Grid-cell comparison of AI runs with the reference map, with chance baselines.

Usage:
  python scripts/grid_score.py --poses P.csv --reference R.shp --road-masks DIR --camera-height 3.06 \
      --run NAME=outputs/run/section1 [--run NAME2=...] [--cells 0.5 1.0] [--out f.json]

Chance: the same detections moved 12/25 m along the road (both ways) and
mirrored across the track, then scored again; skill = score - chance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panodamage.geo import PoseTable  # noqa: E402
from panodamage.gis import load_reference, load_run_detections, reference_damage_type, require_repeat  # noqa: E402
from panodamage.gridscore import Grid, cell_scores, road_domain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", required=True); ap.add_argument("--reference", required=True)
    ap.add_argument("--road-masks", required=True); ap.add_argument("--camera-height", type=float, required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=run_dir")
    ap.add_argument("--cells", type=float, nargs="+", default=[0.5, 1.0])
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--out")
    ap.add_argument("--min-panos", type=int, default=1, help="keep damage seen in at least this many neighbouring panoramas")
    ap.add_argument("--repeat-radius", type=float, default=1.0)
    ap.add_argument("--max-frame-gap", type=int, default=3)
    ap.add_argument("--rules", action="store_true", help="pothole/manhole rules (pothole on manhole, in crack, static)")
    a = ap.parse_args()

    runs = dict(r.split("=", 1) for r in a.run)
    pt = PoseTable(a.poses)
    stems = set.intersection(*[{p.stem for p in Path(d.partition("@")[0], "json").glob("*.json")} for d in runs.values()])
    rows = {Path(k).stem: v for k, v in pt.rows.items() if Path(k).stem in stems}
    cams = np.array([[r["x"], r["y"]] for r in rows.values()])
    refs = [r for r in load_reference(a.reference) if reference_damage_type(r["label"]) is not None]
    frames = []
    for stem, pose in rows.items():
        f = Path(a.road_masks) / f"{stem}_road.png"
        if f.exists():
            frames.append((cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE), pose))

    def axes(xy):
        i = int(np.argmin(np.hypot(*(cams - xy).T))); j = i + 1 if i + 1 < len(cams) else i - 1
        f = cams[max(i, j)] - cams[min(i, j)]; f = f / np.linalg.norm(f)
        return cams[i], f, np.array([f[1], -f[0]])

    def shift(fn):
        def go(polys, pts, lines):
            mv = lambda p: p + (fn(p.mean(0)) - p.mean(0))  # noqa: E731
            return [mv(p) for p in polys], np.array([fn(q) for q in pts]).reshape(-1, 2), [mv(ln) for ln in lines]
        return go

    def mirror(xy):
        c, _, r = axes(xy); return xy - 2 * ((xy - c) @ r) * r

    controls = [shift(lambda xy, k=k: xy + k * axes(xy)[1]) for k in (25, -25, 12)] + [shift(mirror)]
    report = {"images": len(rows), "road_mask_frames": len(frames), "camera_height": a.camera_height, "cells": {}}
    for cell in a.cells:
        grid = Grid(cams, cell)
        dom = road_domain(grid, frames, a.camera_height, a.max_range)
        near = np.zeros_like(dom)
        jj, ii = np.mgrid[0:grid.ny, 0:grid.nx]
        cx = grid.x0 + (ii + 0.5) * cell; cy = grid.y0 + (jj + 0.5) * cell
        for c in cams:  # within max range of the track
            near |= (cx - c[0]) ** 2 + (cy - c[1]) ** 2 <= a.max_range ** 2
        dom &= near
        res = {}
        for group in ("crack", "all"):
            rp = [r["rings"][0] for r in refs if group == "all" or reference_damage_type(r["label"]) == "crack"]
            ref = grid.rasterize(rp)
            for name, run in runs.items():
                run_dir, _, opt = str(run).partition('@')  # NAME=dir@N[r]: seen in >= N panoramas, r = rules
                dets, _ = load_run_detections(run_dir, a.road_masks, rules=a.rules or opt.endswith("r"))
                mp = opt.rstrip("r")
                n_min = int(mp) if mp else a.min_panos
                if n_min > 1:
                    dets, _ = require_repeat(dets, n_min, a.repeat_radius, a.max_frame_gap)
                dets = [d for d in dets if (group == "all" or d["damage_type"] == "crack")
                        and (d["distance_m"] is None or d["distance_m"] <= a.max_range)]
                fps = [d["footprint"] for d in dets if d["footprint"] is not None]
                pts = np.array([[d["x"], d["y"]] for d in dets]).reshape(-1, 2)
                lns = [ln for d in dets for ln in (d.get("lines") or [])]
                # line mode: centre lines where available, footprints for area-type cracks (alligator)
                fps_nl = [d["footprint"] for d in dets if not d.get("lines") and d["footprint"] is not None]
                modes = ("footprint", "point") + (("line",) if lns else ())
                for mode in modes:
                    P, Q, Ls = {"footprint": (fps, np.zeros((0, 2)), []), "point": ([], pts, []),
                                "line": (fps_nl, np.zeros((0, 2)), lns)}[mode]
                    s = cell_scores(grid.rasterize(P, Q, Ls), ref, dom)
                    ch = [cell_scores(grid.rasterize(*c(P, Q, Ls)), ref, dom) for c in controls]
                    for k in ("precision", "recall", "F1", "IoU"):
                        v = [x[k] for x in ch if x[k] is not None]
                        s[k + "_chance"] = float(np.mean(v)) if v else None
                    res.setdefault(group, {}).setdefault(name, {})[mode] = s
                    print(f"cell {cell:.2f} m {group:5s} {name:14s} {mode:9s} road {s['road_cells']:6d} ref {s['ref_cells']:5d} det {s['det_cells']:5d} | "
                          f"P {s['precision'] or 0:.2f} ({s['precision_chance'] or 0:.2f})  R {s['recall'] or 0:.2f} ({s['recall_chance'] or 0:.2f})  "
                          f"F1 {s['F1']:.2f} ({s['F1_chance'] or 0:.2f})  IoU {s['IoU'] or 0:.2f}")
        report["cells"][str(cell)] = res
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
