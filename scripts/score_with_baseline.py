"""Score a run against a GIS reference *and* against a chance baseline.

On densely damaged roads a large fraction of the pavement is close to some
reference polygon, so even misplaced detections "match". The baseline re-scores
the same detections after moving them to wrong places (±25 m and +12 m along
the road, mirrored across the track); skill = real score - baseline score.

Usage:
    python scripts/score_with_baseline.py <run_dir> <pose_csv> <reference_shp> [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panodamage.geo import PoseTable  # noqa: E402
from panodamage.gis import compare_with_reference, load_reference, load_run_detections, require_repeat  # noqa: E402

SETTINGS = [("footprint", 1.0), ("point", 1.0), ("point", 0.5), ("point", 0.25), ("line", 0.5), ("line", 0.25)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("poses")
    ap.add_argument("reference")
    ap.add_argument("--out")
    ap.add_argument("--min-panos", type=int, default=1, help="keep damage seen in at least this many neighbouring panoramas")
    ap.add_argument("--repeat-radius", type=float, default=1.0)
    ap.add_argument("--max-frame-gap", type=int, default=3)
    ap.add_argument("--rules", action="store_true", help="pothole/manhole rules (pothole on manhole, in crack, static)")
    ap.add_argument("--min-score", type=float, default=0.0)
    a = ap.parse_args()

    run = Path(a.run)
    pt = PoseTable(a.poses)
    done = {p.stem for p in (run / "json").glob("*.json")}
    cams = np.array([[r["x"], r["y"]] for k, r in pt.rows.items() if Path(k).stem in done])
    refs = load_reference(a.reference)
    dets, ls = load_run_detections(run, rules=a.rules)
    print('load:', ls)
    if a.min_panos > 1:
        dets, rs = require_repeat(dets, a.min_panos, a.repeat_radius, a.max_frame_gap)
        print('repeat filter:', rs)

    def local_axes(xy):
        i = int(np.argmin(np.hypot(*(cams - xy).T)))
        j = min(i + 1, len(cams) - 1) if i + 1 < len(cams) else i - 1
        d = cams[j] - cams[i] if j > i else cams[i] - cams[j]
        f = d / (np.linalg.norm(d) + 1e-9)
        return cams[i], f, np.array([f[1], -f[0]])

    def moved(fn):
        out = []
        for d in dets:
            d = dict(d)
            xy = np.array([d["x"], d["y"]])
            new = fn(xy)
            if d.get("footprint") is not None:
                d["footprint"] = d["footprint"] + (new - xy)
            if d.get("lines"):
                d["lines"] = [ln + (new - xy) for ln in d["lines"]]
            d["x"], d["y"] = new
            out.append(d)
        return out

    def along(dist):
        return lambda xy: xy + dist * local_axes(xy)[1]

    def mirror(xy):
        c, _, r = local_axes(xy)
        return xy - 2 * ((xy - c) @ r) * r

    controls = [moved(along(25)), moved(along(-25)), moved(along(12)), moved(mirror)]
    report = {"run": str(run), "reference": a.reference, "images": len(done), "settings": []}
    for match_on, buf in SETTINGS:
        kw = dict(match_buffer_m=buf, match_on=match_on, min_score=a.min_score)
        real, _, _ = compare_with_reference(dets, refs, cams, **kw)
        base = [compare_with_reference(c, refs, cams, **kw)[0] for c in controls]
        row = {"match_on": match_on, "buffer_m": buf, "per_type": {}}
        for t, v in real["per_type"].items():
            if not v["reference"] and not v["detections"]:
                continue
            bl = lambda k: None if v[k] is None else round(float(np.mean([b["per_type"][t][k] or 0 for b in base])), 3)  # noqa: E731
            row["per_type"][t] = {**v, "recall_chance": bl("recall"), "precision_chance": bl("precision")}
        report["settings"].append(row)
    txt = json.dumps(report, indent=1)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    for row in report["settings"]:
        for t, v in row["per_type"].items():
            print(f"{row['match_on']:9s} {row['buffer_m']:4.2f}m {t:8s} ref {v['reference']:3d} det {v['detections']:3d} | "
                  f"recall {v['recall']} (chance {v['recall_chance']}) | precision {v['precision']} (chance {v['precision_chance']})")


if __name__ == "__main__":
    main()
