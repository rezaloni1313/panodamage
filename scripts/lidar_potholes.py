"""Potholes of one section: hollows of the LiDAR road surface + potholes YOLO sees, rated low / medium / high by depth
and diameter (panodamage/potholes.py), then checked by a person.

    python scripts/lidar_potholes.py --las S.las --run RUN --road-masks MASKS --damages OUT/damages/ai/damages_clean.geojson \\
        --camera-height 3.055 --pano-dir PANOS --out-dir OUT/potholes

writes candidates.geojson, sheet_*.jpg (photo, view from above, depth) and review.csv. Fill ``confirmed`` with yes or no;
then run again with ``--apply`` (seconds): only the confirmed ones are written into the AI damages, with their severity,
and pci_section.py counts them. A new search keeps the answers given to places that did not move (0.3 m).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, mapping, shape

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from export_dp_damages import CRS, frames_of, yolo_potholes  # noqa: E402
from panodamage import potholes, roadclip  # noqa: E402

COLS = ["id", "confirmed", "severity", "could_also_be", "depth_mm", "diameter_mm", "source", "x", "y", "note"]
LEVELS = ("low", "medium", "high")


def read_review(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    return list(csv.DictReader(text.splitlines(), delimiter=";" if text.split("\n")[0].count(";") > 3 else ","))


def confirmed(folder):
    """Confirmed candidates as (polygon, properties). The severity written in review.csv wins over the measured one; a
    confirmed place without LiDAR has none (the PCI default applies), a flat one is low."""
    folder = Path(folder)
    ans = {r["id"]: r for r in read_review(folder / "review.csv")}
    out = []
    for f in json.loads((folder / "candidates.geojson").read_text(encoding="utf-8"))["features"]:
        p = dict(f["properties"]); r = ans.get(str(p["id"]), {})
        if (r.get("confirmed") or "").strip().lower() not in ("yes", "y", "si", "1"):
            continue
        s = (r.get("severity") or "").strip().lower()
        if s in LEVELS and s != p["severity"]:
            p["severity"], p["rule"] = s, "set by the reviewer"
        elif p["severity"] is None and p["rule"] == "flat":
            p["severity"] = "low"
        p["count"] = max(1.0, float(p.get("count") or 1.0))
        out.append((shape(f["geometry"]), p))
    return out


def apply(folder, damages):
    """Write the confirmed potholes into the AI damages (replacing those of an earlier --apply). One within 0.5 m of a
    pothole that is already there is not added twice."""
    from export_dp_damages import feature, size_of
    js = json.loads(Path(damages).read_text(encoding="utf-8"))
    fs = [f for f in js["features"] if not f["properties"].get("reviewed")]
    there = [shape(f["geometry"]) for f in fs if f["properties"]["group"] == "pothole"]
    n = 0
    for g, p in confirmed(folder):
        if any(g.distance(q) < .5 for q in there):
            continue
        num = max((f["properties"]["num"] for f in fs), default=0) + 1
        fs.append(feature(num, "pothole", g, size_of(np.asarray(g.exterior.coords)), g.area, 1.0, "", source=p["source"],
                          reviewed=True, severity=p["severity"], severity_rule=p["rule"], depth_mm=p["depth_mm"],
                          diameter_mm=p["diameter_mm"], count=p["count"]))
        n += 1
    js["features"] = fs
    Path(damages).write_text(json.dumps(js), encoding="utf-8")
    return n


def picture(surf, poses, pano_dir, h, g, label, rad=1.6, px=420):
    from panodamage.autolabel import world_to_pano
    x, y = g.centroid.x, g.centroid.y
    dist = {k: np.hypot(p["x"] - x, p["y"] - y) for k, p in poses.items()}
    k = min(dist, key=lambda q: dist[q] if dist[q] > 4 else 1e9)
    p = poses[k]
    im = cv2.imdecode(np.fromfile(str(Path(pano_dir) / k), np.uint8), 1)
    H, W = im.shape[:2]
    a = np.linspace(-rad, rad, px); X, Y = np.meshgrid(x + a, y - a)
    u, v, _ = world_to_pano(np.c_[X.ravel(), Y.ravel(), np.full(X.size, p["z"] - h)], p, W, H)
    top = cv2.remap(im, u.reshape(X.shape).astype(np.float32), v.reshape(X.shape).astype(np.float32), 1)
    d = surf.depth[np.clip(((X - surf.x0) / surf.r).astype(int), 0, surf.depth.shape[0] - 1),
                   np.clip(((Y - surf.y0) / surf.r).astype(int), 0, surf.depth.shape[1] - 1)] * 1000
    c = cv2.applyColorMap(np.clip(np.nan_to_num(d) / 60 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    c[~np.isfinite(d)] = 120
    ring = np.asarray((g if g.geom_type == "Polygon" else g.convex_hull).exterior.coords)[:, :2]
    pts = np.c_[(ring[:, 0] - x + rad), (y + rad - ring[:, 1])] * px / (2 * rad)
    cu, cv_, _ = world_to_pano(np.array([[x, y, p["z"] - h]]), p, W, H)
    s = W // 16; r0 = int(np.clip(cv_[0] - s, 0, H - 2 * s))
    view = np.roll(im, s - int(cu[0]), 1)[r0:r0 + 2 * s, :2 * s]
    view = cv2.resize(view, (px, px), interpolation=cv2.INTER_AREA)
    bright = lambda q: np.clip(q * 1.8, 0, 255).astype(np.uint8)
    top = bright(top); cv2.polylines(top, [np.int32(pts)], True, (0, 255, 255), 1, cv2.LINE_AA)
    row = np.hstack([bright(view), top, c])
    bar = np.full((34, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, row])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--las"); ap.add_argument("--run"); ap.add_argument("--road-masks")
    ap.add_argument("--damages", required=True, help="AI damages_clean.geojson (manholes are read; --apply writes)")
    ap.add_argument("--camera-height", type=float); ap.add_argument("--pano-dir")
    ap.add_argument("--apply", action="store_true", help="only write the confirmed potholes of --out-dir into --damages")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid", help="height grid cache (.npz), written when missing")
    ap.add_argument("--yolo-panos", type=int, default=3, help="YOLO potholes seen in at least N panoramas (0 = LiDAR only)")
    a = ap.parse_args()
    if a.apply:
        print(json.dumps(dict(potholes_added=apply(a.out_dir, a.damages))))
        return
    if not (a.las or a.grid) or not a.run or not a.road_masks or not a.pano_dir or a.camera_height is None:
        ap.error("--las (or --grid), --run, --road-masks, --pano-dir and --camera-height are needed")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    poses = {}
    for f in Path(a.run, "json").glob("*.json"):
        js = json.loads(f.read_text(encoding="utf-8"))
        if js.get("pose"):
            poses[f.stem] = js["pose"]
    names = {Path(q).stem: q.name for q in Path(a.pano_dir).glob("*.jpg")}
    if a.grid and Path(a.grid).exists():
        grid = dict(np.load(a.grid))
    else:
        grid = potholes.height_grid(a.las, np.array([[p["x"], p["y"], p["z"]] for p in poses.values()]), a.camera_height)
        if a.grid:
            np.savez_compressed(a.grid, **grid)
    surf = potholes.Surface(grid)

    frames = frames_of(a.run, a.road_masks)
    man = [shape(f["geometry"]) for f in json.loads(Path(a.damages).read_text(encoding="utf-8"))["features"]
           if f["properties"]["group"] == "manhole"]
    with open(Path(a.run, "detections.csv"), newline="", encoding="utf-8") as f:
        man += [Point(float(d["x"]), float(d["y"])).buffer(.35) for d in csv.DictReader(f)
                if d["damage_type"] == "manhole" and d["x"] and float(d["distance_m"]) <= 12]
    found = []
    for g in potholes.hollows(surf, man):
        s = roadclip.road_share(g, list(frames.values()), a.camera_height)
        if s is not None and s >= .5:
            found.append([g, "LiDAR"])
    if a.yolo_panos:
        for p in yolo_potholes(a.run, a.road_masks, man, a.yolo_panos, frames=frames, camera_height=a.camera_height,
                               min_road_share=.5)[0]:
            near = [c for c in found if c[0].distance(p["geom"]) < .3]
            for c in near:
                c[1] = "LiDAR + YOLO"
            if not near:
                found.append([p["geom"], "YOLO"])

    old = read_review(out / "review.csv")
    feats, rows = [], []
    for i, (g, src) in enumerate(found, 1):
        c = g.centroid; r = surf.rate(g)
        feats.append({"type": "Feature", "geometry": mapping(g), "properties": dict(id=i, source=src, **r)})
        prev = next((q for q in old if np.hypot(float(q["x"]) - c.x, float(q["y"]) - c.y) < .3), {})
        rows.append(dict(id=i, confirmed=prev.get("confirmed", ""), severity=prev.get("severity") or r["severity"] or "",
                         could_also_be=r["could_also_be"], depth_mm=r["depth_mm"], diameter_mm=r["diameter_mm"], source=src,
                         x=round(c.x, 2), y=round(c.y, 2), note=prev.get("note", "")))
    (out / "candidates.geojson").write_text(json.dumps({"type": "FeatureCollection", "crs": CRS, "features": feats}), encoding="utf-8")
    with open(out / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
    pp = {names[k]: p for k, p in poses.items() if k in names}

    def one(t):
        (g, src), r = t
        q = "no LiDAR here" if r["depth_mm"] is None else f"{r['depth_mm'] / 10:.1f} cm deep, {r['diameter_mm'] / 10:.0f} cm wide"
        sev = (r["severity"] or "not rated") + (f" (or {r['could_also_be']})" if r["could_also_be"] else "")
        return picture(surf, pp, a.pano_dir, a.camera_height, g, f"No. {r['id']}   {sev}   {q}   found by {src}")
    for q in out.glob("sheet_*.jpg"):
        q.unlink()
    with ThreadPoolExecutor(4) as e:
        pics = list(e.map(one, zip(found, rows)))
    for i in range(0, len(pics), 4):
        cv2.imwrite(str(out / f"sheet_{i // 4 + 1}.jpg"), np.vstack(pics[i:i + 4]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(json.dumps(dict(candidates=len(rows), waiting=sum(not r["confirmed"] for r in rows), out=str(out))))


if __name__ == "__main__":
    main()
