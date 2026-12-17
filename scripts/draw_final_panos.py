"""Draw the FINAL damages of a section (after the verifier, the road mask, "each damage once" and
damage_pipeline.py's pothole/manhole rules) on every panorama that sees them.

Unlike the ``vis`` pictures of an ``infer`` run (every raw detection, before any filtering), each
damage here is a feature of ``damages_clean.geojson``: its ground outline is projected into every
panorama whose camera is ``--dmin``..``--dmax`` m from it, so one damage is the same damage in all
pictures. Colours: damage_pipeline.py's map colours (crack red, pothole orange, manhole cyan); a crack's
label carries its severity from the AI workflow (crack_severity.py). The ground that the road mask
calls not road is greyed out (not red, which is the crack colour), so damages can be checked against the road.

    python scripts/draw_final_panos.py --damages outputs/final/section2/damages/ai/damages_clean.geojson \
        --run outputs/lines2_baseline/section2 --pano-dir ".../panorama images/section 2" \
        --road-masks outputs/road_masks_best/section2 --camera-height 3.055 --out-dir outputs/final/section2/panoramas
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from panodamage.autolabel import world_to_pano  # noqa: E402

COL = {"linear": (0, 0, 255), "alligator": (0, 0, 255), "pothole": (0, 140, 255), "manhole": (255, 255, 0)}  # BGR
NAME = {"linear": "crack", "alligator": "crack", "pothole": "pothole", "manhole": "manhole"}


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def ring_to_pano(ring, pose, h, W, H, step=0.05):
    """polygon ring (x, y) -> pixel polygon (densified so the projection bends as it should)"""
    ring = np.asarray(ring, float)[:, :2]
    pts = [ring[:1]]
    for a, b in zip(ring[:-1], ring[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        pts.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    pts = np.vstack(pts)
    u, v, _ = world_to_pano(np.c_[pts, np.full(len(pts), pose["z"] - h)], pose, W, H)
    if u.max() - u.min() > W / 2:              # crosses the panorama seam: keep it on one side
        u = np.where(u < W / 2, u + W, u)
    return np.c_[u, v]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--damages", required=True, help="damages_clean.geojson of the AI workflow")
    ap.add_argument("--run", required=True, help="infer run (json/ holds the pose of every panorama)")
    ap.add_argument("--pano-dir", required=True)
    ap.add_argument("--road-masks", default=None, help="tint the ground that is not road (255 road / 0 not / 128 unseen)")
    ap.add_argument("--camera-height", type=float, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--width", type=int, default=4096, help="width of the pictures written")
    ap.add_argument("--dmin", type=float, default=2.5)
    ap.add_argument("--dmax", type=float, default=12.0)
    ap.add_argument("--quality", type=int, default=88)
    a = ap.parse_args()

    from shapely.geometry import Point, shape
    feats = json.loads(Path(a.damages).read_text(encoding="utf-8"))["features"]
    geoms = [shape(f["geometry"]) for f in feats]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    index = []
    for jf in sorted(Path(a.run, "json").glob("*.json")):
        r = json.loads(jf.read_text(encoding="utf-8"))
        pose = r.get("pose")
        src = Path(a.pano_dir) / r["image"]
        if not pose or not src.exists():
            continue
        img = imread(src)
        s = a.width / img.shape[1]
        img = cv2.resize(img, (a.width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        if a.road_masks:
            m = imread(Path(a.road_masks) / f"{jf.stem}_road.png", cv2.IMREAD_GRAYSCALE)
            if m is not None:
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                nr = (m < 64) & (np.arange(H)[:, None] > H // 2)          # below the horizon, not road
                grey = img[nr].mean(1, keepdims=True)
                img[nr] = (0.45 * grey + 0.15 * img[nr] + 40).clip(0, 255).astype(np.uint8)
        cam = Point(pose["x"], pose["y"])
        drawn = []
        for f, g in zip(feats, geoms):
            if not (a.dmin <= g.distance(cam) and g.centroid.distance(cam) <= a.dmax):
                continue
            p = f["properties"]
            grp = p.get("group", "linear")
            px = ring_to_pano(g.exterior.coords, pose, a.camera_height, W, H)
            col = COL.get(grp, (255, 255, 255))
            for shift in (0, -W):                    # draw again shifted when it crosses the seam
                q = np.round(px + [shift, 0]).astype(np.int32)
                cv2.polylines(img, [q], True, col, 3, cv2.LINE_AA)
            lab = NAME.get(grp, grp)
            if grp in ("linear", "alligator") and p.get("severity"):
                lab += f" {p['severity']} {p.get('length_m', 0):.1f}m"
            x0, y0 = int(px[:, 0].min()) % W, int(px[:, 1].min()) - 6
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (x0, y0 - th - 4), (x0 + tw + 4, y0 + 2), col, -1)
            cv2.putText(img, lab, (x0 + 2, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0) if grp == "manhole" else (255, 255, 255), 1, cv2.LINE_AA)
            drawn.append(p.get("num"))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        buf.tofile(str(out / f"{jf.stem}.jpg"))
        index.append({"pano": jf.stem, "damages": drawn})
    (out / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")
    print(f"{len(index)} panoramas -> {out}")


if __name__ == "__main__":
    main()
