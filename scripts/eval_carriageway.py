"""Score panorama road masks against the expert's rated carriageway (PCI sample units, DamageBlock.shp).

The LiDAR export of a section holds ALL the ground (carriageway, sidewalks, plazas, parking bays), so it is only
used here to know where the ground is. The reference for 'road' is the expert's sample units of the carriageway.
Every mask pixel below the horizon is projected onto the ground plane under the camera (pose from the trajectory,
camera height from the LiDAR, as in eval_road_masks.py) and each 0.25 m ground cell 3-15 m from the camera takes
the majority value of its pixels. Scores, pooled over the panoramas:

    carriageway_recall  share of unit cells (inside the DamageBlock polygons and on LiDAR ground) called road
    off_carriageway     share of the mask's road cells that are LiDAR ground but farther than --buffer m from
                        every unit (sidewalk, parking bay, plaza, ground beyond parked cars): false road
    lidar_iou ...       IoU / precision / recall against all the LiDAR ground (information only)

The ground projection of each panorama is cached (--cache) so that scoring another mask set takes seconds.
--figure draws, for one panorama, every mask: road inside the units (green), road off the carriageway (red),
unit cells missed (yellow), road in the buffer band or off the LiDAR ground (blue).

    python scripts/eval_carriageway.py --las Export1_2_2.las --traj Export1_2_2.csv --units DamageBlock.shp \
        --vehicle-mask vehicle_mask.png --ignore occluders/ --mask dp=<run>/road_masks --mask new=<dir> \
        --out-dir outputs/road_masks_best/eval_section2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_road_masks as E   # noqa: E402


def unit_rasters(units_path, g, shape, buffer_m):
    import geopandas as gpd
    import shapely
    c = float(g["cell"])
    core = np.zeros(shape, np.uint8)
    for geom in gpd.read_file(os.path.normpath(units_path)).geometry:
        geom = shapely.force_2d(geom)
        for poly in getattr(geom, "geoms", [geom]):
            xy = np.asarray(poly.exterior.coords)
            pts = np.stack([(xy[:, 0] - g["x0"]) / c, (xy[:, 1] - g["y0"]) / c], -1).round().astype(np.int32)
            cv2.fillPoly(core, [pts], 1)
    k = int(round(buffer_m / c))
    buf = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) if k else core
    return core.astype(bool), buf.astype(bool)


def build_cache(a, stems, poses, g, ref, core, buf, shape):
    """per panorama: flat pixel indices used, cell index of each, and per cell: ref / core / buf flags."""
    veh_full = E.imread_gray(a.vehicle_mask) > 0 if a.vehicle_mask else None
    Hm, Wm = shape
    veh0 = np.zeros(shape, bool) if veh_full is None else cv2.resize(
        veh_full.astype(np.uint8), (Wm, Hm), interpolation=cv2.INTER_NEAREST) > 0
    out = {}
    c = float(g["cell"])
    H, W = ref.shape
    for s in stems:
        pose = poses[s + ".jpg"]
        h = E.camera_height(g, pose[0])
        if not np.isfinite(h):
            continue
        X, Y, dist = E.ground_points(shape, pose, h)
        veh = veh0.copy()
        if a.ignore:
            ip = os.path.join(a.ignore, s + ".png")
            if os.path.exists(ip):
                veh |= cv2.resize(E.imread_gray(ip), (Wm, Hm), interpolation=cv2.INTER_NEAREST) > 0
        ok = np.isfinite(X) & (dist >= a.near) & (dist <= a.far) & ~veh
        pix = np.flatnonzero(ok)
        i = ((X.ravel()[pix] - g["x0"]) / c).astype(int)
        j = ((Y.ravel()[pix] - g["y0"]) / c).astype(int)
        inside = (i >= 0) & (i < W) & (j >= 0) & (j < H)
        pix, i, j = pix[inside], i[inside], j[inside]
        uk, inv = np.unique(j.astype(np.int64) * W + i, return_inverse=True)
        jj, ii = uk // W, uk % W
        out[s] = dict(pix=pix.astype(np.int32), inv=inv.astype(np.int32), ref=ref[jj, ii], core=core[jj, ii],
                      buf=buf[jj, ii], cells=uk)
        print(f"cache {len(out)}/{len(stems)}", end="\r", flush=True)
    print()
    return out


def score_mask(m, cc):
    v = m.ravel()[cc["pix"]]
    n = np.bincount(cc["inv"])
    road = np.bincount(cc["inv"], weights=(v == 255), minlength=len(n)) / n
    unseen = np.bincount(cc["inv"], weights=(v == 128), minlength=len(n)) / n
    return road > 0.5, unseen > 0.5


def summarize(pred, ref, core, buf):
    unit = core & ref
    off = pred & ref & ~buf
    tp = int((pred & ref).sum()); fp = int((pred & ~ref).sum()); fn = int((~pred & ref).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"carriageway_recall": round(float(pred[unit].mean()), 4),
            "off_carriageway": round(float(off.sum() / max(pred.sum(), 1)), 4),
            "off_lidar_ground": round(float((pred & ~ref).sum() / max(pred.sum(), 1)), 4),
            "lidar_iou": round(tp / max(tp + fp + fn, 1), 4), "lidar_precision": round(p, 4),
            "lidar_recall": round(r, 4), "road_cells": int(pred.sum()), "unit_cells": int(unit.sum())}


def figure(pano_path, stem, sets, cc, shape, out, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    Hm, Wm = shape
    img = cv2.imdecode(np.fromfile(pano_path, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(cv2.resize(img, (Wm, Hm), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    pix, inv = cc["pix"], cc["inv"]
    unit = np.zeros(Hm * Wm, bool); unit[pix] = (cc["core"] & cc["ref"])[inv]
    offc = np.zeros(Hm * Wm, bool); offc[pix] = (cc["ref"] & ~cc["buf"])[inv]
    used = np.zeros(Hm * Wm, bool); used[pix] = True
    unit, offc, used = unit.reshape(shape), offc.reshape(shape), used.reshape(shape)
    rows = np.where(used.any(1))[0]
    r0, r1 = max(rows.min() - 60, 0), min(rows.max() + 40, Hm)
    cols = {"in": (0, 170, 60), "off": (230, 30, 30), "miss": (250, 200, 0), "other": (30, 90, 230)}
    fig, axes = plt.subplots(len(sets), 1, figsize=(14, 2.9 * len(sets) + 0.6))
    axes = np.atleast_1d(axes)
    for ax, (k, d) in zip(axes, sets.items()):
        m = E.imread_gray(E.mask_path(d, stem))
        m = cv2.resize(m, (Wm, Hm), interpolation=cv2.INTER_NEAREST) == 255
        o = img.astype(float)
        for sel, col in ((m & unit & used, cols["in"]), (m & offc & used, cols["off"]),
                         (~m & unit & used, cols["miss"]), (m & used & ~unit & ~offc, cols["other"])):
            o[sel] = 0.45 * o[sel] + 0.55 * np.array(col)
        ax.imshow(o.astype(np.uint8)[r0:r1])
        sc = scores.get(k, {})
        ax.set_title(f"{k}   carriageway recall {sc.get('carriageway_recall', 0):.3f}   off-carriageway "
                     f"{sc.get('off_carriageway', 0):.3f}   (this panorama)", fontsize=10, loc="left")
        ax.axis("off")
    fig.legend(handles=[Patch(color=np.array(c) / 255, label=t) for c, t in
                        ((cols["in"], "road, inside the rated carriageway units"),
                         (cols["off"], "road on sidewalk / parking / plaza (off the units)"),
                         (cols["miss"], "carriageway unit missed"),
                         (cols["other"], "road in the 0.5 m buffer or off the LiDAR ground"))],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--las", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--units", required=True, help="DamageBlock.shp of the section (rated carriageway)")
    ap.add_argument("--mask", action="append", required=True, help="name=folder with <stem>_road.png")
    ap.add_argument("--vehicle-mask")
    ap.add_argument("--ignore", help="folder <stem>.png, non-zero = left out (cars, people)")
    ap.add_argument("--near", type=float, default=3.0)
    ap.add_argument("--far", type=float, default=15.0)
    ap.add_argument("--buffer", type=float, default=0.5, help="m around the units not counted as off-carriageway")
    ap.add_argument("--mask-size", default="3072x1536")
    ap.add_argument("--cache", help="npz of the ground projection (made if missing)")
    ap.add_argument("--grid-cache", help="npz of the LiDAR grid (made if missing)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--figure", action="append", default=[], help="panorama jpg to draw (repeatable)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    g = E.lidar_grid(a.las, a.grid_cache or os.path.join(a.out_dir, "lidar_road_grid.npz"))
    ref = E.reference_road(g)
    core, buf = unit_rasters(a.units, g, ref.shape, a.buffer)
    poses = E.read_poses(a.traj)
    sets = dict(s.split("=", 1) for s in a.mask)
    Wm, Hm = map(int, a.mask_size.lower().split("x"))
    stems = sorted(os.path.splitext(f)[0] for f in poses)
    stems = [s for s in stems if all(E.mask_path(d, s) for d in sets.values())]
    print(f"{len(stems)} panoramas with a mask in every set")
    cache = None
    if a.cache and os.path.exists(a.cache):
        z = np.load(a.cache, allow_pickle=True)
        cache = z["cache"].item()
    if cache is None or not all(s in cache for s in stems if s in poses):
        cache = build_cache(a, stems, poses, g, ref, core, buf, (Hm, Wm))
        if a.cache:
            np.savez(a.cache, cache=np.array(cache, dtype=object))
    stems = [s for s in stems if s in cache]
    pooled = {k: [] for k in sets}
    per = []
    for s in stems:
        cc = cache[s]
        row = {"pano": s}
        for k, d in sets.items():
            m = E.imread_gray(E.mask_path(d, s))
            if m.shape != (Hm, Wm):
                m = cv2.resize(m, (Wm, Hm), interpolation=cv2.INTER_NEAREST)
            pred, _ = score_mask(m, cc)
            pooled[k].append(pred)
            sm = summarize(pred, cc["ref"], cc["core"], cc["buf"])
            row[k] = {"carriageway_recall": sm["carriageway_recall"], "off_carriageway": sm["off_carriageway"]}
        per.append(row)
    cat = lambda key: np.concatenate([cache[s][key] for s in stems])
    R, C, B = cat("ref"), cat("core"), cat("buf")
    out = {}
    for k in sets:
        out[k] = summarize(np.concatenate(pooled[k]), R, C, B)
        print(f"{k:>12}: " + "  ".join(f"{m}={v}" for m, v in out[k].items()))
    for fp in a.figure:
        stem = os.path.splitext(os.path.basename(fp))[0]
        if stem in cache:
            pr = next(r for r in per if r["pano"] == stem)
            figure(fp, stem, sets, cache[stem], (Hm, Wm), os.path.join(a.out_dir, f"carriageway_{stem}.png"),
                   {k: pr[k] for k in sets})
    with open(os.path.join(a.out_dir, "carriageway_scores.json"), "w") as fh:
        json.dump({"settings": vars(a), "panoramas": len(stems), "scores": out, "per_pano": per}, fh, indent=1)


if __name__ == "__main__":
    main()
