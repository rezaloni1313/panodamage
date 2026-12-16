"""Score panorama road masks against the LiDAR road surface (independent reference).

The LiDAR360 export of a section (class 11, road surface) covers only the carriageway, parking bays included.
Every mask pixel below the horizon is projected onto the road plane under the camera (pose from the trajectory
csv, camera height from the LiDAR), and the ground cells it falls in are compared with the LiDAR road raster:

    road in the mask and in the LiDAR  -> true positive
    road in the mask, not in the LiDAR -> false positive (sidewalk, verge, parking lot ...)
    LiDAR road, not road in the mask   -> false negative

Cells are 0.25 m; each panorama is scored in a ring of --near .. --far metres around the camera, outside the
vehicle mask (and --ignore pixels: cars and people hide the road). Mask values: 255 road, 0 not road, 128 unseen (counted as not road, and reported as 'unseen').

    python scripts/eval_road_masks.py --las section2.las --traj Export1_2_2.csv --vehicle-mask vehicle_mask.png \
        --mask dp=<run>/road_masks --mask vistas=outputs/road_masks_vistas --out-dir outputs/roadmask_eval
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

CELL = 0.25


def imread_gray(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)


def lidar_grid(las_path, cache=None, cell=CELL):
    """occupancy and mean height of the LiDAR road points on a cell grid."""
    if cache and os.path.exists(cache):
        g = np.load(cache)
        return {k: g[k] for k in g.files}
    import laspy
    with laspy.open(las_path) as f:
        mins, maxs = f.header.mins, f.header.maxs
        x0, y0 = np.floor(mins[0]), np.floor(mins[1])
        W, H = int((maxs[0] - x0) / cell) + 2, int((maxs[1] - y0) / cell) + 2
        cnt = np.zeros((H, W), np.int32)
        zs = np.zeros((H, W))
        for p in f.chunk_iterator(5_000_000):
            i = ((np.asarray(p.x) - x0) / cell).astype(int)
            j = ((np.asarray(p.y) - y0) / cell).astype(int)        # row 0 = south
            np.add.at(cnt, (j, i), 1)
            np.add.at(zs, (j, i), np.asarray(p.z))
    z = np.where(cnt > 0, zs / np.maximum(cnt, 1), np.nan)
    g = {"cnt": cnt, "z": z, "x0": np.float64(x0), "y0": np.float64(y0), "cell": np.float64(cell)}
    if cache:
        np.savez_compressed(cache, **g)
    return g


def reference_road(g):
    """LiDAR road cells, small gaps between scan lines closed."""
    occ = (g["cnt"] > 0).astype(np.uint8)
    occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return occ.astype(bool)


def read_poses(csv_path):
    poses = {}
    with open(csv_path, encoding="utf-8-sig") as fh:
        next(fh)
        for line in fh:
            r = line.strip().split(",")
            if len(r) < 11:
                continue
            o = np.array(r[2:5], float)
            d = np.array(r[5:8], float)
            u = np.array(r[8:11], float)
            d /= np.linalg.norm(d)
            u -= d * (u @ d)
            u /= np.linalg.norm(u)
            poses[os.path.basename(r[1])] = (o, d, u, np.cross(d, u))      # origin, forward, up, right
    return poses


def ground_points(shape, pose, h):
    """world x, y of every mask pixel that hits the road plane h metres under the camera (nan elsewhere)."""
    Hm, Wm = shape
    o, d, u, r = pose
    v, uu = np.mgrid[0:Hm, 0:Wm]
    lon = ((uu + 0.5) / Wm - 0.5) * 2 * np.pi
    lat = (0.5 - (v + 0.5) / Hm) * np.pi
    cl = np.cos(lat)
    cx, cy, cz = cl * np.sin(lon), np.sin(lat), cl * np.cos(lon)      # right, up, forward
    ray = cx[..., None] * r + cy[..., None] * u + cz[..., None] * d
    down = ray[..., 2]
    t = np.where(down < -1e-3, h / -np.minimum(down, -1e-3), np.nan)
    return o[0] + t * ray[..., 0], o[1] + t * ray[..., 1], t * np.hypot(ray[..., 0], ray[..., 1])


def camera_height(g, o, radius=2.0):
    c = float(g["cell"])
    i, j = int((o[0] - g["x0"]) / c), int((o[1] - g["y0"]) / c)
    k = int(radius / c)
    z = g["z"][max(j - k, 0):j + k + 1, max(i - k, 0):i + k + 1]
    return o[2] - np.nanmedian(z) if np.isfinite(z).any() else np.nan


_GP = {}


def score_pano(mask, pose, g, ref, veh, near, far, core=None):
    """per ground cell: majority of the mask pixels in it; returns (pred_road, ref_road, unseen) for the cells."""
    h = camera_height(g, pose[0])
    if not np.isfinite(h):
        return None
    key = (id(pose), mask.shape)
    if key not in _GP:                       # the same projection for every mask of this panorama
        _GP.clear()
        _GP[key] = ground_points(mask.shape, pose, h)
    X, Y, dist = _GP[key]
    ok = np.isfinite(X) & (dist >= near) & (dist <= far) & ~veh
    c = float(g["cell"])
    i = ((X[ok] - g["x0"]) / c).astype(int)
    j = ((Y[ok] - g["y0"]) / c).astype(int)
    H, W = ref.shape
    inside = (i >= 0) & (i < W) & (j >= 0) & (j < H)
    i, j, m = i[inside], j[inside], mask[ok][inside]
    key = j.astype(np.int64) * W + i
    uk, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    road = np.bincount(inv, weights=(m == 255)) / n
    unseen = np.bincount(inv, weights=(m == 128)) / n
    jj, ii = uk // W, uk % W
    if core is None:
        return road > 0.5, ref[jj, ii], unseen > 0.5
    return road > 0.5, ref[jj, ii], unseen > 0.5, core[jj, ii]


def metrics(pred, ref):
    tp = int((pred & ref).sum()); fp = int((pred & ~ref).sum()); fn = int((~pred & ref).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"iou": round(tp / max(tp + fp + fn, 1), 4), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / max(p + r, 1e-9), 4), "cells": int(pred.size)}


def comparison_figure(pano_path, stem, sets, pose, g, ref, veh, ignore, scores, out, near, far):
    """one panorama, one row per mask: agreement with the LiDAR road (green), road only in the mask (blue),
    LiDAR road missed by the mask (yellow)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    m0 = imread_gray(mask_path(next(iter(sets.values())), stem))
    Hm, Wm = m0.shape
    img = cv2.imdecode(np.fromfile(pano_path, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(cv2.resize(img, (Wm, Hm), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    X, Y, dist = ground_points((Hm, Wm), pose, camera_height(g, pose[0]))
    c = float(g["cell"])
    i = np.nan_to_num((X - g["x0"]) / c, nan=-1).astype(int)
    j = np.nan_to_num((Y - g["y0"]) / c, nan=-1).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < ref.shape[1]) & (j < ref.shape[0]) & (dist >= near) & (dist <= far) & ~veh
    if ignore is not None:
        ok &= ~ignore
    R = np.zeros(ok.shape, bool)
    R[ok] = ref[j[ok], i[ok]]
    rows = np.where(ok.any(1))[0]
    r0, r1 = max(rows.min() - 40, 0), min(rows.max() + 40, Hm)
    fig, axes = plt.subplots(len(sets), 1, figsize=(12, 2.6 * len(sets) + 0.6))
    axes = np.atleast_1d(axes)
    for ax, (k, d) in zip(axes, sets.items()):
        m = imread_gray(mask_path(d, stem)) == 255
        o = img.astype(float)
        for sel, col in ((R & m & ok, (0, 170, 60)), (m & ~R & ok, (30, 90, 230)), (R & ~m & ok, (250, 200, 0))):
            o[sel] = 0.45 * o[sel] + 0.55 * np.array(col)
        ax.imshow(o.astype(np.uint8)[r0:r1])
        sc = scores.get(k, {})
        ax.set_title(f"{k}   IoU {sc.get('iou', 0):.2f}, precision {sc.get('precision', 0):.2f}, "
                     f"rated carriageway covered {sc.get('recall_units', float('nan')) * 100:.0f} %", fontsize=10, loc="left")
        ax.axis("off")
    fig.legend(handles=[Patch(color=np.array(c) / 255, label=t) for c, t in
                        (((0, 170, 60), "road in the mask and in the LiDAR"), ((30, 90, 230), "road only in the mask"),
                         ((250, 200, 0), "LiDAR road missed by the mask"))], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def mask_path(d, stem):
    for name in (f"{stem}_road.png", f"{stem}.png"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--las", required=True, help="LiDAR road-surface cloud of the section")
    ap.add_argument("--traj", required=True, help="trajectory csv of the panoramas")
    ap.add_argument("--mask", action="append", required=True, help="name=folder with <stem>_road.png masks")
    ap.add_argument("--vehicle-mask", help="png, non-zero = the survey vehicle (left out)")
    ap.add_argument("--ignore", help="folder with <stem>.png, non-zero = left out for every mask (e.g. cars and "
                    "people, which hide the road the LiDAR sees)")
    ap.add_argument("--units", help="polygons of the rated carriageway (LiDAR360 PCI sample units): also report "
                    "the recall inside them ('recall_units')")
    ap.add_argument("--near", type=float, default=3.0)
    ap.add_argument("--far", type=float, default=15.0)
    ap.add_argument("--every", type=int, default=1, help="use every n-th panorama")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--figure-pano", help="panorama file (jpg) for the comparison figure road_mask_comparison.png")
    ap.add_argument("--label", action="append", default=[], help="name=title shown in the figure")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    g = lidar_grid(a.las, os.path.join(a.out_dir, "lidar_road_grid.npz"))
    ref = reference_road(g)
    core = None
    if a.units:
        import geopandas as gpd
        import shapely
        core = np.zeros(ref.shape, np.uint8)
        c = float(g["cell"])
        for geom in gpd.read_file(os.path.normpath(a.units)).geometry:
            geom = shapely.force_2d(geom)
            for poly in getattr(geom, "geoms", [geom]):
                xy = np.asarray(poly.exterior.coords)
                pts = np.stack([(xy[:, 0] - g["x0"]) / c, (xy[:, 1] - g["y0"]) / c], -1).round().astype(np.int32)
                cv2.fillPoly(core, [pts], 1)
        core = core.astype(bool)
    poses = read_poses(a.traj)
    sets = dict(s.split("=", 1) for s in a.mask)
    stems = sorted(os.path.splitext(f)[0] for f in poses)
    stems = [s for s in stems if all(mask_path(d, s) for d in sets.values())][::a.every]
    print(f"{len(stems)} panoramas with a mask in every set")
    veh_full = imread_gray(a.vehicle_mask) > 0 if a.vehicle_mask else None
    pooled = {k: ([], [], [], []) for k in sets}
    per = []
    for s in stems:
        row = {"pano": s}
        for k, d in sets.items():
            m = imread_gray(mask_path(d, s))
            veh = np.zeros(m.shape, bool) if veh_full is None else \
                cv2.resize(veh_full.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if a.ignore:
                ig = imread_gray(os.path.join(a.ignore, s + ".png"))
                veh = veh | (cv2.resize(ig, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)
            r = score_pano(m, poses[s + ".jpg"], g, ref, veh, a.near, a.far, core)
            if r is None:
                continue
            for lst, v in zip(pooled[k], r):
                lst.append(v)
            row[k] = metrics(r[0], r[1])["iou"]
        per.append(row)
    out = {}
    for k, (p, r, u, cu) in pooled.items():
        p, r, u = np.concatenate(p), np.concatenate(r), np.concatenate(u)
        out[k] = metrics(p, r) | {"unseen_share": round(float(u.mean()), 4),
                                  "iou_seen_only": metrics(p[~u], r[~u])["iou"]}
        if cu:
            cu = np.concatenate(cu)
            out[k]["recall_units"] = round(float(p[cu].mean()), 4)
        print(f"{k:>14}: " + "  ".join(f"{m}={v}" for m, v in out[k].items()))
    if a.figure_pano:
        stem = os.path.splitext(os.path.basename(a.figure_pano))[0]
        m0 = imread_gray(mask_path(next(iter(sets.values())), stem))
        rs = lambda b: cv2.resize(b.astype(np.uint8), (m0.shape[1], m0.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        veh = rs(veh_full) if veh_full is not None else np.zeros(m0.shape, bool)
        ig = rs(imread_gray(os.path.join(a.ignore, stem + ".png")) > 0) if a.ignore else None
        titles = dict(t.split("=", 1) for t in a.label)
        comparison_figure(a.figure_pano, stem, {titles.get(k, k): d for k, d in sets.items()}, poses[stem + ".jpg"], g,
                          ref, veh, ig, {titles.get(k, k): v for k, v in out.items()},
                          os.path.join(a.out_dir, "road_mask_comparison.png"), a.near, a.far)
    with open(os.path.join(a.out_dir, "road_mask_scores.json"), "w") as fh:
        json.dump({"settings": vars(a), "panoramas": len(stems), "scores": out, "per_pano_iou": per}, fh, indent=1)


if __name__ == "__main__":
    main()
