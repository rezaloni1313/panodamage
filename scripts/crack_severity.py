"""Severity of every AI crack (ASTM D6433) from the AI workflow's own data: the full-resolution panoramas and the
detector's crack classes. No expert label is used.

Rule (limits fixed in advance, from ASTM D6433 longitudinal / transverse cracking; like LiDAR360, medium is the
default and only clearly thin or clearly severe cracks leave it):

    high    the crack lies in network cracking: at least --alligator-share of the detector's boxes inside the crack
            are alligator_crack (ASTM: a crack surrounded by medium / high random cracking), or its opening is
            > 75 mm, or its edges are severely broken (edge breakage >= --spalled)
    low     really thin: the measured opening is below --thin-px panorama pixels at the crack (default 2 = the image
            blur), i.e. the panorama shows a line but no opening (hairline crack)
    medium  every other crack, also those no panorama sees close enough to measure (2.5-7 m from the camera)

Measurement, for every AI crack (damages_clean.geojson, EPSG:25832):

1. views: the 1-3 panoramas whose camera is 2.5-7 m (horizontal) from the crack, nearest first.
2. ortho image: the panorama (full resolution, 12288 x 6144) resampled onto the road surface of the LiDAR road
   cloud (0.25 m height grid) at 2 mm per pixel. The native panorama pixel at the crack (sqrt(tangential x radial))
   is recorded: ~3-4 mm at 4 m.
3. crack pixels: dark thin structures (black-hat, closing 160 mm) on plain asphalt (paint, curbs, the van left out).
4. opening: 2 x distance-to-background on the crack's medial ridge, median along the crack; median over the views.
5. edge breakage: share of the 0.15 m band each side of the crack that is dark broken texture.

Written into the GeoJSON: severity, severity_rule (thin / resolved / alligator / wide / broken / not_measured),
width_mm, native_mm, views, breakage, alligator_share. pci_section.py --ai-severity measured uses ``severity``.

With --reference (LiDAR360 DamageRegion.shp, field Severity) the AI severities are only COMPARED with the expert's
afterwards (severity_vs_expert.json); the expert's labels never change the AI severity.

Usage:
    python scripts/crack_severity.py --damages outputs/final/section2/damages/ai/damages_clean.geojson \
        --pano-dir "<panoramas>" --traj "<panoramas>/Export1_2_2.csv" --lidar-grid <lidar_road_grid.npz | las> \
        [--vehicle-mask vehicle_mask.png] [--reference DamageRegion.shp] [--debug-dir dir]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_road_masks import lidar_grid, read_poses  # noqa: E402

PX_MM = 2.0                  # ortho pixel (mm)
LIMITS_MM = (10.0, 75.0)     # ASTM D6433 longitudinal / transverse: low < 10 <= medium <= 75 < high
LEVELS = ("low", "medium", "high")


def imread(p, flag=cv2.IMREAD_GRAYSCALE):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def shape_key(geometry):
    """Cache name of a crack: its outline, not its number (numbers and outlines change between exports)."""
    return hashlib.sha1(json.dumps(geometry, sort_keys=True).encode()).hexdigest()[:16]


class Heights:
    """Road height from the LiDAR road grid; gaps filled with the median of the nearby cells."""

    def __init__(self, g):
        self.z, self.x0, self.y0, self.c = g["z"], float(g["x0"]), float(g["y0"]), float(g["cell"])

    def at(self, x, y):
        i = np.clip(((x - self.x0) / self.c).astype(int), 0, self.z.shape[1] - 1)
        j = np.clip(((y - self.y0) / self.c).astype(int), 0, self.z.shape[0] - 1)
        z = self.z[j, i]
        if np.isnan(z).any():
            jc, ic = int(np.median(j)), int(np.median(i))
            k = 8
            win = self.z[max(jc - k, 0):jc + k + 1, max(ic - k, 0):ic + k + 1]
            fill = np.nanmedian(win) if np.isfinite(win).any() else np.nan
            z = np.where(np.isnan(z), fill, z)
        return z


def ortho(pano, pose, heights, poly, max_dist, veh=None):
    """Top-down image (PX_MM) of the panorama on the road inside ``poly``; also valid mask and native px (mm)."""
    o, d, u, r = pose
    H, W = pano.shape[:2]
    disk = Point(o[0], o[1]).buffer(max_dist)
    part = poly.intersection(disk)
    if part.is_empty or part.area < 0.01:
        return None
    x0, y0, x1, y1 = part.buffer(0.05).bounds
    s = PX_MM / 1000.0
    nx, ny = int((x1 - x0) / s) + 1, int((y1 - y0) / s) + 1
    if nx * ny > 12e6:
        return None
    xs = x0 + (np.arange(nx) + 0.5) * s
    ys = y1 - (np.arange(ny) + 0.5) * s                         # row 0 = north
    X, Y = np.meshgrid(xs, ys)
    Z = heights.at(X.ravel(), Y.ravel()).reshape(X.shape)
    v = np.stack([X - o[0], Y - o[1], Z - o[2]], -1)
    cx, cy, cz = v @ r, v @ u, v @ d
    lon = np.arctan2(cx, cz)
    lat = np.arctan2(cy, np.hypot(cx, cz))
    mu = ((lon / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    mv = ((0.5 - lat / np.pi) * H - 0.5).astype(np.float32)
    img = cv2.remap(pano, mu, mv, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    inside = np.zeros((ny, nx), np.uint8)
    rings = [part] if part.geom_type == "Polygon" else list(getattr(part, "geoms", []))
    for p in rings:
        if p.geom_type != "Polygon":
            continue
        pts = np.stack([(np.asarray(p.exterior.xy[0]) - x0) / s, (y1 - np.asarray(p.exterior.xy[1])) / s], 1)
        cv2.fillPoly(inside, [np.round(pts).astype(np.int32)], 1)
    valid = inside.astype(bool) & np.isfinite(Z)
    if veh is not None:
        vh, vw = veh.shape
        vi = np.clip((mv / H * vh).astype(int), 0, vh - 1)
        vj = np.clip((mu / W * vw).astype(int), 0, vw - 1)
        valid &= veh[vi, vj] == 0
    slant = np.linalg.norm(v, axis=-1)
    hgt = np.maximum(-(Z - o[2]), 0.5)
    ang = 2 * np.pi / W
    native = slant * ang * np.sqrt(slant / hgt) * 1000.0        # geometric mean of tangential and radial size (mm)
    return img, valid, native


def measure(img, valid, native, min_ridge=40):
    """Median crack width (mm), ridge count, edge breakage of one ortho view, or None.

    Only plain asphalt is searched: paint, curbs, the van and other objects much brighter (or darker) than the
    asphalt around them are left out, so their edges are not taken for cracks.
    """
    if valid.sum() < 2000:
        return None
    g = cv2.GaussianBlur(img, (0, 0), max(0.6, float(np.median(native[valid])) / PX_MM / 2.5))
    # background: closing with a 160 mm disk at 1/4 scale; black-hat = background - image (dark thin structures)
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bgs = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    bg = cv2.resize(bgs, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    bh = np.clip(bg.astype(np.int16) - g.astype(np.int16), 0, 255).astype(np.float32)
    # plain asphalt: local background close to the asphalt level, nothing bright nearby
    level_ = float(np.median(bg[valid]))
    bright = (g > level_ + 45).astype(np.uint8)
    bright = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(bool)
    asphalt = valid & ~bright & (np.abs(bg.astype(np.float32) - level_) < 30) & (g > 12)
    if asphalt.sum() < 2000:
        return None
    vals = bh[asphalt]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    thr = max(7.0, med + 3.0 * mad)
    crack = ((bh > thr) & asphalt).astype(np.uint8)
    crack = cv2.morphologyEx(crack, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # keep long thin components: length >= 10 cm, mean width (area / half perimeter) <= 150 mm
    cnts, _ = cv2.findContours(crack, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    keep = np.zeros_like(crack)
    for c in cnts:
        area = cv2.contourArea(c)
        half_p = cv2.arcLength(c, True) / 2
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        if max(w, h) * PX_MM >= 100 and area > 20 and area / max(half_p, 1) * PX_MM <= 150:
            cv2.drawContours(keep, [c], -1, 1, cv2.FILLED)
    crack = keep.astype(bool) & (bh > thr)
    if crack.sum() < 100:
        return None
    dist = cv2.distanceTransform(crack.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = crack & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6) & (dist >= 1.0)
    if ridge.sum() < min_ridge:
        return None
    width = np.maximum(2.0 * dist[ridge] - 1.0, 1.0) * PX_MM
    # edge breakage: dark texture in a 0.15 m band each side of the crack, excluding the crack itself
    band = cv2.dilate(crack.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (151, 151))).astype(bool)
    band &= asphalt & ~cv2.dilate(crack.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    breakage = float((bh[band] > thr).mean()) if band.sum() > 500 else float("nan")
    return {"width_mm": float(np.median(width)), "width_p75_mm": float(np.percentile(width, 75)),
            "ridge": int(ridge.sum()), "native_mm": float(np.median(native[valid])), "breakage": breakage,
            "contrast": float(np.median(bh[crack])), "_crack": crack, "_bh": bh}


def level(width_mm, native_mm, breakage, alligator_share, thin_px=2.0, spalled=0.25, alligator=0.5):
    """(severity, reason) of one crack by the rule in the module docstring."""
    if np.isfinite(alligator_share) and alligator_share >= alligator:
        return "high", "alligator"
    if width_mm is not None and np.isfinite(width_mm):
        if width_mm > LIMITS_MM[1]:
            return "high", "wide"
        if np.isfinite(breakage) and breakage >= spalled:
            return "high", "broken"
        if width_mm < thin_px * native_mm:
            return "low", "thin"
        return "medium", "resolved"
    return "medium", "not_measured"


def alligator_shares(feats, detections_csv):
    """Share of the detector's crack boxes inside each crack polygon that are alligator_crack."""
    import pandas as pd
    d = pd.read_csv(detections_csv)
    d = d[(d.damage_type == "crack") & d.x.notna() & d.y.notna()]
    from shapely.geometry import Point
    pts = [Point(x, y) for x, y in zip(d.x, d.y)]
    tree = STRtree(pts)
    alg = (d.class_name == "alligator_crack").to_numpy()
    out = {}
    for i, f in enumerate(feats):
        if f["properties"].get("group") not in ("linear", "alligator"):
            continue
        hit = tree.query(shape(f["geometry"]), predicate="contains")
        out[i] = float(alg[hit].mean()) if len(hit) else float("nan")
    return out


def compare(ai_feats, ref_path, out):
    import os
    import geopandas as gpd
    ref = gpd.read_file(os.path.normpath(ref_path))   # //server/share paths need backslashes for GDAL
    tcol = "Damage Typ" if "Damage Typ" in ref else [c for c in ref.columns if "Type" in c][0]
    ref = ref[ref[tcol].astype(str).str.lower().str.contains("crack")].copy()
    ref["sev"] = ref["Severity"].astype(str).str.strip().str.lower()
    ref = ref[ref.sev.isin(LEVELS)]
    ai = [(shape(f["geometry"]), f["properties"]) for f in ai_feats
          if f["properties"].get("group") in ("linear", "alligator")]
    tree = STRtree([g for g, _ in ai])
    pairs = []
    for g, sev, meth in zip(ref.geometry, ref.sev, ref.get("Method", ["?"] * len(ref))):
        best, bo = None, 0.0
        for i in tree.query(g.buffer(0.5)):
            ov = ai[i][0].intersection(g.buffer(0.5)).area
            if ov > bo:
                best, bo = i, ov
        if best is not None and ai[best][1].get("severity"):
            pairs.append((sev, ai[best][1]["severity"], str(meth), float(g.area)))
    cm = Counter((a, b) for a, b, _, _ in pairs)
    agree = sum(cm[(k, k)] for k in LEVELS) / max(len(pairs), 1)
    within1 = sum(v for (a, b), v in cm.items() if abs(LEVELS.index(a) - LEVELS.index(b)) <= 1) / max(len(pairs), 1)
    by_len = {"expert": {k: float(ref.loc[ref.sev == k, "Length"].sum()) if "Length" in ref else None for k in LEVELS},
              "ai": {k: float(sum(p.get("length_m", 0) for _, p in ai if p.get("severity") == k)) for k in LEVELS}}
    # Cohen's kappa
    n = max(len(pairs), 1)
    pe = sum((sum(cm[(k, j)] for j in LEVELS) / n) * (sum(cm[(j, k)] for j in LEVELS) / n) for k in LEVELS)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    res = {"matched_reference_cracks": len(pairs),
           "confusion_expert_rows_ai_cols": {a: {b: cm[(a, b)] for b in LEVELS} for a in LEVELS},
           "agreement": round(agree, 3), "within_one_level": round(within1, 3), "cohen_kappa": round(kappa, 3),
           "length_m_by_severity": by_len,
           "by_method": {m: round(sum(1 for a, b, mm, _ in pairs if mm == m and a == b) /
                                  max(sum(1 for *_, mm, _ in pairs if mm == m), 1), 3)
                         for m in sorted({p[2] for p in pairs})}}
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--damages", required=True, help="damages_clean.geojson of the AI workflow (updated in place)")
    ap.add_argument("--pano-dir", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--lidar-grid", required=True, help="lidar_road_grid.npz (eval_road_masks.py) or the road LAS")
    ap.add_argument("--vehicle-mask")
    ap.add_argument("--reference", help="LiDAR360 DamageRegion.shp: compare the severities with the expert's")
    ap.add_argument("--min-dist", type=float, default=2.5)
    ap.add_argument("--max-dist", type=float, default=7.0)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--detections", help="detections.csv of the AI run (detector classes, for alligator cracking)")
    ap.add_argument("--thin-px", type=float, default=2.0, help="opening below this many panorama pixels = low")
    ap.add_argument("--alligator-share", type=float, default=0.5, help="share of alligator boxes that makes a crack high")
    ap.add_argument("--spalled", type=float, default=0.25, help="edge breakage share that makes a crack high")
    ap.add_argument("--out", help="write here instead of updating --damages")
    ap.add_argument("--debug-dir")
    ap.add_argument("--cache-dir", help="keep the ortho views here (re-runs then skip the panoramas)")
    a = ap.parse_args()

    gj = json.loads(Path(a.damages).read_text(encoding="utf-8"))
    feats = gj["features"]
    poses = read_poses(a.traj)
    if a.lidar_grid.endswith(".npz"):
        g = {k: v for k, v in np.load(a.lidar_grid).items()}
    else:
        g = lidar_grid(a.lidar_grid)
    heights = Heights(g)
    veh = imread(a.vehicle_mask) if a.vehicle_mask else None
    if veh is not None:
        veh = (veh > 127).astype(np.uint8)

    names = sorted(poses)
    origins = np.array([poses[n][0][:2] for n in names])
    plan = defaultdict(list)                                    # pano -> [feature index]
    for i, f in enumerate(feats):
        if f["properties"].get("group") not in ("linear", "alligator"):
            continue
        poly = shape(f["geometry"])
        c = np.array(poly.centroid.coords[0])
        dd = np.hypot(*(origins - c).T)
        order = [k for k in np.argsort(dd) if a.min_dist <= dd[k] <= a.max_dist][: a.views]
        for k in order:
            plan[names[k]].append(i)

    meas = defaultdict(list)
    dbg = []
    if a.cache_dir:
        os.makedirs(a.cache_dir, exist_ok=True)
    for n_done, name in enumerate(sorted(plan)):
        stem = os.path.splitext(name)[0]
        keys = {i: os.path.join(a.cache_dir, f"{shape_key(feats[i]['geometry'])}_{stem}.npz") if a.cache_dir else None
                for i in plan[name]}
        pano = vm = None
        if not all(k and os.path.exists(k) for k in keys.values()):
            pano = imread(os.path.join(a.pano_dir, name))
            if pano is None:
                continue
            vm = cv2.resize(veh, (pano.shape[1] // 8, pano.shape[0] // 8), interpolation=cv2.INTER_NEAREST) if veh is not None else None
        for i in plan[name]:
            k = keys[i]
            if k and os.path.exists(k):
                z = np.load(k)
                if not z["ok"]:
                    continue
                o = (z["img"], z["valid"], z["native"].astype(np.float32))
            else:
                o = ortho(pano, poses[name], heights, shape(feats[i]["geometry"]), a.max_dist, vm)
                if k:
                    if o is None:
                        np.savez(k, ok=False)
                    else:
                        np.savez_compressed(k, ok=True, img=o[0], valid=o[1], native=o[2].astype(np.float16))
                if o is None:
                    continue
            m = measure(*o)
            if m is None:
                continue
            meas[i].append({kk: v for kk, v in m.items() if not kk.startswith("_")})
            if a.debug_dir and len(dbg) < 400:
                dbg.append((i, name, o[0], m["_crack"], m["width_mm"]))
        if (n_done + 1) % 20 == 0:
            print(f"{n_done + 1}/{len(plan)} panoramas", flush=True)

    count = Counter()
    shares = alligator_shares(feats, a.detections) if a.detections else {}
    for i, f in enumerate(feats):
        pr = f["properties"]
        if pr.get("group") not in ("linear", "alligator"):
            continue
        ms = meas.get(i, [])
        al = shares.get(i, float("nan"))
        w = nat = br = None
        if ms:
            w = float(np.median([m["width_mm"] for m in ms]))
            nat = float(np.median([m["native_mm"] for m in ms]))
            brs = [m["breakage"] for m in ms if np.isfinite(m["breakage"])]
            br = float(np.median(brs)) if brs else float("nan")
        sev, why = level(w, nat if nat else np.nan, br if br is not None else np.nan, al, a.thin_px, a.spalled,
                         a.alligator_share)
        pr.update(severity=sev, severity_rule=why, width_mm=None if w is None else round(w, 1),
                  native_mm=None if nat is None else round(nat, 1), views=len(ms),
                  breakage=None if br is None or not np.isfinite(br) else round(br, 3),
                  alligator_share=None if not np.isfinite(al) else round(al, 2))
        count[sev] += 1
        count["rule_" + why] += 1
    out = a.out or a.damages
    Path(out).write_text(json.dumps(gj), encoding="utf-8")
    widths = [f["properties"]["width_mm"] for f in feats if f["properties"].get("width_mm")]
    summary = {"cracks": sum(count[k] for k in LEVELS), "severity": dict(count),
               "width_mm_percentiles_5_25_50_75_95": np.percentile(widths, [5, 25, 50, 75, 95]).round(1).tolist() if widths else None,
               "native_mm_median": float(np.median([f["properties"]["native_mm"] for f in feats if f["properties"].get("native_mm")] or [np.nan])),
               "rule": {"thin_px": a.thin_px, "alligator_share": a.alligator_share, "spalled": a.spalled,
                        "wide_mm": LIMITS_MM[1]},
               "length_m": {k: round(sum(f["properties"].get("length_m", 0) for f in feats
                                         if f["properties"].get("severity") == k
                                         and f["properties"].get("group") in ("linear", "alligator")), 1) for k in LEVELS}}
    print(json.dumps(summary, indent=1))
    side = Path(out).with_name("crack_severity.json")
    if a.reference:
        summary["vs_expert"] = compare(feats, a.reference, Path(out).with_name("severity_vs_expert.json"))
        print(json.dumps(summary["vs_expert"], indent=1))
    side.write_text(json.dumps(summary, indent=1), encoding="utf-8")

    if a.debug_dir and dbg:
        os.makedirs(a.debug_dir, exist_ok=True)
        dbg.sort(key=lambda t: t[4])
        pick = [dbg[int(k)] for k in np.linspace(0, len(dbg) - 1, min(12, len(dbg)))]
        tiles = []
        for i, name, img, crack, w in pick:
            col = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            col[crack] = (0.5 * col[crack] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            sc = 500 / max(col.shape[:2])
            col = cv2.resize(col, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            canvas = np.full((540, 520, 3), 255, np.uint8)
            canvas[30:30 + col.shape[0], 10:10 + col.shape[1]] = col
            cv2.putText(canvas, f"#{feats[i]['properties']['num']} {w:.0f} mm {level(w, 3.4, np.nan, np.nan)[0]}", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            tiles.append(canvas)
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)])
        cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(os.path.join(a.debug_dir, "crack_width_samples.jpg"))


if __name__ == "__main__":
    main()
