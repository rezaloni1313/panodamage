"""Result figures of one section for the paper (traditional vs AI workflow).

  fig1_road_mask.png       one panorama and its road mask
  fig2_damage_maps.png     the two damage maps (damage_pipeline.py damage-map --paper), traditional above AI
  fig3_pci_map.png         PCI per sample unit on the road, traditional (LiDAR360) above AI, 4 condition classes
  fig4_severity_map.png    severity of every crack on the road, expert above, AI workflow below
  fig5_damage_photos.png   damages found by the AI workflow, crops of the panoramas around the detections
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import sys  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from panodamage import pci  # noqa: E402

# 4-class condition scale: 0-40 more degraded (red), 40-65 degraded (orange), 65-80 moderate (yellow), 80-100 good
CLASSES = [(lo, name, col, hi) for (lo, name, col), hi in zip(pci.CONDITION_CLASSES, (100, 80, 65, 40))]
pci_colour = pci.condition_colour


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def fig_road_mask(pano, mask, out, crop=(0.38, 0.72)):
    """Panorama and its road mask (road green, not road red, unseen part of the panorama not coloured)."""
    img = imread(pano)
    m = imread(mask, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape[:2]
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    over = img.copy()
    road = m == 255
    over[road] = (0.5 * over[road] + 0.5 * np.array([60, 200, 60])).astype(np.uint8)
    below = (np.arange(h) + 0.5)[:, None] > h / 2                                            # ground only
    nroad = (m == 0) & below
    over[nroad] = (0.5 * over[nroad] + 0.5 * np.array([40, 40, 215])).astype(np.uint8)       # BGR red
    y0, y1 = int(crop[0] * h), int(crop[1] * h)
    fig, ax = plt.subplots(2, 1, figsize=(14, 5.6))
    ax[0].imshow(img[y0:y1, :, ::-1]); ax[0].set_title("(a) Panorama (equirectangular, lower part)", loc="left")
    ax[1].imshow(over[y0:y1, :, ::-1]); ax[1].set_title("(b) Road mask", loc="left")
    for a_ in ax:
        a_.axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=(60 / 255, 200 / 255, 60 / 255), label="Road"),
                        Patch(color=(215 / 255, 40 / 255, 40 / 255), label="Not road"),
                        Patch(facecolor="white", edgecolor="0.5", label="Not seen / above the horizon")],
               loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out, dpi=200); plt.close(fig)


def _crop_43(img, box, margin=0.6, min_w=700):
    """4:3 crop around a box (pixel coordinates of the equirectangular panorama)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cw = max((x2 - x1) * (1 + 2 * margin), (y2 - y1) * (1 + 2 * margin) * 4 / 3, min_w)
    ch = cw * 3 / 4
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X0 = int(np.clip(cx - cw / 2, 0, max(w - cw, 0))); Y0 = int(np.clip(cy - ch / 2, 0, max(h - ch, 0)))
    X1, Y1 = int(min(X0 + cw, w)), int(min(Y0 + ch, h))
    return img[Y0:Y1, X0:X1].copy(), X0, Y0


def final_only(dets, damages):
    """Detections that belong to a final damage: position inside a final crack, or within 1 m of a final manhole.
    Raw detections the export removed (off the road, on parked cars) must not reach the figure."""
    import json

    import shapely
    from shapely.geometry import shape
    feats = json.loads(Path(damages).read_text(encoding="utf-8"))["features"]
    geo = {"crack": [], "manhole": [], "pothole": []}
    for f in feats:
        geo[{"linear": "crack", "alligator": "crack"}.get(f["properties"]["group"], f["properties"]["group"])].append(
            shape(f["geometry"]))
    d = dets[dets.x.notna() & dets.y.notna() & (dets.distance_m <= 12)]
    pts = shapely.points(d.x.to_numpy(float), d.y.to_numpy(float))
    keep = np.zeros(len(d), bool)
    for typ, gs in geo.items():
        if gs:
            keep |= (d.damage_type == typ).to_numpy() & shapely.dwithin(pts, shapely.union_all(gs), 0.0 if typ == "crack" else 1.0)
    return d[keep]


def fig_damage_photos(pano_dir, dets, out, n_crack=5, n_manhole=1):
    """Article-style grid of damages found by the AI workflow: crops of the panoramas around the detection box,
    one damage per frame, highest scores first; cracks of every type are labelled "Crack"."""
    d = dets.copy()
    d["label"] = np.where(d.damage_type == "crack", "Crack", d.class_name.str.capitalize())
    frames = sorted(d.image.unique())
    d["frame"] = d.image.map({f: i for i, f in enumerate(frames)})
    first = imread(os.path.join(pano_dir, frames[0]))
    H, W = first.shape[:2]
    # clear examples: not touching the vehicle / unseen bottom, not huge boxes, not too small to see
    ok = (d.y2 < 0.74 * H) & ((d.x2 - d.x1) < 0.12 * W) & ((d.y2 - d.y1) < 0.10 * H) & ((d.x2 - d.x1) > 0.012 * W) \
        & (d.x1 > 0.03 * W) & (d.x2 < 0.97 * W)          # not cut by the left/right seam of the panorama
    d = d[ok]
    pick = []
    for lab, n in (("Crack", n_crack), ("Manhole", n_manhole)):
        sub = d[d.label == lab].sort_values("score", ascending=False)
        for _, r in sub.iterrows():
            if len([p for p in pick if p.label == lab]) >= n:
                break
            if any(abs(r.frame - p.frame) < 5 for p in pick):     # different places along the road
                continue
            pick.append(r)
    if not pick:
        return
    cols = 3
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.75 * rows))
    axes = np.atleast_1d(axes).ravel()
    colours = {"Crack": (40, 40, 230), "Manhole": (200, 150, 0)}
    for k, (ax, r) in enumerate(zip(axes, pick)):
        img = imread(os.path.join(pano_dir, r.image))
        crop, X0, Y0 = _crop_43(img, (r.x1, r.y1, r.x2, r.y2), margin=0.45, min_w=600)
        t = max(3, crop.shape[1] // 250)
        cv2.rectangle(crop, (int(r.x1 - X0), int(r.y1 - Y0)), (int(r.x2 - X0), int(r.y2 - Y0)),
                      colours.get(r.label, (40, 40, 230)), t)
        ax.imshow(crop[:, :, ::-1])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"({chr(97 + k)}) {r.label}, score {r.score:.2f}", fontsize=10)
    for ax in axes[len(pick):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig)


def fig_maps(trad_png, ai_png, out):
    a, b = imread(trad_png), imread(ai_png)
    w = max(a.shape[1], b.shape[1])
    pad = lambda x: cv2.copyMakeBorder(x, 0, 0, 0, w - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    sep = np.full((30, w, 3), 255, np.uint8)
    cv2.imencode(".png", np.vstack([pad(a), sep, pad(b)]))[1].tofile(out)


def fig_pci_map(units, out, traj=None):
    """PCI class strip: one row per workflow, one cell per sample unit (in order along the road)."""
    rows = [("pci_lidar360", "Traditional workflow\n(LiDAR MMS + expert)"),
            ("pci_ai", "AI workflow\n(panoramas + YOLO)")]
    u = units.reset_index(drop=True)
    n = len(u)
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * n + 3.5), 3.0))
    for r, (col, _) in enumerate(rows):
        for i, p in enumerate(u[col]):
            ax.add_patch(plt.Rectangle((i, -r - 1), 0.96, 0.9, facecolor=pci_colour(p), edgecolor="#444444", lw=0.6))
            ax.text(i + 0.48, -r - 0.55, f"{p:.0f}", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.1, n); ax.set_ylim(-len(rows) - 0.1, 0.35)
    ax.set_yticks([-r - 0.55 for r in range(len(rows))], [t for _, t in rows], fontsize=9)
    ax.set_xticks(np.arange(n) + 0.48, [f"{a}\n{b:.0f} m2" for a, b in zip(u.unit_id, u.area_m2)], fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("PCI class per sample unit (in order along the road)", loc="left")
    hand = [Patch(facecolor=c, edgecolor="#444444", label=f"{nm} ({lo}-{hi})") for lo, nm, c, hi in CLASSES]
    fig.legend(handles=hand, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(out, dpi=200); plt.close(fig)


def fig_pci_units(units, out):
    u = units.reset_index(drop=True)
    x = np.arange(len(u))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for lo, name, c, hi in CLASSES:
        ax.axhspan(lo, hi, color=c, alpha=0.22, lw=0)
        ax.text(1.005, (lo + hi) / 2, name, ha="left", va="center", fontsize=9, color="#333333",
                transform=ax.get_yaxis_transform())
    ax.plot(x, u.pci_lidar360, "s-", color="#1f4e9c", ms=8, lw=1.2, label="Traditional workflow (LiDAR MMS + expert)")
    ax.plot(x, u.pci_ai, "o-", color="#111111", ms=8, lw=1.2, label="AI workflow (panoramas + YOLO)")
    ax.set_xticks(x, [f"{a}\n{b:.0f} m2" for a, b in zip(u.unit_id, u.area_m2)], fontsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel("PCI"); ax.set_xlim(-0.6, len(u) - 0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8, ncol=2, frameon=False)
    ax.set_title("PCI per sample unit", loc="left")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pano"); ap.add_argument("--mask"); ap.add_argument("--detections")
    ap.add_argument("--pano-dir", help="panorama folder, for the damage photos (fig5)")
    ap.add_argument("--damages", help="final AI damages_clean.geojson: fig5 then shows only detections kept in it")
    ap.add_argument("--map-trad"); ap.add_argument("--map-ai")
    ap.add_argument("--pci-units"); ap.add_argument("--traj")
    ap.add_argument("--class-strip", action="store_true", help="also the older PCI class strip and per-unit chart")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.pano:
        fig_road_mask(a.pano, a.mask, os.path.join(a.out_dir, "fig1_road_mask.png"))
    if a.detections and a.pano_dir:
        dets = pd.read_csv(a.detections)
        if a.damages:
            dets = final_only(dets, a.damages)
        fig_damage_photos(a.pano_dir, dets, os.path.join(a.out_dir, "fig5_damage_photos.png"))
    if a.map_trad:
        fig_maps(a.map_trad, a.map_ai, os.path.join(a.out_dir, "fig2_damage_maps.png"))
    if a.pci_units:
        u = gpd.read_file(a.pci_units)
        traj = None
        if a.traj:
            t = pd.read_csv(a.traj, sep=None, engine="python")
            cx = [c for c in t.columns if c.strip().lower() in ("x", "easting", "e", "lon_x")]
            cy = [c for c in t.columns if c.strip().lower() in ("y", "northing", "n", "lat_y")]
            if cx and cy:
                traj = t[[cx[0], cy[0]]].to_numpy(float)
        if a.class_strip:
            fig_pci_map(u, os.path.join(a.out_dir, "fig3_pci_classes.png"), traj)
            fig_pci_units(u, os.path.join(a.out_dir, "fig4_pci_units.png"))
        # section folder = <section>/pci/pci_units.geojson -> <section>
        from pci_styles import severity_map, unit_map
        sec = Path(a.pci_units).resolve().parents[1]
        unit_map(sec, Path(a.out_dir) / "fig3_pci_map.png")
        severity_map(sec, Path(a.out_dir) / "fig4_severity_map.png")


if __name__ == "__main__":
    main()
