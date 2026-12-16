"""Grid-cell comparison of an AI damage map with a reference (LiDAR / expert) map.

Counting objects depends on how detections are merged and how the expert split
polygons; a grid does not. The road surface seen by the camera is cut into
square cells (e.g. 0.5 m or 1 m). A cell is "reference damaged" if any reference
polygon touches it and "detected" if any detection footprint (or centre point)
touches it. Precision, recall, F1 and IoU are computed over road cells only.

Road domain: every panorama's road mask (255 road / 0 not / 128 unseen) is
projected onto the ground plane (camera height below the camera) up to
``max_range_m``; a cell is road if more of its projected pixels were road than
not road. Cells never seen are left out.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .autolabel import camera_axes

FINE = 0.05  # m, rasterisation resolution before pooling to cells


class Grid:
    def __init__(self, xy: np.ndarray, cell: float, pad: float = 12.0):
        self.cell = cell
        self.x0, self.y0 = xy.min(0) - pad
        x1, y1 = xy.max(0) + pad
        self.k = int(round(cell / FINE))
        self.nx = int(np.ceil((x1 - self.x0) / cell))
        self.ny = int(np.ceil((y1 - self.y0) / cell))

    def cell_index(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        i = np.floor((pts[:, 0] - self.x0) / self.cell).astype(int)
        j = np.floor((pts[:, 1] - self.y0) / self.cell).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return i[ok], j[ok]

    def rasterize(self, polygons: Iterable[np.ndarray], points: Optional[np.ndarray] = None,
                  lines: Iterable[np.ndarray] = ()) -> np.ndarray:
        """Cells touched by any polygon, polyline or point -> bool (ny, nx)."""
        fine = np.zeros((self.ny * self.k, self.nx * self.k), np.uint8)
        pl = [np.round((np.asarray(ln, float)[:, :2] - [self.x0, self.y0]) / FINE).astype(np.int32) for ln in lines if len(ln) >= 2]
        if pl:
            cv2.polylines(fine, pl, False, 1, 1)
        polys = []
        for p in polygons:
            p = np.asarray(p, float)[:, :2]
            if len(p) < 3:
                continue
            q = np.round((p - [self.x0, self.y0]) / FINE).astype(np.int32)
            polys.append(q)
        if polys:
            cv2.fillPoly(fine, polys, 1)
            cv2.polylines(fine, polys, True, 1, 1)  # thin polygons still touch their cells
        out = fine.reshape(self.ny, self.k, self.nx, self.k).max(axis=(1, 3)).astype(bool)
        if points is not None and len(points):
            i, j = self.cell_index(np.asarray(points, float)[:, :2])
            out[j, i] = True
        return out


def project_road_mask(road_mask: np.ndarray, pose: Dict[str, float], camera_height: float,
                      max_range_m: float = 10.0, step: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Ground points (N, 2) seen in one panorama and whether each is road (255) or not road (0).
    Unseen (128) pixels are skipped."""
    mh, mw = road_mask.shape
    vv, uu = np.mgrid[mh // 2 + 1: mh: step, 0: mw: step]
    vals = road_mask[vv, uu]
    keep = vals != 128
    uu, vv, vals = uu[keep], vv[keep], vals[keep]
    lon = (uu + 0.5) / mw * 2 * np.pi - np.pi
    lat = np.pi / 2 - (vv + 0.5) / mh * np.pi
    d_cam = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], 1)
    r, up, f = camera_axes(pose)
    d = d_cam[:, :1] * r + d_cam[:, 1:2] * up + d_cam[:, 2:3] * f  # ENU
    t = -camera_height / np.minimum(d[:, 2], -1e-6)
    ground = np.array([pose["x"], pose["y"]]) + d[:, :2] * t[:, None]
    ok = (d[:, 2] < -0.02) & (t * np.hypot(d[:, 0], d[:, 1]) <= max_range_m)
    return ground[ok], vals[ok] > 191


def road_domain(grid: Grid, frames: Sequence[Tuple[np.ndarray, Dict[str, float]]], camera_height: float,
                max_range_m: float = 10.0) -> np.ndarray:
    votes = np.zeros((grid.ny, grid.nx), np.int32)
    seen = np.zeros((grid.ny, grid.nx), np.int32)
    for mask, pose in frames:
        g, is_road = project_road_mask(mask, pose, camera_height, max_range_m)
        i, j = grid.cell_index(g)
        ok = (np.floor((g[:, 0] - grid.x0) / grid.cell) >= 0)  # cell_index already filters; recompute road flags
        gi = np.floor((g[:, 0] - grid.x0) / grid.cell).astype(int)
        gj = np.floor((g[:, 1] - grid.y0) / grid.cell).astype(int)
        ok = (gi >= 0) & (gi < grid.nx) & (gj >= 0) & (gj < grid.ny)
        np.add.at(seen, (gj[ok], gi[ok]), 1)
        np.add.at(votes, (gj[ok], gi[ok]), np.where(is_road[ok], 1, -1))
    return (seen > 0) & (votes > 0)


def cell_scores(det: np.ndarray, ref: np.ndarray, domain: np.ndarray) -> Dict[str, float]:
    d, r = det & domain, ref & domain
    tp = int((d & r).sum()); fp = int((d & ~r).sum()); fn = int((~d & r).sum())
    p = tp / (tp + fp) if tp + fp else None
    rc = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * rc / (p + rc) if p and rc else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else None
    return {"road_cells": int(domain.sum()), "ref_cells": int(r.sum()), "det_cells": int(d.sum()), "tp": tp,
            "precision": p, "recall": rc, "F1": f1, "IoU": iou}
