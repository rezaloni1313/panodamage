"""Keep damages on the road only, point by point, with the per-panorama road masks.

The older filter (``gis.load_run_detections``) keeps a detection when half of its panorama box is
road. A long crack box that reaches the sidewalk passes as a whole, so crack lines on the sidewalk
or beyond the curb reach the map. Here every crack line is checked point by point in the panorama
it was detected in: its ground points (camera height below the camera) are projected into that
panorama and looked up in its road mask; only the runs of points on the road are kept.

Point damages (potholes, manholes) are checked in every panorama that sees them from ``dmin`` to
``dmax`` metres: the share of their points on the road, averaged over those panoramas.

Road masks: 255 road, 0 not road, 128 unseen (survey vehicle); unseen counts as not road.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .autolabel import world_to_pano

ROAD = 191


def read_mask(path: str | Path) -> Optional[np.ndarray]:
    import cv2
    p = Path(path)
    if not p.exists():
        return None
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE) > ROAD


def on_road(xy: np.ndarray, pose: Dict[str, float], road: np.ndarray, camera_height: float) -> np.ndarray:
    """bool per ground point (x, y): inside the road mask of the panorama taken at ``pose``."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    pts = np.c_[xy, np.full(len(xy), pose["z"] - camera_height)]
    mh, mw = road.shape
    u, v, _ = world_to_pano(pts, pose, mw, mh)
    ui = np.clip(np.floor(u).astype(int) % mw, 0, mw - 1)
    vi = np.clip(np.floor(v).astype(int), 0, mh - 1)
    return road[vi, ui]


def _densify(line: np.ndarray, step: float) -> np.ndarray:
    line = np.asarray(line, float)[:, :2]
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def clip_lines(lines: Sequence[np.ndarray], pose: Dict[str, float], road: np.ndarray, camera_height: float,
               step: float = 0.05, min_len: float = 0.3) -> List[np.ndarray]:
    """the parts of crack lines (world x, y) that lie on the road, runs shorter than ``min_len`` dropped."""
    out = []
    for ln in lines:
        if len(ln) < 2:
            continue
        pts = _densify(ln, step)
        ok = on_road(pts, pose, road, camera_height)
        # runs of consecutive on-road points
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            run = pts[s:e]
            if len(run) >= 2 and np.hypot(*np.diff(run, axis=0).T).sum() >= min_len:
                out.append(run)
    return out


def polygon_points(poly, spacing: float = 0.1) -> np.ndarray:
    """points inside a shapely polygon (its centroid when it is smaller than ``spacing``)."""
    from shapely import contains_xy
    minx, miny, maxx, maxy = poly.bounds
    X, Y = np.meshgrid(np.arange(minx, maxx + spacing, spacing), np.arange(miny, maxy + spacing, spacing))
    m = contains_xy(poly, X, Y)
    pts = np.c_[X[m], Y[m]]
    return pts if len(pts) else np.array([[poly.centroid.x, poly.centroid.y]])


def road_share(poly, frames: Sequence[tuple], camera_height: float, dmin: float = 2.0, dmax: float = 12.0) -> Optional[float]:
    """mean share of the polygon's points on the road, over the panoramas (pose, road) that see it
    between ``dmin`` and ``dmax`` metres; None when no panorama sees it."""
    pts = polygon_points(poly)
    c = pts.mean(0)
    shares = []
    for pose, road in frames:
        d = float(np.hypot(c[0] - pose["x"], c[1] - pose["y"]))
        if dmin <= d <= dmax:
            shares.append(on_road(pts, pose, road, camera_height).mean())
    return float(np.mean(shares)) if shares else None
