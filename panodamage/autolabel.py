"""Automatic panorama labels from a GIS damage layer + mobile-mapping trajectory.

Every reference polygon (3-D, PolygonZ, in the trajectory's projected CRS) is
projected into each panorama with the camera's full orientation (Direction +
Up vectors of the trajectory export), giving YOLO-segment labels at panorama
level. ``panodamage prepare`` then cuts them into perspective-view tiles like
any hand-made label set, so no manual annotation is needed to fine-tune on
your own imagery.

Reference labels are mapped to the model's classes; generic "Crack" polygons
are split into longitudinal / transverse / alligator by their shape and their
orientation relative to the driving direction.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .panorama import densify_polygon, lonlat_to_pano


def camera_axes(pose: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, forward) unit vectors in ENU from the trajectory Direction / Up vectors."""
    f = np.array([pose["dir_e"], pose["dir_n"], pose["dir_h"]], dtype=np.float64)
    f /= np.linalg.norm(f)
    u = np.array([pose["up_e"], pose["up_n"], pose["up_h"]], dtype=np.float64)
    u -= (u @ f) * f
    u /= np.linalg.norm(u)
    return np.cross(f, u), u, f


def world_to_pano(points: np.ndarray, pose: Dict[str, float], width: int, height: int):
    """ENU world points (N, 3) -> panorama pixels (u, v) and horizontal distance (m)."""
    r, up, f = camera_axes(pose)
    v = np.asarray(points, dtype=np.float64) - np.array([pose["x"], pose["y"], pose["z"]])
    x, y, z = v @ r, v @ up, v @ f
    lon = np.arctan2(x, z)
    lat = np.arctan2(y, np.hypot(x, z))
    u, vv = lonlat_to_pano(lon, lat, width, height)
    return u, vv, np.hypot(v[:, 0], v[:, 1])


def crack_subtype(ring_xy: np.ndarray, heading_deg: float) -> str:
    """longitudinal / transverse / alligator from polygon shape and orientation."""
    pts = ring_xy - ring_xy.mean(0)
    evals, evecs = np.linalg.eigh(np.cov(pts.T))
    major = evecs[:, -1]
    elong = np.sqrt(evals[-1] / max(evals[0], 1e-9))
    h = np.radians(heading_deg)
    along = abs(major @ np.array([np.sin(h), np.cos(h)]))  # |cos| of angle to driving direction
    if elong < 2.5:
        return "alligator_crack"
    return "longitudinal_crack" if along > np.cos(np.radians(45)) else "transverse_crack"


def map_reference_label(label: str, ring_xy: np.ndarray, heading_deg: float) -> Optional[str]:
    lab = label.lower()
    if "alligator" in lab:
        return "alligator_crack"
    if "longitudinal" in lab:
        return "longitudinal_crack"
    if "transverse" in lab:
        return "transverse_crack"
    if "crack" in lab:
        return crack_subtype(ring_xy, heading_deg)
    if "pothole" in lab:
        return "pothole"
    if "manhole" in lab:
        return "manhole"
    return None  # repair / patching: not a damage class


def pano_labels_from_reference(
    refs: Sequence[Dict],
    pose: Dict[str, float],
    width: int,
    height: int,
    class_names: Sequence[str],
    min_range_m: float = 2.5,
    max_range_m: float = 15.0,
    mask: Optional[np.ndarray] = None,
    max_masked: float = 0.15,
    default_ground_z: Optional[float] = None,
) -> List[Tuple[int, np.ndarray]]:
    """Reference polygons visible in one panorama -> [(class_id, polygon_px)]."""
    out = []
    for ref in refs:
        ring = ref["rings"][0]
        if ring.shape[0] < 3:
            continue
        centre = ring.mean(0)
        dist = float(np.hypot(centre[0] - pose["x"], centre[1] - pose["y"]))
        if not (min_range_m <= dist <= max_range_m):
            continue
        name = map_reference_label(ref["label"], ring, pose.get("heading", 0.0))
        if name is None or name not in class_names:
            continue
        z = ref["z"][0] if ref.get("z") is not None else np.full(len(ring), default_ground_z)
        pts3 = np.column_stack([ring, z])
        # Densify in world space so straight road edges follow the panorama's curvature.
        dense = densify_polygon(pts3, step=0.1)  # works in 3-D: heights interpolate along edges
        u, v, _ = world_to_pano(dense, pose, width, height)
        # Unwrap around the 360° seam; skip polygons that straddle it.
        u = np.where(u - u[0] > width / 2, u - width, np.where(u[0] - u > width / 2, u + width, u))
        if u.min() < 0 or u.max() >= width:
            continue
        if mask is not None:
            mh, mw = mask.shape
            mu = np.clip((u / width * mw).astype(int), 0, mw - 1)
            mv = np.clip((v / height * mh).astype(int), 0, mh - 1)
            if mask[mv, mu].mean() > max_masked:
                continue
        out.append((list(class_names).index(name), np.column_stack([u, v])))
    return out
