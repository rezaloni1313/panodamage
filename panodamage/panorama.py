"""Equirectangular (360°) panorama geometry.

Road damage in a 360° panorama is heavily distorted: the road surface sits in
the lower hemisphere, where equirectangular projection stretches objects
horizontally.  Detectors trained on normal photos perform poorly on it, so we
re-project the panorama into a set of undistorted *perspective views* (virtual
pinhole cameras looking down at the road), detect in each view, and map the
results back to panorama coordinates.

Conventions
-----------
* Panorama pixel (u, v): u in [0, W) left->right, v in [0, H) top->bottom.
* Longitude ``lon`` in [-pi, pi): 0 at the image centre, positive to the right.
* Latitude ``lat`` in [-pi/2, pi/2]: positive up, 0 at the horizon.
* World frame: x right, y up, z forward (lon = 0, lat = 0).
* A view has ``yaw`` (rotation about y, positive to the right) and ``pitch``
  (positive looking up).  Road views therefore use a negative pitch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Pixel <-> sphere
# ---------------------------------------------------------------------------


def pano_to_lonlat(u: np.ndarray, v: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Panorama pixel coordinates -> (lon, lat) in radians."""
    lon = (np.asarray(u, dtype=np.float64) / width - 0.5) * 2.0 * np.pi
    lat = (0.5 - np.asarray(v, dtype=np.float64) / height) * np.pi
    return lon, lat


def lonlat_to_pano(lon: np.ndarray, lat: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """(lon, lat) in radians -> panorama pixel coordinates (u wrapped to [0, W))."""
    u = (np.asarray(lon) / (2.0 * np.pi) + 0.5) * width
    v = (0.5 - np.asarray(lat) / np.pi) * height
    return np.mod(u, width), v


def lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """(lon, lat) -> unit direction vectors, shape (..., 3)."""
    cl = np.cos(lat)
    return np.stack([cl * np.sin(lon), np.sin(lat), cl * np.cos(lon)], axis=-1)


def xyz_to_lonlat(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Direction vectors (..., 3) -> (lon, lat)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    norm = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz = xyz / np.maximum(norm, 1e-12)
    lon = np.arctan2(xyz[..., 0], xyz[..., 2])
    lat = np.arcsin(np.clip(xyz[..., 1], -1.0, 1.0))
    return lon, lat


def rotation_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Camera-to-world rotation R = Ry(yaw) @ Rx(pitch) @ Rz(roll)."""
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    # Positive pitch rotates the forward axis (0,0,1) towards +y (up).
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


# ---------------------------------------------------------------------------
# Perspective views
# ---------------------------------------------------------------------------


@dataclass
class PerspectiveView:
    """A virtual pinhole camera placed at the panorama centre."""

    yaw: float
    pitch: float
    fov: float = 90.0  # horizontal field of view in degrees
    width: int = 1024
    height: int = 1024
    roll: float = 0.0
    name: str = ""
    _R: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._R = rotation_matrix(self.yaw, self.pitch, self.roll)
        if not self.name:
            self.name = f"y{self.yaw:+.0f}_p{self.pitch:+.0f}"

    # -- intrinsics ---------------------------------------------------------
    @property
    def focal(self) -> float:
        return 0.5 * self.width / np.tan(np.deg2rad(self.fov) / 2.0)

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    @property
    def R(self) -> np.ndarray:
        return self._R

    # -- view pixel <-> world ray ------------------------------------------
    def pixel_to_ray(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """View pixel -> unit world ray (..., 3)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        d = np.stack([(x - self.cx) / self.focal, -(y - self.cy) / self.focal, np.ones_like(x)], axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ self._R.T

    def ray_to_pixel(self, rays: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World rays (..., 3) -> view pixel (x, y) plus mask of rays in front of the camera."""
        cam = np.asarray(rays, dtype=np.float64) @ self._R  # == (R^T @ ray^T)^T
        z = cam[..., 2]
        front = z > 1e-6
        zs = np.where(front, z, 1.0)
        x = self.focal * cam[..., 0] / zs + self.cx
        y = -self.focal * cam[..., 1] / zs + self.cy
        return x, y, front

    # -- panorama <-> view --------------------------------------------------
    def view_to_pano(self, x: np.ndarray, y: np.ndarray, pano_w: int, pano_h: int) -> Tuple[np.ndarray, np.ndarray]:
        lon, lat = xyz_to_lonlat(self.pixel_to_ray(x, y))
        return lonlat_to_pano(lon, lat, pano_w, pano_h)

    def pano_to_view(self, u: np.ndarray, v: np.ndarray, pano_w: int, pano_h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lon, lat = pano_to_lonlat(u, v, pano_w, pano_h)
        x, y, front = self.ray_to_pixel(lonlat_to_xyz(lon, lat))
        # Pixel centres span [0, W-1]; the image itself covers [-0.5, W-0.5].
        inside = front & (x >= -0.5) & (x <= self.width - 0.5) & (y >= -0.5) & (y <= self.height - 0.5)
        return x, y, inside

    def remap_tables(self, pano_w: int, pano_h: int) -> Tuple[np.ndarray, np.ndarray]:
        """cv2.remap lookup tables that sample the panorama into this view."""
        xs, ys = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        u, v = self.view_to_pano(xs, ys, pano_w, pano_h)
        return u.astype(np.float32), v.astype(np.float32)

    def render(self, pano: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        """Render the perspective view from an equirectangular panorama."""
        h, w = pano.shape[:2]
        map_u, map_v = self.remap_tables(w, h)
        return cv2.remap(pano, map_u, map_v, interpolation, borderMode=cv2.BORDER_WRAP)


def build_views(
    yaws: Sequence[float],
    pitches: Sequence[float],
    fov: float = 90.0,
    size: int = 1024,
) -> List[PerspectiveView]:
    """Grid of perspective views (every yaw x every pitch)."""
    return [PerspectiveView(yaw=float(y), pitch=float(p), fov=fov, width=size, height=size) for p in pitches for y in yaws]


def default_road_views(size: int = 1024) -> List[PerspectiveView]:
    """A good default for vehicle-mounted 360° cameras.

    Eight yaw directions with 50% overlap at two downward pitches cover the
    road surface from directly below the vehicle up to roughly 30 m away.
    """
    return build_views(yaws=range(-180, 180, 45), pitches=(-25.0, -60.0), fov=90.0, size=size)


# ---------------------------------------------------------------------------
# Geometry transfer between views and panorama
# ---------------------------------------------------------------------------


def densify_box(x1: float, y1: float, x2: float, y2: float, n: int = 16) -> np.ndarray:
    """Points sampled along the border of a box (closed, n per edge)."""
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    top = np.stack([x1 + (x2 - x1) * t, np.full_like(t, y1)], 1)
    right = np.stack([np.full_like(t, x2), y1 + (y2 - y1) * t], 1)
    bottom = np.stack([x2 - (x2 - x1) * t, np.full_like(t, y2)], 1)
    left = np.stack([np.full_like(t, x1), y2 - (y2 - y1) * t], 1)
    return np.concatenate([top, right, bottom, left], 0)


def densify_polygon(poly: np.ndarray, step: float = 4.0) -> np.ndarray:
    """Insert points along polygon edges so curved projections stay accurate."""
    poly = np.asarray(poly, dtype=np.float64)
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(a + (b - a) * t)
    return np.concatenate(out, 0)


def unwrap_u(u: np.ndarray, width: int) -> np.ndarray:
    """Make a sequence of panorama x-coordinates continuous across the 0/W seam.

    The result may extend beyond [0, W); it is shifted so its minimum lies in
    [0, W).
    """
    u = np.asarray(u, dtype=np.float64).copy()
    if u.size == 0:
        return u
    # Choose the shift per point that keeps it closest to the circular mean.
    ang = u / width * 2 * np.pi
    ref = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * width
    u = ref + (np.mod(u - ref + width / 2, width) - width / 2)
    shift = np.floor(u.min() / width) * width
    return u - shift


def view_polygon_to_pano(view: PerspectiveView, pts: np.ndarray, pano_w: int, pano_h: int) -> np.ndarray:
    """Project view-space points to (unwrapped) panorama points."""
    pts = np.asarray(pts, dtype=np.float64)
    u, v = view.view_to_pano(pts[:, 0], pts[:, 1], pano_w, pano_h)
    return np.stack([unwrap_u(u, pano_w), v], 1)


def view_box_to_pano(view: PerspectiveView, box: Sequence[float], pano_w: int, pano_h: int) -> np.ndarray:
    """Axis-aligned panorama box (x1, y1, x2, y2) enclosing a view-space box.

    x2 may exceed ``pano_w`` when the box straddles the 360° seam.
    """
    poly = view_polygon_to_pano(view, densify_box(*box), pano_w, pano_h)
    x1, y1 = poly.min(0)
    x2, y2 = poly.max(0)
    return np.array([x1, max(0.0, y1), x2, min(float(pano_h), y2)])


def clip_polygon_to_rect(poly: np.ndarray, w: float, h: float) -> np.ndarray:
    """Sutherland–Hodgman clipping of a polygon to [0, w] x [0, h]."""

    def clip(points: List[np.ndarray], inside, intersect) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        if not points:
            return out
        prev = points[-1]
        for cur in points:
            if inside(cur):
                if not inside(prev):
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(intersect(prev, cur))
            prev = cur
        return out

    def ix(a, b, x):
        t = (x - a[0]) / (b[0] - a[0])
        return np.array([x, a[1] + t * (b[1] - a[1])])

    def iy(a, b, y):
        t = (y - a[1]) / (b[1] - a[1])
        return np.array([a[0] + t * (b[0] - a[0]), y])

    pts = [np.asarray(p, dtype=np.float64) for p in poly]
    pts = clip(pts, lambda p: p[0] >= 0, lambda a, b: ix(a, b, 0.0))
    pts = clip(pts, lambda p: p[0] <= w, lambda a, b: ix(a, b, w))
    pts = clip(pts, lambda p: p[1] >= 0, lambda a, b: iy(a, b, 0.0))
    pts = clip(pts, lambda p: p[1] <= h, lambda a, b: iy(a, b, h))
    return np.array(pts).reshape(-1, 2)


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def pano_polygon_to_view(
    view: PerspectiveView, poly: np.ndarray, pano_w: int, pano_h: int, step: float = 4.0
) -> Tuple[np.ndarray, float]:
    """Project a panorama polygon into a view and clip it to the view frame.

    Returns the clipped polygon (view pixels) and its visible fraction (area
    after clipping / area before clipping, measured in the view plane).
    Points behind the camera make the object invisible in that view.
    """
    dense = densify_polygon(poly, step)
    x, y, _ = view.pano_to_view(dense[:, 0], dense[:, 1], pano_w, pano_h)
    lon, lat = pano_to_lonlat(dense[:, 0], dense[:, 1], pano_w, pano_h)
    cam = lonlat_to_xyz(lon, lat) @ view.R
    # Reject objects that reach behind or far to the side of the camera:
    # projected areas there explode and are meaningless.
    if np.any(cam[:, 2] < 0.05):
        return np.zeros((0, 2)), 0.0
    proj = np.stack([x, y], 1)
    full = polygon_area(proj)
    if full <= 0:
        return np.zeros((0, 2)), 0.0
    clipped = clip_polygon_to_rect(proj, view.width - 1, view.height - 1)
    return clipped, polygon_area(clipped) / full


# ---------------------------------------------------------------------------
# Ground-plane metrics
# ---------------------------------------------------------------------------


def ray_ground_intersection(rays: np.ndarray, camera_height: float) -> Tuple[np.ndarray, np.ndarray]:
    """Intersect world rays with the flat ground plane y = -camera_height.

    Returns ground points (..., 3) in metres (x right, z forward) and a mask of
    rays that actually hit the ground (pointing below the horizon).
    """
    rays = np.asarray(rays, dtype=np.float64)
    dy = rays[..., 1]
    hit = dy < -1e-3
    t = np.where(hit, -camera_height / np.where(hit, dy, -1.0), np.nan)
    return rays * t[..., None], hit


def pano_points_to_ground(u: np.ndarray, v: np.ndarray, pano_w: int, pano_h: int, camera_height: float):
    lon, lat = pano_to_lonlat(u, v, pano_w, pano_h)
    return ray_ground_intersection(lonlat_to_xyz(lon, lat), camera_height)


def iter_views(views: Iterable[PerspectiveView], pano: np.ndarray):
    """Yield (view, rendered image) pairs."""
    for view in views:
        yield view, view.render(pano)
