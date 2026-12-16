"""Physical measurements and severity rating.

For 360° panoramas taken from a vehicle we assume a flat road and a known
camera height; every pixel ray below the horizon then hits the ground at a
computable point, which turns pixel geometry into metres:

* cracks   – length (m), mean / max width (mm), orientation
             (longitudinal / transverse / diagonal / alligator network)
* potholes – area (m²), equivalent diameter, longest dimension
* manholes – diameter, ground-plane circularity and how damaged the pavement
             ring around the cover is

For flat, orthographic pavement images set ``geometry.pixels_per_meter``.
Measurements are approximate (flat-road assumption, monocular camera) and
become unreliable beyond ``geometry.max_distance_m``.
"""
from __future__ import annotations

from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np

from .config import GeometryConfig, SeverityConfig
from .features import ridge_response
from .panorama import pano_points_to_ground, polygon_area, ray_ground_intersection
from .tiling import Tile

# ---------------------------------------------------------------------------
# Pixel -> ground
# ---------------------------------------------------------------------------


class GroundModel:
    def __init__(self, cfg: GeometryConfig):
        self.cfg = cfg

    def tile_to_ground(self, tile: Tile, x: np.ndarray, y: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Tile pixels -> ground points (N, 2) as (lateral x, forward z) metres."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if tile.view is not None:
            pts, hit = ray_ground_intersection(tile.view.pixel_to_ray(x, y), self.cfg.camera_height_m)
            g = pts[..., [0, 2]]
            valid = hit & (np.linalg.norm(g, axis=-1) <= self.cfg.max_distance_m)
            return g, valid
        if self.cfg.pixels_per_meter:
            g = np.stack([x + tile.offset[0], y + tile.offset[1]], -1) / self.cfg.pixels_per_meter
            return g, np.ones(x.shape, bool)
        return None, np.zeros(x.shape, bool)

    def source_to_ground(
        self, u: np.ndarray, v: np.ndarray, width: int, height: int, spherical: bool
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        if spherical:
            pts, hit = pano_points_to_ground(u, v, width, height, self.cfg.camera_height_m)
            g = pts[..., [0, 2]]
            valid = hit & (np.linalg.norm(g, axis=-1) <= self.cfg.max_distance_m)
            return g, valid
        if self.cfg.pixels_per_meter:
            return np.stack([u, v], -1) / self.cfg.pixels_per_meter, np.ones(u.shape, bool)
        return None, np.zeros(u.shape, bool)


# ---------------------------------------------------------------------------
# Crack segmentation and skeleton analysis
# ---------------------------------------------------------------------------


def zhang_suen_thinning(mask: np.ndarray) -> np.ndarray:
    """Binary skeleton (vectorised Zhang–Suen)."""
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning(mask.astype(np.uint8) * 255) > 0
    img = np.pad(mask.astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            c = img[1:-1, 1:-1]
            nbrs = [p2, p3, p4, p5, p6, p7, p8, p9]
            b = sum(n.astype(np.int32) for n in nbrs)
            a = sum(((nbrs[i] == 0) & (nbrs[(i + 1) % 8] == 1)).astype(np.int32) for i in range(8))
            if step == 0:
                cond = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                cond = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (c == 1) & (b >= 2) & (b <= 6) & (a == 1) & cond
            if remove.any():
                img[1:-1, 1:-1][remove] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


def segment_crack(crop_bgr: np.ndarray, min_component_px: int = 30, max_cover: float = 0.08) -> np.ndarray:
    """Classical crack segmentation for detectors that only output boxes.

    Asphalt texture gives many short dark specks; a crack is a long connected dark
    line; paint and vehicle edges are dark next to bright. So:
      1. multi-scale Hessian dark-ridge response (thin lines, 1.5-3.5 px);
      2. strict threshold relative to the crop itself: top few percent AND well
         above the robust background level (median + 6 MAD);
      3. ridges within a few pixels of bright areas (paint, vehicle, sky) removed;
      4. only long components kept: skeleton length >= max(min_component_px,
         8 % of the crop diagonal), elongated or branching;
      5. at most ``max_cover`` of the crop: if more passes, the longest win
         (a crack box is mostly intact asphalt around the crack).
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    ridge = np.max([ridge_response(g, s) for s in (1.5, 2.5, 3.5)], axis=0)
    med = float(np.median(ridge))
    mad = float(np.median(np.abs(ridge - med))) + 1e-6
    thr = max(np.percentile(ridge, 93), med + 6.0 * mad)
    cand = ridge > thr
    # bright structures: paint, vehicle body, kerb; their edges look like dark ridges
    gm = float(np.median(gray))
    gmad = float(np.median(np.abs(gray.astype(np.float32) - gm))) + 1.0
    bright = (gray > gm + 6.0 * gmad).astype(np.uint8)
    bright = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    cand &= bright == 0
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    min_len = max(min_component_px, 0.08 * np.hypot(h, w))
    comps = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 10:
            continue
        span = np.hypot(bw, bh)  # extent of the component: a crack spans far for its area
        fill = area / max(1, bw * bh)
        if span >= min_len and (max(bw, bh) / max(1, min(bw, bh)) >= 2.0 or fill < 0.3):
            comps.append((span, i, area))
    keep = np.zeros((h, w), bool)
    budget = max_cover * h * w
    for span, i, area in sorted(comps, reverse=True):
        if area > budget and keep.any():
            break
        keep |= labels == i
        budget -= area
    return keep


def crack_path(crop_bgr: np.ndarray, bright_penalty: float = 25.0) -> np.ndarray:
    """Minimal-path crack centre line across a detector box (one pixel wide, bool mask).

    The darkest continuous path from one short side of the box to the other,
    found by dynamic programming (like seam carving): cost = 1 / dark-ridge
    strength, 1-pixel sideways step allowed per step, so the path follows the
    crack through faint gaps instead of breaking. Paint, kerbs and the vehicle
    (bright areas, dilated) are heavily penalised so their edges are not taken.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    transpose = h > w  # walk along the longer side
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    ridge = np.max([ridge_response(g, s) for s in (1.0, 1.5, 2.5)], axis=0)
    ridge = ridge / (np.percentile(ridge, 99) + 1e-9)
    cost = 1.0 / (np.clip(ridge, 0, 1) + 0.05)
    gm = float(np.median(gray))
    gmad = float(np.median(np.abs(gray.astype(np.float32) - gm))) + 1.0
    # the ridge filter responds up to ~3 sigma away from a bright edge: protect that band
    bright = cv2.dilate((gray > gm + 4.0 * gmad).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    cost = cost * np.where(bright > 0, bright_penalty, 1.0)
    if transpose:
        cost = cost.T
    rows, cols = cost.shape
    acc = cost.copy()
    back = np.zeros((rows, cols), np.int8)
    for x in range(1, cols):
        prev = acc[:, x - 1]
        up = np.r_[np.inf, prev[:-1]]
        down = np.r_[prev[1:], np.inf]
        stack = np.stack([up, prev, down])
        k = np.argmin(stack, axis=0)
        acc[:, x] += stack[k, np.arange(rows)]
        back[:, x] = k - 1
    y = int(np.argmin(acc[:, -1]))
    path = np.zeros((rows, cols), bool)
    for x in range(cols - 1, -1, -1):
        path[y, x] = True
        y = int(np.clip(y + int(back[y, x]), 0, rows - 1))
    return path.T if transpose else path


def trace_skeleton(skel: np.ndarray, min_len: int = 3) -> List[np.ndarray]:
    """Split a one-pixel skeleton into polylines (arrays of (x, y) pixels).

    Walks from endpoints first (then from any leftover pixel, for loops), always
    to an unvisited 8-neighbour; a junction ends one chain and starts others.
    """
    ys, xs = np.nonzero(skel)
    if len(xs) == 0:
        return []
    on = set(zip(xs.tolist(), ys.tolist()))
    nbrs = lambda x, y: [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and (x + dx, y + dy) in on]  # noqa: E731
    deg = {q: len(nbrs(*q)) for q in on}
    visited = set()
    chains = []
    starts = [q for q in on if deg[q] == 1] + [q for q in on if deg[q] != 1]
    for st in starts:
        if st in visited:
            continue
        chain = [st]
        visited.add(st)
        cur = st
        while True:
            nxt = [q for q in nbrs(*cur) if q not in visited]
            if not nxt:
                break
            # prefer 4-neighbours (straighter), then diagonals
            nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
            cur = nxt[0]
            visited.add(cur)
            chain.append(cur)
            if deg[cur] >= 3:
                break
        # end on an adjacent junction pixel (even if already used) so branches connect
        # (junctions are often clusters of 2-4 pixels: prefer one not visited yet)
        junc = [q for q in nbrs(*cur) if deg[q] >= 3 and q not in chain]
        junc.sort(key=lambda q: q in visited)
        if junc:
            chain.append(junc[0])
            visited.add(junc[0])
        if len(chain) >= min_len:
            chains.append(np.array(chain, dtype=np.int64))
    return chains


def simplify_line(line: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on a (N, 2) float polyline."""
    if len(line) <= 2:
        return line
    a, b = line[0], line[-1]
    ab = b - a
    n = np.hypot(*ab)
    rel = line - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / n if n > 1e-12 else np.hypot(*rel.T)
    i = int(np.argmax(d))
    if d[i] <= tol:
        return np.vstack([a, b])
    return np.vstack([simplify_line(line[: i + 1], tol)[:-1], simplify_line(line[i:], tol)])


def _skeleton_graph_stats(skel: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Skeleton pixel coordinates, junction count and endpoint count."""
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    nb = cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero(skel)
    deg = nb[ys, xs]
    return np.stack([xs, ys], 1), int((deg >= 3).sum()), int((deg == 1).sum())


def measure_crack(
    tile: Tile, box: np.ndarray, ground: GroundModel, polygon: Optional[np.ndarray] = None, pad: int = 4,
    method: str = "segment",
) -> Dict[str, float]:
    """Crack geometry inside a detector box.

    method "path": one minimal-path centre line across the box (linear cracks);
    method "segment": thresholded dark-ridge mask (networks, e.g. alligator)."""
    img = tile.image
    h, w = img.shape[:2]
    x1, y1 = int(max(0, np.floor(box[0]) - pad)), int(max(0, np.floor(box[1]) - pad))
    x2, y2 = int(min(w, np.ceil(box[2]) + pad)), int(min(h, np.ceil(box[3]) + pad))
    if x2 - x1 < 3 or y2 - y1 < 3:
        return {}
    crop = img[y1:y2, x1:x2]
    if polygon is not None and len(polygon) >= 3:
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round(polygon - [x1, y1]).astype(np.int32)], 1)
        # Segmentation masks are coarse at crack scale; keep the dark ridge inside them.
        refined = segment_crack(crop, min_component_px=15) & mask.astype(bool)
        mask = refined if refined.sum() > 0.15 * mask.sum() else mask.astype(bool)
    elif method == "path":
        mask = crack_path(crop)
    else:
        mask = segment_crack(crop)
    if mask.sum() < 10:
        return {}
    skel = mask if method == "path" else zhang_suen_thinning(mask)
    pts, n_junctions, n_endpoints = _skeleton_graph_stats(skel)
    if len(pts) < 5:
        return {}

    gx, gy = pts[:, 0] + x1, pts[:, 1] + y1
    metrics: Dict[str, float] = {
        "skeleton_px": float(len(pts)),
        "mask_px": float(mask.sum()),
        "junctions": float(n_junctions),
        "endpoints": float(n_endpoints),
    }
    g0, v0 = ground.tile_to_ground(tile, gx, gy)
    if g0 is None or v0.mean() < 0.8:
        return metrics  # no metric calibration, or too far for reliable numbers
    g_dx, _ = ground.tile_to_ground(tile, gx + 1, gy)
    g_dy, _ = ground.tile_to_ground(tile, gx, gy + 1)
    m_per_px = 0.5 * (np.linalg.norm(g_dx - g0, axis=1) + np.linalg.norm(g_dy - g0, axis=1))

    # Length: sum of ground distances between 8-connected skeleton neighbours (each pair once).
    index = -np.ones(skel.shape, np.int64)
    index[pts[:, 1], pts[:, 0]] = np.arange(len(pts))
    length = 0.0
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ny, nx = pts[:, 1] + dy, pts[:, 0] + dx
        ok = (ny >= 0) & (ny < skel.shape[0]) & (nx >= 0) & (nx < skel.shape[1])
        j = np.full(len(pts), -1)
        j[ok] = index[ny[ok], nx[ok]]
        sel = j >= 0
        length += np.linalg.norm(g0[sel] - g0[j[sel]], axis=1)[v0[sel] & v0[j[sel]]].sum()

    # Width: 2 x distance-to-background at the skeleton, converted with the local scale.
    # The line mask is deliberately strict (thinner than the crack); width uses the
    # dark pixels next to the centre line instead.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    background = cv2.medianBlur(gray.astype(np.uint8), 21).astype(np.float32)
    dark = gray < background - max(8.0, 0.15 * float(np.median(background)))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    wmask = mask | (dark & near)
    dist = cv2.distanceTransform(wmask.astype(np.uint8), cv2.DIST_L2, 3)
    width_mm = 2.0 * dist[pts[:, 1], pts[:, 0]] * m_per_px * 1000.0
    width_mm = width_mm[v0]

    # Orientation relative to the driving direction (+z = vehicle forward, yaw 0).
    gp = g0[v0]
    cov = np.cov((gp - gp.mean(0)).T) if len(gp) > 2 else np.eye(2)
    evals, evecs = np.linalg.eigh(cov)
    main = evecs[:, -1]
    angle = float(np.degrees(np.arctan2(abs(main[0]), abs(main[1]))))  # 0 = longitudinal, 90 = transverse
    linearity = float(1.0 - evals[0] / (evals[-1] + 1e-12))
    junction_density = n_junctions / max(length, 1e-3)
    if junction_density > 4.0 and linearity < 0.85:
        pattern = "alligator"
    elif angle < 30:
        pattern = "longitudinal"
    elif angle > 60:
        pattern = "transverse"
    else:
        pattern = "diagonal"
    area_m2 = float(mask.sum() * np.median(m_per_px[v0]) ** 2)

    # Crack centre lines on the ground (lateral, forward metres): the skeleton traced
    # into polylines and simplified to 2 cm. Used for mapping and line-based scoring.
    local = -np.ones(skel.shape, np.int64)
    local[pts[:, 1], pts[:, 0]] = np.arange(len(pts))
    lines = []
    for ch in trace_skeleton(skel):
        idx = local[ch[:, 1], ch[:, 0]]
        idx = idx[v0[idx]]
        if len(idx) >= 2:
            ln = simplify_line(g0[idx].astype(np.float64), 0.02)
            if np.hypot(*(ln[-1] - ln[0])) > 0.02 or len(ln) > 2:
                lines.append(ln)
    metrics["_ground_lines"] = lines
    if method == "segment":  # network cracks: ground outline of the cracked pixels themselves
        my, mx = np.nonzero(mask)
        step = max(1, len(mx) // 4000)
        gm_, vm_ = ground.tile_to_ground(tile, mx[::step] + x1, my[::step] + y1)
        if gm_ is not None and vm_.sum() >= 10:
            hull = cv2.convexHull(gm_[vm_].astype(np.float32)).reshape(-1, 2).astype(np.float64)
            if len(hull) >= 3:
                metrics["_ground_hull"] = hull
    metrics.update(
        {
            "length_m": float(length),
            "width_mean_mm": float(np.mean(width_mm)) if len(width_mm) else float("nan"),
            "width_max_mm": float(np.percentile(width_mm, 95)) if len(width_mm) else float("nan"),
            "orientation_deg": angle,
            "linearity": linearity,
            "junctions_per_m": float(junction_density),
            "pattern": pattern,
            "affected_area_m2": area_m2,
            "ground_resolution_mm": float(np.median(m_per_px[v0]) * 1000.0),
        }
    )
    return metrics


# ---------------------------------------------------------------------------
# Area objects (potholes, manholes)
# ---------------------------------------------------------------------------


def footprint_polygon(box: np.ndarray, polygon: Optional[np.ndarray], n: int = 48) -> np.ndarray:
    """Object outline in source pixels: mask polygon, or the ellipse inscribed in the box."""
    if polygon is not None and len(polygon) >= 3:
        return np.asarray(polygon, dtype=np.float64)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rx, ry = (box[2] - box[0]) / 2, (box[3] - box[1]) / 2
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def measure_area_object(tile: Tile, box: np.ndarray, polygon: Optional[np.ndarray], ground: GroundModel) -> Dict[str, float]:
    """Ground-plane size of a pothole / manhole, measured in its best tile.

    A perspective view maps the road plane by a homography, so the footprint
    measured there is far tighter than one derived from the (curved)
    panorama box.
    """
    poly = footprint_polygon(box, polygon)
    g, valid = ground.tile_to_ground(tile, poly[:, 0], poly[:, 1])
    if g is None or valid.mean() < 0.9:
        return {}
    g = g[valid]
    area = polygon_area(g)
    perim = float(np.linalg.norm(np.diff(np.vstack([g, g[:1]]), axis=0), axis=1).sum())
    d = np.linalg.norm(g[:, None] - g[None], axis=-1)
    return {
        "area_m2": float(area),
        "equivalent_diameter_m": float(2 * np.sqrt(area / np.pi)),
        "max_dimension_m": float(d.max()),
        "ground_circularity": float(4 * np.pi * area / (perim**2 + 1e-12)),
    }


def surround_damage(tile: Tile, box: np.ndarray, ring: float = 0.5) -> float:
    """Fraction of strong dark-ridge (crack-like) pixels in a ring around ``box``."""
    img = tile.image
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    ox1, oy1 = int(max(0, box[0] - ring * bw)), int(max(0, box[1] - ring * bh))
    ox2, oy2 = int(min(w, box[2] + ring * bw)), int(min(h, box[3] + ring * bh))
    if ox2 - ox1 < 8 or oy2 - oy1 < 8:
        return float("nan")
    gray = cv2.cvtColor(img[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY)
    r = ridge_response(gray, 1.5)
    strong = r > (np.median(r) + 4 * (np.percentile(r, 75) - np.median(r)) + 1e-6)
    inner = np.zeros_like(strong)
    ix1, iy1 = int(box[0]) - ox1, int(box[1]) - oy1
    ix2, iy2 = int(box[2]) - ox1, int(box[3]) - oy1
    # Exclude the cover itself plus a small margin (its rim is a strong edge by design).
    m = int(0.08 * max(bw, bh))
    inner[max(0, iy1 - m) : iy2 + m, max(0, ix1 - m) : ix2 + m] = True
    ring_px = ~inner
    return float(strong[ring_px].mean()) if ring_px.any() else float("nan")


def _position_dict(x: float, z: float) -> Dict[str, float]:
    return {
        "distance_m": float(np.hypot(x, z)),
        "bearing_deg": float(np.degrees(np.arctan2(x, z))),  # relative to the camera forward direction
        "lateral_m": float(x),
        "forward_m": float(z),
    }


def tile_footprint_ground(
    tile: Tile, box: np.ndarray, polygon: Optional[np.ndarray], ground: GroundModel, rectangle: bool = False, n_edge: int = 6
) -> Optional[np.ndarray]:
    """Object outline on the ground (lateral, forward metres), or None if not on the ground."""
    if polygon is not None and len(polygon) >= 3:
        poly = np.asarray(polygon, dtype=np.float64)
    elif rectangle:  # cracks: the box itself is the affected area
        x1, y1, x2, y2 = box
        t = np.linspace(0, 1, n_edge, endpoint=False)
        poly = np.concatenate([
            np.stack([x1 + (x2 - x1) * t, np.full_like(t, y1)], 1), np.stack([np.full_like(t, x2), y1 + (y2 - y1) * t], 1),
            np.stack([x2 - (x2 - x1) * t, np.full_like(t, y2)], 1), np.stack([np.full_like(t, x1), y2 - (y2 - y1) * t], 1)])
    else:
        poly = footprint_polygon(box, None, 24)
    g, valid = ground.tile_to_ground(tile, poly[:, 0], poly[:, 1])
    if g is None or valid.mean() < 0.9:
        return None
    return g[valid]


def finalize_crack_metrics(m: Dict, footprint: Optional[np.ndarray], max_resolution_mm: float = 5.0) -> Dict:
    """Make crack numbers honest for the image resolution at the crack.

    * Width is only reported where one pixel covers <= ``max_resolution_mm``
      of road; elsewhere a 2 mm crack and a 20 mm crack look the same.
    * The skeleton length can never exceed the diagonal of the crack's own
      ground footprint (paint edges, shadows and joints inflate it); when the
      skeleton is missing the footprint's longest dimension is used instead.
    """
    m = dict(m)
    res = m.get("ground_resolution_mm")
    if res is not None and np.isfinite(res) and res > max_resolution_mm:
        m["width_mean_mm"] = None
        m["width_max_mm"] = None
    if footprint is not None and len(footprint) >= 3:
        span = np.ptp(footprint, axis=0)
        diag = float(np.hypot(*span))
        d = np.linalg.norm(footprint[:, None] - footprint[None], axis=-1)
        m["footprint_area_m2"] = float(polygon_area(footprint))
        skel = m.get("length_m")
        if skel is None or not np.isfinite(skel):
            m["length_m"], m["length_source"] = float(d.max()), "footprint"
        elif skel > diag:
            m["length_m"], m["length_source"] = diag, "footprint_capped"
        else:
            m["length_source"] = "skeleton"
    return m


def tile_position_metrics(tile: Tile, box: np.ndarray, polygon: Optional[np.ndarray], ground: GroundModel) -> Dict[str, float]:
    """Distance / bearing of the footprint centroid on the ground, measured in the tile."""
    poly = footprint_polygon(box, polygon)
    g, valid = ground.tile_to_ground(tile, poly[:, 0], poly[:, 1])
    if g is None or valid.mean() < 0.9 or tile.view is None:
        return {}
    x, z = g[valid].mean(0)
    return _position_dict(x, z)


def position_metrics(box: np.ndarray, width: int, height: int, spherical: bool, ground: GroundModel) -> Dict[str, float]:
    """Distance and bearing of the object's ground contact point from the panorama box (fallback)."""
    u = np.array([(box[0] + box[2]) / 2 % width if spherical else (box[0] + box[2]) / 2])
    v = np.array([box[3] - 0.25 * (box[3] - box[1])])
    g, valid = ground.source_to_ground(u, v, width, height, spherical)
    if g is None or not valid[0]:
        return {}
    x, z = g[0]
    return _position_dict(x, z)


# ---------------------------------------------------------------------------
# Severity
# ---------------------------------------------------------------------------


def _grade(value: Optional[float], thresholds) -> Optional[int]:
    if value is None or not np.isfinite(value):
        return None
    lo, hi = thresholds
    return 0 if value <= lo else (1 if value <= hi else 2)


LEVELS = ("low", "medium", "high")


def rate_severity(damage_type: str, m: Dict, cfg: SeverityConfig) -> str:
    if damage_type == "crack":
        grades = [g for g in (_grade(m.get("width_max_mm"), cfg.crack_width_mm), _grade(m.get("length_m"), cfg.crack_length_m)) if g is not None]
        if not grades:
            return "unknown"
        level = max(grades)
        if m.get("pattern") == "alligator":
            level = 2  # fatigue cracking indicates structural failure
        return LEVELS[level]
    if damage_type == "pothole":
        g = _grade(m.get("area_m2"), cfg.pothole_area_m2)
        return "unknown" if g is None else LEVELS[g]
    if damage_type == "manhole":
        g = _grade(m.get("surround_damage"), cfg.manhole_surround_damage)
        return "unknown" if g is None else LEVELS[g]
    return "unknown"


def clip_polygon_to_disk(poly: np.ndarray, radius: float, centre=(0.0, 0.0), n: int = 64) -> Optional[np.ndarray]:
    """Part of a polygon within ``radius`` of ``centre`` (Sutherland-Hodgman against a 64-gon)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    disk = np.stack([centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)], 1)
    out = [np.asarray(p, float) for p in poly]
    for a, b in zip(disk, np.roll(disk, -1, 0)):
        if not out:
            return None
        inside = lambda q: (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) >= 0  # noqa: E731
        res = []
        for i, cur in enumerate(out):
            prev = out[i - 1]
            ci, pi = inside(cur), inside(prev)
            if ci != pi:
                d1, d2 = prev - a, cur - prev
                den = (b[0] - a[0]) * d2[1] - (b[1] - a[1]) * d2[0]
                if abs(den) > 1e-12:
                    u = ((b[1] - a[1]) * d1[0] - (b[0] - a[0]) * d1[1]) / den
                    res.append(prev + u * d2)
            if ci:
                res.append(cur)
        out = res
    return np.array(out) if len(out) >= 3 else None


def network_footprint(hull: Optional[np.ndarray], box_footprint: Optional[np.ndarray],
                      min_area_m2: float = 0.05, max_depth_m: float = 3.0) -> Optional[np.ndarray]:
    """Ground area of a crack network (alligator).

    The whole box footprint is wrong for boxes reaching towards the horizon (it
    stretches 10-20 m away). Use the outline of the cracked pixels when there is
    one; otherwise the box footprint cut at ``max_depth_m`` beyond its nearest
    point to the camera.
    """
    use_hull = hull is not None and len(hull) >= 3 and polygon_area(hull) >= min_area_m2
    base = hull if use_hull else box_footprint
    if base is None or len(base) < 3:
        return None
    # both cases: never deeper than max_depth_m beyond the near edge (the far part of a
    # box is road towards the horizon, where texture also passes as cracked pixels)
    near_src = box_footprint if box_footprint is not None and len(box_footprint) >= 3 else base
    r_near = float(np.hypot(*np.asarray(near_src).T).min())
    return clip_polygon_to_disk(base, r_near + max_depth_m)
