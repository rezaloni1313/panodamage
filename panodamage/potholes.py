"""Potholes from the LiDAR road surface: depth map, hollows, and severity by depth and diameter.

Severity follows the PCI pothole table (depth x average diameter; FAA PAVEAIR distress guide, roadway potholes, the
same PCI method as ASTM D6433). A pothole shallower than 13 mm or narrower than 100 mm is not rated by the table.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

MIN_DEPTH_MM, MIN_DIAMETER_MM, LARGE_MM, LARGE_UNIT_M2 = 13.0, 100.0, 750.0, 0.5
_TABLE = (("low", "low", "medium"),        # 13-25 mm deep; diameter 100-200, 200-450, 450-750 mm
          ("low", "medium", "high"),       # 25-50 mm
          ("medium", "medium", "high"))    # > 50 mm


def severity(depth_mm: float, diameter_mm: float) -> Tuple[Optional[str], float]:
    """(severity, number of potholes it counts for). Above 750 mm: medium up to 25 mm deep, else high, counted as
    area / 0.5 m2 (never less than 1). (None, 0) when the table does not rate it."""
    if not (depth_mm >= MIN_DEPTH_MM and diameter_mm >= MIN_DIAMETER_MM):
        return None, 0.0
    if diameter_mm > LARGE_MM:
        area = math.pi * (diameter_mm / 2000.0) ** 2
        return ("high" if depth_mm > 25 else "medium"), max(1.0, area / LARGE_UNIT_M2)
    row = 0 if depth_mm <= 25 else 1 if depth_mm <= 50 else 2
    col = 0 if diameter_mm <= 200 else 1 if diameter_mm <= 450 else 2
    return _TABLE[row][col], 1.0


def height_grid(las: str, poses: np.ndarray, camera_height: float, cell: float = 0.03, reach: float = 9.0,
                band: float = 0.45) -> Dict[str, np.ndarray]:
    """Mean height per cell of the LiDAR points within ``reach`` m of the trajectory and ``band`` m of the road.
    poses: N x 3 camera positions (x, y, z)."""
    import laspy
    from scipy.spatial import cKDTree
    tree = cKDTree(poses[:, :2])
    x0, y0 = poses[:, :2].min(0) - reach - 1
    nx, ny = np.ceil((poses[:, :2].max(0) + reach + 1 - [x0, y0]) / cell).astype(int)
    s, n = np.zeros(nx * ny), np.zeros(nx * ny, np.int64)
    with laspy.open(las) as f:
        for c in f.chunk_iterator(8_000_000):
            x, y, z = np.asarray(c.x), np.asarray(c.y), np.asarray(c.z)
            m = (x > x0) & (y > y0) & (x < x0 + (nx - 1) * cell) & (y < y0 + (ny - 1) * cell)
            x, y, z = x[m], y[m], z[m]
            if not len(x):
                continue
            d, i = tree.query(np.c_[x, y], distance_upper_bound=reach)
            k = np.isfinite(d); x, y, z, i = x[k], y[k], z[k], i[k]
            k = np.abs(z - (poses[i, 2] - camera_height)) < band; x, y, z = x[k], y[k], z[k]
            q = ((x - x0) / cell).astype(np.int64) * ny + ((y - y0) / cell).astype(np.int64)
            s += np.bincount(q, z - poses[0, 2], nx * ny); n += np.bincount(q, minlength=nx * ny)
    h = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32).reshape(nx, ny)
    return dict(h=h, n=n.reshape(nx, ny).astype(np.uint16), x0=x0, y0=y0, r=cell)


class Surface:
    """Height grid at double cell size and its depth below the surrounding road (1.7 m disc, 60th percentile)."""

    def __init__(self, grid, with_depth: bool = True):
        from scipy import ndimage as nd
        h, n = grid["h"], grid["n"].astype(float)
        a, b = h.shape[0] // 2 * 2, h.shape[1] // 2 * 2
        two = lambda q: q[:a, :b].reshape(a // 2, 2, b // 2, 2).sum((1, 3))
        c = two(n)
        self.z = np.where(c > 0, two(np.nan_to_num(h) * n) / np.maximum(c, 1), np.nan)
        self.x0, self.y0, self.r = float(grid["x0"]), float(grid["y0"]), 2 * float(grid["r"])
        self.depth = None
        if with_depth:
            ok = np.isfinite(self.z)
            w = nd.uniform_filter(ok.astype(float), 3)
            zs = np.where(w > .3, nd.uniform_filter(np.nan_to_num(self.z), 3) / np.maximum(w, 1e-6), np.nan)
            ok = np.isfinite(zs)
            i = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
            k = int(round(0.85 / self.r))
            disc = np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k
            self.depth = np.where(ok, nd.percentile_filter(zs[tuple(i)], 60, footprint=disc) - zs, np.nan)

    def window(self, bounds):
        """(row slice, column slice, X, Y) of the cells inside bounds."""
        i0, i1 = (int(np.clip((v - self.x0) / self.r, 0, self.z.shape[0] - 1)) for v in (bounds[0], bounds[2]))
        j0, j1 = (int(np.clip((v - self.y0) / self.r, 0, self.z.shape[1] - 1)) for v in (bounds[1], bounds[3]))
        X, Y = np.meshgrid(self.x0 + (np.arange(i0, i1 + 1) + .5) * self.r,
                           self.y0 + (np.arange(j0, j1 + 1) + .5) * self.r, indexing="ij")
        return slice(i0, i1 + 1), slice(j0, j1 + 1), X, Y

    def measure(self, poly, ring: float = 0.8, floor_mm: float = MIN_DEPTH_MM, margin: float = 0.1):
        """Depth (95th percentile, mm), equivalent diameter (mm) of the hole inside ``poly`` below a plane fitted to
        the ring of road around it (outliers left out). None without enough LiDAR cells."""
        from scipy import ndimage as nd
        from shapely import contains_xy
        outer = poly.buffer(margin + ring)
        si, sj, X, Y = self.window(outer.bounds)
        Z = self.z[si, sj]; ok = np.isfinite(Z)
        inn = contains_xy(poly.buffer(margin), X, Y)
        around = contains_xy(outer, X, Y) & ~inn & ok
        if around.sum() < 30 or not inn.any() or (inn & ok).sum() < .5 * inn.sum():
            return None
        A = np.c_[X.ravel() - X.mean(), Y.ravel() - Y.mean(), np.ones(X.size)]
        zv, use = Z.ravel(), around.ravel()
        for _ in range(6):
            p = np.linalg.lstsq(A[use], zv[use], rcond=None)[0]
            res = zv - A @ p
            use = around.ravel() & (np.abs(res) < 3 * 1.48 * max(np.median(np.abs(res[use])), .002))
        d = np.where(inn & ok, -res.reshape(Z.shape), 0.0)
        lab, n = nd.label(d > floor_mm / 1000)
        if not n:
            return 0.0, 0.0
        v = d[lab == 1 + int(np.argmax(nd.sum(d, lab, range(1, n + 1))))]
        return float(np.percentile(v, 95) * 1000), float(2000 * math.sqrt(len(v) * self.r ** 2 / math.pi))

    def rate(self, poly) -> dict:
        """Severity of the hole, plus every other level it gets when the reference road or the rim limit changes."""
        m = self.measure(poly)
        if m is None:
            return dict(depth_mm=None, diameter_mm=None, severity=None, count=0.0, could_also_be="", rule="no LiDAR")
        sev, count = severity(*m)
        other = {severity(*q)[0] for r in (.4, .8) for f in (10.0, 13.0) if (q := self.measure(poly, r, f))} - {sev, None}
        return dict(depth_mm=round(m[0]), diameter_mm=round(m[1]), severity=sev, count=round(count, 2),
                    could_also_be="/".join(sorted(other)), rule="depth x diameter" if sev else "flat")


def hollows(surf: Surface, manholes=(), min_depth: float = .02, min_area: float = .03):
    """Pothole-like hollows of the depth map: at least 25 mm deep, 12 cm wide, not elongated, away from curbs
    (raised cells), from the edge of the data and from manholes. Returns shapely polygons."""
    from scipy import ndimage as nd
    from shapely.geometry import MultiPoint
    R = surf.r; dep = np.nan_to_num(surf.depth)
    lab, _ = nd.label(dep > min_depth, np.ones((3, 3)))
    edge = nd.distance_transform_edt(np.isfinite(surf.depth)) * R
    up, n = nd.label(dep < -.04)
    big = nd.sum(dep < -.04, up, range(n + 1)) * R * R > .05
    big[0] = False
    curb = nd.distance_transform_edt(~big[up]) * R if big.any() else np.full(dep.shape, np.inf)
    out = []
    for k, sl in enumerate(nd.find_objects(lab), 1):
        m = lab[sl] == k
        if m.sum() * R * R < min_area or 2 * nd.distance_transform_edt(np.pad(m, 1)).max() * R < .12:
            continue
        if edge[sl][m].min() < .12 or curb[sl][m].min() < .35 or np.percentile(dep[sl][m], 95) < .025:
            continue
        i, j = np.nonzero(m)
        xy = np.c_[surf.x0 + (i + sl[0].start + .5) * R, surf.y0 + (j + sl[1].start + .5) * R]
        g = MultiPoint(xy).buffer(R / 2 + 1e-4, cap_style="square").buffer(0)
        c = list(g.minimum_rotated_rectangle.exterior.coords)
        e = sorted(math.dist(c[q], c[q + 1]) for q in (0, 1))
        if e[1] / max(e[0], R) > 3 or any(g.distance(q) < .5 for q in manholes):
            continue
        out.append(g if g.geom_type == "Polygon" else g.convex_hull)
    return out
