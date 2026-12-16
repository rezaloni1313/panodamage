"""Splitting large / panoramic images into detector-sized tiles.

Two strategies share one interface:

* :class:`EquirectTiler` – 360° equirectangular panoramas are re-projected into
  undistorted perspective views (see :mod:`panodamage.panorama`).
* :class:`SlidingWindowTiler` – flat wide panoramas (stitched strips, line-scan
  pavement images, ordinary photos) are cut into overlapping windows.

Every tile knows how to map geometry back to the source image so detections
from all tiles can be merged in one coordinate frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .panorama import PerspectiveView, default_road_views, view_box_to_pano, view_polygon_to_pano


@dataclass
class Tile:
    name: str
    image: np.ndarray
    source_w: int
    source_h: int
    view: Optional[PerspectiveView] = None  # set for equirectangular tiles
    offset: tuple = (0, 0)  # set for sliding-window tiles (x0, y0)

    @property
    def is_spherical(self) -> bool:
        return self.view is not None

    def box_to_source(self, box: Sequence[float]) -> np.ndarray:
        if self.view is not None:
            return view_box_to_pano(self.view, box, self.source_w, self.source_h)
        x0, y0 = self.offset
        x1, y1, x2, y2 = box
        return np.array([x1 + x0, y1 + y0, x2 + x0, y2 + y0], dtype=np.float64)

    def polygon_to_source(self, poly: np.ndarray) -> np.ndarray:
        poly = np.asarray(poly, dtype=np.float64)
        if self.view is not None:
            return view_polygon_to_pano(self.view, poly, self.source_w, self.source_h)
        return poly + np.asarray(self.offset, dtype=np.float64)

    def border_distance(self, box: Sequence[float]) -> float:
        """Distance (px) from a tile-space box to the nearest tile edge.

        Boxes touching the edge are likely truncated; fusion down-weights them.
        """
        h, w = self.image.shape[:2]
        x1, y1, x2, y2 = box
        return float(min(x1, y1, w - 1 - x2, h - 1 - y2))


class EquirectTiler:
    def __init__(self, views: Optional[List[PerspectiveView]] = None):
        self.views = views or default_road_views()
        self._cache = {}

    def tiles(self, image: np.ndarray) -> List[Tile]:
        import cv2

        h, w = image.shape[:2]
        out = []
        for view in self.views:
            key = (view.name, view.fov, view.width, view.height, w, h)
            if key not in self._cache:  # remap tables are expensive; reuse them
                self._cache[key] = view.remap_tables(w, h)
            mu, mv = self._cache[key]
            img = cv2.remap(image, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            out.append(Tile(view.name, img, w, h, view=view))
        return out


class SlidingWindowTiler:
    def __init__(self, tile_size: int = 1024, overlap: float = 0.25, roi_top: float = 0.0):
        """``roi_top`` skips the top fraction of the image (sky / buildings)."""
        if not 0 <= overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        self.tile_size = tile_size
        self.overlap = overlap
        self.roi_top = roi_top

    @staticmethod
    def _starts(length: int, size: int, stride: int, begin: int = 0) -> List[int]:
        if length - begin <= size:
            return [begin]
        starts = list(range(begin, length - size, stride))
        starts.append(length - size)  # last tile flush with the edge
        return sorted(set(starts))

    def tiles(self, image: np.ndarray) -> List[Tile]:
        h, w = image.shape[:2]
        size = self.tile_size
        stride = max(1, int(size * (1 - self.overlap)))
        y_begin = min(int(h * self.roi_top), max(0, h - size))
        out = []
        for y0 in self._starts(h, size, stride, y_begin):
            for x0 in self._starts(w, size, stride):
                crop = image[y0 : y0 + size, x0 : x0 + size]
                out.append(Tile(f"x{x0}_y{y0}", crop, w, h, offset=(x0, y0)))
        return out


def is_equirectangular(image: np.ndarray, tol: float = 0.02) -> bool:
    h, w = image.shape[:2]
    return abs(w / h - 2.0) < 2.0 * tol
