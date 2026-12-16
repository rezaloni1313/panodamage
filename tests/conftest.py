import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from panodamage.panorama import pano_points_to_ground  # noqa: E402
from panodamage.types import TileDetection  # noqa: E402

CAMERA_HEIGHT = 2.5


def synthetic_panorama(width=2048, objects=(), seed=0):
    """Grey asphalt-like 360° panorama with dark discs ('potholes') on the ground.

    ``objects``: iterable of (forward_m, lateral_m, radius_m).
    """
    h = width // 2
    rng = np.random.default_rng(seed)
    img = np.full((h, width, 3), 150, np.uint8)
    img[: h // 2] = (210, 190, 170)  # sky
    noise = rng.normal(0, 6, (h, width, 1))
    img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(h) + 0.5)
    g, hit = pano_points_to_ground(u, v, width, h, CAMERA_HEIGHT)
    for fwd, lat, r in objects:
        d = np.hypot(g[..., 0] - lat, g[..., 2] - fwd)
        img[hit & (d < r)] = (35, 35, 35)
    return img


class DarkBlobDetector:
    """Stand-in for YOLO: reports large dark blobs in each tile as class ``cls_id``."""

    def __init__(self, cls_id=1, min_area=150):
        self.cls_id = cls_id
        self.min_area = min_area

    def predict(self, tiles):
        out = []
        for i, t in enumerate(tiles):
            gray = cv2.cvtColor(t.image, cv2.COLOR_BGR2GRAY)
            mask = (gray < 80).astype(np.uint8)
            n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            for k in range(1, n):
                x, y, w, h, a = stats[k]
                if a >= self.min_area:
                    out.append(TileDetection(self.cls_id, 0.9, np.array([x, y, x + w, y + h], float), i))
        return out


@pytest.fixture
def camera_height():
    return CAMERA_HEIGHT
