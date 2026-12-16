"""Dataset handling: panorama-level YOLO labels -> perspective-tile training data.

Annotate the *panoramas* once (YOLO detect or YOLO segment format, the usual
export of CVAT / Roboflow / Label Studio).  ``scripts/prepare_dataset.py``
re-projects every panorama into the same perspective views used at inference
time and transfers the labels geometrically, so the detector trains on exactly
the image statistics it will see in production.

Label formats (one object per line, normalised to [0, 1]):
    detect:  cls cx cy w h
    segment: cls x1 y1 x2 y2 ... xn yn
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .panorama import PerspectiveView, clip_polygon_to_rect, pano_polygon_to_view, polygon_area
from .tiling import Tile

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class LabeledObject:
    cls_id: int
    polygon: np.ndarray  # (N, 2) pixels in the source image
    is_box: bool  # True if it came from a bounding box label

    @property
    def box(self) -> np.ndarray:
        return np.array([*self.polygon.min(0), *self.polygon.max(0)])


def list_images(folder: str | Path) -> List[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def label_path_for(image_path: Path, images_root: Path, labels_root: Path) -> Path:
    return (labels_root / image_path.relative_to(images_root)).with_suffix(".txt")


def read_yolo_labels(path: str | Path, width: int, height: int) -> List[LabeledObject]:
    objs: List[LabeledObject] = []
    path = Path(path)
    if not path.exists():
        return objs
    for line in path.read_text(encoding="utf-8").splitlines():
        vals = line.split()
        if not vals:
            continue
        cls = int(float(vals[0]))
        nums = np.array(vals[1:], dtype=np.float64)
        if len(nums) == 4:
            cx, cy, bw, bh = nums * [width, height, width, height]
            poly = np.array([[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2], [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]])
            objs.append(LabeledObject(cls, poly, True))
        elif len(nums) >= 6 and len(nums) % 2 == 0:
            objs.append(LabeledObject(cls, nums.reshape(-1, 2) * [width, height], False))
        else:
            raise ValueError(f"{path}: malformed label line '{line}'")
    return objs


def project_objects_to_tile(
    tile: Tile, objects: Sequence[LabeledObject], min_visibility: float = 0.4, min_size_px: float = 8.0
) -> List[Tuple[int, np.ndarray, bool]]:
    """Transfer source-image objects to a tile. Returns (cls, polygon_px, is_box)."""
    th, tw = tile.image.shape[:2]
    out = []
    for obj in objects:
        if tile.view is not None:
            poly, vis = pano_polygon_to_view(tile.view, obj.polygon, tile.source_w, tile.source_h)
        else:
            shifted = obj.polygon - np.asarray(tile.offset, dtype=np.float64)
            full = polygon_area(shifted)
            poly = clip_polygon_to_rect(shifted, tw - 1, th - 1)
            vis = polygon_area(poly) / full if full > 0 else 0.0
        if vis < min_visibility or len(poly) < 3:
            continue
        x1, y1 = poly.min(0)
        x2, y2 = poly.max(0)
        if min(x2 - x1, y2 - y1) < min_size_px:
            continue
        out.append((obj.cls_id, poly, obj.is_box))
    return out


def format_yolo_line(cls: int, poly: np.ndarray, w: int, h: int, task: str) -> str:
    if task == "segment":
        pts = (poly / [w, h]).clip(0, 1).ravel()
        return f"{cls} " + " ".join(f"{v:.6f}" for v in pts)
    x1, y1 = poly.min(0)
    x2, y2 = poly.max(0)
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def split_items(items: Sequence, ratios: Dict[str, float], seed: int = 0, groups: Optional[Sequence[str]] = None) -> Dict[str, list]:
    """Split by *group* (e.g. capture sequence / road segment) so near-duplicate
    consecutive panoramas never land in both train and val."""
    groups = list(groups) if groups is not None else [str(i) for i in range(len(items))]
    uniq = sorted(set(groups))
    random.Random(seed).shuffle(uniq)
    names = list(ratios)
    bounds = np.cumsum([ratios[n] for n in names]) / sum(ratios.values()) * len(uniq)
    assign = {}
    start = 0
    for name, end in zip(names, bounds):
        for g in uniq[start : int(round(end))]:
            assign[g] = name
        start = int(round(end))
    out: Dict[str, list] = {n: [] for n in names}
    for item, g in zip(items, groups):
        out[assign.get(g, names[0])].append(item)
    return out


def views_for_training(base: Sequence[PerspectiveView], jitter_deg: float, rng: random.Random) -> List[PerspectiveView]:
    """Optionally jitter yaw / pitch so the detector sees objects at many positions in the frame."""
    if jitter_deg <= 0:
        return list(base)
    return [
        PerspectiveView(
            yaw=v.yaw + rng.uniform(-jitter_deg, jitter_deg),
            pitch=v.pitch + rng.uniform(-jitter_deg / 2, jitter_deg / 2),
            fov=v.fov * rng.uniform(0.9, 1.1),
            width=v.width,
            height=v.height,
        )
        for v in base
    ]
