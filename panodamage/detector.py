"""Deep-learning detector (Ultralytics YOLO, detection or instance segmentation).

Segmentation weights (``*-seg.pt``) are recommended: crack masks are needed for
length / width measurement, and mask outlines give far tighter panorama
footprints than boxes after re-projection.
"""
from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np

from .config import DetectorConfig
from .tiling import Tile
from .types import TileDetection

log = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


class YoloDetector:
    def __init__(self, cfg: DetectorConfig, num_classes: int):
        from ultralytics import YOLO

        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model = YOLO(cfg.weights)
        names = getattr(self.model, "names", None) or {}
        if names and len(names) != num_classes:
            raise ValueError(
                f"Detector weights have {len(names)} classes {dict(names)} but the config lists {num_classes}. "
                "Make the config 'classes' match the dataset the model was trained on."
            )
        self.is_segmentation = getattr(self.model, "task", "detect") == "segment"
        log.info("Loaded %s (%s) on %s", cfg.weights, "segment" if self.is_segmentation else "detect", self.device)

    def predict(self, tiles: Sequence[Tile]) -> List[TileDetection]:
        out: List[TileDetection] = []
        bs = max(1, self.cfg.batch)
        for start in range(0, len(tiles), bs):
            chunk = tiles[start : start + bs]
            results = self.model.predict(
                [t.image for t in chunk],  # BGR numpy arrays
                imgsz=self.cfg.imgsz,
                conf=self.cfg.conf,
                iou=self.cfg.iou,
                device=self.device,
                half=self.cfg.half and self.device != "cpu",
                augment=self.cfg.augment,
                retina_masks=True,
                verbose=False,
            )
            for offset, (tile, res) in enumerate(zip(chunk, results)):
                out.extend(self._parse(res, tile, start + offset))
        return out

    def _parse(self, res, tile: Tile, tile_index: int) -> List[TileDetection]:
        dets: List[TileDetection] = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        boxes = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        polygons = res.masks.xy if (res.masks is not None) else [None] * len(boxes)
        for box, score, cls, poly in zip(boxes, scores, classes, polygons):
            score = float(score)
            if tile.border_distance(box) < self.cfg.border_margin_px:
                score *= self.cfg.border_penalty  # truncated by the tile edge; another view sees it whole
            dets.append(
                TileDetection(
                    cls_id=int(cls),
                    score=score,
                    box=box.astype(np.float64),
                    tile_index=tile_index,
                    polygon=None if poly is None or len(poly) < 3 else np.asarray(poly, dtype=np.float64),
                )
            )
        return dets
