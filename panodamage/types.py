"""Data structures shared across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class TileDetection:
    """A raw detection in tile (view) coordinates."""

    cls_id: int
    score: float
    box: np.ndarray  # x1, y1, x2, y2 in tile pixels
    tile_index: int
    polygon: Optional[np.ndarray] = None  # (N, 2) tile pixels, from segmentation models
    verifier_probs: Optional[np.ndarray] = None  # [background, class0, class1, ...]
    fused_score: Optional[float] = None


@dataclass
class Detection:
    """A final detection in source-image (panorama) coordinates."""

    cls_id: int
    cls_name: str
    damage_type: str
    score: float
    box: np.ndarray  # x1, y1, x2, y2 – x2 may exceed the image width at the 360° seam
    det_score: float = 0.0
    verifier_score: Optional[float] = None
    polygon: Optional[np.ndarray] = None
    n_views: int = 1
    views: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    severity: str = "unknown"
    geo: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        def r(x, n=2):
            return None if x is None else round(float(x), n)

        return {
            "class_id": int(self.cls_id),
            "class_name": self.cls_name,
            "damage_type": self.damage_type,
            "score": r(self.score, 4),
            "detector_score": r(self.det_score, 4),
            "verifier_score": r(self.verifier_score, 4),
            "box": [r(v, 1) for v in self.box],
            "polygon": None if self.polygon is None else [[r(x, 1), r(y, 1)] for x, y in self.polygon],
            "n_views": int(self.n_views),
            "views": list(self.views),
            "metrics": {k: (r(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in self.metrics.items()},
            "severity": self.severity,
            "geo": self.geo,
        }
