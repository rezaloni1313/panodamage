"""Merging detections from overlapping tiles / views.

Adjacent perspective views overlap by design, so the same pothole is usually
detected 2–4 times.  We merge per class with Weighted Box Fusion (or NMS) in
panorama coordinates.  For 360° panoramas the x axis is circular: a box at
x = 10 and one at x = W - 10 can be the same object, so IoU is evaluated with
the boxes shifted by -W, 0 and +W.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class Candidate:
    cls_id: int
    score: float
    box: np.ndarray
    view: str = ""
    polygon: Optional[np.ndarray] = None
    det_score: float = 0.0
    verifier_score: Optional[float] = None
    ref: int = -1  # index of the originating TileDetection


@dataclass
class Cluster:
    members: List[Candidate] = field(default_factory=list)
    box: Optional[np.ndarray] = None


def _area(b: np.ndarray) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def best_shift(a: np.ndarray, b: np.ndarray, wrap_width: Optional[float]) -> float:
    """The horizontal shift of ``b`` (0 or ±W) that best overlaps ``a``."""
    if not wrap_width:
        return 0.0
    shifts = (0.0, wrap_width, -wrap_width)
    inters = [_inter(a, b + np.array([s, 0, s, 0])) for s in shifts]
    return shifts[int(np.argmax(inters))]


def wrap_iou(a: np.ndarray, b: np.ndarray, wrap_width: Optional[float] = None) -> float:
    s = best_shift(a, b, wrap_width)
    b = b + np.array([s, 0, s, 0])
    inter = _inter(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def wrap_iomin(a: np.ndarray, b: np.ndarray, wrap_width: Optional[float] = None) -> float:
    """Intersection over the smaller box – merges fragments of long cracks."""
    s = best_shift(a, b, wrap_width)
    b = b + np.array([s, 0, s, 0])
    m = min(_area(a), _area(b))
    return _inter(a, b) / m if m > 0 else 0.0


def normalize_box(box: np.ndarray, wrap_width: Optional[float]) -> np.ndarray:
    """Shift a box so that x1 lies in [0, W)."""
    if not wrap_width:
        return box
    shift = np.floor(box[0] / wrap_width) * wrap_width
    return box - np.array([shift, 0, shift, 0])


def _cluster(
    cands: Sequence[Candidate], iou_thr: float, wrap_width: Optional[float], iomin_thr: Optional[float]
) -> List[Cluster]:
    clusters: List[Cluster] = []
    for c in sorted(cands, key=lambda c: -c.score):
        target = None
        for cl in clusters:
            if wrap_iou(cl.box, c.box, wrap_width) >= iou_thr or (
                iomin_thr is not None and wrap_iomin(cl.box, c.box, wrap_width) >= iomin_thr
            ):
                target = cl
                break
        if target is None:
            clusters.append(Cluster([c], c.box.copy()))
            continue
        s = best_shift(target.box, c.box, wrap_width)
        shifted = Candidate(**{**c.__dict__, "box": c.box + np.array([s, 0, s, 0])})
        if shifted.polygon is not None:
            shifted.polygon = shifted.polygon + np.array([s, 0])
        target.members.append(shifted)
        boxes = np.stack([m.box for m in target.members])
        w = np.array([m.score for m in target.members])
        target.box = (boxes * w[:, None]).sum(0) / w.sum()
    return clusters


def fuse(
    cands: Sequence[Candidate],
    method: str = "wbf",
    iou_thr: float = 0.45,
    wrap_width: Optional[float] = None,
    iomin_thr_by_class: Optional[dict] = None,
    min_views_for_full_score: int = 1,
) -> List[Cluster]:
    """Class-wise fusion. Returns clusters whose ``box`` is the fused box.

    * ``wbf`` – score-weighted average box of each cluster, score = max member.
    * ``nms`` – keep the top-scoring box of each cluster.
    """
    iomin_thr_by_class = iomin_thr_by_class or {}
    out: List[Cluster] = []
    for cls in sorted({c.cls_id for c in cands}):
        group = [c for c in cands if c.cls_id == cls]
        for cl in _cluster(group, iou_thr, wrap_width, iomin_thr_by_class.get(cls)):
            if method == "nms":
                cl.box = cl.members[0].box.copy()
            elif method == "wbf" and len(cl.members) > 1:
                # Cracks fragments: union box rather than average, so the whole crack is covered.
                if cls in iomin_thr_by_class:
                    boxes = np.stack([m.box for m in cl.members])
                    cl.box = np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])
            elif method not in ("wbf", "nms"):
                raise ValueError(f"Unknown fusion method '{method}'")
            cl.box = normalize_box(cl.box, wrap_width)
            n_views = len({m.view for m in cl.members})
            if n_views < min_views_for_full_score:
                for m in cl.members:
                    m.score *= (n_views / min_views_for_full_score) ** 0.5
            out.append(cl)
    return out
