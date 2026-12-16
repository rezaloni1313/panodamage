"""Panorama-level evaluation of the *whole* pipeline (not just the tile detector).

Uses seam-aware IoU and reports per-class AP (all-point interpolation, as in
COCO / VOC2010+), precision, recall and F1 at the operating threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .fusion import wrap_iou


@dataclass
class _ClassAcc:
    scores: List[float] = field(default_factory=list)
    tp: List[int] = field(default_factory=list)
    n_gt: int = 0


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


class Evaluator:
    def __init__(self, class_names: Sequence[str], iou_thrs: Sequence[float] = (0.5,), score_thr: float = 0.0):
        self.class_names = list(class_names)
        self.iou_thrs = list(iou_thrs)
        self.score_thr = score_thr
        self.acc = {t: {c: _ClassAcc() for c in range(len(class_names))} for t in self.iou_thrs}

    def add(self, pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, wrap_width: Optional[float] = None) -> None:
        pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
        gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
        pred_scores = np.asarray(pred_scores, dtype=np.float64)
        pred_cls = np.asarray(pred_cls, dtype=int)
        gt_cls = np.asarray(gt_cls, dtype=int)
        for thr in self.iou_thrs:
            for c in range(len(self.class_names)):
                acc = self.acc[thr][c]
                g = gt_boxes[gt_cls == c]
                acc.n_gt += len(g)
                sel = np.where(pred_cls == c)[0]
                sel = sel[np.argsort(-pred_scores[sel])]
                used = np.zeros(len(g), bool)
                for i in sel:
                    ious = np.array([wrap_iou(pred_boxes[i], gb, wrap_width) for gb in g]) if len(g) else np.zeros(0)
                    j = int(np.argmax(ious)) if len(ious) else -1
                    hit = j >= 0 and ious[j] >= thr and not used[j]
                    if hit:
                        used[j] = True
                    acc.scores.append(float(pred_scores[i]))
                    acc.tp.append(int(hit))

    def compute(self) -> Dict:
        report: Dict = {"per_class": {}, "iou_thresholds": self.iou_thrs}
        maps = []
        for thr in self.iou_thrs:
            aps = []
            for c, name in enumerate(self.class_names):
                acc = self.acc[thr][c]
                order = np.argsort(-np.array(acc.scores)) if acc.scores else np.zeros(0, int)
                tp = np.array(acc.tp)[order] if acc.tp else np.zeros(0)
                scores = np.array(acc.scores)[order] if acc.scores else np.zeros(0)
                ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
                recall = ctp / max(1, acc.n_gt)
                precision = ctp / np.maximum(1, ctp + cfp)
                ap = average_precision(recall, precision) if acc.n_gt and len(tp) else 0.0
                aps.append(ap)
                entry = report["per_class"].setdefault(name, {"n_gt": acc.n_gt})
                entry[f"AP@{thr:.2f}"] = round(ap, 4)
                if thr == self.iou_thrs[0]:
                    m = scores >= self.score_thr
                    t = int(tp[m].sum()) if len(tp) else 0
                    fp = int(m.sum()) - t
                    p = t / max(1, t + fp)
                    r = t / max(1, acc.n_gt)
                    entry.update({"TP": t, "FP": fp, "FN": acc.n_gt - t, "precision": round(p, 4),
                                  "recall": round(r, 4), "F1": round(2 * p * r / max(1e-9, p + r), 4)})
            report[f"mAP@{thr:.2f}"] = round(float(np.mean(aps)), 4) if aps else 0.0
            maps.append(np.mean(aps) if aps else 0.0)
        if len(self.iou_thrs) > 1:
            report["mAP@mean"] = round(float(np.mean(maps)), 4)
        return report
