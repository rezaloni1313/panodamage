"""Drawing detections on panoramas (seam-aware) and tiles."""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .pipeline import ImageResult

# BGR colours per damage type, severity changes the label background.
TYPE_COLORS = {"crack": (0, 200, 255), "pothole": (40, 40, 230), "manhole": (230, 160, 30)}
SEVERITY_COLORS = {"low": (80, 180, 80), "medium": (0, 165, 255), "high": (0, 0, 220), "unknown": (128, 128, 128)}


def _label(img, text, x, y, color, scale):
    th = max(1, int(round(scale * 2)))
    (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    y = max(tht + base + 2, y)
    cv2.rectangle(img, (x, y - tht - base - 4), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)


def draw_result(image: np.ndarray, result: ImageResult, alpha: float = 0.35, max_width: Optional[int] = None) -> np.ndarray:
    h, w = image.shape[:2]
    scale = max(0.5, w / 4000.0)
    lw = max(2, int(w / 1500))
    shifts = (0.0, -float(w)) if result.spherical else (0.0,)

    # Pass 1: translucent mask fill.
    overlay = image.copy()
    for det in result.detections:
        if det.polygon is not None:
            color = TYPE_COLORS.get(det.damage_type, (255, 255, 255))
            for s in shifts:
                cv2.fillPoly(overlay, [np.round(det.polygon + np.array([s, 0])).astype(np.int32)], color)
    out = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    # Pass 2: crisp outlines, boxes and labels.
    for det in result.detections:
        color = TYPE_COLORS.get(det.damage_type, (255, 255, 255))
        for s in shifts:  # draw twice so boxes crossing the 360° seam appear on both sides
            x1, y1, x2, y2 = det.box + np.array([s, 0, s, 0])
            if x2 < 0 or x1 > w:
                continue
            if det.polygon is not None:
                pts = np.round(det.polygon + np.array([s, 0])).astype(np.int32)
                cv2.polylines(out, [pts], True, color, lw, cv2.LINE_AA)
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, lw, cv2.LINE_AA)
            text = f"{det.cls_name} {det.score:.2f}"
            m = det.metrics
            if "length_m" in m:
                text += f" {m['length_m']:.1f}m"
            elif "area_m2" in m:
                text += f" {m['area_m2']:.2f}m2"
            if det.severity != "unknown":
                text += f" [{det.severity}]"
            _label(out, text, int(max(0, x1)), int(y1) - 2, SEVERITY_COLORS.get(det.severity, color), scale)
    if max_width and w > max_width:
        out = cv2.resize(out, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    return out
