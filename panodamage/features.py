"""Hand-crafted texture / shape features for the classical-ML verifier.

The verifier is a second opinion on every deep-learning detection.  It uses
features that are known to separate pavement distress from look-alikes
(shadows, tar sealing, lane paint, wet patches, drain grates):

* HOG – edge structure (crack direction, circular manhole rim)
* LBP – micro-texture (rough pothole bottom vs. smooth asphalt)
* GLCM – co-occurrence statistics (contrast, homogeneity, energy, correlation)
* Gabor energies – oriented thin structures at several scales
* Hessian ridge response – thin *dark* lines, the signature of cracks
* Intensity / colour statistics, edge density, contour circularity
* Box geometry – aspect ratio, size and position in the view

Only NumPy and OpenCV are used so the features are fast and portable.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

FEATURE_VERSION = 3


def hog_features(gray: np.ndarray, cells: int = 6, bins: int = 9) -> np.ndarray:
    """Histogram of oriented gradients (Dalal–Triggs, unsigned, L2-Hys).

    ``cells`` x ``cells`` cells, non-overlapping 2x2-cell blocks. Implemented in
    NumPy because OpenCV 5 dropped ``cv2.HOGDescriptor``.
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    h, w = g.shape
    ch, cw = h // cells, w // cells
    mag, ang = mag[: ch * cells, : cw * cells], ang[: ch * cells, : cw * cells]
    # Linear interpolation between the two nearest orientation bins.
    pos = ang / (180.0 / bins) - 0.5
    b0 = np.floor(pos).astype(int) % bins
    b1 = (b0 + 1) % bins
    w1 = pos - np.floor(pos)
    hist = np.zeros((cells, cells, bins), np.float64)
    cy = (np.arange(ch * cells) // ch)[:, None].repeat(cw * cells, 1)
    cx = (np.arange(cw * cells) // cw)[None, :].repeat(ch * cells, 0)
    np.add.at(hist, (cy, cx, b0), mag * (1 - w1))
    np.add.at(hist, (cy, cx, b1), mag * w1)
    blocks = []
    for by in range(0, cells - 1, 2):
        for bx in range(0, cells - 1, 2):
            v = hist[by : by + 2, bx : bx + 2].ravel()
            v = v / np.sqrt((v**2).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            blocks.append(v / np.sqrt((v**2).sum() + 1e-6))
    return np.concatenate(blocks)


def _lbp_hist(gray: np.ndarray) -> np.ndarray:
    """Rotation-invariant uniform LBP (P=8, R=1) histogram with 10 bins."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = [(g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx] >= c).astype(np.uint8) for dy, dx in offsets]
    bits = np.stack(bits, 0)
    transitions = np.abs(np.diff(np.concatenate([bits, bits[:1]], 0).astype(np.int8), axis=0)).sum(0)
    ones = bits.sum(0)
    code = np.where(transitions <= 2, ones, 9)  # 0..8 uniform patterns, 9 = non-uniform
    hist = np.bincount(code.ravel(), minlength=10).astype(np.float64)
    return hist / max(1.0, hist.sum())


def _glcm_features(gray: np.ndarray, levels: int = 16) -> np.ndarray:
    q = (gray.astype(np.int32) * levels // 256).clip(0, levels - 1)
    feats = []
    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        h, w = q.shape
        y0, y1 = max(0, -dy), h - max(0, dy)
        x0, x1 = max(0, -dx), w - max(0, dx)
        a = q[y0:y1, x0:x1]
        b = q[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        m = np.bincount((a * levels + b).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        m = m + m.T
        m /= max(1.0, m.sum())
        contrast = (m * (i - j) ** 2).sum()
        dissim = (m * np.abs(i - j)).sum()
        homog = (m / (1.0 + (i - j) ** 2)).sum()
        energy = np.sqrt((m**2).sum())
        mu_i, mu_j = (i * m).sum(), (j * m).sum()
        sd_i = np.sqrt(((i - mu_i) ** 2 * m).sum())
        sd_j = np.sqrt(((j - mu_j) ** 2 * m).sum())
        corr = ((i - mu_i) * (j - mu_j) * m).sum() / (sd_i * sd_j + 1e-9)
        feats.extend([contrast, dissim, homog, energy, corr])
    return np.array(feats)


_GABOR = {}


def _gabor_features(gray: np.ndarray) -> np.ndarray:
    img = gray.astype(np.float32) / 255.0
    feats = []
    for lambd in (4.0, 8.0):
        for k in range(4):
            theta = k * np.pi / 4
            key = (lambd, k)
            if key not in _GABOR:
                kern = cv2.getGaborKernel((15, 15), sigma=0.56 * lambd, theta=theta, lambd=lambd, gamma=0.5, psi=0)
                _GABOR[key] = kern - kern.mean()
            r = np.abs(cv2.filter2D(img, cv2.CV_32F, _GABOR[key]))
            feats.extend([r.mean(), r.std()])
    feats = np.array(feats)
    # Orientation anisotropy: cracks respond strongly to one orientation only.
    energies = feats[0::2].reshape(2, 4)
    aniso = (energies.max(1) - energies.min(1)) / (energies.mean(1) + 1e-9)
    return np.concatenate([feats, aniso])


def ridge_response(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Hessian-based response to thin dark lines (positive on dark ridges)."""
    img = cv2.GaussianBlur(gray.astype(np.float32) / 255.0, (0, 0), sigma)
    dxx = cv2.Sobel(img, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(img, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(img, cv2.CV_32F, 1, 1, ksize=3)
    tmp = np.sqrt((dxx - dyy) ** 2 + 4 * dxy**2)
    l1 = 0.5 * (dxx + dyy + tmp)  # largest eigenvalue
    # Dark line on bright background => large positive curvature across the line.
    return np.maximum(l1, 0) * sigma**2


def _ridge_features(gray: np.ndarray) -> np.ndarray:
    feats = []
    for s in (1.0, 2.0, 4.0):
        r = ridge_response(gray, s)
        thr = r.mean() + 2 * r.std()
        feats.extend([r.mean(), np.percentile(r, 90), (r > thr).mean()])
    return np.array(feats)


def _intensity_features(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float64) / 255.0
    mu, sd = g.mean(), g.std() + 1e-9
    skew = ((g - mu) ** 3).mean() / sd**3
    kurt = ((g - mu) ** 4).mean() / sd**4
    p = np.percentile(g, [5, 25, 50, 75, 95])
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float64) / 255.0
    # Centre vs. surround contrast: potholes and manholes differ from the ring around them.
    h, w = g.shape
    cy, cx = h // 2, w // 2
    centre = g[cy - h // 4 : cy + h // 4, cx - w // 4 : cx + w // 4]
    ring_mask = np.ones_like(g, bool)
    ring_mask[cy - h // 4 : cy + h // 4, cx - w // 4 : cx + w // 4] = False
    cs = centre.mean() - g[ring_mask].mean()
    return np.concatenate([[mu, sd, skew, kurt], p, hsv.mean(0), hsv.std(0), [cs]])


def _edge_features(gray: np.ndarray) -> np.ndarray:
    v = np.median(gray)
    edges = cv2.Canny(gray, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    hist, _ = np.histogram(ang, bins=12, range=(0, np.pi), weights=mag)
    hist = hist / (hist.sum() + 1e-9)
    entropy = -(hist * np.log(hist + 1e-12)).sum()
    # Largest contour circularity / ellipse fit (manhole covers are round / elliptical).
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    circ, fill, axis_ratio = 0.0, 0.0, 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area, per = cv2.contourArea(c), cv2.arcLength(c, True)
        circ = 4 * np.pi * area / (per**2 + 1e-9)
        fill = area / gray.size
        if len(c) >= 5:
            (_, _), (ma, mi), _ = cv2.fitEllipse(c)
            axis_ratio = min(ma, mi) / (max(ma, mi) + 1e-9)
    return np.array([edges.mean() / 255.0, mag.mean(), mag.std(), entropy, circ, fill, axis_ratio])


def crop_with_context(image: np.ndarray, box: Sequence[float], context: float, size: int) -> np.ndarray:
    """Square-ish crop around ``box`` padded by ``context`` x box size, resized to ``size``."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
    x1, x2 = x1 - context * bw, x2 + context * bw
    y1, y2 = y1 - context * bh, y2 + context * bh
    xi1, yi1 = int(np.clip(np.floor(x1), 0, w - 1)), int(np.clip(np.floor(y1), 0, h - 1))
    xi2, yi2 = int(np.clip(np.ceil(x2), xi1 + 1, w)), int(np.clip(np.ceil(y2), yi1 + 1, h))
    crop = image[yi1:yi2, xi1:xi2]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def extract_features(
    image: np.ndarray,
    box: Sequence[float],
    crop_size: int = 96,
    context: float = 0.15,
) -> np.ndarray:
    """Feature vector for one candidate region of a BGR tile.

    The detector score is deliberately *not* a feature: ground-truth training
    crops have none, and the two scores are combined later by score fusion.
    """
    crop = crop_with_context(image, box, context, crop_size)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)  # illumination robustness
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    geom = np.array(
        [
            np.log(bw / bh),
            np.log(bw * bh / (w * h)),
            ((y1 + y2) / 2) / h,  # vertical position: far/near in a road view
            ((x1 + x2) / 2) / w,
        ]
    )
    parts = [
        hog_features(gray_eq),
        _lbp_hist(gray_eq),
        _glcm_features(gray_eq),
        _gabor_features(gray_eq),
        _ridge_features(gray),
        _intensity_features(crop, gray),
        _edge_features(gray),
        geom,
    ]
    feats = np.concatenate([np.asarray(p, dtype=np.float64).ravel() for p in parts])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
