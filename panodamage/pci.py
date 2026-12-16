"""Pavement Condition Index (PCI) after ASTM D6433 (asphalt-surfaced roads, metric units).

ASTM D6433, "Standard Practice for Roads and Parking Lots Pavement Condition Index Surveys", rates a sample unit
(asphalt: 225 +/- 90 m2) from 100 (perfect) to 0 (failed):

1. For each distress type and severity, sum its quantity in the sample unit (m2, m or count, see ``DISTRESSES``) and
   compute the density = quantity / unit area * 100 (%).
2. Read the deduct value (DV) of each (distress, severity) from its deduct curve.
3. If at most one DV is greater than 2, CDV = total of the DVs. Otherwise keep the m largest DVs with
   m = 1 + 9/98 * (100 - HDV) (HDV = highest DV, m <= 10); the fractional part of m multiplies the next DV.
4. Iterate: q = number of DVs > 2, TDV = their total, CDV = f_q(TDV) from the AC corrected-deduct curves; set the
   smallest DV > 2 to 2 and repeat until q = 1 (f_1(TDV) = TDV). The largest CDV is used.
5. PCI = 100 - max CDV, and the rating comes from ``RATINGS``.

The standard gives the deduct curves only as graphs. ``DEDUCT_CURVES`` and ``CDV_CURVES`` are numeric versions of
them (see the comments for the source of every curve); they are plain tables, so a licensed digitisation can replace
them without changing any code (``load_curves``).

Cracks: PCI does not use the crack type for the map, but ASTM D6433 rates alligator (fatigue) cracking by its AREA and
longitudinal/transverse cracking by its LENGTH on different curves, so the type is kept here. Longitudinal and
transverse cracks are ONE distress in the standard (summed per severity), not two.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SEVERITIES = ("low", "medium", "high")
FT2_PER_M2 = 10.7639

# distress key -> (ASTM D6433 asphalt distress number, unit of the quantity)
DISTRESSES: Dict[str, Tuple[int, str]] = {
    "alligator": (1, "m2"),
    "long_trans": (10, "m"),
    "patching": (11, "m2"),
    "pothole": (13, "count"),
}

# ASTM D6433 PCI rating scale (standard 7-class scale)
RATINGS = ((86, "Good"), (71, "Satisfactory"), (56, "Fair"), (41, "Poor"), (26, "Very Poor"), (11, "Serious"),
           (0, "Failed"))

# Deduct curves: (distress, severity) -> list of (density %, deduct value), interpolated linearly in log10(density),
# continued with the last segment's slope past the last point (up to density 100 %), DV kept in 0..100. Points read from the ASTM D6433 asphalt graphs as digitised in the
# open-source pavement_condition_index library (observed_deduct_values.rb); they agree within 1-2 DV with the
# polynomials of Wu (2015) and reproduce the deduct values written by LiDAR360 (LiMMP) for section 6_10_1.
_LT_D = (0.1, 0.2, 0.4, 1, 2, 4, 10, 20, 30)
_AC_D = (0.1, 0.2, 0.4, 1, 2, 4, 10, 20, 40, 100)
_PA_D = (0.1, 0.2, 0.4, 1, 2, 4, 10, 20, 40, 50)
_PO_D = (0.01, 0.02, 0.04, 0.1, 0.2, 0.4, 1, 2, 4, 10)
_DV = {
    ("alligator", "low"): (_AC_D, (3.7, 4.0, 4.9, 10.7, 16.9, 23.7, 32.8, 40.0, 48.7, 61.7)),
    ("alligator", "medium"): (_AC_D, (6.3, 9.9, 13.8, 21.3, 27.9, 35.3, 45.8, 54.8, 64.3, 77.4)),
    ("alligator", "high"): (_AC_D, (11.9, 15.6, 20.1, 30.0, 39.9, 49.8, 61.1, 70.0, 78.9, 91.1)),
    ("long_trans", "low"): (_LT_D, (0.0, 0.0, 0.3, 2.0, 5.2, 9.3, 16.7, 23.9, 28.5)),
    ("long_trans", "medium"): (_LT_D, (0.0, 0.7, 3.3, 8.7, 14.1, 20.0, 30.4, 39.8, 44.4)),
    ("long_trans", "high"): (_LT_D, (3.9, 6.7, 10.9, 18.3, 27.0, 38.9, 60.9, 79.1, 86.9)),
    ("patching", "low"): (_PA_D, (0.0, 0.3, 0.5, 2.0, 4.3, 7.9, 16.1, 23.3, 31.3, 33.0)),
    ("patching", "medium"): (_PA_D, (2.6, 3.8, 5.7, 9.4, 13.6, 19.6, 31.3, 42.0, 54.1, 57.6)),
    ("patching", "high"): (_PA_D, (6.3, 8.6, 12.9, 19.4, 25.3, 33.7, 51.9, 67.0, 77.6, 80.2)),
    ("pothole", "low"): (_PO_D, (1.8, 5.6, 10.9, 21.7, 31.6, 42.5, 58.3, 71.4, 84.0, 100.0)),
    ("pothole", "medium"): (_PO_D, (6.0, 10.7, 18.9, 34.6, 49.7, 66.0, 91.7, 100.0, 100.0, 100.0)),
    ("pothole", "high"): (_PO_D, (20.1, 27.6, 37.6, 55.4, 71.4, 87.7, 100.0, 100.0, 100.0, 100.0)),
}
DEDUCT_CURVES: Dict[Tuple[str, str], List[Tuple[float, float]]] = {k: list(zip(d, v)) for k, (d, v) in _DV.items()}

# AC corrected deduct curves: q -> list of (TDV, CDV), linear in TDV (below TDV 30: straight line to 0; above 200:
# held). q = 1 is CDV = TDV. Same source (observed_corrected_deduct_values.rb, asphalt q2..q7, digitised from ASTM).
_TDV = tuple(range(30, 201, 10))
_CDV = {
    2: (21.9, 29.3, 36.9, 43.7, 50.4, 57.4, 63.7, 69.8, 75.4, 80.7, 85.6, 90.0, 93.9, 97.6, 101.3, 104.3, 106.7, 108.9),
    3: (16.7, 24.3, 31.1, 37.8, 44.8, 50.7, 56.9, 63.0, 68.3, 73.1, 78.3, 83.3, 88.0, 92.0, 96.3, 99.8, 103.0, 105.0),
    4: (12.4, 19.3, 26.3, 33.0, 39.4, 45.6, 51.1, 56.7, 62.4, 67.8, 73.1, 78.5, 82.8, 86.9, 90.4, 93.3, 95.9, 98.1),
    5: (9.3, 16.3, 22.8, 28.9, 35.2, 40.9, 46.7, 51.9, 57.0, 62.4, 67.2, 72.2, 76.7, 80.9, 84.8, 88.1, 91.1, 93.3),
    6: (6.1, 13.1, 19.8, 25.6, 31.7, 37.6, 43.0, 48.1, 53.3, 58.7, 63.1, 68.0, 72.8, 77.2, 81.3, 84.6, 87.6, 90.2),
    7: (6.1, 13.1, 19.8, 25.6, 31.7, 37.6, 43.0, 48.1, 53.3, 58.7, 63.1, 67.4, 71.3, 74.8, 77.2, 79.4, 81.1, 82.2),
}
CDV_CURVES: Dict[int, List[Tuple[float, float]]] = {q: list(zip(_TDV, v)) for q, v in _CDV.items()}

CURVE_SOURCES: Dict[str, str] = {
    "deduct": "ASTM D6433 asphalt deduct curves, points digitised in brandnewbox/pavement_condition_index "
              "(github.com/brandnewbox/pavement_condition_index, lookups/observed_deduct_values.rb); cross-checked "
              "with Wu, K. (2015) Development of PCI-based Pavement Performance Model for Management of Road "
              "Infrastructure System, M.S. thesis, Arizona State University, Appendix A",
    "cdv": "ASTM D6433 asphalt CDV curves q=2..7, same library (observed_corrected_deduct_values.rb); q>7 uses q=7",
    "density": "alligator, patching: m2/m2; longitudinal & transverse: m/m2 (as LiDAR360 LiMMP); potholes: count/ft2; x 100",
}


# 4-class condition scale used in the paper (PCI from 0 to 100), with its map colours
CONDITION_CLASSES = ((80, "Good", "#1a9641"), (65, "Moderate", "#ffd92f"), (40, "Degraded", "#f28e2b"),
                     (0, "More degraded", "#d7191c"))


def condition_class(pci: float) -> str:
    """0-40 more degraded, 40-65 degraded, 65-80 moderate, 80-100 good (a value on a limit goes to the better class)."""
    for lo, name, _ in CONDITION_CLASSES:
        if pci >= lo:
            return name
    return CONDITION_CLASSES[-1][1]


def condition_colour(pci: float) -> str:
    for lo, _, col in CONDITION_CLASSES:
        if pci >= lo:
            return col
    return CONDITION_CLASSES[-1][2]


def rating(pci: float) -> str:
    for lo, name in RATINGS:
        if pci >= lo:
            return name
    return "Failed"


def deduct_value(distress: str, severity: str, density: float,
                 curves: Optional[Mapping[Tuple[str, str], Sequence[Tuple[float, float]]]] = None) -> float:
    """DV of one (distress, severity) at ``density`` % (0 when the density is 0)."""
    if density is None or not math.isfinite(density) or density <= 0:
        return 0.0
    pts = (curves or DEDUCT_CURVES)[(distress, severity)]
    d = np.array([p[0] for p in pts], float)
    v = np.array([p[1] for p in pts], float)
    x = math.log10(min(max(density, 1e-4), 100.0))
    lx = np.log10(d)
    if x <= lx[0]:                       # below the first knot: go linearly in density down to (0, 0)
        return float(max(0.0, v[0] * density / d[0]))
    if x > lx[-1] and len(lx) > 1:      # past the last digitised point: continue the last segment (log density)
        slope = (v[-1] - v[-2]) / (lx[-1] - lx[-2])
        return float(np.clip(v[-1] + max(slope, 0.0) * (x - lx[-1]), 0.0, 100.0))
    return float(np.clip(np.interp(x, lx, v), 0.0, 100.0))


def corrected_deduct(q: int, tdv: float, curves: Optional[Mapping[int, Sequence[Tuple[float, float]]]] = None) -> float:
    if q <= 1:
        return float(tdv)
    cc = curves or CDV_CURVES
    pts = cc[min(q, max(cc))]
    t = np.array([p[0] for p in pts], float)
    c = np.array([p[1] for p in pts], float)
    if tdv <= t[0]:
        return float(c[0] * tdv / t[0]) if t[0] > 0 else 0.0
    return float(min(100.0, np.interp(tdv, t, c)))  # CDV > 100 means PCI 0


@dataclass
class PCIResult:
    pci: float
    rating: str
    max_cdv: float
    deducts: List[Tuple[str, str, float, float, float]] = field(default_factory=list)  # distress, sev, qty, density, DV
    iterations: List[Tuple[int, float, float]] = field(default_factory=list)          # q, TDV, CDV

    def as_dict(self) -> Dict:
        return {"pci": round(self.pci, 2), "rating": self.rating, "max_cdv": round(self.max_cdv, 2),
                "deducts": [dict(distress=a, severity=b, quantity=round(c, 4), density=round(d, 4), dv=round(e, 2))
                            for a, b, c, d, e in self.deducts],
                "iterations": [dict(q=a, tdv=round(b, 2), cdv=round(c, 2)) for a, b, c in self.iterations]}


def pci_from_deducts(dvs: Iterable[float], cdv_curves=None) -> Tuple[float, float, List[Tuple[int, float, float]]]:
    """ASTM D6433 steps 3-5 from a list of deduct values. Returns (PCI, max CDV, iterations)."""
    dv = sorted((float(x) for x in dvs if x and x > 0), reverse=True)
    if not dv:
        return 100.0, 0.0, []
    if sum(1 for x in dv if x > 2.0) <= 1:
        tdv = sum(dv)
        return max(0.0, 100.0 - tdv), tdv, [(1, tdv, tdv)]
    m = min(10.0, 1.0 + 9.0 / 98.0 * (100.0 - dv[0]))
    k = int(m)
    kept = dv[:k]
    if len(dv) > k:
        kept.append(dv[k] * (m - k))
    its = []
    cur = list(kept)
    while True:
        q = sum(1 for x in cur if x > 2.0)
        tdv = sum(cur)
        cdv = corrected_deduct(q, tdv, cdv_curves)
        its.append((q, tdv, cdv))
        if q <= 1:
            break
        i = min((i for i, x in enumerate(cur) if x > 2.0), key=lambda i: cur[i])
        cur[i] = 2.0
    best = max(c for _, _, c in its)
    return max(0.0, 100.0 - best), best, its


def compute_pci(quantities: Mapping[Tuple[str, str], float], unit_area_m2: float,
                deduct_curves=None, cdv_curves=None) -> PCIResult:
    """PCI of one sample unit from {(distress, severity): quantity} (units as in ``DISTRESSES``)."""
    rows = []
    for (dist, sev), qty in sorted(quantities.items()):
        if qty <= 0:
            continue
        dens = 100.0 * qty / unit_area_m2
        if DISTRESSES[dist][1] == "count":       # potholes: count per sample-unit area in ft2 (the pothole graph is
            dens /= FT2_PER_M2                    # in counts per ft2; LiDAR360 LiMMP also divides by 10.764)
        rows.append((dist, sev, float(qty), dens, deduct_value(dist, sev, dens, deduct_curves)))
    p, best, its = pci_from_deducts([r[4] for r in rows], cdv_curves)
    return PCIResult(p, rating(p), best, rows, its)


def load_curves(path: str) -> None:
    """Replace the built-in curves with a JSON file {"deduct": {"alligator|low": [[d, dv], ...], ...},
    "cdv": {"2": [[tdv, cdv], ...], ...}}."""
    with open(path, encoding="utf-8") as f:
        js = json.load(f)
    if "deduct" in js:
        DEDUCT_CURVES.clear()
        DEDUCT_CURVES.update({tuple(k.split("|")): [tuple(p) for p in v] for k, v in js["deduct"].items()})
    if "cdv" in js:
        CDV_CURVES.clear()
        CDV_CURVES.update({int(k): [tuple(p) for p in v] for k, v in js["cdv"].items()})
