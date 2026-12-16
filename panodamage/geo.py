"""Geo-referencing detections from camera poses.

Two pose sources are supported:

* GPS: ``image,lat,lon[,heading][,camera_height]`` – results in WGS84 lat/lon.
* Projected (mobile-mapping trajectory, e.g. ETRS89 / UTM 32N): either
  ``image,x,y[,heading]`` or a mobile-mapping export with the columns
  ``Timestamp, Filename, Origin(E, N, H), Direction(E, N, H), Up(E, N, H), ...``
  – results in the same projected metres, which is exact at these distances
  and matches GIS reference layers directly.

``heading`` is the compass bearing (degrees clockwise from north/grid north)
of the panorama centre column (yaw 0). For trajectory exports it is derived
from the ``Direction`` vector.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

EARTH_RADIUS_M = 6_371_008.8


def destination_point(lat: float, lon: float, bearing_deg: float, distance_m: float):
    """Great-circle destination from (lat, lon) after travelling ``distance_m`` along ``bearing_deg``."""
    phi1, lam1 = np.radians(lat), np.radians(lon)
    theta = np.radians(bearing_deg)
    delta = distance_m / EARTH_RADIUS_M
    phi2 = np.arcsin(np.sin(phi1) * np.cos(delta) + np.cos(phi1) * np.sin(delta) * np.cos(theta))
    lam2 = lam1 + np.arctan2(np.sin(theta) * np.sin(delta) * np.cos(phi1), np.cos(delta) - np.sin(phi1) * np.sin(phi2))
    return float(np.degrees(phi2)), float((np.degrees(lam2) + 540) % 360 - 180)


def _is_trajectory_export(header: List[str]) -> bool:
    joined = ",".join(header).lower()
    return "filename" in joined and "easting" in joined and "direction" in joined


class PoseTable:
    """Camera poses keyed by image file name (see module docstring for formats)."""

    def __init__(self, paths: str | Path | List[str | Path]):
        self.rows: Dict[str, Dict[str, float]] = {}
        for path in [paths] if isinstance(paths, (str, Path)) else paths:
            self._load(Path(path))

    def _load(self, path: Path) -> None:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            if _is_trajectory_export(header):
                # Header cells are split by the commas inside "Origin (E,N,H)", so read by position.
                for r in reader:
                    if len(r) < 8:
                        continue
                    de, dn = float(r[5]), float(r[6])
                    self.rows[Path(r[1]).name] = {
                        "dir_e": de, "dir_n": dn, "dir_h": float(r[7]),
                        "up_e": float(r[8]), "up_n": float(r[9]), "up_h": float(r[10]),
                        "x": float(r[2]),
                        "y": float(r[3]),
                        "z": float(r[4]),
                        "heading": float(np.degrees(np.arctan2(de, dn)) % 360),
                        "timestamp": float(r[0]),
                    }
                return
            cols = [h.strip() for h in header]
            key = "image" if "image" in cols else ("filename" if "filename" in cols else cols[0])
            for r in reader:
                row = dict(zip(cols, r))
                self.rows[Path(row[key]).name] = {k: float(v) for k, v in row.items() if k != key and v not in ("", None)}

    def get(self, image_path: str | Path) -> Optional[Dict[str, float]]:
        return self.rows.get(Path(image_path).name)

    def __len__(self) -> int:
        return len(self.rows)


def ground_to_world(pose: Dict[str, float], lateral: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Camera ground coordinates (x right, z forward, metres) -> projected world (x east, y north)."""
    h = np.radians(pose.get("heading", 0.0))
    east = pose["x"] + forward * np.sin(h) + lateral * np.cos(h)
    north = pose["y"] + forward * np.cos(h) - lateral * np.sin(h)
    return np.stack([east, north], -1)


def georeference(pose: Dict[str, float], bearing_deg: float, distance_m: float) -> Dict[str, float]:
    heading = pose.get("heading", 0.0)
    compass = round((heading + bearing_deg) % 360, 2)
    if "x" in pose and "y" in pose:  # projected CRS: plain plane geometry
        b = np.radians(heading + bearing_deg)
        return {"x": round(pose["x"] + distance_m * np.sin(b), 3), "y": round(pose["y"] + distance_m * np.cos(b), 3),
                "compass_bearing_deg": compass}
    lat, lon = destination_point(pose["lat"], pose["lon"], heading + bearing_deg, distance_m)
    return {"lat": round(lat, 8), "lon": round(lon, 8), "compass_bearing_deg": compass}


def merge_world_detections(dets: List[Dict], radius_m: float = 1.0, same_type_only: bool = True) -> List[Dict]:
    """Merge detections of the same defect seen from consecutive panoramas.

    ``dets``: dicts with ``x, y, score, damage_type`` (+ anything else). Greedy by
    score: every detection within ``radius_m`` of a kept one (same type) joins it.
    Returns the kept detections with ``n_frames`` and the mean position.
    """
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["score"])
    used = np.zeros(len(dets), bool)
    xy = np.array([[d["x"], d["y"]] for d in dets]).reshape(-1, 2)
    out = []
    for i in order:
        if used[i]:
            continue
        d = np.hypot(*(xy - xy[i]).T)
        group = [j for j in np.where((d <= radius_m) & ~used)[0]
                 if not same_type_only or dets[j]["damage_type"] == dets[i]["damage_type"]]
        used[group] = True
        merged = dict(dets[i])
        merged["x"], merged["y"] = xy[group].mean(0).tolist()
        merged["n_frames"] = len(group)
        merged["images"] = sorted({dets[j].get("image", "") for j in group})
        if any(dets[j].get("lines") for j in group):  # crack centre lines from every frame
            merged["lines"] = [ln for j in group for ln in (dets[j].get("lines") or [])]
        out.append(merged)
    return out
