"""Camera height above the road from a LiDAR point cloud (.las, uncompressed).

Ground-plane measurements need the height of the panorama centre above the
road. With a mobile-mapping trajectory (camera x, y, z) and the LiDAR cloud of
the same run, it is simply camera z minus the road surface z directly below.
The file is streamed in chunks, so multi-GB clouds work in modest memory.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Dict, List

import numpy as np


def read_las_header(path: str | Path) -> Dict:
    with open(path, "rb") as fh:
        h = fh.read(375)
    if h[:4] != b"LASF":
        raise ValueError(f"{path} is not a LAS file (LAZ is not supported – decompress it first)")
    version = (h[24], h[25])
    offset = struct.unpack("<I", h[96:100])[0]
    fmt = h[104] & 0x3F
    rec_len = struct.unpack("<H", h[105:107])[0]
    count = struct.unpack("<I", h[107:111])[0]
    if version >= (1, 4) and count == 0:
        count = struct.unpack("<Q", h[247:255])[0]
    scale = struct.unpack("<3d", h[131:155])
    off = struct.unpack("<3d", h[155:179])
    bounds = struct.unpack("<6d", h[179:227])  # max x, min x, max y, min y, max z, min z
    return {"version": version, "offset": offset, "format": fmt, "record_length": rec_len, "count": count,
            "scale": scale, "offsets": off, "bounds": bounds}


def camera_heights(
    las_path: str | Path,
    cameras: List[Dict[str, float]],
    radius_m: float = 1.5,
    chunk_points: int = 5_000_000,
) -> List[float]:
    """Height of each camera (dicts with x, y, z) above the LiDAR ground below it.

    Ground = median of the lowest 30 % of points within ``radius_m``
    horizontally (robust to kerbs, the vehicle and noise above the road).
    """
    hd = read_las_header(las_path)
    cams = np.array([[c["x"], c["y"], c["z"]] for c in cameras], dtype=np.float64)
    sx, sy, sz = hd["scale"]
    ox, oy, oz = hd["offsets"]
    dtype = np.dtype({"names": ["X", "Y", "Z"], "formats": ["<i4", "<i4", "<i4"], "offsets": [0, 4, 8],
                      "itemsize": hd["record_length"]})
    mm = np.memmap(las_path, dtype=dtype, mode="r", offset=hd["offset"], shape=(hd["count"],))
    lo = cams[:, :2].min(0) - radius_m
    hi = cams[:, :2].max(0) + radius_m
    near_z: List[List[np.ndarray]] = [[] for _ in range(len(cams))]
    for start in range(0, hd["count"], chunk_points):
        chunk = np.asarray(mm[start : start + chunk_points])
        x = chunk["X"] * sx + ox
        y = chunk["Y"] * sy + oy
        sel = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
        if not sel.any():
            continue
        x, y, z = x[sel], y[sel], chunk["Z"][sel] * sz + oz
        for i, (cx, cy, cz) in enumerate(cams):
            m = (np.hypot(x - cx, y - cy) <= radius_m) & (z < cz - 0.5)
            if m.any():
                near_z[i].append(z[m])
    out = []
    for (cx, cy, cz), zs in zip(cams, near_z):
        if not zs:
            out.append(float("nan"))
            continue
        z = np.sort(np.concatenate(zs))
        out.append(float(cz - np.median(z[: max(1, int(0.3 * len(z)))])))
    return out
