"""Writing results: per-image JSON, a flat CSV inventory and a GeoJSON layer."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, List, Optional

from .pipeline import ImageResult

CSV_FIELDS = [
    "image", "class_name", "damage_type", "severity", "score", "detector_score", "verifier_score",
    "x1", "y1", "x2", "y2", "n_views", "distance_m", "bearing_deg", "length_m", "width_max_mm",
    "pattern", "area_m2", "equivalent_diameter_m", "surround_damage", "lat", "lon", "x", "y",
]


def write_json(result: ImageResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2, default=float), encoding="utf-8")


def _rows(results: Iterable[ImageResult]):
    for res in results:
        for det in res.detections:
            d = det.to_dict()
            m = d["metrics"]
            yield {
                "image": Path(res.image_path).name,
                "class_name": d["class_name"],
                "damage_type": d["damage_type"],
                "severity": d["severity"],
                "score": d["score"],
                "detector_score": d["detector_score"],
                "verifier_score": d["verifier_score"],
                **dict(zip(("x1", "y1", "x2", "y2"), d["box"])),
                "n_views": d["n_views"],
                **{k: m.get(k) for k in ("distance_m", "bearing_deg", "length_m", "width_max_mm", "pattern",
                                         "area_m2", "equivalent_diameter_m", "surround_damage")},
                "lat": (d["geo"] or {}).get("lat"),
                "lon": (d["geo"] or {}).get("lon"),
                "x": (d["geo"] or {}).get("x"),
                "y": (d["geo"] or {}).get("y"),
            }


def write_csv(results: List[ImageResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(_rows(results))


def _flat_props(det, image: str) -> dict:
    props = det.to_dict()
    props.pop("polygon", None)
    props.pop("geo", None)
    m = props.pop("metrics", {}) or {}
    props.update({f"m_{k}": v for k, v in m.items()})  # flat attributes are easier in GIS tables
    props["views"] = ",".join(props.get("views", []))
    props["box"] = ",".join(str(v) for v in props.get("box", []))
    props["image"] = image
    return props


def write_geojson(results: List[ImageResult], path: str | Path, crs: Optional[str] = None) -> int:
    """Geo-referenced detections (needs poses). Returns the number of features.

    Writes ``<path>`` (points) and, for projected poses, ``<stem>_footprints.geojson``
    (ground footprint polygons) and ``<stem>_lines.geojson`` (crack centre lines). ``crs`` like "EPSG:25832" is recorded so QGIS /
    ArcGIS place the layer correctly.
    """
    points, polys, lines = [], [], []
    for res in results:
        for det in res.detections:
            if not det.geo:
                continue
            props = _flat_props(det, Path(res.image_path).name)
            if "x" in det.geo:
                xy = [det.geo["x"], det.geo["y"]]
            else:
                xy = [det.geo["lon"], det.geo["lat"]]
            points.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": xy}, "properties": props})
            fp = det.geo.get("footprint")
            if fp and len(fp) >= 3:
                ring = fp + [fp[0]]
                polys.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": props})
            ls = det.geo.get("lines")
            if ls:
                lines.append({"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": ls}, "properties": props})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def dump(features, p):
        fc = {"type": "FeatureCollection", "features": features}
        if crs:
            fc["crs"] = {"type": "name", "properties": {"name": "urn:ogc:def:crs:" + crs.replace(":", "::")}}
        p.write_text(json.dumps(fc, indent=1, default=float), encoding="utf-8")

    dump(points, path)
    if polys:
        dump(polys, path.with_name(path.stem + "_footprints.geojson"))
    if lines:
        dump(lines, path.with_name(path.stem + "_lines.geojson"))
    return len(points)
