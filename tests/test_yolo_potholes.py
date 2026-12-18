"""Pothole rule of scripts/export_dp_damages.py: YOLO potholes confirmed by several panoramas."""
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_dp_damages as ex  # noqa: E402


def det(x, y, img, score=0.5, dist=5.0, kind="pothole"):
    sq = np.array([[x - 0.3, y - 0.3], [x + 0.3, y - 0.3], [x + 0.3, y + 0.3], [x - 0.3, y + 0.3]])
    return {"x": x, "y": y, "score": score, "damage_type": kind, "class_name": kind, "distance_m": dist,
            "footprint": sq, "image": img, "lines": [], "box": None, "severity": None}


def run_rule(monkeypatch, dets, manholes=(), **kw):
    monkeypatch.setattr(ex, "load_run_detections", lambda run, masks, road_min_fraction=0.0: (dets, {}))
    return ex.yolo_potholes("run", "masks", list(manholes), **kw)


def test_kept_only_when_seen_in_enough_panoramas(monkeypatch):
    dets = [det(0, 0, f"p{i}", 0.4 + 0.1 * i) for i in range(3)] + [det(10, 0, "p0"), det(10.2, 0, "p0")]
    kept, dropped = run_rule(monkeypatch, dets, min_panos=3)
    assert len(kept) == 1 and kept[0]["n_panos"] == 3
    assert abs(kept[0]["geom"].centroid.x) < 0.01 and abs(kept[0]["score"] - 0.6) < 1e-9   # best member's footprint
    assert dropped == []                     # too few panoramas: not reported, simply not a pothole


def test_pothole_on_manhole_dropped(monkeypatch):
    dets = [det(0, 0, f"p{i}") for i in range(4)]
    kept, dropped = run_rule(monkeypatch, dets, manholes=[Point(0.5, 0).buffer(0.4)], min_panos=3)
    assert kept == [] and dropped[0]["why"] == "on manhole"


def test_far_detections_and_other_classes_ignored(monkeypatch):
    dets = [det(0, 0, f"p{i}", dist=15.0) for i in range(4)] + [det(5, 5, f"p{i}", kind="manhole") for i in range(4)]
    kept, dropped = run_rule(monkeypatch, dets, min_panos=3)
    assert kept == [] and dropped == []


def test_off_road_dropped(monkeypatch):
    dets = [det(0, 0, f"p{i}") for i in range(3)]
    monkeypatch.setattr(ex.roadclip, "road_share", lambda poly, frames, h: 0.1)
    kept, dropped = run_rule(monkeypatch, dets, min_panos=3, frames={"p0": None}, camera_height=3.0)
    assert kept == [] and dropped[0]["why"] == "off road"
