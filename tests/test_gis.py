import struct

import cv2
import numpy as np
import pytest

from panodamage.config import load_config
from panodamage.geo import PoseTable, georeference, ground_to_world, merge_world_detections
from panodamage.gis import compare_with_reference, load_reference, polygon_distance
from panodamage.pipeline import DamagePipeline

from .conftest import CAMERA_HEIGHT, DarkBlobDetector, synthetic_panorama

TRAJ = """Timestamp,Filename,Origin (Easting[m],Northing[m],Height[m]),Direction(Easting[m],Northing[m],Height[m]),Up(Easting[m],Northing[m],Height[m]),Roll(X)[deg],Pitch(Y)[deg],Yaw(Z)[deg],Omega[deg],Phi[deg],Kappa[deg]
1.0,a.jpg,394238.0,4990440.0,252.9,1.0,0.0,0.0,0,0,1,0,0,0,0,0,0
2.0,b.jpg,394240.0,4990440.0,252.9,0.0,1.0,0.0,0,0,1,0,0,0,0,0,0
"""


def test_trajectory_export_parsing(tmp_path):
    f = tmp_path / "Export.csv"
    f.write_text(TRAJ)
    pt = PoseTable(f)
    assert len(pt) == 2
    assert pt.get("x/y/a.jpg")["heading"] == pytest.approx(90.0)  # direction east
    assert pt.get("b.jpg")["heading"] == pytest.approx(0.0)
    assert pt.get("b.jpg")["x"] == 394240.0


def test_ground_to_world_and_georeference_agree():
    pose = {"x": 1000.0, "y": 2000.0, "heading": 30.0}
    w = ground_to_world(pose, np.array([1.5]), np.array([4.0]))[0]
    g = georeference(pose, np.degrees(np.arctan2(1.5, 4.0)), np.hypot(1.5, 4.0))
    assert w == pytest.approx([g["x"], g["y"]], abs=1e-3)
    east = ground_to_world({"x": 0.0, "y": 0.0, "heading": 90.0}, np.array([0.0]), np.array([5.0]))[0]
    assert east == pytest.approx([5.0, 0.0], abs=1e-9)


def test_merge_across_frames():
    dets = [{"x": 0.0, "y": 0.0, "score": 0.9, "damage_type": "crack", "image": "a"},
            {"x": 0.5, "y": 0.2, "score": 0.6, "damage_type": "crack", "image": "b"},
            {"x": 0.4, "y": 0.0, "score": 0.7, "damage_type": "pothole", "image": "b"},
            {"x": 5.0, "y": 0.0, "score": 0.8, "damage_type": "crack", "image": "c"}]
    m = merge_world_detections(dets, 1.0)
    assert len(m) == 3
    assert max(x["n_frames"] for x in m) == 2


def test_polygon_distance():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    assert polygon_distance([1, 1], sq) == 0.0
    assert polygon_distance([3, 1], sq) == pytest.approx(1.0)
    assert polygon_distance(sq + [2.5, 0], sq) == pytest.approx(0.5)
    assert polygon_distance(sq + [1, 1], sq) == 0.0


def _write_shapefile(base, polys, labels):
    recs = b""
    for i, ring in enumerate(polys, 1):
        ring = np.vstack([ring, ring[:1]])
        c = struct.pack("<i4d", 5, *ring.min(0), *ring.max(0)) + struct.pack("<ii", 1, len(ring)) + struct.pack("<i", 0)
        c += ring.astype("<f8").tobytes()
        recs += struct.pack(">ii", i, len(c) // 2) + c
    hdr = struct.pack(">i5ii", 9994, 0, 0, 0, 0, 0, (100 + len(recs)) // 2) + struct.pack("<ii4d4d", 1000, 5, 0, 0, 0, 0, 0, 0, 0, 0)
    base.with_suffix(".shp").write_bytes(hdr + recs)
    flen = 50
    dbf = struct.pack("<BBBBIHH20x", 3, 26, 1, 1, len(labels), 32 + 32 + 1, 1 + flen)
    dbf += b"Damage Typ".ljust(11, b"\0") + b"C" + b"\0" * 4 + bytes([flen, 0]) + b"\0" * 14 + b"\r"
    for lab in labels:
        dbf += b" " + lab.encode().ljust(flen)
    base.with_suffix(".dbf").write_bytes(dbf + b"\x1a")


def test_shapefile_reader_and_comparison(tmp_path):
    base = tmp_path / "ref"
    crack = np.array([[10, 0], [12, 0], [12, 0.4], [10, 0.4]], float)
    hole = np.array([[20, 1], [20.6, 1], [20.6, 1.6], [20, 1.6]], float)
    far = np.array([[500, 500], [501, 500], [501, 501], [500, 501]], float)
    patch = np.array([[30, 0], [31, 0], [31, 1], [30, 1]], float)
    _write_shapefile(base, [crack, hole, far, patch], ["Longitudinal Cracking", "Pothole", "Crack", "Patching"])
    refs = load_reference(base.with_suffix(".shp"))
    assert [r["label"] for r in refs] == ["Longitudinal Cracking", "Pothole", "Crack", "Patching"]
    assert np.allclose(refs[0]["rings"][0][:4], crack)
    dets = [
        {"x": 11.0, "y": 0.5, "score": 0.8, "damage_type": "crack", "class_name": "longitudinal_crack", "image": "a"},
        {"x": 11.3, "y": 0.3, "score": 0.6, "damage_type": "crack", "class_name": "longitudinal_crack", "image": "b"},
        {"x": 40.0, "y": 0.0, "score": 0.9, "damage_type": "crack", "class_name": "transverse_crack", "image": "b"},
    ]
    cams = np.array([[x, 0.0] for x in range(0, 50, 2)])
    report, merged, scored = compare_with_reference(dets, refs, cams, merge_radius_m=1.5, match_buffer_m=1.0, max_range_m=10)
    assert report["per_type"]["crack"] == {"reference": 1, "found": 1, "recall": 1.0, "detections": 2, "correct": 1,
                                           "precision": 0.5, "F1": 0.667}
    assert report["per_type"]["pothole"]["recall"] == 0.0
    assert len(scored) == 2  # far polygon outside the corridor, patching not scored


def test_vehicle_mask_drops_detections(tmp_path):
    pano = synthetic_panorama(2048, objects=[(4.0, 0.0, 0.4), (-4.0, 0.0, 0.4)])
    h, w = pano.shape[:2]
    mask = np.zeros((h // 4, w // 4), np.uint8)
    mask[:, : w // 16] = 255  # mask the area behind the camera (left edge ...)
    mask[:, -w // 16 :] = 255  # ... and right edge, i.e. lon = ±180°
    mp = tmp_path / "mask.png"
    cv2.imwrite(str(mp), mask)
    o = {"verifier.enabled": False, "projection.views.size": 512, "geometry.camera_height_m": CAMERA_HEIGHT}
    res_all = DamagePipeline(load_config("configs/default.yaml", o), detector=DarkBlobDetector(1)).process(pano)
    res_mask = DamagePipeline(load_config("configs/default.yaml", {**o, "projection.mask": str(mp)}), detector=DarkBlobDetector(1)).process(pano)
    assert len(res_all.detections) == 2 and len(res_mask.detections) == 1
    assert abs(res_mask.detections[0].metrics["bearing_deg"]) < 10  # the one in front survives


def test_require_repeat_drops_single_frame_detections():
    from panodamage.gis import require_repeat
    def det(img, x, y, t="crack", lines=()):
        return {"image": img, "x": x, "y": y, "damage_type": t, "lines": [np.array(l, float) for l in lines]}
    dets = [det("p001", 0.0, 0.0), det("p002", 0.4, 0.1), det("p003", 0.2, -0.3),   # same crack in 3 frames
            det("p002", 20.0, 0.0),                                                # seen once only
            det("p002", 5.0, 0.0, "pothole"), det("p003", 5.2, 0.0, "crack"),      # different types
            det("p001", 50.0, 0.0), det("p009", 50.0, 0.0),                        # frames too far apart
            det("p004", 10.0, 0.0, lines=[[[8, 0], [12, 0]]]),                     # long crack line ...
            det("p005", 11.8, 0.6, lines=[[[11.5, 0.6], [12.5, 0.6]]])]            # ... seen at its end
    kept, stats = require_repeat(dets, min_panos=2, radius_m=1.0, max_frame_gap=3)
    got = sorted((d["image"], d["x"]) for d in kept)
    assert got == [("p001", 0.0), ("p002", 0.4), ("p003", 0.2), ("p004", 10.0), ("p005", 11.8)]
    assert {d["n_panos"] for d in kept if d["x"] < 1} == {3}
    kept3, _ = require_repeat(dets, min_panos=3)
    assert len(kept3) == 3
