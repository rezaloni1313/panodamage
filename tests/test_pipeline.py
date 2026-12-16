import json

import cv2
import numpy as np
import pytest

from panodamage.config import load_config
from panodamage.dataset import format_yolo_line, project_objects_to_tile, read_yolo_labels
from panodamage.measure import GroundModel, measure_crack, zhang_suen_thinning
from panodamage.pipeline import DamagePipeline
from panodamage.report import write_csv, write_json
from panodamage.tiling import EquirectTiler, Tile
from panodamage.visualize import draw_result

from .conftest import CAMERA_HEIGHT, DarkBlobDetector, synthetic_panorama


def _cfg(**over):
    o = {"verifier.enabled": False, "projection.views.size": 512, "geometry.camera_height_m": CAMERA_HEIGHT}
    o.update(over)
    return load_config("configs/default.yaml", o)


def test_config_loads_and_rejects_unknown_keys(tmp_path):
    cfg = _cfg()
    assert cfg.class_names == ["crack", "pothole", "manhole"]
    bad = tmp_path / "bad.yaml"
    bad.write_text("detector: {confidence: 0.3}\n")
    with pytest.raises(KeyError):
        load_config(bad)


@pytest.mark.parametrize("forward,lateral", [(4.0, 0.0), (-4.0, 0.3), (0.5, 3.5)])
def test_end_to_end_single_pothole(forward, lateral, tmp_path):
    pano = synthetic_panorama(2048, objects=[(forward, lateral, 0.4)])
    pipe = DamagePipeline(_cfg(), detector=DarkBlobDetector(cls_id=1))
    res = pipe.process(pano, "synthetic.jpg")
    assert res.spherical
    potholes = [d for d in res.detections if d.cls_name == "pothole"]
    assert len(potholes) == 1, [d.to_dict() for d in res.detections]
    det = potholes[0]
    true_dist = np.hypot(forward, lateral)
    assert abs(det.metrics["distance_m"] - true_dist) < 0.25 * true_dist + 0.3
    true_bearing = np.degrees(np.arctan2(lateral, forward))
    diff = (det.metrics["bearing_deg"] - true_bearing + 180) % 360 - 180
    assert abs(diff) < 8
    assert det.metrics["area_m2"] == pytest.approx(np.pi * 0.4**2, rel=0.35)
    assert det.severity in ("low", "medium", "high")
    # Outputs serialise and render.
    write_json(res, tmp_path / "r.json")
    write_csv([res], tmp_path / "r.csv")
    json.loads((tmp_path / "r.json").read_text())
    assert draw_result(pano, res).shape == pano.shape


def test_two_separate_potholes_stay_separate():
    pano = synthetic_panorama(2048, objects=[(4.0, -1.5, 0.35), (6.0, 2.0, 0.35)])
    res = DamagePipeline(_cfg(), detector=DarkBlobDetector(cls_id=1)).process(pano)
    assert len(res.detections) == 2


def test_georeference_with_pose():
    pano = synthetic_panorama(2048, objects=[(5.0, 0.0, 0.4)])
    pose = {"lat": 45.0628, "lon": 7.6624, "heading": 90.0}
    res = DamagePipeline(_cfg(), detector=DarkBlobDetector(cls_id=1)).process(pano, pose=pose)
    geo = res.detections[0].geo
    assert geo is not None
    assert abs(geo["lat"] - pose["lat"]) < 1e-5  # heading east => latitude unchanged
    assert geo["lon"] > pose["lon"]


def test_crack_measurement_flat_calibrated():
    img = np.full((600, 600, 3), 160, np.uint8)
    cv2.line(img, (100, 300), (500, 300), (40, 40, 40), 4)  # 400 px = 4 m at 100 px/m, 4 px ~ 40 mm
    tile = Tile("t", img, 600, 600, offset=(0, 0))
    ground = GroundModel(load_config(None, {"geometry.pixels_per_meter": 100.0}).geometry)
    m = measure_crack(tile, np.array([90, 290, 510, 310], float), ground)
    assert m["length_m"] == pytest.approx(4.0, rel=0.1)
    assert 20 < m["width_max_mm"] < 80
    assert m["pattern"] == "longitudinal" or m["orientation_deg"] > 60  # x-axis line: lateral in image space


def test_thinning_single_pixel_wide():
    mask = np.zeros((50, 50), bool)
    mask[20:26, 5:45] = True
    sk = zhang_suen_thinning(mask)
    assert sk.sum() > 30 and sk.sum(axis=0)[10:40].max() == 1


def test_label_transfer_to_views(tmp_path):
    pano = synthetic_panorama(2048, objects=[(4.0, 0.0, 0.4)])
    h, w = pano.shape[:2]
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(gray < 80)
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    lf = tmp_path / "p.txt"
    lf.write_text(f"1 {(x1 + x2) / 2 / w} {(y1 + y2) / 2 / h} {(x2 - x1) / w} {(y2 - y1) / h}\n")
    objs = read_yolo_labels(lf, w, h)
    cfg = _cfg()
    from panodamage.panorama import build_views

    v = cfg.projection.views
    tiles = EquirectTiler(build_views(v.yaws, v.pitches, v.fov, v.size)).tiles(pano)
    hits = 0
    for t in tiles:
        for cls, poly, _ in project_objects_to_tile(t, objs, min_visibility=0.9):
            hits += 1
            line = format_yolo_line(cls, poly, t.image.shape[1], t.image.shape[0], "detect")
            vals = np.array(line.split()[1:], float)
            assert (vals >= 0).all() and (vals <= 1).all()
            # The projected label must contain the dark blob in that tile.
            g = cv2.cvtColor(t.image, cv2.COLOR_BGR2GRAY) < 80
            by, bx = np.nonzero(g)
            px1, py1 = poly.min(0)
            px2, py2 = poly.max(0)
            inside = (bx >= px1 - 3) & (bx <= px2 + 3) & (by >= py1 - 3) & (by <= py2 + 3)
            assert inside.mean() > 0.95
    assert hits >= 1


def test_road_mask_drops_damage_off_the_road(tmp_path):
    pano = synthetic_panorama(2048, objects=[(4.0, 0.0, 0.4)])  # pothole straight ahead
    h, w = pano.shape[:2]
    masks = tmp_path / "road"
    masks.mkdir()
    road = np.full((h // 4, w // 4), 255, np.uint8)
    cv2.imwrite(str(masks / "on_road_road.png"), road)
    road[:, w // 8 - w // 16: w // 8 + w // 16] = 0  # forward sector = sidewalk
    cv2.imwrite(str(masks / "off_road_road.png"), road)
    road[:] = 128
    cv2.imwrite(str(masks / "unseen_road.png"), road)
    pipe = DamagePipeline(_cfg(**{"projection.road_mask_dir": str(masks)}), detector=DarkBlobDetector(cls_id=1))
    count = lambda name: sum(d.cls_name == "pothole" for d in pipe.process(pano, name).detections)  # noqa: E731
    assert count("on_road.jpg") == 1
    assert count("off_road.jpg") == 0
    assert count("unseen.jpg") == 0          # not seen by the road segmenter -> not road
    assert count("no_mask_file.jpg") == 1    # missing mask -> kept (warning)


def test_crack_ground_lines_follow_the_crack():
    img = np.full((600, 600, 3), 160, np.uint8)
    cv2.line(img, (100, 300), (500, 300), (40, 40, 40), 4)
    tile = Tile("t", img, 600, 600, offset=(0, 0))
    ground = GroundModel(load_config(None, {"geometry.pixels_per_meter": 100.0}).geometry)
    m = measure_crack(tile, np.array([90, 290, 510, 310], float), ground)
    lines = m["_ground_lines"]
    assert lines, "no centre line traced"
    pts = np.vstack(lines)
    total = sum(np.linalg.norm(np.diff(ln, axis=0), axis=1).sum() for ln in lines)
    assert total == pytest.approx(4.0, rel=0.15)               # same length as the crack
    assert np.ptp(pts[:, 1]) < 0.1 and np.ptp(pts[:, 0]) > 3.5  # one straight line, simplified
    assert sum(len(ln) for ln in lines) < 20


def test_trace_and_simplify_branching_skeleton():
    from panodamage.measure import simplify_line, trace_skeleton
    sk = np.zeros((40, 40), bool)
    sk[20, 5:35] = True     # horizontal
    sk[5:20, 20] = True     # branch up from the middle
    chains = trace_skeleton(sk)
    covered = {tuple(q) for c in chains for q in c}
    assert len(covered) == sk.sum()      # every skeleton pixel is on a line
    assert len(chains) >= 2
    line = np.stack([np.linspace(0, 1, 50), 0.001 * np.sin(np.linspace(0, 20, 50))], 1)
    assert len(simplify_line(line, 0.01)) == 2


def test_line_matching_uses_crack_lines():
    from panodamage.gis import compare_with_reference
    ref = {"rings": [np.array([[0, 0], [10, 0], [10, 0.3], [0, 0.3]], float)], "label": "Crack"}
    on = {"x": 5.0, "y": 3.0, "score": 0.9, "damage_type": "crack", "lines": [np.array([[1.0, 0.1], [9.0, 0.2]])]}
    off = {"x": 5.0, "y": 0.1, "score": 0.8, "damage_type": "crack", "lines": [np.array([[1.0, 3.0], [9.0, 3.0]])]}
    cams = np.array([[5.0, 2.0]])
    r, merged, refs = compare_with_reference([on], [ref], cams, match_on="line")
    assert r["per_type"]["crack"]["recall"] == 1.0 and r["per_type"]["crack"]["precision"] == 1.0
    r, _, _ = compare_with_reference([off], [ref], cams, match_on="line")
    assert r["per_type"]["crack"]["recall"] == 0.0   # centre on the crack, but the line is 3 m away
    r, _, _ = compare_with_reference([off], [ref], cams, match_on="point")
    assert r["per_type"]["crack"]["recall"] == 1.0


def test_crack_path_follows_faint_crack_and_avoids_paint():
    from panodamage.measure import crack_path
    rng = np.random.default_rng(0)
    img = rng.normal(110, 12, (120, 300)).clip(0, 255).astype(np.uint8)   # asphalt texture
    ys = (60 + 15 * np.sin(np.linspace(0, 3, 300))).astype(int)
    for x, y in enumerate(ys):
        if x % 40 < 34:                                                     # faint, interrupted crack
            img[y, x] = 70
    img[10:22, :] = 230                                                     # paint stripe
    path = crack_path(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    py = np.array([np.nonzero(path[:, x])[0].mean() for x in range(300)])
    assert np.median(np.abs(py - ys)) <= 1.5
    assert (np.abs(py - ys) <= 3).mean() > 0.85


def test_crack_path_large_and_tall_boxes():
    from panodamage.measure import crack_path
    img = np.full((400, 160, 3), 120, np.uint8)   # taller than wide, > 127 rows
    cv2.line(img, (80, 0), (90, 399), (60, 60, 60), 2)
    path = crack_path(img)
    assert path.shape == (400, 160) and path.any(axis=1).all()
    xs = np.array([np.nonzero(path[y])[0].mean() for y in range(400)])
    assert np.median(np.abs(xs - (80 + 10 * np.arange(400) / 399))) <= 2


def test_network_footprint_never_reaches_the_horizon():
    from panodamage.measure import clip_polygon_to_disk, network_footprint, polygon_area
    box_fp = np.array([[-1.0, 5.0], [1.0, 5.0], [4.0, 20.0], [-4.0, 20.0]])   # box footprint up to 20 m away
    fp = network_footprint(None, box_fp)
    r = np.hypot(*fp.T)
    near = np.hypot(1.0, 5.0)                      # nearest corner of the box footprint
    assert r.max() <= near + 3.0 + 1e-6 and r.min() == pytest.approx(near, abs=1e-6)
    hull = np.array([[0.0, 6.0], [1.0, 6.0], [1.0, 7.0], [0.0, 7.0]])
    assert polygon_area(network_footprint(hull, box_fp)) == pytest.approx(1.0, rel=1e-3)  # real cracked area wins
    far_hull = np.array([[0.0, 6.0], [1.0, 6.0], [1.0, 18.0], [0.0, 18.0]])  # texture near the horizon
    assert np.hypot(*network_footprint(far_hull, box_fp).T).max() <= near + 3.0 + 1e-6
    sq = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    assert polygon_area(clip_polygon_to_disk(sq, 10.0)) == pytest.approx(4.0)
    assert clip_polygon_to_disk(sq + 50, 10.0) is None
