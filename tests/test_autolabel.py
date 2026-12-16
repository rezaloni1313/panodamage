import numpy as np

from panodamage.autolabel import crack_subtype, map_reference_label, pano_labels_from_reference, world_to_pano

# Camera at (1000, 2000, 103) heading due north, level.
POSE = {"x": 1000.0, "y": 2000.0, "z": 103.0, "heading": 0.0,
        "dir_e": 0.0, "dir_n": 1.0, "dir_h": 0.0, "up_e": 0.0, "up_n": 0.0, "up_h": 1.0}
W, H = 2000, 1000
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole", "manhole"]


def test_ground_point_ahead_projects_to_centre_below_horizon():
    u, v, d = world_to_pano(np.array([[1000.0, 2003.0, 100.0]]), POSE, W, H)
    assert abs(u[0] - W / 2) < 1
    expected_lat = -np.degrees(np.arctan2(3, 3))  # 3 m down, 3 m ahead -> -45 deg
    assert abs(v[0] - (0.5 - expected_lat / 180) * H) < 1
    assert abs(d[0] - 3) < 1e-9


def test_point_to_the_right_is_right_of_centre():
    u, _, _ = world_to_pano(np.array([[1003.0, 2003.0, 100.0]]), POSE, W, H)
    assert u[0] > W / 2 + 100


def test_crack_subtypes_follow_driving_direction():
    along = np.array([[0, 0], [0.2, 0], [0.2, 3], [0, 3]], float)   # long in north
    across = along[:, ::-1]
    blob = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert crack_subtype(along, 0.0) == "longitudinal_crack"
    assert crack_subtype(across, 0.0) == "transverse_crack"
    assert crack_subtype(blob, 0.0) == "alligator_crack"
    assert map_reference_label("Patching", blob, 0) is None
    assert map_reference_label("Pothole", blob, 0) == "pothole"


def test_reference_polygon_becomes_label_and_respects_range():
    ring = np.array([[999.5, 2005], [1000.5, 2005], [1000.5, 2006], [999.5, 2006]], float)
    refs = [{"rings": [ring], "z": [np.full(4, 100.0)], "label": "Pothole"},
            {"rings": [ring + [0, 30]], "z": [np.full(4, 100.0)], "label": "Pothole"}]  # 35 m: too far
    labs = pano_labels_from_reference(refs, POSE, W, H, NAMES)
    assert len(labs) == 1 and labs[0][0] == NAMES.index("pothole")
    poly = labs[0][1]
    assert poly[:, 0].min() < W / 2 < poly[:, 0].max() and poly[:, 1].min() > H / 2
