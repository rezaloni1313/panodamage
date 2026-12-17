import numpy as np
from shapely.geometry import Polygon

from panodamage import roadclip
from panodamage.autolabel import world_to_pano

# camera at the origin, 3 m above the road, looking north (+y), up = +z
POSE = {"x": 0.0, "y": 0.0, "z": 3.0, "dir_e": 0.0, "dir_n": 1.0, "dir_h": 0.0, "up_e": 0.0, "up_n": 0.0, "up_h": 1.0}
H_CAM = 3.0
W, H = 2048, 1024


def road_mask_left_of(x_edge):
    """road = ground with x < x_edge (a curb running north at x = x_edge)"""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    lon = (u / W - 0.5) * 2 * np.pi
    lat = (0.5 - v / H) * np.pi
    d = np.c_[np.sin(lon.ravel()) * np.cos(lat.ravel()), np.sin(lat.ravel()), np.cos(lon.ravel()) * np.cos(lat.ravel())]
    t = np.where(d[:, 1] < -1e-6, -H_CAM / np.minimum(d[:, 1], -1e-6), np.inf)
    x = d[:, 0] * t                       # camera right = east (x)
    return (np.isfinite(t) & (x < x_edge)).reshape(H, W)


def test_projection_hits_the_ground_point():
    u, v, dist = world_to_pano(np.array([[0.0, 5.0, 0.0]]), POSE, W, H)
    assert abs(u[0] - W / 2) < 1 and v[0] > H / 2 and abs(dist[0] - 5.0) < 1e-6


def test_crack_crossing_the_curb_is_cut_at_the_curb():
    road = road_mask_left_of(2.0)
    line = np.array([[-1.0, 6.0], [4.0, 6.0]])            # 5 m, 3 m on the road, 2 m beyond the curb
    kept = roadclip.clip_lines([line], POSE, road, H_CAM)
    assert len(kept) == 1
    assert kept[0][:, 0].max() <= 2.05 and abs(np.hypot(*np.diff(kept[0], axis=0).T).sum() - 3.0) < 0.15


def test_crack_on_the_sidewalk_is_dropped():
    road = road_mask_left_of(2.0)
    assert roadclip.clip_lines([np.array([[3.0, 5.0], [3.0, 8.0]])], POSE, road, H_CAM) == []


def test_road_share_of_a_manhole():
    road = road_mask_left_of(2.0)
    on = Polygon([(-0.3, 6), (0.3, 6), (0.3, 6.6), (-0.3, 6.6)])
    off = Polygon([(3.0, 6), (3.6, 6), (3.6, 6.6), (3.0, 6.6)])
    assert roadclip.road_share(on, [(POSE, road)], H_CAM) > 0.95
    assert roadclip.road_share(off, [(POSE, road)], H_CAM) < 0.05
    assert roadclip.road_share(on, [(POSE, road)], H_CAM, dmax=3.0) is None   # no panorama sees it
