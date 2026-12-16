import numpy as np
import pytest

from panodamage.panorama import (
    PerspectiveView,
    clip_polygon_to_rect,
    lonlat_to_pano,
    lonlat_to_xyz,
    pano_polygon_to_view,
    pano_to_lonlat,
    polygon_area,
    ray_ground_intersection,
    unwrap_u,
    view_box_to_pano,
    xyz_to_lonlat,
)
from panodamage.tiling import SlidingWindowTiler


def test_lonlat_roundtrip():
    rng = np.random.default_rng(0)
    lon = rng.uniform(-np.pi, np.pi, 100)
    lat = rng.uniform(-1.5, 1.5, 100)
    lon2, lat2 = xyz_to_lonlat(lonlat_to_xyz(lon, lat))
    assert np.allclose(lon, lon2) and np.allclose(lat, lat2)
    u, v = lonlat_to_pano(lon, lat, 4000, 2000)
    lon3, lat3 = pano_to_lonlat(u, v, 4000, 2000)
    assert np.allclose(np.mod(lon - lon3 + np.pi, 2 * np.pi) - np.pi, 0, atol=1e-9)
    assert np.allclose(lat, lat3)


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (45, -30), (180, -60), (-135, -25)])
def test_view_pano_roundtrip(yaw, pitch):
    view = PerspectiveView(yaw, pitch, fov=90, width=640, height=480)
    xs, ys = np.meshgrid(np.linspace(0, 639, 9), np.linspace(0, 479, 7))
    u, v = view.view_to_pano(xs, ys, 4096, 2048)
    x2, y2, inside = view.pano_to_view(u, v, 4096, 2048)
    assert inside.all()
    assert np.allclose(xs, x2, atol=1e-6) and np.allclose(ys, y2, atol=1e-6)


def test_view_centre_direction():
    view = PerspectiveView(yaw=90, pitch=-30, width=101, height=101)
    lon, lat = xyz_to_lonlat(view.pixel_to_ray(50, 50))
    assert np.isclose(np.degrees(lon), 90) and np.isclose(np.degrees(lat), -30)


def test_render_marker_lands_at_expected_pixel():
    pano = np.zeros((1000, 2000, 3), np.uint8)
    u, v = lonlat_to_pano(np.radians(30), np.radians(-40), 2000, 1000)
    pano[int(v) - 3 : int(v) + 4, int(u) - 3 : int(u) + 4] = 255
    view = PerspectiveView(yaw=30, pitch=-40, width=201, height=201)
    img = view.render(pano)
    ys, xs = np.nonzero(img[..., 0] > 128)
    assert abs(xs.mean() - 100) < 2 and abs(ys.mean() - 100) < 2


def test_box_across_seam_is_unwrapped():
    view = PerspectiveView(yaw=180, pitch=-45, width=512, height=512)
    box = view_box_to_pano(view, [200, 200, 312, 312], 4000, 2000)
    assert box[2] > box[0]
    assert box[2] - box[0] < 1000  # not a bogus full-width box
    assert box[0] < 4000 < box[2] or 1800 < box[0] < 4000


def test_unwrap_u():
    u = np.array([3990.0, 3995.0, 5.0, 10.0])
    out = unwrap_u(u, 4000)
    assert out.max() - out.min() < 30


def test_polygon_projection_visibility():
    view = PerspectiveView(yaw=0, pitch=-40, width=512, height=512)
    centre_u, centre_v = lonlat_to_pano(0.0, np.radians(-40), 4000, 2000)
    poly = np.array([[centre_u - 40, centre_v - 20], [centre_u + 40, centre_v - 20], [centre_u + 40, centre_v + 20], [centre_u - 40, centre_v + 20]])
    clipped, vis = pano_polygon_to_view(view, poly, 4000, 2000)
    assert vis > 0.99 and len(clipped) >= 4
    behind = poly + [2000, 0]  # opposite direction
    _, vis_b = pano_polygon_to_view(view, behind, 4000, 2000)
    assert vis_b == 0.0


def test_clip_polygon():
    sq = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float)
    c = clip_polygon_to_rect(sq, 100, 100)
    assert np.isclose(polygon_area(c), 100)


def test_ground_intersection():
    ray = np.array([[0.0, -np.sin(np.radians(45)), np.cos(np.radians(45))]])
    g, hit = ray_ground_intersection(ray, 2.0)
    assert hit[0] and np.allclose(g[0], [0, -2, 2])


def test_sliding_window_covers_image():
    img = np.zeros((1500, 5000, 3), np.uint8)
    tiles = SlidingWindowTiler(1024, 0.25, roi_top=0.0).tiles(img)
    cover = np.zeros(img.shape[:2], bool)
    for t in tiles:
        x0, y0 = t.offset
        cover[y0 : y0 + t.image.shape[0], x0 : x0 + t.image.shape[1]] = True
    assert cover.all()
    assert np.allclose(tiles[3].box_to_source([0, 0, 10, 10])[:2], tiles[3].offset)
