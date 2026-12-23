"""Pothole severity table, LiDAR depth measurement and the review step."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lidar_potholes as lp  # noqa: E402
from panodamage import potholes as ph  # noqa: E402


@pytest.mark.parametrize("depth,row", [(13, "LLM"), (25, "LLM"), (26, "LMH"), (50, "LMH"), (51, "MMH")])
def test_table(depth, row):
    got = "".join(ph.severity(depth, d)[0][0].upper() for d in (150, 300, 600))
    assert got == row


def test_limits_and_large_potholes():
    assert ph.severity(12, 400) == (None, 0.0) and ph.severity(40, 90) == (None, 0.0)
    assert ph.severity(20, 200)[0] == "low" and ph.severity(20, 450)[0] == "low" and ph.severity(20, 750)[0] == "medium"
    s, n = ph.severity(20, 1200); assert s == "medium" and n == pytest.approx(np.pi * .36 / .5)
    assert ph.severity(30, 800) == ("high", pytest.approx(np.pi * .16 / .5))


def surface(depth=.04, radius=.25):
    """8 x 8 m sloping road with one flat-bottomed hole at (4, 4)."""
    r = .03; n = int(8 / r); q = (np.arange(n) + .5) * r
    X, Y = np.meshgrid(q, q, indexing="ij")
    h = .02 * X - .01 * Y - depth * (np.hypot(X - 4, Y - 4) < radius)
    h = h + np.random.default_rng(0).normal(0, .002, h.shape)
    return ph.Surface(dict(h=h, n=np.ones(h.shape), x0=0.0, y0=0.0, r=r))


def test_hole_is_found_and_measured_on_a_slope():
    s = surface()
    g = ph.hollows(s)
    assert len(g) == 1 and g[0].centroid.distance(Point(4, 4)) < .1
    m = s.rate(g[0])
    assert abs(m["depth_mm"] - 40) < 6 and abs(m["diameter_mm"] - 500) < 70 and m["severity"] == "high"
    assert ph.hollows(s, [Point(4, 4).buffer(.3)]) == []          # a manhole is not a pothole


def test_flat_road_gives_nothing():
    s = surface(depth=0)
    assert ph.hollows(s) == []
    assert s.rate(Point(4, 4).buffer(.3))["severity"] is None
    assert s.rate(Point(40, 40).buffer(.3))["rule"] == "no LiDAR"


def test_only_confirmed_potholes_reach_the_damages(tmp_path):
    base = dict(source="LiDAR", could_also_be="", depth_mm=40, diameter_mm=500, count=1.0, rule="depth x diameter")
    rows = [("yes", "high", "high"), ("no", "high", "high"), ("", "high", "high"), ("yes", "medium", "low")]
    fs = [{"type": "Feature", "geometry": mapping(Point(5 * i, 0).buffer(.3)), "properties": dict(base, id=i, severity=m)}
          for i, (_, m, _) in enumerate(rows)]
    (tmp_path / "candidates.geojson").write_text(json.dumps({"features": fs}))
    with open(tmp_path / "review.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "confirmed", "severity"]); w.writerows([(i, c, s) for i, (c, _, s) in enumerate(rows)])
    d = tmp_path / "damages.geojson"
    d.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(Point(50, 0).buffer(1)), "properties": {"num": 7, "group": "linear"}}]}))
    for _ in range(2):                                            # twice: no duplicates
        assert lp.apply(tmp_path, d) == 2
    p = [f["properties"] for f in json.loads(d.read_text())["features"]]
    assert [(q["num"], q.get("severity")) for q in p] == [(7, None), (8, "high"), (9, "low")]


def test_pci_counts_a_large_pothole_by_area():
    gpd = pytest.importorskip("geopandas")
    import pci_section as ps
    from shapely.geometry import box
    units = gpd.GeoDataFrame({"u": [1]}, geometry=[box(0, 0, 20, 10)])
    dam = gpd.GeoDataFrame({"distress": ["pothole"] * 2, "severity": ["high"] * 2, "count": [2.2, np.nan]},
                           geometry=[Point(3, 3).buffer(.5), Point(9, 3).buffer(.2)])
    assert ps.quantities(units, dam)[0] == {("pothole", "high"): pytest.approx(3.2)}
