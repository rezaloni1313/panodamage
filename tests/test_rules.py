import numpy as np

from panodamage.rules import apply_rules

W, H = 3600, 1800  # 10 px per degree


def det(t, box, score=0.5):
    return {"damage_type": t, "class_name": t, "score": score, "box": list(map(float, box))}


def frame(i, dets):
    return {"image": f"p{i:03d}", "width": W, "height": H, "detections": dets}


def test_pothole_on_manhole_and_in_crack():
    fr = frame(0, [det("manhole", [1000, 1200, 1100, 1250]), det("pothole", [1010, 1205, 1080, 1245]),  # cover
                   det("crack", [2000, 1100, 2400, 1300]), det("pothole", [2100, 1150, 2200, 1200]),     # inside crack
                   det("pothole", [3000, 1200, 3060, 1240]),                                             # real
                   det("manhole", [3590, 1300, 3640, 1340]), det("pothole", [-5, 1302, 30, 1338])])      # across seam
    out, st = apply_rules([fr])
    types = sorted(d["damage_type"] for d in out[0]["detections"])
    assert st["pothole_on_manhole"] == 2 and st["pothole_in_crack"] == 1
    assert types == ["crack", "manhole", "manhole", "manhole", "manhole", "pothole"]


def test_static_filter_drops_vehicle_fixed_potholes_not_cracks():
    frames = []
    for i in range(20):
        dets = [det("pothole", [1800, 1500, 1850, 1540]),               # same place in every frame
                det("crack", [1300, 1450, 1500, 1550]),                 # wheel-path crack: kept
                det("pothole", [100 + 150 * i, 1200, 140 + 150 * i, 1230])]  # moves through the view
        frames.append(frame(i, dets))
    out, st = apply_rules(frames)
    assert st["static_pothole"] == 20
    assert all(sum(d["damage_type"] == "crack" for d in f["detections"]) == 1 for f in out)
    assert sum(d["damage_type"] == "pothole" for f in out for d in f["detections"]) == 20
