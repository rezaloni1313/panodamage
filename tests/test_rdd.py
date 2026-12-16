import json

import cv2
import numpy as np

from panodamage.config import load_config
from panodamage.rdd import import_rdd2022

VOC = """<annotation><filename>{name}.jpg</filename><size><width>{w}</width><height>{h}</height><depth>3</depth></size>
{objs}</annotation>"""
OBJ = "<object><name>{n}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"


def _make(root, country, idx, w, h, objs):
    base = root / country / country / "train"
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "annotations" / "xmls").mkdir(parents=True, exist_ok=True)
    name = f"{country}_{idx:06d}"
    cv2.imwrite(str(base / "images" / f"{name}.jpg"), np.full((h, w, 3), 128, np.uint8))
    body = "".join(OBJ.format(n=n, x1=a, y1=b, x2=c, y2=d) for n, a, b, c, d in objs)
    (base / "annotations" / "xmls" / f"{name}.xml").write_text(VOC.format(name=name, w=w, h=h, objs=body))


def test_import_maps_classes_tiles_large_images_and_skips_paint(tmp_path):
    root = tmp_path / "RDD2022"
    for i in range(30):
        _make(root, "Japan", i, 600, 600, [("D00", 10, 10, 100, 300), ("D50", 300, 300, 400, 380), ("D44", 0, 0, 50, 50)])
    for i in range(10):
        _make(root, "Norway", i, 3650, 2044, [("D40", 1800, 1500, 1900, 1580), ("rotation", 0, 0, 10, 10)])
    cfg = load_config("configs/rdd2022.yaml")
    out = tmp_path / "out"
    import_rdd2022(root, out, cfg.class_names, ratios={"train": 0.6, "val": 0.2, "test": 0.2}, empty_keep=0.0, group_block=5)
    stats = json.loads((out / "stats.json").read_text())
    assert stats["ignored_labels"]["D44"] == 30 and stats["ignored_labels"]["rotation"] == 10
    lines = [l for f in (out / "labels").rglob("*.txt") for l in f.read_text().splitlines()]
    ids = {int(l.split()[0]) for l in lines}
    assert ids == {cfg.class_names.index(n) for n in ("longitudinal_crack", "manhole", "pothole")}
    norway = [p for p in (out / "images").rglob("Norway_*.jpg")]
    assert norway and all("__x" in p.stem for p in norway)  # tiled
    assert all(cv2.imread(str(p)).shape[0] <= 1024 for p in norway)
    # Hold-out whole images exist for full-pipeline evaluation.
    assert list((out / "holdout").rglob("*.jpg"))
    # Splits never share a frame block.
    manifest = json.loads((out / "split_manifest.json").read_text())
    assert not set(manifest["train"]) & set(manifest["test"])
