"""Import the RDD2022 road damage dataset (Pascal-VOC XML) as a YOLO dataset.

RDD2022 (Arya et al., CRDDC 2022) has ~47k smartphone / vehicle images from
Japan, India, Czech Republic, Norway, the United States and China. Its
labels map onto our damage types:

    D00 longitudinal crack  D01 longitudinal construction joint -> longitudinal_crack
    D10 transverse crack    D11 transverse construction joint   -> transverse_crack
    D20 alligator crack                                         -> alligator_crack
    D40 pothole                                                 -> pothole
    D50 manhole cover                                           -> manhole
    D43 crosswalk blur, D44 white-line blur, others             -> ignored

The released "test" folders have no labels, so labelled images are split
into train / val / test here. Consecutive frames are grouped in blocks so
near-duplicates never cross splits. Very large images (Norway, 3650x2044)
are cut into tiles; the rest are kept whole. Held-out *whole* images and
their labels are also written to ``holdout/`` so ``panodamage evaluate``
can score the full pipeline on them.
"""
from __future__ import annotations

import json
import logging
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from .dataset import LabeledObject, format_yolo_line, project_objects_to_tile, split_items
from .pipeline import imread, imwrite
from .tiling import SlidingWindowTiler, Tile

log = logging.getLogger(__name__)

DEFAULT_CLASS_MAP: Dict[str, str] = {
    "D00": "longitudinal_crack",
    "D01": "longitudinal_crack",
    "D10": "transverse_crack",
    "D11": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
    "D50": "manhole",
}


def _frame_index(stem: str) -> int:
    digits = re.sub(r"\D", "", stem)
    return int(digits) if digits else 0


def find_rdd_images(root: Path, countries: Optional[Sequence[str]] = None) -> List[Tuple[str, Path, Path]]:
    """(country, image, xml) for every labelled RDD2022 training image under ``root``.

    Works with the official layout ``<Country>/train/images|annotations/xmls``
    and with the doubly nested layout produced by extracting per-country zips.
    """
    out = []
    for xml in sorted(root.rglob("*.xml")):
        if "train" not in {p.lower() for p in xml.parts}:
            continue
        m = re.match(r"(.+?)_\d+$", xml.stem)
        country = m.group(1) if m else xml.parent.name
        if countries and country not in countries:
            continue
        img_dir = next((p for p in xml.parents if p.name.lower() == "train"), xml.parent) / "images"
        img = img_dir / f"{xml.stem}.jpg"
        if img.exists():
            out.append((country, img, xml))
    return out


def read_voc(xml: Path, name_to_id: Dict[str, int]) -> Tuple[List[LabeledObject], Counter, Tuple[int, int]]:
    tree = ET.parse(xml).getroot()
    size = tree.find("size")
    wh = (int(float(size.findtext("width", "0"))), int(float(size.findtext("height", "0")))) if size is not None else (0, 0)
    objs, skipped = [], Counter()
    for o in tree.iter("object"):
        name = (o.findtext("name") or "").strip()
        bb = o.find("bndbox")
        if name not in name_to_id or bb is None:
            skipped[name] += 1
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 - x1 < 2 or y2 - y1 < 2:
            skipped["degenerate"] += 1
            continue
        poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
        objs.append(LabeledObject(name_to_id[name], poly, True))
    return objs, skipped, wh


def import_rdd2022(
    root: str | Path,
    out_dir: str | Path,
    class_names: Sequence[str],
    class_map: Optional[Dict[str, str]] = None,
    countries: Optional[Sequence[str]] = None,
    max_per_country: Optional[int] = None,
    ratios: Optional[Dict[str, float]] = None,
    empty_keep: float = 0.3,
    tile_above: int = 1280,
    tile_size: int = 1024,
    group_block: int = 20,
    seed: int = 0,
) -> Path:
    """Write a YOLO detection dataset from RDD2022. Returns the data.yaml path."""
    root, out_dir = Path(root), Path(out_dir)
    class_map = class_map or DEFAULT_CLASS_MAP
    missing = {v for v in class_map.values()} - set(class_names)
    if missing:
        raise ValueError(f"class_map targets {sorted(missing)} are not in the config classes {list(class_names)}")
    name_to_id = {k: list(class_names).index(v) for k, v in class_map.items()}
    ratios = ratios or {"train": 0.8, "val": 0.1, "test": 0.1}
    rng = random.Random(seed)

    items = find_rdd_images(root, countries)
    if not items:
        raise FileNotFoundError(f"No labelled RDD2022 images under {root}")
    by_country: Dict[str, list] = {}
    for it in items:
        by_country.setdefault(it[0], []).append(it)
    # Random subset per country, sampled as whole consecutive blocks.
    selected = []
    for country, lst in sorted(by_country.items()):
        if max_per_country and len(lst) > max_per_country:
            blocks: Dict[str, list] = {}
            for it in lst:
                blocks.setdefault(f"{country}_{_frame_index(it[1].stem) // group_block}", []).append(it)
            keys = sorted(blocks)
            rng.shuffle(keys)
            chosen: list = []
            for k in keys:
                if len(chosen) >= max_per_country:
                    break
                chosen.extend(blocks[k])
            lst = chosen[:max_per_country]
        selected.extend(lst)
    groups = [f"{c}_{_frame_index(img.stem) // group_block}" for c, img, _ in selected]
    splits = split_items(selected, ratios, seed=seed, groups=groups)

    tiler = SlidingWindowTiler(tile_size, overlap=0.2, roi_top=0.0)
    stats: Dict = {"countries": {c: len(v) for c, v in by_country.items()}, "class_map": class_map}
    skipped_total: Counter = Counter()
    manifest: Dict[str, List[str]] = {}
    for split, lst in splits.items():
        img_out, lbl_out = out_dir / "images" / split, out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        counts: Counter = Counter()
        st = {"source_images": len(lst), "images": 0, "objects": 0, "empty_images": 0}
        manifest[split] = [str(img) for _, img, _ in lst]
        for country, img_path, xml in lst:
            objs, skipped, _ = read_voc(xml, name_to_id)
            skipped_total.update(skipped)
            img = imread(img_path)
            h, w = img.shape[:2]
            if split != "train":  # whole images + labels for full-pipeline evaluation
                ho = out_dir / "holdout" / split
                imwrite(ho / "images" / img_path.name, img)
                (ho / "labels").mkdir(parents=True, exist_ok=True)
                (ho / "labels" / f"{img_path.stem}.txt").write_text(
                    "\n".join(format_yolo_line(o.cls_id, o.polygon, w, h, "detect") for o in objs), encoding="utf-8"
                )
            tiles = tiler.tiles(img) if max(h, w) > tile_above else [Tile("full", img, w, h, offset=(0, 0))]
            for tile in tiles:
                labels = project_objects_to_tile(tile, objs, min_visibility=0.5, min_size_px=4)
                if not labels and rng.random() > empty_keep:
                    continue
                th, tw = tile.image.shape[:2]
                stem = img_path.stem if tile.name == "full" else f"{img_path.stem}__{tile.name}"
                imwrite(img_out / f"{stem}.jpg", tile.image, 95)
                (lbl_out / f"{stem}.txt").write_text(
                    "\n".join(format_yolo_line(c, p, tw, th, "detect") for c, p, _ in labels), encoding="utf-8"
                )
                st["images"] += 1
                st["objects"] += len(labels)
                st["empty_images"] += int(not labels)
                counts.update(class_names[c] for c, _, _ in labels)
        st["per_class"] = dict(counts)
        stats[split] = st
        log.info("%s: %s", split, st)
    stats["ignored_labels"] = dict(skipped_total)

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {"path": str(out_dir.resolve()), **{s: f"images/{s}" for s in splits}, "names": dict(enumerate(class_names))},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return data_yaml
