"""Training: tile-dataset preparation, YOLO detector training, ML verifier training."""
from __future__ import annotations

import json
import logging
import random
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import yaml

from .config import Config
from .dataset import (
    format_yolo_line,
    label_path_for,
    list_images,
    project_objects_to_tile,
    read_yolo_labels,
    split_items,
    views_for_training,
)
from .fusion import wrap_iou
from .panorama import build_views
from .pipeline import imread, imwrite
from .tiling import EquirectTiler, SlidingWindowTiler, is_equirectangular

log = logging.getLogger(__name__)


def _progress(it, **kw):
    try:
        from tqdm import tqdm

        return tqdm(it, **kw)
    except ImportError:  # pragma: no cover
        return it


# ---------------------------------------------------------------------------
# 1. Dataset preparation
# ---------------------------------------------------------------------------


def prepare_dataset(
    cfg: Config,
    images_dir: str | Path,
    labels_dir: str | Path,
    out_dir: str | Path,
    task: str = "segment",
    ratios: Optional[Dict[str, float]] = None,
    group_regex: Optional[str] = None,
    train_copies: int = 2,
    jitter_deg: float = 10.0,
    background_keep: float = 0.15,
    min_visibility: float = 0.4,
    seed: int = 0,
    split_fn=None,
    require_label_file: bool = False,
    images: Optional[List[Path]] = None,
) -> Path:
    """Convert labelled panoramas into a YOLO tile dataset. Returns the data.yaml path.

    ``split_fn(path) -> "train" | "val" | "test" | None`` overrides the random
    grouped split (None = skip the image). ``require_label_file`` skips images
    without a label file, so unlabelled images are not mistaken for clean road.
    """
    images_dir, labels_dir, out_dir = Path(images_dir), Path(labels_dir), Path(out_dir)
    ratios = ratios or {"train": 0.8, "val": 0.1, "test": 0.1}
    images = list(images) if images is not None else list_images(images_dir)
    if require_label_file:
        images = [p for p in images if label_path_for(p, images_dir, labels_dir).exists()]
    if not images:
        raise FileNotFoundError(f"No images in {images_dir}")
    groups = None
    if group_regex:
        rx = re.compile(group_regex)
        groups = [(m.group(1) if (m := rx.search(p.stem)) else p.stem) for p in images]
    if split_fn is not None:
        splits = {}
        for p in images:
            sp = split_fn(p)
            if sp:
                splits.setdefault(sp, []).append(p)
    else:
        splits = split_items(images, ratios, seed=seed, groups=groups)
    rng = random.Random(seed)
    v = cfg.projection.views
    base_views = build_views(v.yaws, v.pitches, v.fov, v.size)
    f = cfg.projection.flat
    flat_tiler = SlidingWindowTiler(f.tile_size, f.overlap, f.roi_top)

    stats: Dict[str, Dict[str, int]] = {}
    manifest: Dict[str, List[str]] = {}
    for split, items in splits.items():
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        st = stats.setdefault(split, {"panoramas": len(items), "tiles": 0, "objects": 0, "background_tiles": 0})
        manifest[split] = [str(p.relative_to(images_dir)) for p in items]
        copies = train_copies if split == "train" else 1
        for img_path in _progress(items, desc=f"prepare {split}"):
            img = imread(img_path)
            h, w = img.shape[:2]
            objs = read_yolo_labels(label_path_for(img_path, images_dir, labels_dir), w, h)
            spherical = cfg.projection.mode == "equirect" or (cfg.projection.mode == "auto" and is_equirectangular(img))
            for copy in range(copies):
                if spherical:
                    views = views_for_training(base_views, jitter_deg if (split == "train" and copy > 0) else 0.0, rng)
                    tiles = EquirectTiler(views).tiles(img)
                else:
                    tiles = flat_tiler.tiles(img)
                for tile in tiles:
                    labels = project_objects_to_tile(tile, objs, min_visibility)
                    if not labels:
                        if rng.random() > background_keep:
                            continue
                        st["background_tiles"] += 1
                    th, tw = tile.image.shape[:2]
                    stem = f"{img_path.stem}__{tile.name}__c{copy}"
                    imwrite(out_dir / "images" / split / f"{stem}.jpg", tile.image, cfg.output.jpeg_quality)
                    lines = [format_yolo_line(c, p, tw, th, task) for c, p, _ in labels]
                    (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                    st["tiles"] += 1
                    st["objects"] += len(labels)
                if not spherical:
                    break  # jitter only applies to spherical views

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(out_dir.resolve()),
                **{s: f"images/{s}" for s in splits},
                "names": {i: n for i, n in enumerate(cfg.class_names)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log.info("Dataset written to %s: %s", out_dir, stats)
    return data_yaml


# ---------------------------------------------------------------------------
# 2. Deep-learning detector
# ---------------------------------------------------------------------------

# Augmentations chosen for road imagery: horizontal flips are valid, vertical
# flips are not (the road is always at the bottom); mild rotation and strong
# photometric jitter cover camera tilt, shadows, wet roads and dusk.
ROAD_AUGMENT = dict(
    fliplr=0.5,
    flipud=0.0,
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    shear=2.0,
    perspective=0.0005,
    hsv_h=0.015,
    hsv_s=0.6,
    hsv_v=0.45,
    mosaic=1.0,
    mixup=0.1,
    close_mosaic=10,
)


def train_detector(
    data_yaml: str | Path,
    model: str = "yolo11m-seg.pt",
    epochs: int = 150,
    imgsz: int = 1024,
    batch: int = -1,
    device: str = "auto",
    project: str = "runs/panodamage",
    name: str = "detector",
    export_to: Optional[str | Path] = "models/detector.pt",
    **overrides,
) -> Path:
    from ultralytics import YOLO

    from .detector import resolve_device

    yolo = YOLO(model)
    params = dict(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolve_device(device),
        project=project,
        name=name,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        patience=40,
        amp=True,
        cache=False,
        seed=0,
        deterministic=False,
        plots=True,
        **ROAD_AUGMENT,
    )
    if "seg" in Path(model).stem:
        params["copy_paste"] = 0.15  # paste potholes / cracks onto clean road
        params["overlap_mask"] = True
    params.update(overrides)
    results = yolo.train(**params)
    best = Path(results.save_dir) / "weights" / "best.pt"
    log.info("Best weights: %s", best)
    if export_to:
        Path(export_to).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, export_to)
        log.info("Copied to %s", export_to)
    return best


# ---------------------------------------------------------------------------
# 3. Classical-ML verifier
# ---------------------------------------------------------------------------


def _read_tile_boxes(label_file: Path, w: int, h: int):
    boxes, classes = [], []
    if label_file.exists():
        for line in label_file.read_text(encoding="utf-8").splitlines():
            vals = line.split()
            if not vals:
                continue
            nums = np.array(vals[1:], dtype=np.float64)
            if len(nums) == 4:
                cx, cy, bw, bh = nums * [w, h, w, h]
                boxes.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
            else:
                pts = nums.reshape(-1, 2) * [w, h]
                boxes.append([*pts.min(0), *pts.max(0)])
            classes.append(int(float(vals[0])))
    return np.array(boxes).reshape(-1, 4), np.array(classes, dtype=int)


def _jitter_box(box, rng: np.random.Generator, amount=0.1):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    d = rng.uniform(-amount, amount, 4) * [bw, bh, bw, bh]
    return np.array([x1 + d[0], y1 + d[1], x2 + d[2], y2 + d[3]])


def _random_background_boxes(gt: np.ndarray, sizes: np.ndarray, w: int, h: int, n: int, rng) -> List[np.ndarray]:
    out = []
    for _ in range(n * 10):
        if len(out) >= n:
            break
        bw, bh = sizes[rng.integers(len(sizes))] if len(sizes) else rng.uniform(32, 256, 2)
        bw, bh = min(bw, w - 2), min(bh, h - 2)
        x1, y1 = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
        box = np.array([x1, y1, x1 + bw, y1 + bh])
        if all(wrap_iou(box, g) < 0.1 for g in gt):
            out.append(box)
    return out


def build_verifier_samples(
    dataset_dir: Path,
    split: str,
    crop_size: int,
    context: float,
    detector=None,
    negatives_per_tile: int = 2,
    positive_jitter_copies: int = 1,
    max_tiles: Optional[int] = None,
    seed: int = 0,
    featurize=None,
):
    """Verifier samples of one split. ``featurize(img, boxes) -> (N, D)`` replaces the hand-crafted features
    (e.g. the DINOv2 embeddings of ``deep_verifier``); the samples themselves do not change."""
    from .features import extract_features
    from .tiling import Tile

    rng = np.random.default_rng(seed)
    img_dir = dataset_dir / "images" / split
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if max_tiles:
        files = [files[i] for i in sorted(rng.choice(len(files), min(max_tiles, len(files)), replace=False))]
    X, y, kinds = [], [], []
    sizes = []
    # First pass for the box-size distribution used to sample realistic negatives.
    for p in files[: min(len(files), 500)]:
        lf = dataset_dir / "labels" / split / f"{p.stem}.txt"
        if lf.exists():
            b, _ = _read_tile_boxes(lf, 1, 1)
            sizes.extend((b[:, 2:] - b[:, :2]).tolist())
    rel_sizes = np.array(sizes).reshape(-1, 2)

    if featurize is None:  # hand-crafted features of the classical verifier
        def featurize(img, boxes):
            return [extract_features(img, b, crop_size, context) for b in boxes]

    for p in _progress(files, desc=f"verifier features ({split})"):
        img = imread(p)
        h, w = img.shape[:2]
        gt, gcls = _read_tile_boxes(dataset_dir / "labels" / split / f"{p.stem}.txt", w, h)
        boxes: List = []
        for b, c in zip(gt, gcls):
            for k in range(1 + positive_jitter_copies):
                boxes.append(b if k == 0 else _jitter_box(b, rng))
                y.append(c + 1)
                kinds.append("gt")
        for box in _random_background_boxes(gt, rel_sizes * [w, h], w, h, negatives_per_tile, rng):
            boxes.append(box)
            y.append(0)
            kinds.append("random_bg")
        if detector is not None:  # hard negatives / confusions mined from the detector itself
            for d in detector.predict([Tile(p.stem, img, w, h)]):
                ious = np.array([wrap_iou(d.box, g) for g in gt]) if len(gt) else np.zeros(0)
                if len(ious) and ious.max() >= 0.5:
                    if gcls[ious.argmax()] != d.cls_id:
                        boxes.append(d.box)
                        y.append(int(gcls[ious.argmax()]) + 1)
                        kinds.append("confusion")
                elif not len(ious) or ious.max() < 0.2:
                    boxes.append(d.box)
                    y.append(0)
                    kinds.append("hard_negative")
        if boxes:  # one call per tile: a deep featurizer embeds the whole batch at once
            X.extend(featurize(img, boxes))
    return np.array(X), np.array(y), kinds


def train_verifier(
    cfg: Config,
    dataset_dir: str | Path,
    out_path: str | Path = "models/verifier.joblib",
    kind: str = "hgb",
    use_detector: bool = True,
    max_tiles: Optional[int] = None,
    negatives_per_tile: int = 2,
    seed: int = 0,
) -> Dict:
    from sklearn.metrics import classification_report, confusion_matrix

    from .verifier import Verifier, make_classifier

    dataset_dir = Path(dataset_dir)
    vc = cfg.verifier
    detector = None
    if use_detector and Path(cfg.detector.weights).exists():
        from .detector import YoloDetector

        detector = YoloDetector(cfg.detector, len(cfg.classes))
    elif use_detector:
        log.warning("Detector weights %s not found: training without hard negatives.", cfg.detector.weights)

    Xtr, ytr, ktr = build_verifier_samples(dataset_dir, "train", vc.crop_size, vc.context, detector, negatives_per_tile, 1, max_tiles, seed)
    if len(set(ytr)) < 2:
        raise RuntimeError("Need at least background + one damage class to train the verifier.")
    model = make_classifier(kind, seed)
    model.fit(Xtr, ytr)
    names = ["background"] + cfg.class_names
    report: Dict = {"train_samples": {k: int(ktr.count(k)) for k in set(ktr)}, "classifier": kind}
    if (dataset_dir / "images" / "val").exists():
        Xva, yva, _ = build_verifier_samples(dataset_dir, "val", vc.crop_size, vc.context, detector, negatives_per_tile, 0, max_tiles, seed + 1)
        if len(yva):
            pred = model.predict(Xva)
            labels = list(range(len(names)))
            report["val"] = classification_report(yva, pred, labels=labels, target_names=names, output_dict=True, zero_division=0)
            report["val_confusion_matrix"] = confusion_matrix(yva, pred, labels=labels).tolist()
            log.info("\n%s", classification_report(yva, pred, labels=labels, target_names=names, zero_division=0))
    Verifier(model, cfg.class_names, vc.crop_size, vc.context).save(out_path, extra={"report": report})
    Path(out_path).with_suffix(".report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    log.info("Verifier saved to %s", out_path)
    return report
