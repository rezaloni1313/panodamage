"""Command-line interface:  python -m panodamage <command> ...

Commands
--------
prepare         labelled panoramas -> YOLO tile dataset
import-rdd      RDD2022 (Pascal-VOC XML) -> YOLO dataset
train-detector  train the YOLO detector / segmenter on the tile dataset
train-verifier  train the classical-ML verifier (with detector hard negatives)
infer           run the full pipeline on images or folders
evaluate        panorama-level mAP / precision / recall of the full pipeline
compare-gis     compare geo-referenced detections with a reference shapefile
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

from .config import load_config

log = logging.getLogger("panodamage")


def _overrides(args) -> Dict:
    o = {}
    for key, attr in (("detector.weights", "weights"), ("detector.conf", "conf"), ("detector.device", "device"),
                      ("verifier.model", "verifier"), ("projection.mode", "projection")):
        if getattr(args, attr, None) is not None:
            o[key] = getattr(args, attr)
    if getattr(args, "no_verifier", False):
        o["verifier.enabled"] = False
    for key, attr in (("projection.mask", "mask"), ("projection.road_mask_dir", "road_masks"), ("geometry.camera_height_m", "camera_height"), ("geometry.crs", "crs")):
        if getattr(args, attr, None) is not None:
            o[key] = getattr(args, attr)
    return o


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", default="configs/default.yaml", help="YAML config")
    p.add_argument("--weights", help="override detector weights")
    p.add_argument("--verifier", help="override verifier model path")
    p.add_argument("--no-verifier", action="store_true", help="disable the ML verifier")
    p.add_argument("--conf", type=float, help="detector confidence threshold")
    p.add_argument("--device", help="cpu, 0, 0,1, mps, auto")
    p.add_argument("--projection", choices=["auto", "equirect", "flat"])
    p.add_argument("--mask", help="vehicle / no-data mask image (white = ignore)")
    p.add_argument("--road-masks", help="folder of per-image road masks <stem>_road.png (255 road, 0 not, 128 unseen)")
    p.add_argument("--camera-height", type=float, help="camera height above the road in metres")
    p.add_argument("--crs", help="CRS of projected poses, e.g. EPSG:25832")


def cmd_prepare(args) -> None:
    from .training import prepare_dataset

    cfg = load_config(args.config, _overrides(args))
    ratios = dict(zip(("train", "val", "test"), args.split))
    data_yaml = prepare_dataset(
        cfg, args.images, args.labels, args.out, task=args.task, ratios=ratios, group_regex=args.group_regex,
        train_copies=args.copies, jitter_deg=args.jitter, background_keep=args.background_keep,
        min_visibility=args.min_visibility, seed=args.seed,
    )
    print(f"data.yaml: {data_yaml}")


def cmd_import_rdd(args) -> None:
    from .rdd import import_rdd2022

    cfg = load_config(args.config)
    data_yaml = import_rdd2022(
        args.root, args.out, cfg.class_names, countries=args.countries, max_per_country=args.max_per_country,
        ratios=dict(zip(("train", "val", "test"), args.split)), empty_keep=args.empty_keep, seed=args.seed,
    )
    print(f"data.yaml: {data_yaml}")
    print((Path(args.out) / "stats.json").read_text())


def cmd_train_detector(args) -> None:
    from .training import train_detector

    extra = json.loads(args.extra) if args.extra else {}
    best = train_detector(args.data, args.model, args.epochs, args.imgsz, args.batch, args.device or "auto",
                          args.project, args.name, args.export_to, **extra)
    print(f"best weights: {best}")


def cmd_train_verifier(args) -> None:
    from .training import train_verifier

    cfg = load_config(args.config, _overrides(args))
    report = train_verifier(cfg, args.dataset, args.out, args.kind, not args.no_hard_negatives, args.max_tiles,
                            args.negatives_per_tile)
    if "val" in report:
        print(json.dumps({k: v for k, v in report["val"].items() if isinstance(v, dict)}, indent=1))


def _collect_images(inputs: List[str]) -> List[Path]:
    from .dataset import IMAGE_EXTS, list_images

    out: List[Path] = []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            out.extend(list_images(p))
        elif p.suffix.lower() in IMAGE_EXTS:
            out.append(p)
        else:
            log.warning("Skipping %s", p)
    return out


def cmd_infer(args) -> None:
    from .geo import PoseTable
    from .pipeline import DamagePipeline, imread, imwrite
    from .report import write_csv, write_geojson, write_json
    from .visualize import draw_result

    cfg = load_config(args.config, _overrides(args))
    out = Path(args.out)
    images = _collect_images(args.inputs)
    if not images:
        sys.exit("No input images found.")
    poses = PoseTable(args.poses) if args.poses else None
    if poses is not None:
        missing = [p.name for p in images if poses.get(p) is None]
        log.info("Poses for %d/%d images", len(images) - len(missing), len(images))
        if missing:
            log.warning("No pose for %d images (no geo output for them), e.g. %s", len(missing), missing[:3])
        if args.only_posed:
            images = [p for p in images if poses.get(p) is not None]
    pipe = DamagePipeline(cfg)
    results = []
    for i, path in enumerate(images, 1):
        img = imread(path)
        res = pipe.process(img, str(path), poses.get(path) if poses else None)
        results.append(res)
        write_json(res, out / "json" / f"{path.stem}.json")
        if cfg.output.save_visualization:
            imwrite(out / "vis" / f"{path.stem}.jpg", draw_result(img, res, max_width=args.vis_width), cfg.output.jpeg_quality)
        if cfg.output.save_tiles:
            for t in res.tiles:
                imwrite(out / "tiles" / path.stem / f"{t.name}.jpg", t.image)
        log.info("[%d/%d] %s: %s (%.1fs)", i, len(images), path.name, res.summary() or "no damage", res.timings["total"])
    write_csv(results, out / "detections.csv")
    n_geo = write_geojson(results, out / "detections.geojson", cfg.geometry.crs) if poses else 0
    totals: Dict[str, int] = {}
    for r in results:
        for k, v in r.summary().items():
            totals[k] = totals.get(k, 0) + v
    summary = {"images": len(results), "detections": totals, "geo_features": n_geo, "config": cfg.to_dict()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"images": len(results), "detections": totals, "output": str(out)}, indent=1))


def cmd_evaluate(args) -> None:
    from .dataset import label_path_for, read_yolo_labels
    from .evaluation import Evaluator
    from .pipeline import DamagePipeline, imread

    cfg = load_config(args.config, _overrides(args))
    images_root, labels_root = Path(args.images), Path(args.labels)
    images = _collect_images([args.images])
    if args.manifest:  # evaluate only the held-out panoramas of a prepared dataset
        keep = set(json.loads(Path(args.manifest).read_text())[args.split])
        images = [p for p in images if str(p.relative_to(images_root)) in keep]
    pipe = DamagePipeline(cfg)
    ev = Evaluator(cfg.class_names, iou_thrs=args.iou, score_thr=cfg.fusion.min_score)
    for path in images:
        img = imread(path)
        h, w = img.shape[:2]
        res = pipe.process(img, str(path))
        gts = read_yolo_labels(label_path_for(path, images_root, labels_root), w, h)
        ev.add([d.box for d in res.detections], [d.score for d in res.detections], [d.cls_id for d in res.detections],
               [g.box for g in gts], [g.cls_id for g in gts], wrap_width=float(w) if res.spherical else None)
    report = ev.compute()
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


def cmd_compare_gis(args) -> None:
    import numpy as np

    from .geo import PoseTable
    from .gis import compare_with_reference, load_detections, load_reference, write_comparison_layers

    run = Path(args.run)
    poses = PoseTable(args.poses)
    processed = [p.stem for p in (run / "json").glob("*.json")]
    cams = [poses.rows[k] for k in poses.rows if Path(k).stem in processed]
    camera_xy = np.array([[c["x"], c["y"]] for c in cams])
    dets = load_detections(run / "detections.geojson")
    refs = load_reference(args.reference, args.type_field)
    report, merged, scored = compare_with_reference(
        dets, refs, camera_xy, args.merge_radius, args.buffer, args.max_range, args.min_score, match_on=args.match_on)
    report["reference_file"] = str(args.reference)
    report["images"] = len(processed)
    out = Path(args.out or run / "comparison")
    write_comparison_layers(out, merged, scored, args.crs)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="panodamage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="build a YOLO tile dataset from labelled panoramas")
    _add_common(p)
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True, help="YOLO labels, same relative layout as images")
    p.add_argument("--out", required=True)
    p.add_argument("--task", choices=["detect", "segment"], default="segment")
    p.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--group-regex", help=r"regex whose group(1) is the capture-sequence id, e.g. '^(.+)_\d+$'")
    p.add_argument("--copies", type=int, default=2, help="training copies with jittered views")
    p.add_argument("--jitter", type=float, default=10.0, help="view jitter in degrees")
    p.add_argument("--background-keep", type=float, default=0.15, help="fraction of empty tiles to keep")
    p.add_argument("--min-visibility", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("import-rdd", help="convert RDD2022 (Pascal-VOC) into a YOLO dataset")
    p.add_argument("-c", "--config", default="configs/rdd2022.yaml")
    p.add_argument("--root", required=True, help="folder containing the extracted RDD2022 countries")
    p.add_argument("--out", required=True)
    p.add_argument("--countries", nargs="+", help="e.g. Japan India Czech Norway United_States")
    p.add_argument("--max-per-country", type=int, help="random sample size per country")
    p.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--empty-keep", type=float, default=0.3, help="fraction of label-free images to keep")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_import_rdd)

    p = sub.add_parser("train-detector", help="train YOLO on the tile dataset")
    p.add_argument("--data", required=True, help="data.yaml from 'prepare'")
    p.add_argument("--model", default="yolo11m-seg.pt", help="start weights / model yaml (det or -seg)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=-1, help="-1 = auto batch size")
    p.add_argument("--device")
    p.add_argument("--project", default="runs/panodamage")
    p.add_argument("--name", default="detector")
    p.add_argument("--export-to", default="models/detector.pt")
    p.add_argument("--extra", help='JSON dict of extra ultralytics train args, e.g. \'{"workers": 4}\'')
    p.set_defaults(func=cmd_train_detector)

    p = sub.add_parser("train-verifier", help="train the ML verifier")
    _add_common(p)
    p.add_argument("--dataset", required=True, help="tile dataset folder from 'prepare'")
    p.add_argument("--out", default="models/verifier.joblib")
    p.add_argument("--kind", choices=["hgb", "rf", "et"], default="hgb")
    p.add_argument("--no-hard-negatives", action="store_true")
    p.add_argument("--max-tiles", type=int)
    p.add_argument("--negatives-per-tile", type=int, default=2)
    p.set_defaults(func=cmd_train_verifier)

    p = sub.add_parser("infer", help="detect damage in images / folders")
    _add_common(p)
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--out", default="outputs")
    p.add_argument("--poses", nargs="+", help="pose CSV(s): image,lat,lon[,heading] / image,x,y[,heading] / trajectory export")
    p.add_argument("--vis-width", type=int, default=4096)
    p.add_argument("--only-posed", action="store_true", help="skip images that have no pose")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("evaluate", help="panorama-level evaluation of the full pipeline")
    _add_common(p)
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--manifest", help="split_manifest.json from 'prepare'")
    p.add_argument("--split", default="test")
    p.add_argument("--iou", type=float, nargs="+", default=[0.5, 0.75])
    p.add_argument("--out")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("compare-gis", help="compare geo-referenced detections with a reference shapefile")
    p.add_argument("--run", required=True, help="output folder of 'infer' (with detections.geojson)")
    p.add_argument("--reference", required=True, help="reference polygon shapefile (.shp)")
    p.add_argument("--poses", required=True, nargs="+", help="the pose CSV(s) used for 'infer'")
    p.add_argument("--type-field", help="attribute with the damage type (auto-detected)")
    p.add_argument("--merge-radius", type=float, default=0.5, help="merge detections across frames (m); 1.5 blends neighbouring cracks")
    p.add_argument("--buffer", type=float, default=0.5, help="match tolerance (m)")
    p.add_argument("--match-on", choices=["point", "footprint"], default="point")
    p.add_argument("--max-range", type=float, default=10.0, help="score only within this distance of the track (m)")
    p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--crs", default=None, help="CRS for the output layers, e.g. EPSG:25832")
    p.add_argument("--out")
    p.set_defaults(func=cmd_compare_gis)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
