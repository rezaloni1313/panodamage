"""End-to-end inference: panorama -> tiles -> DL detection -> ML verification
-> multi-view fusion -> measurement -> severity -> geo-reference."""
from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .config import Config
from .fusion import Candidate, fuse
from .geo import georeference, ground_to_world
from .measure import (
    GroundModel,
    finalize_crack_metrics,
    measure_area_object,
    measure_crack,
    network_footprint,
    position_metrics,
    rate_severity,
    surround_damage,
    tile_footprint_ground,
    tile_position_metrics,
)
from .panorama import build_views
from .tiling import EquirectTiler, SlidingWindowTiler, Tile, is_equirectangular
from .types import Detection, TileDetection

log = logging.getLogger(__name__)


def imread(path: str | Path) -> np.ndarray:
    """cv2.imread that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Cannot encode image: {path}")
    buf.tofile(str(path))


@dataclass
class ImageResult:
    image_path: str
    width: int
    height: int
    spherical: bool
    detections: List[Detection] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)
    pose: Optional[Dict[str, float]] = None
    tiles: List[Tile] = field(default_factory=list, repr=False)

    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for d in self.detections:
            out[d.cls_name] = out.get(d.cls_name, 0) + 1
        return out

    def to_dict(self) -> Dict:
        return {
            "image": self.image_path,
            "width": self.width,
            "height": self.height,
            "projection": "equirectangular" if self.spherical else "flat",
            "pose": self.pose,
            "summary": self.summary(),
            "timings_s": {k: round(v, 3) for k, v in self.timings.items()},
            "detections": [d.to_dict() for d in self.detections],
        }


def _align_polygon(poly: Optional[np.ndarray], box: np.ndarray, wrap: Optional[float]) -> Optional[np.ndarray]:
    if poly is None or not wrap:
        return poly
    k = np.round((box[0] - poly[:, 0].min()) / wrap)
    return poly + np.array([k * wrap, 0.0])


class DamagePipeline:
    def __init__(self, cfg: Config, detector=None, verifier=None):
        """``detector`` / ``verifier`` may be injected (tests, custom models);
        otherwise they are loaded from the paths in the config."""
        self.cfg = cfg
        if detector is None:
            from .detector import YoloDetector

            detector = YoloDetector(cfg.detector, num_classes=len(cfg.classes))
        self.detector = detector
        if verifier is None and cfg.verifier.enabled and cfg.verifier.kind == "vlm":
            from .vlm_verifier import VlmVerifier

            dev = str(cfg.detector.device)
            dev = "cpu" if dev == "cpu" else f"cuda:{dev.split(',')[0]}" if dev[:1].isdigit() else "cuda"
            verifier = VlmVerifier(cfg.class_names, [c.type for c in cfg.classes], cfg.verifier.vlm_model,
                                   device=dev, batch=cfg.verifier.vlm_batch, context=cfg.verifier.vlm_context)
        elif verifier is None and cfg.verifier.enabled and cfg.verifier.kind in ("dino", "hgb+dino"):
            from .deep_verifier import DeepVerifier

            dev = str(cfg.detector.device)
            dev = "cpu" if dev == "cpu" else f"cuda:{dev.split(',')[0]}" if dev[:1].isdigit() else "cuda"
            if cfg.verifier.kind == "dino":
                verifier = DeepVerifier.load(cfg.verifier.model, expected_classes=cfg.class_names, device=dev)
            else:
                from .verifier import AverageVerifier, Verifier

                s = cfg.verifier.dino_share
                verifier = AverageVerifier(
                    [Verifier.load(cfg.verifier.model, expected_classes=cfg.class_names),
                     DeepVerifier.load(cfg.verifier.dino_model, expected_classes=cfg.class_names, device=dev)],
                    [1 - s, s])
        elif verifier is None and cfg.verifier.enabled:
            if Path(cfg.verifier.model).exists():
                from .verifier import Verifier

                verifier = Verifier.load(cfg.verifier.model, expected_classes=cfg.class_names)
            else:
                log.warning("Verifier model %s not found – running detector only.", cfg.verifier.model)
        self.verifier = verifier if cfg.verifier.enabled else None
        v = cfg.projection.views
        self.equirect_tiler = EquirectTiler(build_views(v.yaws, v.pitches, v.fov, v.size))
        f = cfg.projection.flat
        self.flat_tiler = SlidingWindowTiler(f.tile_size, f.overlap, f.roi_top)
        self.mask = None
        if cfg.projection.mask:
            m = cv2.imdecode(np.fromfile(cfg.projection.mask, np.uint8), cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise IOError(f"Cannot read mask {cfg.projection.mask}")
            self.mask = m > 127

    # ------------------------------------------------------------------
    def masked_fraction(self, tile: Tile, box: np.ndarray, n: int = 7, mask: Optional[np.ndarray] = None) -> float:
        """Fraction of a tile box that falls on True pixels of ``mask`` (default: the vehicle mask)."""
        mask = self.mask if mask is None else mask
        if mask is None:
            return 0.0
        xs, ys = np.meshgrid(np.linspace(box[0], box[2], n), np.linspace(box[1], box[3], n))
        if tile.view is not None:
            u, v = tile.view.view_to_pano(xs.ravel(), ys.ravel(), tile.source_w, tile.source_h)
        else:
            u, v = xs.ravel() + tile.offset[0], ys.ravel() + tile.offset[1]
        mh, mw = mask.shape
        mu = np.clip((np.asarray(u) / tile.source_w * mw).astype(int), 0, mw - 1)
        mv = np.clip((np.asarray(v) / tile.source_h * mh).astype(int), 0, mh - 1)
        return float(mask[mv, mu].mean())

    def road_mask_for(self, image_path: str) -> Optional[np.ndarray]:
        """Boolean road mask (True = road) for one image, or None if not configured / missing."""
        pc = self.cfg.projection
        if not pc.road_mask_dir or not image_path:
            return None
        f = Path(pc.road_mask_dir) / pc.road_mask_pattern.format(stem=Path(image_path).stem)
        if not f.exists():
            log.warning("No road mask for %s (%s) - detections not road-filtered.", Path(image_path).name, f)
            return None
        m = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise IOError(f"Cannot read road mask {f}")
        return (m > 64) if pc.road_unseen_is_road else (m > 191)

    # ------------------------------------------------------------------
    def _is_spherical(self, image: np.ndarray) -> bool:
        mode = self.cfg.projection.mode
        if mode == "equirect":
            return True
        if mode == "flat":
            return False
        return is_equirectangular(image)

    def _verify(self, tiles: Sequence[Tile], dets: List[TileDetection]) -> List[TileDetection]:
        vc = self.cfg.verifier
        if self.verifier is None:
            for d in dets:
                d.fused_score = d.score
            return dets
        by_tile: Dict[int, List[TileDetection]] = {}
        for d in dets:
            by_tile.setdefault(d.tile_index, []).append(d)
        kept: List[TileDetection] = []
        for ti, group in by_tile.items():
            probs = self.verifier.predict_proba(tiles[ti].image, [d.box for d in group])
            for d, p in zip(group, probs):
                d.verifier_probs = p
                if p[0] >= vc.reject_background_prob:
                    continue  # verifier is confident this is background (shadow, paint, stain…)
                d.fused_score = (1 - vc.weight) * d.score + vc.weight * float(p[d.cls_id + 1])
                kept.append(d)
        return kept

    # ------------------------------------------------------------------
    def process(self, image: np.ndarray, image_path: str = "", pose: Optional[Dict[str, float]] = None) -> ImageResult:
        cfg = self.cfg
        t0 = time.perf_counter()
        h, w = image.shape[:2]
        spherical = self._is_spherical(image)
        tiles = (self.equirect_tiler if spherical else self.flat_tiler).tiles(image)
        t1 = time.perf_counter()

        raw = self.detector.predict(tiles)
        if self.mask is not None:  # vehicle body, no-data band
            thr = cfg.projection.mask_max_overlap
            raw = [d for d in raw if self.masked_fraction(tiles[d.tile_index], d.box) <= thr]
        road = self.road_mask_for(image_path)
        if road is not None:  # keep damage on the carriageway only (no sidewalk, kerb, parking)
            rmin = cfg.projection.road_min_fraction
            raw = [d for d in raw if self.masked_fraction(tiles[d.tile_index], d.box, mask=road) >= rmin]
        t2 = time.perf_counter()
        dets = self._verify(tiles, raw)
        t3 = time.perf_counter()

        cands = []
        for i, d in enumerate(dets):
            tile = tiles[d.tile_index]
            cands.append(
                Candidate(
                    cls_id=d.cls_id,
                    score=float(d.fused_score),
                    box=tile.box_to_source(d.box),
                    view=tile.name,
                    polygon=None if d.polygon is None else tile.polygon_to_source(d.polygon),
                    det_score=d.score,
                    verifier_score=None if d.verifier_probs is None else float(d.verifier_probs[d.cls_id + 1]),
                    ref=i,
                )
            )
        wrap = float(w) if spherical else None
        crack_ids = {i: 0.6 for i, c in enumerate(cfg.classes) if c.type == "crack"}
        clusters = fuse(
            cands,
            method=cfg.fusion.method,
            iou_thr=cfg.fusion.iou_thr,
            wrap_width=wrap,
            iomin_thr_by_class=crack_ids,
            min_views_for_full_score=cfg.fusion.min_views_for_full_score,
        )
        t4 = time.perf_counter()

        geom = cfg.geometry
        if pose and "camera_height" in pose:
            geom = dataclasses.replace(geom, camera_height_m=pose["camera_height"])
        ground = GroundModel(geom)
        results: List[Detection] = []
        for cl in clusters:
            best = max(cl.members, key=lambda m: m.score)
            spec = cfg.classes[best.cls_id]
            thr = cfg.fusion.per_class_min_score.get(spec.name, cfg.fusion.min_score)
            if best.score < thr:
                continue
            td = dets[best.ref]
            tile = tiles[td.tile_index]
            poly = _align_polygon(best.polygon, cl.box, wrap)

            metrics = tile_position_metrics(tile, td.box, td.polygon, ground) or position_metrics(cl.box, w, h, spherical, ground)
            ground_lines = []
            ground_hull = None
            network = False
            if spec.type == "crack":
                # linear cracks: one centre line per box; networks (alligator): area, no line
                network = "alligator" in spec.name
                metrics.update(measure_crack(tile, td.box, ground, td.polygon, method="segment" if network else "path"))
                ground_lines = [] if network else metrics.pop("_ground_lines", [])
                metrics.pop("_ground_lines", None)
                ground_hull = metrics.pop("_ground_hull", None)
                fp = tile_footprint_ground(tile, td.box, td.polygon, ground, rectangle=True)
                metrics = finalize_crack_metrics(metrics, fp)
            else:
                metrics.update(measure_area_object(tile, td.box, td.polygon, ground))
                if spec.type == "manhole":
                    metrics["surround_damage"] = surround_damage(tile, td.box)

            det = Detection(
                cls_id=best.cls_id,
                cls_name=spec.name,
                damage_type=spec.type,
                score=best.score,
                box=cl.box,
                det_score=max(m.det_score for m in cl.members),
                verifier_score=best.verifier_score,
                polygon=poly,
                n_views=len({m.view for m in cl.members}),
                views=sorted({m.view for m in cl.members}),
                metrics=metrics,
            )
            det.severity = rate_severity(spec.type, metrics, cfg.severity)
            if pose and ("lat" in pose or "x" in pose) and "distance_m" in metrics:
                det.geo = georeference(pose, metrics["bearing_deg"], metrics["distance_m"])
                if "x" in pose:  # ground footprint polygon in the projected CRS
                    fp = tile_footprint_ground(tile, td.box, td.polygon, ground, rectangle=spec.type == "crack")
                    if network:  # alligator: cracked-pixel outline, never the whole box towards the horizon
                        fp = network_footprint(ground_hull, fp)
                    if fp is not None:
                        det.geo["footprint"] = np.round(ground_to_world(pose, fp[:, 0], fp[:, 1]), 3).tolist()
                    if ground_lines:  # crack centre lines in the projected CRS
                        det.geo["lines"] = [np.round(ground_to_world(pose, ln[:, 0], ln[:, 1]), 3).tolist() for ln in ground_lines]
            results.append(det)
        results.sort(key=lambda d: -d.score)
        t5 = time.perf_counter()

        return ImageResult(
            image_path=str(image_path),
            width=w,
            height=h,
            spherical=spherical,
            detections=results,
            pose=pose,
            tiles=tiles if cfg.output.save_tiles else [],
            timings={
                "tiling": t1 - t0,
                "detection": t2 - t1,
                "verification": t3 - t2,
                "fusion": t4 - t3,
                "measurement": t5 - t4,
                "total": t5 - t0,
            },
        )

    def process_file(self, path: str | Path, pose: Optional[Dict[str, float]] = None) -> ImageResult:
        return self.process(imread(path), str(path), pose)
