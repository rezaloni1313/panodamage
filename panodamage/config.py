"""Typed configuration loaded from YAML."""
from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

DAMAGE_TYPES = ("crack", "pothole", "manhole")


@dataclass
class ClassSpec:
    name: str
    type: str  # one of DAMAGE_TYPES; lets you use sub-classes (e.g. alligator_crack -> crack)

    def __post_init__(self) -> None:
        if self.type not in DAMAGE_TYPES:
            raise ValueError(f"class '{self.name}': type must be one of {DAMAGE_TYPES}, got '{self.type}'")


@dataclass
class ViewsConfig:
    yaws: List[float] = field(default_factory=lambda: list(range(-180, 180, 45)))
    pitches: List[float] = field(default_factory=lambda: [-25.0, -60.0])
    fov: float = 90.0
    size: int = 1024


@dataclass
class FlatConfig:
    tile_size: int = 1024
    overlap: float = 0.25
    roi_top: float = 0.35


@dataclass
class ProjectionConfig:
    mode: str = "auto"  # auto | equirect | flat
    # Binary image (any size, resized to the panorama) where white = invalid
    # pixels: the mapping vehicle, black no-data bands. Detections whose
    # footprint overlaps it by more than mask_max_overlap are dropped.
    mask: Optional[str] = None
    mask_max_overlap: float = 0.3
    # Per-image road mask folder (e.g. Grounded-SAM output): <stem>_road.png with
    # 255 = road, 0 = not road, 128 = not seen. A detection is kept only if at
    # least road_min_fraction of its box lies on road (unseen counts as not road
    # unless road_unseen_is_road). Missing mask file -> detection kept, warning.
    road_mask_dir: Optional[str] = None
    road_mask_pattern: str = "{stem}_road.png"
    road_min_fraction: float = 0.5
    road_unseen_is_road: bool = False
    views: ViewsConfig = field(default_factory=ViewsConfig)
    flat: FlatConfig = field(default_factory=FlatConfig)


@dataclass
class DetectorConfig:
    weights: str = "models/detector.pt"
    imgsz: int = 1024
    conf: float = 0.15
    iou: float = 0.5
    device: str = "auto"
    half: bool = False
    augment: bool = False  # test-time augmentation
    batch: int = 8
    border_margin_px: int = 6  # boxes closer than this to a tile edge are down-weighted
    border_penalty: float = 0.85


@dataclass
class VerifierConfig:
    enabled: bool = True
    # hgb = hand-crafted features (model), dino = DINOv2 features (model), vlm = vision-language model (vlm_model),
    # hgb+dino = mean of the probabilities of both (model + dino_model)
    kind: str = "hgb"
    model: str = "models/verifier.joblib"
    dino_model: str = "models/rdd2022_dino_verifier.joblib"  # used by kind hgb+dino
    dino_share: float = 0.5  # hgb+dino: p = (1 - dino_share) * p_hgb + dino_share * p_dino
    vlm_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"  # Hugging Face id or local folder
    vlm_batch: int = 8
    vlm_context: float = 0.3  # crop padding for the VLM (more road around the box than the HGB crop)
    weight: float = 0.35  # fused = (1 - weight) * detector + weight * verifier
    reject_background_prob: float = 0.85
    crop_size: int = 96
    context: float = 0.15  # crop padding as a fraction of the box size


@dataclass
class FusionConfig:
    method: str = "wbf"  # wbf | nms
    iou_thr: float = 0.45
    min_score: float = 0.30
    per_class_min_score: Dict[str, float] = field(default_factory=dict)
    min_views_for_full_score: int = 1  # objects seen in fewer views get penalised if > 1


@dataclass
class GeometryConfig:
    camera_height_m: float = 2.5
    max_distance_m: float = 30.0  # ground-plane metrics beyond this are unreliable
    pixels_per_meter: Optional[float] = None  # for flat, orthographic pavement images
    crs: Optional[str] = None  # projected CRS of x/y poses, e.g. "EPSG:25832" (written to GeoJSON)


@dataclass
class SeverityConfig:
    crack_width_mm: List[float] = field(default_factory=lambda: [3.0, 10.0])  # low < a <= medium < b <= high
    crack_length_m: List[float] = field(default_factory=lambda: [1.0, 5.0])
    pothole_area_m2: List[float] = field(default_factory=lambda: [0.1, 0.5])
    manhole_surround_damage: List[float] = field(default_factory=lambda: [0.03, 0.08])  # crack-pixel fraction around cover


@dataclass
class OutputConfig:
    save_visualization: bool = True
    save_tiles: bool = False
    save_masks: bool = False
    jpeg_quality: int = 92


@dataclass
class Config:
    classes: List[ClassSpec] = field(
        default_factory=lambda: [ClassSpec("crack", "crack"), ClassSpec("pothole", "pothole"), ClassSpec("manhole", "manhole")]
    )
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @property
    def class_names(self) -> List[str]:
        return [c.name for c in self.classes]

    def class_type(self, cls_id: int) -> str:
        return self.classes[cls_id].type

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build(cls, data: Any):
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise KeyError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    for key, value in data.items():
        f = names[key]
        default = f.default_factory() if f.default_factory is not MISSING else f.default  # type: ignore[misc]
        if key == "classes":
            kwargs[key] = [ClassSpec(**c) for c in value]
        elif is_dataclass(default):
            kwargs[key] = _build(type(default), value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: Optional[str | Path] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """Load a YAML config; missing keys fall back to defaults.

    ``overrides`` uses dotted keys, e.g. ``{"detector.conf": 0.25}``.
    """
    data: Dict[str, Any] = {}
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    for dotted, value in (overrides or {}).items():
        node = data
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return _build(Config, data)
