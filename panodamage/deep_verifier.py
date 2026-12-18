"""Deep-feature verifier: DINOv2 embeddings + a classical ML classifier.

Same job, samples and output as the HGB verifier (``verifier.py``): every YOLO box is cropped with
some context and classified as background or one of the detector classes. Only the features change:
instead of hand-crafted texture features (HOG, LBP, Gabor, ...) the crop is embedded by a frozen
self-supervised vision transformer (DINOv2, Meta), and a small classifier (logistic regression or
gradient boosting) is trained on those embeddings with the RDD2022 tiles and the detector's own false
detections. The backbone is never fine-tuned and no survey or expert data is used.

Feature vector = [CLS token, mean patch token, 4 box-geometry features] (2 x 768 + 4 for dinov2-base).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .features import crop_with_context

log = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
DEEP_FEATURE_VERSION = "dinov2-cls-mean-geom-1"


def box_geometry(box: Sequence[float], w: int, h: int) -> np.ndarray:
    """Shape and position of a box in its tile (the same 4 values the HGB verifier uses)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return np.array([np.log(bw / bh), np.log(bw * bh / (w * h)), ((y1 + y2) / 2) / h, ((x1 + x2) / 2) / w])


def to_tensor_batch(crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
    """BGR uint8 crops (N of SxSx3) -> normalised float32 NCHW array."""
    x = np.stack(crops_bgr)[..., ::-1].astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


class DinoFeaturizer:
    def __init__(self, backbone: str = "facebook/dinov2-base", device: str = "cuda", crop_size: int = 224,
                 context: float = 0.15, batch: int = 64):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.backbone, self.crop_size, self.context, self.batch = backbone, crop_size, context, batch
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModel.from_pretrained(backbone, dtype=self.dtype).to(self.device).eval()

    def embed_crops(self, crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(crops_bgr), self.batch):
            x = self.torch.from_numpy(to_tensor_batch(crops_bgr[i:i + self.batch])).to(self.device, self.dtype)
            with self.torch.inference_mode():
                tok = self.model(pixel_values=x).last_hidden_state.float()
            out.append(self.torch.cat([tok[:, 0], tok[:, 1:].mean(1)], 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

    def __call__(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        """(N, D) features of ``boxes`` in a BGR tile."""
        if len(boxes) == 0:
            return np.zeros((0, 0))
        h, w = image.shape[:2]
        crops = [crop_with_context(image, b, self.context, self.crop_size) for b in boxes]
        geom = np.stack([box_geometry(b, w, h) for b in boxes])
        return np.concatenate([self.embed_crops(crops), geom], 1)


def make_deep_classifier(kind: str = "logreg", seed: int = 0):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced", random_state=seed)
    elif kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, class_weight="balanced",
                                             early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"unknown classifier {kind}")
    return make_pipeline(StandardScaler(), clf)


class DeepVerifier:
    def __init__(self, model, class_names: Sequence[str], backbone: str, crop_size: int, context: float,
                 device: str = "cuda"):
        self.model, self.class_names = model, list(class_names)
        self.featurizer = DinoFeaturizer(backbone, device, crop_size, context)

    def save(self, path, extra: Optional[Dict] = None) -> None:  # pragma: no cover - thin joblib wrapper
        import joblib

        f = self.featurizer
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "class_names": self.class_names, "backbone": f.backbone,
                     "crop_size": f.crop_size, "context": f.context, "feature_version": DEEP_FEATURE_VERSION,
                     **(extra or {})}, path)

    @classmethod
    def load(cls, path, expected_classes: Optional[Sequence[str]] = None, device: str = "cuda") -> "DeepVerifier":
        import joblib

        blob = joblib.load(path)
        if blob.get("feature_version") != DEEP_FEATURE_VERSION:
            raise RuntimeError(f"{path} has feature version {blob.get('feature_version')}, code expects {DEEP_FEATURE_VERSION}")
        if expected_classes is not None and list(expected_classes) != blob["class_names"]:
            raise RuntimeError(f"Verifier classes {blob['class_names']} != config classes {list(expected_classes)}")
        return cls(blob["model"], blob["class_names"], blob["backbone"], blob["crop_size"], blob["context"], device)

    def predict_proba(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        """(N, 1 + n_classes) probabilities, column 0 = background, like ``Verifier.predict_proba``."""
        if len(boxes) == 0:
            return np.zeros((0, len(self.class_names) + 1))
        proba = self.model.predict_proba(self.featurizer(image, boxes))
        full = np.zeros((len(boxes), len(self.class_names) + 1))
        full[:, list(self.model.classes_)] = proba
        return full


def train_deep_verifier(cfg, dataset_dir, out_path, backbone: str = "facebook/dinov2-base",
                        kinds: Sequence[str] = ("logreg", "hgb"), crop_size: int = 224,
                        negatives_per_tile: int = 2, max_tiles: Optional[int] = None, seed: int = 0,
                        device: str = "cuda") -> Dict:
    """Embed the verifier samples once, fit each classifier in ``kinds``, keep the best on the RDD2022
    validation split (macro F1) and save it to ``out_path``."""
    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    from .training import build_verifier_samples

    dataset_dir = Path(dataset_dir)
    vc = cfg.verifier
    detector = None
    if Path(cfg.detector.weights).exists():
        from .detector import YoloDetector

        detector = YoloDetector(cfg.detector, len(cfg.classes))
    feat = DinoFeaturizer(backbone, device, crop_size, vc.context)
    Xtr, ytr, ktr = build_verifier_samples(dataset_dir, "train", crop_size, vc.context, detector,
                                           negatives_per_tile, 1, max_tiles, seed, featurize=feat)
    Xva, yva, _ = build_verifier_samples(dataset_dir, "val", crop_size, vc.context, detector,
                                         negatives_per_tile, 0, max_tiles, seed + 1, featurize=feat)
    names = ["background"] + cfg.class_names
    labels = list(range(len(names)))
    report: Dict = {"backbone": backbone, "train_samples": {k: int(ktr.count(k)) for k in set(ktr)},
                    "val_samples": int(len(yva)), "candidates": {}}
    best = None
    for kind in kinds:
        model = make_deep_classifier(kind, seed).fit(Xtr, ytr)
        pred = model.predict(Xva)
        f1 = float(f1_score(yva, pred, labels=labels, average="macro", zero_division=0))
        report["candidates"][kind] = {
            "macro_f1": f1,
            "val": classification_report(yva, pred, labels=labels, target_names=names, output_dict=True, zero_division=0),
            "val_confusion_matrix": confusion_matrix(yva, pred, labels=labels).tolist(),
        }
        log.info("%s: val macro F1 %.3f", kind, f1)
        if best is None or f1 > best[0]:
            best = (f1, kind, model)
    report["classifier"] = best[1]
    ver = DeepVerifier.__new__(DeepVerifier)
    ver.model, ver.class_names, ver.featurizer = best[2], list(cfg.class_names), feat
    ver.save(out_path, extra={"report": report})
    import json

    Path(out_path).with_suffix(".report.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report
