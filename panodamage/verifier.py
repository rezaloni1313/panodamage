"""Classical machine-learning verifier (gradient-boosted trees on hand-crafted features).

Label space: 0 = background, k + 1 = detector class k.

At inference every DL detection is scored by the verifier and the two scores
are fused::

    fused = (1 - w) * p_detector + w * p_verifier(class)

and detections the verifier is confident are background are dropped.  The
verifier is trained on ground-truth crops, random background crops and – most
importantly – *hard negatives*: the detector's own false positives (see
``scripts/train_verifier.py``).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .features import FEATURE_VERSION, extract_features

log = logging.getLogger(__name__)


def make_classifier(kind: str = "hgb", random_state: int = 0):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "hgb":
        clf = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=600,
            max_leaf_nodes=31,
            l2_regularization=1e-3,
            early_stopping=True,
            validation_fraction=0.12,
            n_iter_no_change=30,
            class_weight="balanced",
            random_state=random_state,
        )
    elif kind == "rf":
        clf = RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=random_state
        )
    elif kind == "et":
        clf = ExtraTreesClassifier(
            n_estimators=600, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=random_state
        )
    else:
        raise ValueError(f"unknown classifier kind '{kind}'")
    return make_pipeline(StandardScaler(), clf)


class Verifier:
    def __init__(self, model, class_names: Sequence[str], crop_size: int = 96, context: float = 0.15):
        self.model = model
        self.class_names = list(class_names)
        self.crop_size = crop_size
        self.context = context

    # -- persistence --------------------------------------------------------
    def save(self, path: str | Path, extra: Optional[Dict] = None) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "class_names": self.class_names,
                "crop_size": self.crop_size,
                "context": self.context,
                "feature_version": FEATURE_VERSION,
                **(extra or {}),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, expected_classes: Optional[Sequence[str]] = None) -> "Verifier":
        import joblib

        blob = joblib.load(path)
        if blob.get("feature_version") != FEATURE_VERSION:
            raise RuntimeError(
                f"Verifier {path} was trained with feature version {blob.get('feature_version')}, "
                f"code expects {FEATURE_VERSION}. Re-run scripts/train_verifier.py."
            )
        if expected_classes is not None and list(expected_classes) != blob["class_names"]:
            raise RuntimeError(f"Verifier classes {blob['class_names']} != config classes {list(expected_classes)}")
        return cls(blob["model"], blob["class_names"], blob["crop_size"], blob["context"])

    # -- inference ----------------------------------------------------------
    def features(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        if len(boxes) == 0:
            return np.zeros((0, 0))
        return np.stack([extract_features(image, b, self.crop_size, self.context) for b in boxes])

    def predict_proba(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        """(N, 1 + n_classes) probabilities, column 0 = background."""
        if len(boxes) == 0:
            return np.zeros((0, len(self.class_names) + 1))
        proba = self.model.predict_proba(self.features(image, boxes))
        # The classifier only knows labels seen in training; expand to the full label space.
        full = np.zeros((len(boxes), len(self.class_names) + 1))
        labels: List[int] = list(self.model.classes_)
        full[:, labels] = proba
        return full


class AverageVerifier:
    """Weighted mean of the (N, 1 + n_classes) probabilities of several verifiers (e.g. HGB + DINOv2):
    two verifiers built on different features make different mistakes, the mean keeps what both agree on."""

    def __init__(self, members: Sequence, weights: Optional[Sequence[float]] = None):
        if not members:
            raise ValueError("AverageVerifier needs at least one verifier")
        w = np.ones(len(members)) if weights is None else np.asarray(weights, float)
        if len(w) != len(members) or (w < 0).any() or w.sum() <= 0:
            raise ValueError(f"bad weights {weights} for {len(members)} verifiers")
        self.members, self.weights = list(members), w / w.sum()

    def predict_proba(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        return sum(wi * m.predict_proba(image, boxes) for wi, m in zip(self.weights, self.members))
