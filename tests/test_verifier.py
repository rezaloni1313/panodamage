import cv2
import numpy as np
import pytest

from panodamage.features import extract_features

sklearn = pytest.importorskip("sklearn")

from panodamage.verifier import Verifier, make_classifier  # noqa: E402


def _patch(kind, rng):
    img = np.clip(rng.normal(150, 12, (128, 128, 3)), 0, 255).astype(np.uint8)
    if kind == 1:  # crack: thin dark polyline
        pts = np.cumsum(rng.normal(0, 6, (8, 2)), 0) + [20, 64]
        pts[:, 0] = np.linspace(10, 118, 8)
        cv2.polylines(img, [pts.astype(np.int32)], False, (50, 50, 50), int(rng.integers(1, 3)))
    elif kind == 2:  # pothole: dark irregular blob
        cv2.ellipse(img, (64, 64), (int(rng.integers(25, 40)), int(rng.integers(15, 30))), float(rng.uniform(0, 180)), 0, 360, (60, 60, 60), -1)
    elif kind == 3:  # manhole: grey disc with rim
        cv2.circle(img, (64, 64), 40, (110, 110, 110), -1)
        cv2.circle(img, (64, 64), 40, (40, 40, 40), 3)
    return img


def test_features_are_finite_and_fixed_length():
    rng = np.random.default_rng(0)
    f = [extract_features(_patch(k, rng), [10, 10, 118, 118]) for k in range(4)]
    assert len({len(x) for x in f}) == 1
    assert all(np.isfinite(x).all() for x in f)


def test_verifier_learns_synthetic_classes(tmp_path):
    rng = np.random.default_rng(1)
    X, y = [], []
    for _ in range(40):
        for k in range(4):
            X.append(extract_features(_patch(k, rng), [10, 10, 118, 118]))
            y.append(k)
    model = make_classifier("rf")
    model.fit(np.array(X), np.array(y))
    v = Verifier(model, ["crack", "pothole", "manhole"])
    path = tmp_path / "v.joblib"
    v.save(path)
    v2 = Verifier.load(path, ["crack", "pothole", "manhole"])
    rng = np.random.default_rng(99)
    correct = 0
    for k in range(4):
        img = _patch(k, rng)
        p = v2.predict_proba(img, [[10, 10, 118, 118]])[0]
        correct += int(np.argmax(p) == k)
        assert p.shape == (4,) and np.isclose(p.sum(), 1)
    assert correct >= 3
