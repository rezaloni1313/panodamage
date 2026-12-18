"""DINOv2 verifier helpers and the pluggable featurizer of the verifier samples (no model download)."""
import numpy as np
import pytest

from panodamage.deep_verifier import IMAGENET_MEAN, IMAGENET_STD, box_geometry, make_deep_classifier, to_tensor_batch


def test_box_geometry():
    g = box_geometry((10, 20, 50, 40), 100, 80)
    assert g[0] == pytest.approx(np.log(40 / 20))          # aspect
    assert g[1] == pytest.approx(np.log(800 / 8000))       # relative area
    assert g[2] == pytest.approx(30 / 80) and g[3] == pytest.approx(30 / 100)


def test_tensor_batch_rgb_and_normalised():
    crop = np.zeros((4, 4, 3), np.uint8)
    crop[..., 2] = 255                                     # pure red in BGR
    x = to_tensor_batch([crop, crop])
    assert x.shape == (2, 3, 4, 4) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == pytest.approx((1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0])   # red -> channel 0
    assert x[0, 2, 0, 0] == pytest.approx((0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2])


@pytest.mark.parametrize("kind", ["logreg", "hgb"])
def test_classifier_on_separable_features(kind):
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (60, 8)), rng.normal(4, 1, (60, 8))]
    y = np.r_[np.zeros(60, int), np.ones(60, int)]
    m = make_deep_classifier(kind).fit(X, y)
    assert (m.predict(X) == y).mean() > 0.95


def test_build_samples_uses_custom_featurizer(tmp_path):
    import cv2

    from panodamage.training import build_verifier_samples

    for split in ("train",):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
        img = np.full((64, 64, 3), 128, np.uint8)
        cv2.imwrite(str(tmp_path / "images" / split / "a.jpg"), img)
        (tmp_path / "labels" / split / "a.txt").write_text("0 0.5 0.5 0.25 0.25\n")
    calls = []

    def feat(img, boxes):
        calls.append(len(boxes))
        return [np.array([b[0], b[1]], float) for b in boxes]

    X, y, kinds = build_verifier_samples(tmp_path, "train", 32, 0.15, None, 2, 1, featurize=feat)
    assert calls == [len(y)]                               # one batched call per tile
    assert X.shape == (len(y), 2)
    assert kinds.count("gt") == 2 and (y[np.array(kinds) == "gt"] == 1).all()


def test_average_verifier():
    from panodamage.verifier import AverageVerifier

    class Fixed:
        def __init__(self, p):
            self.p = np.asarray(p, float)

        def predict_proba(self, image, boxes):
            return np.tile(self.p, (len(boxes), 1))

    v = AverageVerifier([Fixed([0.8, 0.2, 0.0]), Fixed([0.2, 0.6, 0.2])], [0.5, 0.5])
    p = v.predict_proba(None, [(0, 0, 1, 1), (1, 1, 2, 2)])
    assert p.shape == (2, 3) and p[0].tolist() == pytest.approx([0.5, 0.4, 0.1])
    assert AverageVerifier([Fixed([1, 0]), Fixed([0, 1])], [3, 1]).predict_proba(None, [(0, 0, 1, 1)])[0].tolist() == pytest.approx([0.75, 0.25])
    with pytest.raises(ValueError):
        AverageVerifier([Fixed([1, 0])], [1, 1])
