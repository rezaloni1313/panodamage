"""VLM verifier helpers (no model download needed)."""
import numpy as np
import pytest

from panodamage.vlm_verifier import class_columns, crop_box, letters_to_proba

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole", "manhole"]
TYPES = ["crack", "crack", "crack", "pothole", "manhole"]


def test_columns_and_proba_layout():
    cols = class_columns(NAMES, TYPES)
    assert cols == [0, 0, 0, 1, 2]
    p = letters_to_proba(np.array([[0.6, 0.1, 0.1, 0.2]]), cols)
    assert p.shape == (1, 6)
    assert p[0, 0] == pytest.approx(0.2)            # background = "no damage"
    assert list(p[0, 1:4]) == pytest.approx([0.6] * 3)   # every crack type gets the crack answer
    assert p[0, 4] == pytest.approx(0.1) and p[0, 5] == pytest.approx(0.1)


def test_unknown_type_rejected():
    with pytest.raises(ValueError):
        class_columns(["patch"], ["patch"])


def test_crop_box_context_and_size():
    img = np.zeros((500, 800, 3), np.uint8)
    img[200:300, 300:500] = 255                     # the box
    c = crop_box(img, (300, 200, 500, 300), context=0.3, out_side=448)
    assert max(c.shape[:2]) == 448 and c.shape[2] == 3
    assert c[c.shape[0] // 2, c.shape[1] // 2].tolist() == [255, 255, 255]   # box in the centre
    assert c[0, 0].tolist() == [0, 0, 0]            # road around it is included
    tiny = crop_box(img, (10, 10, 12, 12), out_side=448)   # tiny box near the edge: padded, clipped, no crash
    assert max(tiny.shape[:2]) == 448
