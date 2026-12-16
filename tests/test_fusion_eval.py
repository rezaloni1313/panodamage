import numpy as np

from panodamage.evaluation import Evaluator
from panodamage.fusion import Candidate, fuse, wrap_iou


def test_wrap_iou_across_seam():
    a = np.array([3990.0, 100, 4030, 140])  # straddles the seam (unwrapped)
    b = np.array([0.0, 100, 30, 140])  # same object, normalised side
    assert wrap_iou(a, b, 4000) > 0.7
    assert wrap_iou(a, b, None) == 0.0


def test_wbf_merges_duplicates_and_keeps_classes_apart():
    c = [
        Candidate(1, 0.9, np.array([100.0, 100, 200, 200]), "v1"),
        Candidate(1, 0.6, np.array([110.0, 105, 210, 205]), "v2"),
        Candidate(2, 0.8, np.array([100.0, 100, 200, 200]), "v1"),
        Candidate(1, 0.7, np.array([600.0, 100, 700, 200]), "v1"),
    ]
    clusters = fuse(c, "wbf", 0.45)
    assert len(clusters) == 3
    merged = [cl for cl in clusters if len(cl.members) == 2][0]
    assert 100 < merged.box[0] < 110


def test_crack_fragments_merge_by_iomin():
    c = [
        Candidate(0, 0.8, np.array([100.0, 100, 600, 130]), "v1"),
        Candidate(0, 0.7, np.array([300.0, 105, 450, 125]), "v2"),
    ]
    assert len(fuse(c, "wbf", 0.45)) == 2
    merged = fuse(c, "wbf", 0.45, iomin_thr_by_class={0: 0.6})
    assert len(merged) == 1 and merged[0].box[2] == 600


def test_fusion_across_seam_normalises_box():
    c = [
        Candidate(1, 0.9, np.array([3980.0, 100, 4040, 160]), "a"),
        Candidate(1, 0.8, np.array([-18.0, 100, 41, 160]), "b"),
    ]
    clusters = fuse(c, "wbf", 0.45, wrap_width=4000)
    assert len(clusters) == 1
    assert 0 <= clusters[0].box[0] < 4000


def test_evaluator_perfect_and_miss():
    ev = Evaluator(["crack", "pothole"], iou_thrs=[0.5])
    gt = [[10, 10, 50, 50], [100, 100, 150, 150]]
    ev.add([[10, 10, 50, 50], [300, 300, 320, 320]], [0.9, 0.4], [1, 1], gt, [1, 0])
    r = ev.compute()
    assert r["per_class"]["pothole"]["AP@0.50"] == 1.0
    assert r["per_class"]["pothole"]["FP"] == 1
    assert r["per_class"]["crack"]["AP@0.50"] == 0.0
