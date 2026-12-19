"""Tests for frame-level failure labels."""

from __future__ import annotations

import numpy as np

from fieldvision.failures import frame_failures, iou_matrix, matched_gt, wilson


def _npz(gt, det, n=1):
    """gt: list of (img, cls, box); det: list of (img, cls, conf, box)."""
    return {
        "names": np.array([f"{i}.jpg" for i in range(n)]),
        "gt_img": np.array([g[0] for g in gt], dtype=np.int32),
        "gt_cls": np.array([g[1] for g in gt], dtype=np.int16),
        "gt_box": np.array([g[2] for g in gt], dtype=np.float32).reshape(-1, 4),
        "det_img": np.array([d[0] for d in det], dtype=np.int32),
        "det_cls": np.array([d[1] for d in det], dtype=np.int16),
        "det_conf": np.array([d[2] for d in det], dtype=np.float32),
        "det_box": np.array([d[3] for d in det], dtype=np.float32).reshape(-1, 4),
    }


BIG = (0, 0, 100, 100)        # area 10,000
SMALL = (200, 200, 210, 210)  # area 100


def test_iou_identical_and_disjoint() -> None:
    m = iou_matrix(np.array([BIG], dtype=np.float32), np.array([BIG, SMALL], dtype=np.float32))
    assert np.allclose(m, [[1.0, 0.0]])


def test_one_detection_matches_one_box_only() -> None:
    gt = np.array([BIG, (1, 1, 101, 101)], dtype=np.float32)
    found = matched_gt(gt, np.array([0, 0]), np.array([BIG], dtype=np.float32),
                       np.array([0]), np.array([0.9]))
    assert found.sum() == 1


def test_detected_person_is_not_a_failure() -> None:
    npz = _npz([(0, 0, BIG)], [(0, 0, 0.9, BIG)])
    assert not frame_failures(npz, conf=0.5, min_area=0)[0]


def test_low_confidence_detection_does_not_count() -> None:
    npz = _npz([(0, 0, BIG)], [(0, 0, 0.3, BIG)])
    assert frame_failures(npz, conf=0.5, min_area=0)[0]


def test_missed_box_below_area_threshold_is_ignored() -> None:
    npz = _npz([(0, 0, BIG), (0, 1, SMALL)], [(0, 0, 0.9, BIG)])
    assert frame_failures(npz, conf=0.5, min_area=0)[0]
    assert not frame_failures(npz, conf=0.5, min_area=1000)[0]


def test_rider_detection_finds_pedestrian_unless_class_aware() -> None:
    npz = _npz([(0, 0, BIG)], [(0, 1, 0.9, BIG)])
    assert not frame_failures(npz, conf=0.5, min_area=0)[0]
    assert frame_failures(npz, conf=0.5, min_area=0, class_aware=True)[0]


def test_non_person_classes_ignored_and_frames_kept_apart() -> None:
    npz = _npz([(0, 2, BIG), (1, 0, BIG)], [(0, 0, 0.9, BIG)], n=2)
    assert list(frame_failures(npz, conf=0.5, min_area=0)) == [False, True]


def test_wilson_interval_contains_estimate() -> None:
    lo, hi = wilson(30, 100)
    assert lo < 0.3 < hi and 0.2 < lo and hi < 0.4
