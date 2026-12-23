"""Tests for baseline scores, monitor features and metrics."""

from __future__ import annotations

import numpy as np

from fieldvision.metrics import (alarm_threshold, apply_threshold, auroc, aurc,
                                 bootstrap_indices, recall_at_fpr)
from fieldvision.scores import (FEATURE_NAMES, detector_features, ensemble_disagreement,
                                knn_novelty, pair_f1, trivial_baselines)


def _npz(dets, n):
    """dets: list of (img, cls, conf, box)."""
    return {"names": np.array([f"{i}.jpg" for i in range(n)]),
            "det_img": np.array([d[0] for d in dets], dtype=np.int32),
            "det_cls": np.array([d[1] for d in dets], dtype=np.int16),
            "det_conf": np.array([d[2] for d in dets], dtype=np.float32),
            "det_box": np.array([d[3] for d in dets], dtype=np.float32).reshape(-1, 4)}


A = (0, 0, 40, 100)
B = (200, 0, 240, 100)


def test_feature_vector_has_39_named_entries() -> None:
    z = _npz([(0, 0, 0.9, A), (0, 2, 0.5, B), (1, 1, 0.1, A)], 2)
    f = detector_features(z, np.array([[50.0, 10.0], [20.0, 5.0]]))
    assert f.shape == (2, 39) == (2, len(FEATURE_NAMES))
    col = {n: i for i, n in enumerate(FEATURE_NAMES)}
    assert f[0, col["n_person"]] == 1 and f[0, col["n_class_2"]] == 1
    assert f[1, col["n_person"]] == 0 and f[1, col["n_person_near_miss"]] == 1
    assert f[0, col["person_area_max"]] == 4000


def test_trivial_baselines_point_towards_failure() -> None:
    z = _npz([(0, 0, 0.9, A)], 2)
    b = trivial_baselines(detector_features(z, np.array([[50.0, 1.0], [20.0, 1.0]])))
    assert b["max_confidence"][1] > b["max_confidence"][0]   # no detections looks riskier
    assert b["person_count"][1] > b["person_count"][0]
    assert b["brightness"][1] > b["brightness"][0]           # darker looks riskier


def test_pair_f1_and_disagreement() -> None:
    one = (np.array([A], np.float32), np.array([0.9], np.float32))
    none = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    assert pair_f1(one, one) == 1.0 and pair_f1(none, none) == 1.0 and pair_f1(one, none) == 0.0
    agree = _npz([(0, 0, 0.9, A)], 2)
    differ = _npz([(0, 0, 0.9, B)], 2)
    d = ensemble_disagreement([agree, agree, differ])
    assert d[1] == 0.0 and np.isclose(d[0], 1 - 1 / 3)


def test_knn_novelty_is_zero_inside_and_larger_far_away() -> None:
    ref = np.tile(np.array([[1.0, 0.0]]), (60, 1))
    d = knn_novelty(np.array([[2.0, 0.0], [0.0, 1.0]]), ref, k=50)
    assert np.isclose(d[0], 0.0, atol=1e-3) and np.isclose(d[1], np.sqrt(2), atol=1e-3)


def test_recall_at_fpr_never_exceeds_target_fpr_with_ties() -> None:
    fail = np.array([False] * 100 + [True] * 10)
    score = np.concatenate([np.zeros(90), np.ones(10), np.ones(10) * 2])
    t = alarm_threshold(score, fail)
    fpr, rec = apply_threshold(score, fail, t)
    assert fpr <= 0.05 and rec == 1.0 and recall_at_fpr(score, fail) == 1.0
    tied = np.zeros(110)  # a score that cannot separate anything
    assert recall_at_fpr(tied, fail) == 0.0


def test_auroc_and_aurc_known_values() -> None:
    fail = np.array([False, False, True, True])
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), fail) == 1.0
    assert auroc(np.zeros(4), fail) == 0.5
    assert aurc(np.array([0.1, 0.2, 0.8, 0.9]), fail) < aurc(np.array([0.9, 0.8, 0.2, 0.1]), fail)


def test_bootstrap_indices_are_reproducible() -> None:
    assert np.array_equal(bootstrap_indices(50, 5), bootstrap_indices(50, 5))
