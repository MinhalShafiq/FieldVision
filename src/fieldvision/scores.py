"""Per-frame baseline scores and monitor features (PREREGISTRATION.md, section 5).

Every score is oriented so that HIGHER means "more likely a failure". All inputs
are saved outputs: detections (fieldvision.detect), DINOv2 embeddings
(fieldvision.features) and image brightness (fieldvision.image_stats). Nothing
here runs a model.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from fieldvision.failures import PERSON, iou_matrix, matched_gt

DEPLOYED_CONF = 0.21
SMALL_AREA = 576.0
N_CLASSES = 6
HIST_EDGES = np.linspace(0.001, 1.0, 21)
KNN_K = 50

FEATURE_NAMES = (
    [f"person_conf_hist_{i:02d}" for i in range(20)]
    + ["n_person"] + [f"n_class_{c}" for c in range(N_CLASSES)]
    + ["person_area_min", "person_area_median", "person_area_max", "person_small_share"]
    + ["max_conf_any", "max_conf_person", "mean_conf_person", "n_boxes_all",
       "n_person_near_miss", "n_person_overlap_pairs"]
    + ["brightness_mean", "brightness_std"]
)


def _per_image(npz) -> list[np.ndarray]:
    """Indices of detections for each image, in names order."""
    n = len(npz["names"])
    order = np.argsort(npz["det_img"], kind="stable")
    starts = np.searchsorted(npz["det_img"][order], np.arange(n + 1))
    return [order[starts[i]:starts[i + 1]] for i in range(n)]


def detector_features(npz, brightness: np.ndarray) -> np.ndarray:
    """The 39 per-frame features of the gradient-boosted monitor (method 7)."""
    conf, cls, box = npz["det_conf"], npz["det_cls"], npz["det_box"]
    rows = []
    for i, idx in enumerate(_per_image(npz)):
        c, k, b = conf[idx], cls[idx], box[idx]
        person = np.isin(k, PERSON)
        kept = c >= DEPLOYED_CONF
        pk = person & kept
        area = (b[pk, 2] - b[pk, 0]) * (b[pk, 3] - b[pk, 1])
        hist, _ = np.histogram(c[person], bins=HIST_EDGES)
        overlaps = iou_matrix(b[pk], b[pk])
        pairs = int(np.sum(np.triu(overlaps >= 0.5, k=1)))
        rows.append(np.concatenate([
            hist,
            [pk.sum()], [np.sum(kept & (k == j)) for j in range(N_CLASSES)],
            [area.min(), np.median(area), area.max(), np.mean(area < SMALL_AREA)] if len(area) else [0, 0, 0, 0],
            [c.max() if len(c) else 0.0, c[person].max() if person.any() else 0.0,
             c[pk].mean() if pk.any() else 0.0, len(c),
             np.sum(person & (c >= 0.05) & (c < DEPLOYED_CONF)), pairs],
            brightness[i],
        ]).astype(np.float32))
    feats = np.stack(rows)
    assert feats.shape[1] == len(FEATURE_NAMES)
    return feats


def trivial_baselines(feats: np.ndarray) -> dict[str, np.ndarray]:
    """Methods 1-4, read off the feature matrix (higher = more likely failure)."""
    col = {n: i for i, n in enumerate(FEATURE_NAMES)}
    return {
        "max_confidence": -feats[:, col["max_conf_any"]],
        "mean_person_confidence": -feats[:, col["mean_conf_person"]],
        "person_count": -feats[:, col["n_person"]],
        "brightness": -feats[:, col["brightness_mean"]],
    }


def _person_boxes(npz) -> list[tuple[np.ndarray, np.ndarray]]:
    keep = np.isin(npz["det_cls"], PERSON) & (npz["det_conf"] >= DEPLOYED_CONF)
    out = []
    for idx in _per_image(npz):
        idx = idx[keep[idx]]
        out.append((npz["det_box"][idx], npz["det_conf"][idx]))
    return out


def pair_f1(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    """Person-box F1 between two detectors' outputs on one frame (IoU 0.5, one-to-one)."""
    (box_a, _), (box_b, conf_b) = a, b
    if len(box_a) + len(box_b) == 0:
        return 1.0
    tp = int(matched_gt(box_a, np.zeros(len(box_a), np.int16), box_b,
                        np.zeros(len(box_b), np.int16), conf_b).sum())
    return 2 * tp / (len(box_a) + len(box_b))


def ensemble_disagreement(seed_npzs: list) -> np.ndarray:
    """Method 5: 1 - mean pairwise person-box F1 over all seed pairs."""
    names = seed_npzs[0]["names"]
    if any(not np.array_equal(z["names"], names) for z in seed_npzs):
        raise ValueError("seed detections cover different images or orders")
    per_seed = [_person_boxes(z) for z in seed_npzs]
    pairs = list(combinations(range(len(seed_npzs)), 2))
    return np.array([1.0 - np.mean([pair_f1(per_seed[s][i], per_seed[t][i]) for s, t in pairs])
                     for i in range(len(names))])


def knn_novelty(query: np.ndarray, reference: np.ndarray, k: int = KNN_K,
                chunk: int = 2048) -> np.ndarray:
    """Method 6: Euclidean distance of L2-normalised features to the k-th nearest reference."""
    q = query.astype(np.float32)
    r = reference.astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    out = np.empty(len(q), dtype=np.float32)
    for lo in range(0, len(q), chunk):
        sims = q[lo:lo + chunk] @ r.T
        kth = -np.partition(-sims, k - 1, axis=1)[:, k - 1]
        out[lo:lo + chunk] = np.sqrt(np.clip(2.0 - 2.0 * kth, 0.0, None))
    return out
