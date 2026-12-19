"""Frame-level failure labels computed from saved detections (fieldvision.detect).

A frame is a failure if the deployed detector misses at least one ground-truth
person box (pedestrian or rider) whose area is at least `min_area` pixels, at
IoU >= `iou`, among detections with confidence >= `conf`.

Matching is greedy and one-to-one: detections are taken in order of confidence,
each claims the unmatched ground-truth box it overlaps most (if IoU >= `iou`).
With `class_aware=False` a pedestrian detection may match a rider box and vice
versa: both are "a person was found". All person ground truth takes part in the
matching; `min_area` only decides which *misses* count.
"""

from __future__ import annotations

import numpy as np

PERSON = (0, 1)  # pedestrian, rider in configs/classes.yaml order


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box of a (N, 4) and b (M, 4), both x1 y1 x2 y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def matched_gt(gt_box: np.ndarray, gt_cls: np.ndarray, det_box: np.ndarray,
               det_cls: np.ndarray, det_conf: np.ndarray, iou: float = 0.5,
               class_aware: bool = False) -> np.ndarray:
    """Boolean per ground-truth box: was it matched by some detection."""
    found = np.zeros(len(gt_box), dtype=bool)
    if len(gt_box) == 0 or len(det_box) == 0:
        return found
    overlaps = iou_matrix(det_box, gt_box)
    for d in np.argsort(-det_conf, kind="stable"):
        cand = overlaps[d].copy()
        cand[found] = -1.0
        if class_aware:
            cand[gt_cls != det_cls[d]] = -1.0
        g = int(np.argmax(cand))
        if cand[g] >= iou:
            found[g] = True
    return found


def frame_failures(npz, conf: float, min_area: float, iou: float = 0.5,
                   class_aware: bool = False) -> np.ndarray:
    """Boolean per image (in npz['names'] order): did the detector miss a person."""
    n = len(npz["names"])
    gp = np.isin(npz["gt_cls"], PERSON)
    dp = np.isin(npz["det_cls"], PERSON) & (npz["det_conf"] >= conf)
    g_img, g_cls, g_box = npz["gt_img"][gp], npz["gt_cls"][gp], npz["gt_box"][gp]
    d_img, d_cls, d_box, d_conf = (npz["det_img"][dp], npz["det_cls"][dp],
                                   npz["det_box"][dp], npz["det_conf"][dp])
    g_area = (g_box[:, 2] - g_box[:, 0]) * (g_box[:, 3] - g_box[:, 1])
    g_order, d_order = np.argsort(g_img, kind="stable"), np.argsort(d_img, kind="stable")
    g_starts = np.searchsorted(g_img[g_order], np.arange(n + 1))
    d_starts = np.searchsorted(d_img[d_order], np.arange(n + 1))
    fail = np.zeros(n, dtype=bool)
    for i in range(n):
        gi = g_order[g_starts[i]:g_starts[i + 1]]
        if len(gi) == 0:
            continue
        di = d_order[d_starts[i]:d_starts[i + 1]]
        found = matched_gt(g_box[gi], g_cls[gi], d_box[di], d_cls[di], d_conf[di],
                           iou, class_aware)
        fail[i] = bool(np.any(~found & (g_area[gi] >= min_area)))
    return fail


def person_f1_threshold(npz, iou: float = 0.5, min_area: float = 0.0,
                        grid: np.ndarray | None = None) -> tuple[float, dict]:
    """Confidence threshold maximising box-level F1 for persons (class-agnostic)."""
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2) if grid is None else grid
    gp = np.isin(npz["gt_cls"], PERSON)
    g_box_all = npz["gt_box"][gp]
    g_area = (g_box_all[:, 2] - g_box_all[:, 0]) * (g_box_all[:, 3] - g_box_all[:, 1])
    n_gt = int(np.sum(g_area >= min_area))
    curve = {}
    for t in grid:
        dp = np.isin(npz["det_cls"], PERSON) & (npz["det_conf"] >= t)
        tp = fp = 0
        for i in np.unique(np.concatenate([npz["gt_img"][gp], npz["det_img"][dp]])):
            gm, dm = gp & (npz["gt_img"] == i), dp & (npz["det_img"] == i)
            gb = npz["gt_box"][gm]
            found = matched_gt(gb, npz["gt_cls"][gm], npz["det_box"][dm], npz["det_cls"][dm],
                               npz["det_conf"][dm], iou)
            area = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
            tp += int(np.sum(found & (area >= min_area)))
            fp += int(dm.sum()) - int(found.sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / n_gt if n_gt else 0.0
        curve[float(t)] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    best = max(curve, key=lambda t: curve[t]["f1"])
    return best, curve


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))
