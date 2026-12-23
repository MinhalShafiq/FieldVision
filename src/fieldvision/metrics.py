"""Monitor metrics and the image-level bootstrap (PREREGISTRATION.md, sections 6 and 8).

`score` is per frame, higher = more likely a failure; `fail` is the boolean
failure label per frame.

Recall at a fixed FPR: the alarm fires when score > t, where t is the smallest
observed score with (share of non-failure frames scoring above t) <= fpr.
Frames tied at t do not alarm, so the realised FPR never exceeds the target.
"""

from __future__ import annotations

import numpy as np

FPR = 0.05
N_BOOT = 10_000


def alarm_threshold(score: np.ndarray, fail: np.ndarray, fpr: float = FPR) -> float:
    neg = np.sort(score[~fail])
    if len(neg) == 0:
        return -np.inf
    # count of negatives strictly above each candidate value
    cand = np.unique(neg)
    above = len(neg) - np.searchsorted(neg, cand, side="right")
    ok = cand[above <= fpr * len(neg)]
    return float(ok.min())


def recall_at_fpr(score: np.ndarray, fail: np.ndarray, fpr: float = FPR) -> float:
    if not fail.any():
        return float("nan")
    return float(np.mean(score[fail] > alarm_threshold(score, fail, fpr)))


def apply_threshold(score: np.ndarray, fail: np.ndarray, t: float) -> tuple[float, float]:
    """Realised (FPR, recall) of a frozen threshold (threshold transfer)."""
    alarm = score > t
    return float(alarm[~fail].mean()), float(alarm[fail].mean())


def auroc(score: np.ndarray, fail: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    n_pos, n_neg = int(fail.sum()), int((~fail).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[fail].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def aurc(score: np.ndarray, fail: np.ndarray) -> float:
    """Area under the risk-coverage curve: frames accepted from lowest score up.

    Ties are broken by a stable sort; lower is better.
    """
    order = np.argsort(score, kind="mergesort")
    risk = np.cumsum(fail[order]) / np.arange(1, len(score) + 1)
    return float(risk.mean())


def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = 20230660) -> np.ndarray:
    """Image-level resamples, shared across methods so comparisons are paired."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n), dtype=np.int32)


def bootstrap(metric, score: np.ndarray, fail: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.array([metric(score[i], fail[i]) for i in idx])


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    s = samples[~np.isnan(samples)]
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))
