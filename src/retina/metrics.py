"""Ordinal grading helpers: score-to-grade thresholds and quadratic weighted kappa."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score

DEFAULT_THRESHOLDS = [0.5, 1.5, 2.5, 3.5]


def to_grades(scores: np.ndarray, thresholds=DEFAULT_THRESHOLDS) -> np.ndarray:
    return np.digitize(scores, np.sort(np.asarray(thresholds)))


def qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def optimize_thresholds(scores: np.ndarray, y_true: np.ndarray, rounds: int = 3) -> list[float]:
    """Coordinate search for the 4 cut-points that maximize QWK on the given (validation) data."""
    thr = list(DEFAULT_THRESHOLDS)
    best = qwk(y_true, to_grades(scores, thr))
    for _ in range(rounds):
        for k in range(len(thr)):
            lo = thr[k - 1] + 0.05 if k > 0 else -0.5
            hi = thr[k + 1] - 0.05 if k < len(thr) - 1 else 4.5
            for cand in np.linspace(lo, hi, 41):
                trial = thr.copy()
                trial[k] = float(cand)
                score = qwk(y_true, to_grades(scores, trial))
                if score > best:
                    best, thr = score, trial
    return thr
