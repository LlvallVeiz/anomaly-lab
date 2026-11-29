"""Classical statistical anomaly detectors, all pure numpy.

Detectors
---------
z-score
    ``z = |y - mean(y)| / std(y)``; flag points with ``z > threshold``.
    Simple and global: it assumes the whole series is roughly stationary.

IQR fence (Tukey)
    With ``Q1`` / ``Q3`` the 25th / 75th percentiles and ``IQR = Q3 - Q1``,
    flag points outside ``[Q1 - k*IQR, Q3 + k*IQR]`` (``k = 1.5`` by
    default). Robust to the anomalies themselves because quartiles are
    barely moved by a few outliers.

Rolling z-score
    Same idea as the global z-score, but the mean/std are computed from
    a trailing window of the previous ``window`` points, so the detector
    adapts to drift and seasonality instead of comparing against one
    global mean.
"""

from __future__ import annotations

import numpy as np


def zscore_detector(
    y: np.ndarray, threshold: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Global z-score detector.

    Returns
    -------
    (mask, scores):
        ``mask`` is a boolean array (True = flagged as anomalous),
        ``scores`` the absolute z-score of every point.
    """
    y = np.asarray(y, dtype=float)
    mean = float(y.mean())
    std = float(y.std())
    if std == 0.0:
        # A perfectly flat series has no outliers by this definition.
        return np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=float)
    scores = np.abs(y - mean) / std
    return scores > threshold, scores


def iqr_detector(
    y: np.ndarray, k: float = 1.5
) -> tuple[np.ndarray, tuple[float, float]]:
    """Tukey IQR-fence detector.

    Returns
    -------
    (mask, (lower, upper)):
        ``mask`` is a boolean array (True = flagged), ``(lower, upper)``
        the fence bounds ``Q1 - k*IQR`` and ``Q3 + k*IQR``.
    """
    y = np.asarray(y, dtype=float)
    q1, q3 = np.percentile(y, [25, 75])
    iqr = float(q3 - q1)
    lower = float(q1 - k * iqr)
    upper = float(q3 + k * iqr)
    mask = (y < lower) | (y > upper)
    return mask, (lower, upper)


def rolling_zscore(
    y: np.ndarray,
    window: int = 24,
    threshold: float = 3.0,
    min_periods: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rolling (trailing-window) z-score detector.

    For each point ``i`` the score is ``|y[i] - mean| / std`` where the
    mean/std are taken over the ``window`` points *before* ``i`` (the
    point itself is excluded, so a spike cannot hide inside its own
    baseline). Points with fewer than ``min_periods`` predecessors get
    a score of 0 (not flagged). ``min_periods`` defaults to
    ``window // 2``.

    Returns
    -------
    (mask, scores):
        Boolean flag mask and the rolling z-score of every point.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if window < 2:
        raise ValueError("window must be >= 2")
    if min_periods is None:
        min_periods = max(1, window // 2)

    scores = np.zeros(n, dtype=float)
    for i in range(n):
        lo = max(0, i - window)
        hist = y[lo:i]  # trailing window, current point excluded
        if len(hist) < min_periods:
            continue
        std = float(hist.std())
        if std == 0.0:
            # Perfectly constant baseline: any deviation from it is an
            # infinitely significant outlier.
            scores[i] = np.inf if float(y[i]) != float(hist.mean()) else 0.0
            continue
        scores[i] = abs(float(y[i]) - float(hist.mean())) / std
    return scores > threshold, scores
