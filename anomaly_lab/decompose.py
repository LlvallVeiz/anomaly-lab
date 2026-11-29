"""STL-style seasonal decomposition via moving averages.

Method (classical decomposition, the textbook precursor of STL)
----------------------------------------------------------------
Given a series ``y`` with seasonal period ``p``:

1. **Trend** -- a centred moving average with window ``p`` (adjusted to
   the nearest odd number so the window is symmetric around each point).
   Averaging over exactly one period cancels the seasonal component,
   leaving the trend. At the edges the window is truncated to the
   available points, so the trend is least reliable in the first/last
   ``p // 2`` samples.
2. **Seasonal** -- for each phase ``0..p-1``, average ``y - trend`` over
   all points with that phase, then centre the pattern so it sums to
   zero (a seasonal component must average to zero over one period).
   The full seasonal component is this pattern tiled across the series.
3. **Residual** -- ``y - trend - seasonal``; this is where anomalies
   live once trend and seasonality are removed.

A pure linear series is recovered exactly in the interior (a symmetric
moving average of a line is the line itself), and a pure sine of period
``p`` averages to zero over a full period, so its trend is ~0 and its
seasonal component is the sine itself.
"""

from __future__ import annotations

import numpy as np


def _centered_moving_average(y: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average; window forced odd for symmetry."""
    if window % 2 == 0:
        window += 1
    half = window // 2
    n = len(y)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    trend = np.empty(n, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        trend[i] = (csum[hi] - csum[lo]) / (hi - lo)
    return trend


def decompose(y: np.ndarray, seasonal_period: int) -> dict[str, np.ndarray]:
    """Decompose ``y`` into trend / seasonal / residual.

    Parameters
    ----------
    y:
        Input series.
    seasonal_period:
        Length of one seasonal cycle, in samples.

    Returns
    -------
    dict with keys ``"trend"``, ``"seasonal"`` and ``"residual"``,
    each an array the same length as ``y`` with
    ``y == trend + seasonal + residual`` (up to float rounding).
    """
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        raise ValueError("need at least 2 points to decompose")
    if seasonal_period < 2:
        raise ValueError("seasonal_period must be >= 2")

    trend = _centered_moving_average(y, seasonal_period)
    detrended = y - trend

    # Seasonal pattern: mean detrended value per phase, centred to sum 0.
    # The moving average uses truncated windows at the edges, so the
    # trend (and hence the detrended values) are unreliable in the
    # first/last half-window; exclude those points from the averages
    # (falling back to all points of a phase if none remain).
    window = seasonal_period if seasonal_period % 2 == 1 else seasonal_period + 1
    half = window // 2
    interior = np.zeros(len(y), dtype=bool)
    interior[half : len(y) - half if half > 0 else len(y)] = True
    pattern = np.zeros(seasonal_period, dtype=float)
    for phase in range(seasonal_period):
        idx = np.arange(phase, len(y), seasonal_period)
        good = idx[interior[idx]] if interior[idx].any() else idx
        pattern[phase] = detrended[good].mean() if len(good) else 0.0
    pattern -= pattern.mean()
    seasonal = np.tile(pattern, len(y) // seasonal_period + 1)[: len(y)]

    residual = y - trend - seasonal
    return {"trend": trend, "seasonal": seasonal, "residual": residual}
