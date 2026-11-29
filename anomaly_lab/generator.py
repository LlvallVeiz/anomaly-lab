"""Synthetic time-series generation with injected anomalies.

Model
-----
A series is built as an additive model, the same structure that classical
seasonal decomposition assumes:

    y[t] = base + trend * t + seasonal_amp * sin(2*pi*t / seasonal_period)
           + noise[t],   noise[t] ~ N(0, noise_std^2)

All randomness comes from a seeded ``numpy.random.Generator``, so a given
seed always reproduces the exact same series.
"""

from __future__ import annotations

import numpy as np


def generate_series(
    n: int,
    trend: float = 0.0,
    seasonal_period: int = 24,
    seasonal_amp: float = 1.0,
    noise_std: float = 1.0,
    seed: int | None = None,
    base: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic time series.

    Parameters
    ----------
    n:
        Number of points.
    trend:
        Linear slope added per time step (``trend * t``).
    seasonal_period:
        Period of the sinusoidal seasonal component, in samples.
    seasonal_amp:
        Amplitude of the sinusoidal seasonal component.
    noise_std:
        Standard deviation of the Gaussian noise.
    seed:
        Seed for the random number generator. The same seed always
        yields the same series.
    base:
        Constant offset.

    Returns
    -------
    (t, y):
        ``t`` is ``arange(n)`` as floats, ``y`` the generated values.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if seasonal_period <= 0:
        raise ValueError("seasonal_period must be positive")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")

    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    seasonal = seasonal_amp * np.sin(2.0 * np.pi * t / seasonal_period)
    noise = rng.normal(0.0, noise_std, size=n)
    y = base + trend * t + seasonal + noise
    return t, y


def inject_anomalies(
    t: np.ndarray,
    y: np.ndarray,
    indices,
    magnitudes,
    kind: str = "point",
    plateau_len: int = 5,
) -> tuple[np.ndarray, set[int]]:
    """Inject anomalies into a copy of ``y`` and return the ground truth.

    Parameters
    ----------
    t, y:
        Time axis and values (``t`` is only used for its length).
    indices:
        Positions at which anomalies start.
    magnitudes:
        Additive shift applied at each anomaly (same length as
        ``indices``; a negative magnitude is a downward spike).
    kind:
        ``"point"`` -- a single-point spike: ``y[i] += magnitude``.
        ``"contextual"`` -- a short plateau/shift: the magnitude is
        added to ``plateau_len`` consecutive points starting at ``i``,
        so the values are individually plausible but wrong in context.
    plateau_len:
        Length of the plateau for ``kind="contextual"``.

    Returns
    -------
    (y_new, true_indices):
        The modified series and the set of *all* indices whose value
        was changed (for a contextual anomaly this is the whole plateau,
        which is what an evaluator should count as ground truth).
    """
    y_new = np.array(y, dtype=float, copy=True)
    indices = [int(i) for i in indices]
    magnitudes = [float(m) for m in magnitudes]
    if len(indices) != len(magnitudes):
        raise ValueError("indices and magnitudes must have the same length")
    if kind not in ("point", "contextual"):
        raise ValueError("kind must be 'point' or 'contextual'")
    if plateau_len < 1:
        raise ValueError("plateau_len must be >= 1")

    n = len(y_new)
    true_idx: set[int] = set()
    for idx, mag in zip(indices, magnitudes):
        if not 0 <= idx < n:
            raise IndexError(f"anomaly index {idx} out of range for length {n}")
        if kind == "point":
            y_new[idx] += mag
            true_idx.add(idx)
        else:  # contextual: a plateau of plateau_len points
            end = min(n, idx + plateau_len)
            y_new[idx:end] += mag
            true_idx.update(range(idx, end))
    return y_new, true_idx
