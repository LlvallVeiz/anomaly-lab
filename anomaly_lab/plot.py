"""Matplotlib visualisations (Agg backend: no display needed)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _as_flag_array(flagged, n: int) -> np.ndarray:
    arr = np.asarray(flagged)
    if arr.dtype == bool:
        return np.flatnonzero(arr)
    return np.asarray(sorted(int(i) for i in arr), dtype=int)


def plot_series(
    t: np.ndarray,
    y: np.ndarray,
    flagged=None,
    path: str = "series.png",
    title: str = "Time series with flagged anomalies",
) -> str:
    """Line plot of the series with flagged points as red scatter markers.

    Returns the path the figure was saved to.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, y, color="#1f77b4", linewidth=1.0, label="series")
    if flagged is not None:
        idx = _as_flag_array(flagged, len(y))
        idx = idx[(idx >= 0) & (idx < len(y))]
        if len(idx):
            ax.scatter(
                t[idx],
                y[idx],
                color="#d62728",
                s=45,
                zorder=5,
                label=f"flagged anomaly (n={len(idx)})",
            )
    ax.set_xlabel("t")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_comparison(
    t: np.ndarray,
    y: np.ndarray,
    flags_a,
    flags_b,
    label_a: str = "z-score",
    label_b: str = "isolation forest",
    path: str = "comparison.png",
    title: str = "Detector comparison",
) -> str:
    """Two stacked panels: the same series with each detector's flags.

    Returns the path the figure was saved to.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, flags, label in (
        (axes[0], flags_a, label_a),
        (axes[1], flags_b, label_b),
    ):
        ax.plot(t, y, color="#1f77b4", linewidth=1.0)
        idx = _as_flag_array(flags, len(y))
        idx = idx[(idx >= 0) & (idx < len(y))]
        if len(idx):
            ax.scatter(t[idx], y[idx], color="#d62728", s=45, zorder=5)
        ax.set_ylabel("y")
        ax.set_title(f"{label} — {len(idx)} flagged")
    axes[1].set_xlabel("t")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
