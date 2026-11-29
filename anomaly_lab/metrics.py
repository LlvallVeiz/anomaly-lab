"""Evaluation metrics against known injected anomalies.

Definitions (TP = true positive, FP = false positive, FN = false
negative, TN = true negative, all counted over the ``n`` points of the
series):

    precision = TP / (TP + FP)   -- of the flagged points, how many were real
    recall    = TP / (TP + FN)   -- of the real anomalies, how many were found
    F1        = 2*P*R / (P + R)  -- harmonic mean of precision and recall

Edge-case conventions (documented, so callers are never surprised):

- No points predicted (TP + FP == 0) -> precision = 0.0. Flagging
  nothing earns no precision credit.
- No true anomalies (TP + FN == 0) -> recall = 0.0.
- P + R == 0 -> F1 = 0.0.
"""

from __future__ import annotations

import numpy as np


def _as_index_set(indices_or_mask, n: int) -> set[int]:
    """Accept either a boolean mask array or an iterable of indices."""
    if isinstance(indices_or_mask, (set, list, tuple)):
        # NB: np.asarray(a_set) yields a 0-d object array, so handle
        # plain iterables before touching numpy.
        return set(int(i) for i in indices_or_mask)
    arr = np.asarray(indices_or_mask)
    if arr.dtype == bool:
        if len(arr) != n:
            raise ValueError(f"mask length {len(arr)} != n ({n})")
        return set(int(i) for i in np.flatnonzero(arr))
    if arr.ndim == 0:  # e.g. an empty set passed through asarray
        return set()
    return set(int(i) for i in arr)


def confusion(
    true_idx, pred_idx, n: int
) -> dict[str, int]:
    """Confusion counts (TP/FP/FN/TN) over ``n`` points.

    ``true_idx`` / ``pred_idx`` may be boolean masks or index iterables.
    """
    true_set = _as_index_set(true_idx, n)
    pred_set = _as_index_set(pred_idx, n)
    tp = len(true_set & pred_set)
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    tn = n - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision_recall_f1(
    true_idx, pred_idx, n: int
) -> dict[str, float | int]:
    """Precision / recall / F1 plus confusion counts.

    Returns a dict with keys ``precision``, ``recall``, ``f1``,
    ``tp``, ``fp``, ``fn``, ``tn``.
    """
    c = confusion(true_idx, pred_idx, n)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (
        precision + recall
    ) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, **c}
