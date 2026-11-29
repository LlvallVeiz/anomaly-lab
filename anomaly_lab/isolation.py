"""Isolation forest implemented from scratch (Liu, Ting & Zhou, 2008).

Idea
----
Anomalies are "few and different", so they are isolated quickly: a tree
built by repeatedly picking a random feature and a random split value
between that feature's min and max will separate an outlier in a few
splits, while a normal point buried inside a dense cluster needs many.

Scoring
-------
For a point ``x`` let ``h(x)`` be its path length (number of edges from
the root to the leaf it lands in, plus an adjustment for the leaf size).
With ``n`` the subsample size, the average path length of an
unsuccessful search in a binary search tree is

    c(n) = 2*H(n-1) - 2*(n-1)/n,   H(i) = 1 + 1/2 + ... + 1/i

(the harmonic number), and the anomaly score is

    s(x, n) = 2^(-E[h(x)] / c(n))

so ``s`` is close to 1 for clear anomalies, ~0.5 for points with no
distinct anomaly signal, and close to 0 for points deep inside clusters.

Implementation notes
--------------------
- Each tree is built on a random subsample (default 256 points) without
  replacement, which both speeds things up and decorrelates the trees.
- ``max_depth`` defaults to ``ceil(log2(subsample_size))`` as in the
  original paper; growth also stops when a node holds a single point or
  all its values are identical on the chosen feature.
- A leaf holding ``m > 1`` points contributes ``c(m)`` to the path
  length, exactly as the paper prescribes.
- Works on 1-D series (pass ``y.reshape(-1, 1)``) and on multi-feature
  arrays alike; a seeded RNG makes results reproducible.
"""

from __future__ import annotations

import numpy as np


def harmonic_number(n: int) -> float:
    """H(n) = 1 + 1/2 + ... + 1/n (H(0) = 0)."""
    if n <= 0:
        return 0.0
    return float(np.sum(1.0 / np.arange(1, n + 1)))


def c_factor(n: int) -> float:
    """Average path length of an unsuccessful BST search over ``n`` items.

    c(n) = 2*H(n-1) - 2*(n-1)/n for n > 2, c(2) = 1, c(n <= 1) = 0.
    """
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * harmonic_number(n - 1) - 2.0 * (n - 1) / n


# A tree node is a tuple:
#   ("leaf", size)                                  -- terminal node
#   ("split", feature, value, left, right)          -- internal node
def _build_tree(
    X: np.ndarray, rng: np.random.Generator, depth: int, max_depth: int
) -> tuple:
    n, n_features = X.shape
    if depth >= max_depth or n <= 1:
        return ("leaf", n)
    feature = int(rng.integers(0, n_features))
    col = X[:, feature]
    lo, hi = float(col.min()), float(col.max())
    if lo == hi:
        return ("leaf", n)
    split = float(rng.uniform(lo, hi))
    left_mask = col < split
    if left_mask.all() or not left_mask.any():
        return ("leaf", n)
    return (
        "split",
        feature,
        split,
        _build_tree(X[left_mask], rng, depth + 1, max_depth),
        _build_tree(X[~left_mask], rng, depth + 1, max_depth),
    )


def _path_length(x: np.ndarray, node: tuple, depth: int) -> float:
    if node[0] == "leaf":
        return depth + c_factor(node[1])
    _, feature, split, left, right = node
    if x[feature] < split:
        return _path_length(x, left, depth + 1)
    return _path_length(x, right, depth + 1)


class IsolationForest:
    """Isolation forest for anomaly scoring.

    Parameters
    ----------
    n_trees:
        Number of isolation trees in the forest.
    subsample_size:
        Points sampled (without replacement) per tree.
    max_depth:
        Maximum tree depth; defaults to ``ceil(log2(subsample_size))``.
    seed:
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_trees: int = 100,
        subsample_size: int = 256,
        max_depth: int | None = None,
        seed: int | None = None,
    ) -> None:
        if n_trees < 1:
            raise ValueError("n_trees must be >= 1")
        if subsample_size < 2:
            raise ValueError("subsample_size must be >= 2")
        self.n_trees = n_trees
        self.subsample_size = subsample_size
        self.max_depth = max_depth
        self.seed = seed
        self.trees_: list[tuple] = []
        self.subsample_size_: int = subsample_size
        self.max_depth_: int = 0

    def fit(self, X: np.ndarray) -> "IsolationForest":
        """Build the forest on ``X`` (shape ``(n_samples, n_features)``)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        n = X.shape[0]
        if n < 2:
            raise ValueError("need at least 2 samples to fit")
        rng = np.random.default_rng(self.seed)
        sub = min(self.subsample_size, n)
        self.subsample_size_ = sub
        self.max_depth_ = (
            self.max_depth
            if self.max_depth is not None
            else int(np.ceil(np.log2(sub)))
        )
        self.trees_ = [
            _build_tree(
                X[rng.choice(n, size=sub, replace=False)],
                rng,
                depth=0,
                max_depth=self.max_depth_,
            )
            for _ in range(self.n_trees)
        ]
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score per sample: near 1 = anomaly, ~0.5 = normal.

        Requires :meth:`fit` to have been called first.
        """
        if not self.trees_:
            raise RuntimeError("IsolationForest is not fitted yet")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        c = c_factor(self.subsample_size_)
        scores = np.empty(X.shape[0], dtype=float)
        for i, x in enumerate(X):
            avg_path = float(
                np.mean([_path_length(x, tree, 0) for tree in self.trees_])
            )
            scores[i] = 2.0 ** (-avg_path / c) if c > 0 else 0.5
        return scores

    def predict(self, X: np.ndarray, threshold: float = 0.6) -> np.ndarray:
        """Boolean mask of points flagged as anomalies (score > threshold)."""
        return self.anomaly_score(X) > threshold
