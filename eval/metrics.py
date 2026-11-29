"""Ranking metrics for one list with exactly one correct item.

Every function takes the 1-based rank of the target inside the candidate list.
"""

import math

import numpy as np

K = 5


def recall_at_k(rank: int, k: int = K) -> float:
    """1 if the target is in the top k, else 0."""
    return 1.0 if rank <= k else 0.0


def ndcg_at_k(rank: int, k: int = K) -> float:
    """With one correct item the ideal score is 1, so nDCG is 1 / log2(rank + 1)."""
    return 1.0 / math.log2(rank + 1) if rank <= k else 0.0


def mrr(rank: int) -> float:
    return 1.0 / rank


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean, by resampling the users with replacement."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
