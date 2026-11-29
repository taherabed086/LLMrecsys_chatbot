"""The three fast systems: random, popularity and Item-kNN (cosine).

Each system gives every candidate a score. A higher score means more likely.
"""

import numpy as np
import pandas as pd
from scipy import sparse


def random_scores(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.random(n)


def popularity_scores(candidates: list, pop: pd.Series) -> np.ndarray:
    """Users who reviewed the item before the cutoff; unseen items get 0."""
    return pop.reindex(candidates).fillna(0).to_numpy(dtype=float)


class ItemKNN:
    """Item-based CF: score = sum of cosine similarities to the user's history items."""

    def __init__(self, matrix: sparse.spmatrix, items: list):
        self.matrix = matrix.tocsc().astype(float)
        self.col = {item: j for j, item in enumerate(items)}
        self.norms = np.sqrt(self.matrix.multiply(self.matrix).sum(axis=0)).A1

    def scores(self, history: list, candidates: list) -> np.ndarray:
        result = np.zeros(len(candidates))
        hist_cols = [self.col[a] for a in history if a in self.col]
        known = [(k, self.col[a]) for k, a in enumerate(candidates) if a in self.col]
        if not hist_cols or not known:
            return result
        positions, cand_cols = map(list, zip(*known))
        dots = (self.matrix[:, hist_cols].T @ self.matrix[:, cand_cols]).toarray()
        denom = np.outer(self.norms[hist_cols], self.norms[cand_cols])
        sims = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
        result[positions] = sims.sum(axis=0)
        return result


def target_rank(scores: np.ndarray, is_target: np.ndarray, rng: np.random.Generator) -> int:
    """1-based rank of the target. Ties are broken at random, not by list order."""
    shuffle = rng.permutation(len(scores))
    order = shuffle[np.argsort(-scores[shuffle], kind="stable")]
    return int(np.where(is_target[order])[0][0]) + 1
