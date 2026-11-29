"""Small hand-checked tests for the metrics and the fast systems."""

import math

import numpy as np
import pandas as pd
from scipy import sparse

from metrics import bootstrap_ci, mrr, ndcg_at_k, recall_at_k
from systems import ItemKNN, popularity_scores, target_rank


def test_recall_edges():
    assert recall_at_k(1) == 1.0
    assert recall_at_k(5) == 1.0
    assert recall_at_k(6) == 0.0


def test_ndcg_values():
    assert ndcg_at_k(1) == 1.0
    assert math.isclose(ndcg_at_k(2), 1 / math.log2(3))
    assert ndcg_at_k(6) == 0.0


def test_mrr():
    assert mrr(1) == 1.0
    assert mrr(4) == 0.25


def test_bootstrap_ci_brackets_the_mean():
    low, high = bootstrap_ci([1, 0, 1, 0, 1, 0, 1, 0])
    assert low <= 0.5 <= high


def test_target_rank_without_ties():
    scores = np.array([0.1, 0.9, 0.5])
    is_target = np.array([False, False, True])
    assert target_rank(scores, is_target, np.random.default_rng(0)) == 2


def test_target_rank_ties_are_random_not_positional():
    scores = np.zeros(20)
    is_target = np.zeros(20, dtype=bool)
    is_target[0] = True
    ranks = {target_rank(scores, is_target, np.random.default_rng(s)) for s in range(50)}
    assert len(ranks) > 5


def test_popularity_unseen_item_is_zero():
    pop = pd.Series({"a": 10, "b": 3})
    assert popularity_scores(["a", "z", "b"], pop).tolist() == [10.0, 0.0, 3.0]


def test_item_knn_cosine_by_hand():
    # users x items: u0 has a,b  u1 has a,b  u2 has a,c
    m = sparse.csc_matrix(np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1]]))
    knn = ItemKNN(m, ["a", "b", "c"])
    # cos(a,b) = 2 / (sqrt(3) * sqrt(2)); cos(a,c) = 1 / (sqrt(3) * 1)
    got = knn.scores(["a"], ["b", "c", "unknown"])
    assert math.isclose(got[0], 2 / (math.sqrt(3) * math.sqrt(2)))
    assert math.isclose(got[1], 1 / math.sqrt(3))
    assert got[2] == 0.0
