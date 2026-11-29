"""Tests for the pure parts of embed_baseline.py (no model download)."""

import numpy as np

from embed_baseline import user_scores


def test_candidate_closest_to_mean_history_scores_highest():
    history = np.array([[1.0, 0.0], [0.0, 1.0]])  # mean points halfway
    cands = np.array([[1.0, 0.0], [np.sqrt(0.5), np.sqrt(0.5)], [-1.0, 0.0]])
    scores = user_scores(history, cands)
    assert scores.argmax() == 1
    assert scores.argmin() == 2


def test_zero_mean_history_gives_zero_scores():
    history = np.array([[1.0, 0.0], [-1.0, 0.0]])
    assert (user_scores(history, np.array([[1.0, 0.0]])) == 0).all()
