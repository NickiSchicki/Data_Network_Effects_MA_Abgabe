"""Quality measures, computed from the one thing the runs store: the rank of
the target among all candidates.

rank = 1 means the target was the model's first recommendation.
n_candidates is the number of products it competed against (the whole
catalogue minus what is masked for this user).

This is the only place where these formulas exist. The run printout,
show.py and the analysis notebooks all call these functions.
"""
from __future__ import annotations

import numpy as np


def auc(rank, n_candidates):
    """Share of the other candidates ranked below the target.

    1.0 = the target beat every other product, 0.5 = chance, 0.0 = last.
    This is the decision metric (DESIGN.md, Section 2).
    """
    rank = np.asarray(rank, dtype=float)
    n_candidates = np.asarray(n_candidates, dtype=float)
    return (n_candidates - rank) / np.maximum(n_candidates - 1, 1)


def gini(rank, n_candidates):
    """2·AUC − 1: the same information, but 0 at chance. Used where a curve
    needs a natural zero (the elasticity reported with H1b)."""
    return 2.0 * auc(rank, n_candidates) - 1.0


def hit_at_k(rank, k):
    """1 if the target is among the first k recommendations, else 0."""
    return (np.asarray(rank) <= k).astype(float)


def hit_at_10(rank):
    """1 if the target is among the first 10 recommendations, else 0."""
    return hit_at_k(rank, 10)


def ndcg_at_10(rank):
    """Like hit@10, but a hit at position 1 counts more than one at position 10."""
    rank = np.asarray(rank, dtype=float)
    return np.where(rank <= 10, 1.0 / np.log2(rank + 1), 0.0)


def mrr(rank):
    """1 / rank: 1 for the first place, 0.5 for the second, and so on."""
    return 1.0 / np.asarray(rank, dtype=float)
