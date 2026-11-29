"""Two models that learn nothing about individual users: random and popularity.
Each class below starts with its model card.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Model


class Random(Model):
    """random: products in random order. The floor every other model is compared with.

    What it does
        Every product gets a random score; the list is a random order.

    Where other users' data enter
        Nowhere. The model ignores all interactions, so its AUC is 0.5 at every
        network size. If it did not, the evaluation would be biased.

    Settings and where they come from
        none

    Randomness   the scores, from the draw seed
    Cost         8 s for the largest Video Games cell, almost all of it ranking
                 (timed in v2 on the pod)
    Limits       none; it is meant to know nothing
    Reference    a standard baseline
    Origin       experiments_v2 dne/models/baselines.py @ 35c93b5, unchanged
    """
    name = "random"
    own_data_score = 0

    def fit(self, network: pd.DataFrame) -> "Random":
        self.items = np.sort(network.item_id.unique())
        self.items = self.items[self.focal_positions()]      # E7: scores only the focal products
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        rng = np.random.RandomState(self.seed)
        return rng.rand(len(user_ids), len(self.items))


class Popularity(Model):
    """popularity: the best-sellers, the same list for everyone.

    What it does
        Counts how often each product was bought by the network users and ranks
        the products by that count, for every user alike.

    Where other users' data enter
        In the counts: every network user's purchases add to them. The cohort
        user's own history plays no part (their own products are only left out
        when ranking). It learns from the data, but nothing about the user:
        own-data score 1.

    Settings and where they come from
        none

    Randomness   none (ties are broken by the evaluator's tiny noise)
    Cost         8 s for the largest Video Games cell (timed in v2 on the pod)
    Limits       ignores the user entirely
    Reference    a standard baseline
    Origin       experiments_v2 dne/models/baselines.py @ 35c93b5, unchanged
    """
    name = "popularity"
    own_data_score = 1

    def fit(self, network: pd.DataFrame) -> "Popularity":
        if self.focal_items is not None:
            network = network[network.item_id.isin(self.focal_items)]   # E7: counts over the focal catalogue only
        counts = network.item_id.value_counts()
        self.items = np.sort(network.item_id.unique())
        self.item_counts = counts.reindex(self.items).fillna(0).to_numpy(dtype=float)
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        return np.tile(self.item_counts, (len(user_ids), 1))
