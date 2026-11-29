"""Two models built on the user-product table: svd and itemknn_svd.
Each class below starts with its model card. (v3 also had als, dropped on
2026-10-22: one matrix-factorization model is enough, and svd is the one
that is easy to explain.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .base import Model, history_matrix

SVD_FACTORS = 50
ITEMKNN_FACTORS = 128


def user_item_matrix(network: pd.DataFrame, items: np.ndarray) -> csr_matrix:
    """users × products matrix of the network, a 1 where the user has the product."""
    users = np.sort(network.user_id.unique())
    rows = np.searchsorted(users, network.user_id.to_numpy())
    columns = np.searchsorted(items, network.item_id.to_numpy())
    return csr_matrix((np.ones(len(network)), (rows, columns)), shape=(len(users), len(items)))


class SVD(Model):
    """svd: compresses the user-product table into 50 "taste dimensions".

    What it does
        Writes the network's table "who bought what" (1 = bought) as the product
        of a user part and a product part with 50 columns each (truncated
        singular value decomposition). Each product becomes 50 numbers. A cohort
        user, whom the model never trained on, is placed in the same 50
        dimensions from their own history: their vector is the sum of their
        products' vectors (the "fold-in" of PureSVD, the same formula the
        decomposition uses for the users it was fitted on). The score for a
        product is the dot product of the two vectors.

    Where other users' data enter
        In the 50 dimensions and the product vectors, computed from the network's
        table. Other users decide what the dimensions mean and therefore where
        every product lands. The cohort user's own products only decide where
        the user lands.

    Settings and where they come from
        SVD_FACTORS = 50        v1 constant (data_network_effects.py), no tuning record

    Randomness   TruncatedSVD uses a randomized algorithm, seeded with the draw seed
    Cost         10 s for the largest Video Games cell (timed in v2 on the pod)
    Limits       a product nobody in the network bought has no vector; it is
                 ranked like a random known product (amazon/evaluate.py)
    Reference    PureSVD: Cremonesi, Koren & Turrin (2010), thesis key cremonesi2010:
                 missing entries count as 0 and the whole table is decomposed.
    Origin       experiments_v2 dne/models/svd.py @ 35c93b5; v4 scores the cohort
                 by fold-in instead of from the decomposed table (rule B)
    """
    name = "svd"
    own_data_score = 2

    def fit(self, network: pd.DataFrame) -> "SVD":
        from sklearn.decomposition import TruncatedSVD

        self.items = np.sort(network.item_id.unique())
        matrix = user_item_matrix(network, self.items)
        n_components = min(SVD_FACTORS, matrix.shape[0] - 1, matrix.shape[1] - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=self.seed)
        svd.fit(matrix)
        self.item_factors = svd.components_.T                # products × factors
        focal = self.focal_positions()                       # E7: foreign products shape the factors, only focal ones are scored
        self.items, self.item_factors = self.items[focal], self.item_factors[focal]
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        owned = history_matrix(user_ids, history, self.items)
        user_factors = owned @ self.item_factors               # fold-in: sum of the products' vectors
        return np.asarray(user_factors @ self.item_factors.T)


class ItemKNNSVD(Model):
    """itemknn_svd: "customers who bought this also bought".

    What it does
        Every product gets 128 numbers from an SVD of the product × user table;
        products bought by the same people get similar numbers. Two products are
        similar if their numbers point in the same direction (cosine). A user's
        score for a product = the sum of its similarity to every product the
        user has.

    Where other users' data enter
        In the product numbers, which are computed from the network users.
        More network users mean more co-purchases and better similarities.
        The cohort user's own products only decide which similarities are summed.

    Settings and where they come from
        ITEMKNN_FACTORS = 128   v2 choice (config.yaml); v1 used 100; no tuning
                                record and no reason for the change found

    Randomness   the randomized SVD, seeded with the draw seed
    Cost         13 s for the largest Video Games cell (timed in v2 on the pod)
    Limits       a product nobody in the network bought has no numbers; it is
                 ranked like a random known product (amazon/evaluate.py)
    Reference    item-based collaborative filtering: Sarwar et al. (2001), thesis
                 key sarwar2001
    Origin       experiments_v2 dne/models/itemknn.py @ 35c93b5, same logic
    """
    name = "itemknn_svd"
    own_data_score = 2

    def fit(self, network: pd.DataFrame) -> "ItemKNNSVD":
        from sklearn.decomposition import TruncatedSVD

        self.items = np.sort(network.item_id.unique())
        matrix = user_item_matrix(network, self.items)
        n_components = min(ITEMKNN_FACTORS, matrix.shape[1] - 1, matrix.shape[0] - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=self.seed)
        item_vectors = svd.fit_transform(matrix.T)           # products × factors

        # unit length, so that a dot product is the cosine similarity
        lengths = np.linalg.norm(item_vectors, axis=1, keepdims=True)
        lengths[lengths == 0] = 1.0
        self.item_vectors = item_vectors / lengths
        focal = self.focal_positions()                       # E7: as in svd
        self.items, self.item_vectors = self.items[focal], self.item_vectors[focal]
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        owned = history_matrix(user_ids, history, self.items)
        # sum over the user's products of their similarity to every product
        user_vectors = owned @ self.item_vectors
        return np.asarray(user_vectors @ self.item_vectors.T)
