"""A model built on product-to-product relations: linden. The class below
starts with its model card. (v3 also had ease here, dropped on 2026-10-22:
it could not run in the other domains and its fixed λ made its curve the
least interpretable, DESIGN.md Section 3.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix

from .base import Model, history_matrix

LINDEN_NEIGHBOURS = 500
LINDEN_BLOCK = 2000          # products per block; only memory depends on it


class Linden(Model):
    """linden: Amazon's original item-to-item recommender (2003).

    What it does
        Two products are similar if the same users bought both (cosine of their
        buyer lists). Every product keeps its 500 most similar products. A user's
        score for a product = the sum of its similarity to the user's products.
        The same idea as itemknn_svd, but counted directly instead of through an
        SVD.

    Where other users' data enter
        In the product-product similarities, computed from the network users'
        purchases. The cohort user's own products only decide which similarities
        are summed. In E7 the model counts over the focal catalogue only and
        ignores the foreign rows (zero by construction, DESIGN.md Section 5).

    Settings and where they come from
        LINDEN_NEIGHBOURS = 500   the best of eight variants in the v1 pilot
                                  (robustness sweep, DNE_ROBUSTNESS_REPORT.md: AUC
                                  0.624 and sampled Hit@10 0.321 at the full network)
        LINDEN_BLOCK = 2,000      only memory depends on it, not the result

    Randomness   none
    Cost         12 s for the largest Video Games cell (timed in v2 on the pod)
    Limits       a product nobody bought has no similarities (ranked like a random
                 known product)
    Reference    Linden, Smith & York (2003), thesis key linden2003
    Origin       experiments_v2 dne/models/linden.py @ 35c93b5. Computed in blocks
                 here (the v2 version built the full product × product matrix,
                 59 GB for Toys); v3's checks/port_against_v2.py showed identical
                 ranks on Video Games.
    """
    name = "linden"
    own_data_score = 2

    def fit(self, network: pd.DataFrame) -> "Linden":
        if self.focal_items is not None:
            # E7: a counting model over the focal catalogue ignores the foreign
            # rows. (With them, the 500-neighbour lists of focal products would
            # fill up with foreign products and the focal scores would change
            # through the cap, not through any information: seen 2026-10-23.)
            network = network[network.item_id.isin(self.focal_items)]
        self.items = np.sort(network.item_id.unique())
        users = np.sort(network.user_id.unique())

        # users × products with a 1 where the user bought the product,
        # then turned around: each row is one product and its buyers
        user_products = csr_matrix((np.ones(len(network), dtype=np.float32),
                                    (np.searchsorted(users, network.user_id.to_numpy()),
                                     np.searchsorted(self.items, network.item_id.to_numpy()))),
                                   shape=(len(users), len(self.items)))
        user_products.data[:] = 1.0
        buyers = user_products.T.tocsr()

        # unit-length buyer vectors, so that a dot product is the cosine
        lengths = np.sqrt(np.asarray(buyers.multiply(buyers).sum(axis=1)).ravel())
        inverse = np.divide(1.0, lengths, out=np.zeros_like(lengths), where=lengths > 0)
        normalized = (sp.diags(inverse.astype(np.float32)) @ buyers).tocsr()
        normalized_t = normalized.T.tocsr()

        n_items = len(self.items)
        keep_rows, keep_columns, keep_values = [], [], []
        for start in range(0, n_items, LINDEN_BLOCK):
            stop = min(start + LINDEN_BLOCK, n_items)
            similarity = (normalized[start:stop] @ normalized_t).toarray()   # block × products
            for local_row in range(stop - start):
                similarity[local_row, start + local_row] = 0.0               # not similar to itself
            if LINDEN_NEIGHBOURS < n_items:
                nearest = np.argpartition(-similarity, LINDEN_NEIGHBOURS, axis=1)[:, :LINDEN_NEIGHBOURS]
            else:
                nearest = np.tile(np.arange(n_items), (stop - start, 1))
            rows = np.repeat(np.arange(start, stop), nearest.shape[1])
            columns = nearest.ravel()
            values = similarity[rows - start, columns]
            keep_rows.append(rows)
            keep_columns.append(columns)
            keep_values.append(values)

        self.similarity = csr_matrix(
            (np.concatenate(keep_values).astype(np.float32),
             (np.concatenate(keep_rows), np.concatenate(keep_columns))),
            shape=(n_items, n_items))
        self.similarity.eliminate_zeros()
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        owned = history_matrix(user_ids, history, self.items)
        return np.asarray((owned @ self.similarity).todense(), dtype=np.float32)
