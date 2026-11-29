"""What every model can do: learn from the network, then score products for
users it has never seen.

    model = SomeModel(seed=101, validation=validation_history).fit(network)
    scores = model.score(user_ids, history)   # one row per user, one column per product

- fit(network) learns from a table with the columns user_id, item_id,
  timestamp: the interactions of the network users of one cell, nothing
  else. It sets model.items, the products the model knows, sorted.
- score(user_ids, history) returns a matrix of shape
  (len(user_ids), len(model.items)); higher = recommended more strongly.
  `history` holds the users' own interactions (same columns). The model
  did not train on them (rule B, DESIGN.md Section 3): they are the query.
  Products the model does not know are ignored in the query.
- validation: the validation users' histories (same columns). The three
  models that train in steps (xgboost_strict, twotower_v2, bert4rec) use
  them to decide when to stop; the others ignore them.
- full_network: the interactions of the domain's whole network. The two
  neural models compute their step budget from it (25 passes over the
  largest cell, DESIGN.md Section 3), so that every cell of a domain gets
  the same budget; the others ignore it.
- focal_items: in E7 the training set also holds products of another
  domain. A model learns from all of them, but it scores only the focal
  products (the catalogue): after fit, model.items is reduced to the focal
  products it knows, and the item-side parameters with it
  (focal_positions). None, the default, means every product is focal.

The evaluator (amazon/evaluate.py) only uses fit and score, so every model
is compared in exactly the same way. The two helpers below turn a history
into the two things a model can read from it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class Model:
    name = "model"
    own_data_score = None   # H3: 0 = learns nothing from the interactions,
                            #     1 = only counts, 2 = learns item representations

    def __init__(self, seed: int = 0, validation: pd.DataFrame | None = None,
                 full_network: pd.DataFrame | None = None, focal_items: np.ndarray | None = None):
        self.seed = seed
        self.validation = validation
        self.full_network = full_network
        self.focal_items = focal_items
        self.items: np.ndarray | None = None

    def focal_positions(self) -> np.ndarray:
        """Positions in self.items (sorted) of the products the model scores:
        the focal ones it knows, or all of them when nothing is focal."""
        if self.focal_items is None:
            return np.arange(len(self.items))
        return np.flatnonzero(np.isin(self.items, self.focal_items))

    def fit(self, network: pd.DataFrame) -> "Model":
        raise NotImplementedError

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


def known_positions(items: np.ndarray, item_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each item id: its column among the model's (sorted) items, and
    whether the model knows it at all."""
    item_ids = np.asarray(item_ids)
    positions = np.searchsorted(items, item_ids)
    clipped = np.minimum(positions, len(items) - 1)
    known = (len(items) > 0) & (items[clipped] == item_ids)
    return clipped, known


def history_matrix(user_ids: np.ndarray, history: pd.DataFrame, items: np.ndarray) -> csr_matrix:
    """users × products matrix with a 1 where the user has the product.
    Products the model does not know are left out."""
    user_ids = np.asarray(user_ids)
    row_of_user = pd.Series(np.arange(len(user_ids)), index=pd.Index(user_ids))
    own = history[history.user_id.isin(row_of_user.index)]
    columns, known = known_positions(items, own.item_id.to_numpy())
    rows = row_of_user.loc[own.user_id].to_numpy()
    matrix = csr_matrix((np.ones(int(known.sum()), dtype=np.float32), (rows[known], columns[known])),
                        shape=(len(user_ids), len(items)))
    matrix.sum_duplicates()
    matrix.data[:] = 1.0
    return matrix


def history_sequences(history: pd.DataFrame, items: np.ndarray) -> dict:
    """user_id -> the user's known products as column indices, oldest first.
    Products the model does not know are left out."""
    ordered = history.sort_values("timestamp", kind="stable")
    columns, known = known_positions(items, ordered.item_id.to_numpy())
    kept = pd.DataFrame({"user_id": ordered.user_id.to_numpy()[known], "column": columns[known]})
    return kept.groupby("user_id", sort=True)["column"].apply(list).to_dict()
