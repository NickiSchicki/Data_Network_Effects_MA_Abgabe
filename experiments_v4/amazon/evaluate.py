"""How good is a trained model for the cohort? The rank of each user's target
among all products of the catalogue.

For every cohort user:

1. The model scores every product it knows, given the user's own history as
   the query (the model never trained on that history: rule B).
2. Products the model has never seen (they are not in its training data) get
   a score drawn from the scores of the products it does know. A model has
   no information about them, so they rank like a random known product.
   This keeps `random` at AUC 0.5 at every network size, and it does not
   punish a model for a product it could not know. With small networks most
   of the catalogue is unknown, so this rule matters more in v4 than in v3.
3. The user's own history and their other future products are masked: the
   own history because recommending it again is no prediction, the other
   future products because the model should not be punished for ranking a
   real later purchase above the target.
4. A tiny amount of noise breaks ties, so a model that gives many products
   the same score does not win every tie by accident.
5. rank = 1 + the number of unmasked products scored above the target.

Steps 2 to 5 are unchanged from v3 (ported from experiments_v2
dne/evaluate.py, commit 35c93b5). The random numbers are drawn in the same
order as there, so the same model gives the same ranks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIE_NOISE = 1e-10


def masked_products(cohort: pd.DataFrame, history: pd.DataFrame) -> list[frozenset]:
    """Per cohort user: their own training history and their other future
    products. The target itself is never masked."""
    own = history.groupby("user_id").item_id.agg(set)
    masked = []
    for user, target, other_future in zip(cohort.user_id, cohort.target_item,
                                          cohort.other_future_items):
        products = set(own.get(user, set())) | set(other_future)
        products.discard(target)
        masked.append(frozenset(products))
    return masked


def scores_on_catalog(model, users: np.ndarray, history: pd.DataFrame,
                      catalog: np.ndarray, masked: list[frozenset],
                      rng: np.random.RandomState) -> np.ndarray:
    """The model's scores laid out over the full catalogue (steps 1, 2 and 4)."""
    raw = np.asarray(model.score(users, history), dtype=np.float64)
    if raw.shape != (len(users), len(model.items)):
        raise ValueError(f"{model.name}: score matrix has shape {raw.shape}, "
                         f"expected {(len(users), len(model.items))}")
    if not np.isfinite(raw).all():
        raise ValueError(f"{model.name}: score matrix contains NaN or inf")

    position_in_catalog = {item: i for i, item in enumerate(catalog)}
    known_catalog_columns = []      # where a known product sits in the catalogue
    known_model_columns = []        # where the same product sits in the model's scores
    for j, item in enumerate(model.items):
        if item in position_in_catalog:
            known_catalog_columns.append(position_in_catalog[item])
            known_model_columns.append(j)

    scores = np.empty((len(users), len(catalog)))
    if len(known_catalog_columns) == 0:
        scores[:] = 0.0                      # the model knows nothing: noise decides
    else:
        known_scores = raw[:, known_model_columns]
        scores[:, known_catalog_columns] = known_scores
        unknown_columns = np.setdiff1d(np.arange(len(catalog)), np.asarray(known_catalog_columns))
        if len(unknown_columns) > 0:
            known_items = np.asarray(catalog)[np.asarray(known_catalog_columns)]
            column_of_known_item = {item: k for k, item in enumerate(known_items)}
            all_known = np.arange(len(known_items))
            for i in range(len(users)):
                # draw only from products this user may be recommended
                allowed = np.ones(len(known_items), dtype=bool)
                for item in masked[i]:
                    k = column_of_known_item.get(item)
                    if k is not None:
                        allowed[k] = False
                pool = all_known if allowed.all() else all_known[allowed]
                if len(pool) == 0:
                    pool = all_known
                draw = rng.randint(0, len(pool), size=len(unknown_columns))
                scores[i, unknown_columns] = known_scores[i, pool[draw]]

    scores += rng.uniform(0.0, TIE_NOISE, size=scores.shape)
    return scores


def rank_targets(model, cohort: pd.DataFrame, history: pd.DataFrame,
                 catalog: np.ndarray, seed: int) -> pd.DataFrame:
    """Rank of each cohort user's target among all unmasked products.

    history: the cohort's own training interactions (the query).
    Returns one row per user: user_id, stratum, rank, n_candidates.
    """
    rng = np.random.RandomState(seed)
    users = cohort.user_id.to_numpy()
    targets = cohort.target_item.to_numpy()
    masked = masked_products(cohort, history)
    scores = scores_on_catalog(model, users, history, catalog, masked, rng)

    position_in_catalog = {item: i for i, item in enumerate(catalog)}
    ranks = np.empty(len(users), dtype=int)
    n_candidates = np.empty(len(users), dtype=int)
    for i, target in enumerate(targets):
        is_masked = np.zeros(len(catalog), dtype=bool)
        for item in masked[i]:
            j = position_in_catalog.get(item)
            if j is not None:
                is_masked[j] = True
        row = np.where(is_masked, -np.inf, scores[i])
        target_score = row[position_in_catalog[target]]
        ranks[i] = 1 + int((row > target_score).sum())
        n_candidates[i] = int((~is_masked).sum())

    return pd.DataFrame({
        "user_id": users,
        "stratum": cohort.stratum.to_numpy(),
        "rank": ranks,
        "n_candidates": n_candidates,
    })
