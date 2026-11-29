"""A tree-boosting model: xgboost_strict. The class below starts with its model card.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .base import Model, history_matrix

SVD_FACTORS = 50
N_TREES = 200
TREE_DEPTH = 6
LEARNING_RATE = 0.1
ROW_SAMPLE = 0.8
COLUMN_SAMPLE = 0.8
MIN_POSITIVES = 500
EARLY_STOPPING_ROUNDS = 20
ROWS_PER_PREDICTION_BATCH = 500_000      # only limits memory


def negative_products(rng: np.random.RandomState, matrix: csr_matrix,
                      users: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """One random product per row, from `columns`, that the user does NOT have.

    Draw at random; redraw only those that hit one of the user's own
    products. At real sparsity one redraw round is almost always enough;
    after 100 rounds the remaining rows draw from an explicit list.
    """
    negatives = columns[rng.randint(0, len(columns), len(users))]
    for _ in range(100):
        collides = np.asarray(matrix[users, negatives]).ravel() > 0
        if not collides.any():
            return negatives
        negatives[collides] = columns[rng.randint(0, len(columns), int(collides.sum()))]
    collides = np.asarray(matrix[users, negatives]).ravel() > 0
    for k in np.flatnonzero(collides):
        user = users[k]
        owned = matrix.indices[matrix.indptr[user]:matrix.indptr[user + 1]]
        allowed = np.setdiff1d(columns, owned)
        if len(allowed):
            negatives[k] = rng.choice(allowed)
    return negatives


def labelled_pairs(matrix: csr_matrix, user_features: np.ndarray, item_features: np.ndarray,
                   rng: np.random.RandomState, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every (user, product) pair of the matrix whose product is one of
    `columns` as a positive example, and for each one a random product of
    `columns` the user does not have as a negative. In E1 to E6 `columns`
    is every product; in E7 the focal ones (only those are ranked).
    Returns the feature rows (user part, product part) and the labels."""
    pairs = matrix.tocoo()
    focal = np.isin(pairs.col, columns)
    users, positives = pairs.row[focal], pairs.col[focal]
    negatives = negative_products(rng, matrix, users, columns)
    X = np.vstack([np.hstack([user_features[users], item_features[positives]]),
                   np.hstack([user_features[users], item_features[negatives]])]).astype(np.float32)
    y = np.hstack([np.ones(len(users)), np.zeros(len(users))])
    return X, y


class XGBoostStrict(Model):
    """xgboost_strict: a decision-tree learner that predicts "would this user buy this?"

    What it does
        1. SVD of the network's user-product table gives every product 50
           numbers; a user's 50 numbers are the sum of their products' numbers
           (the same fold-in as svd).
        2. Every real (user, product) pair of the network is a positive; for
           each, a random product the user does not have is a negative.
        3. XGBoost (at most 200 trees, depth 6) learns to tell them apart.
           After every tree the same kind of pairs, built from the validation
           users' histories, are scored; training stops when they stop
           improving (early stopping, the stopping signal every trained model
           of v4 uses).
        4. A user's score for a product = the predicted probability.

    Where other users' data enter
        Twice: in the SVD numbers (computed from the network) and in the
        training examples (pairs of the network users).

    Settings and where they come from
        SVD_FACTORS = 50, N_TREES = 200, TREE_DEPTH = 6,
        LEARNING_RATE = 0.1,
        ROW_SAMPLE = 0.8, COLUMN_SAMPLE = 0.8          v1 constants (train_xgboost),
                                                       no tuning record
        EARLY_STOPPING_ROUNDS = 20,
        MIN_POSITIVES = 500                            the "strict" safeguards from
                                                       the v1 audit (exp10): the plain
                                                       version overfit tiny training sets
        all pairs, no cap                              v3 decision (DESIGN v3 §8): with
                                                       the v1 cap of 100,000 the training
                                                       set stopped growing from about 20 %
                                                       of the network on
        stopping signal: the validation users          v4 (DESIGN.md Section 3); v3 held
                                                       back 20 % of the cell's own pairs

    Randomness   the sampled negatives and the trees' subsampling, seeded with
                 the draw seed
    Cost         35 s for the largest Video Games cell on the Mac (17 s training,
                 18 s ranking: every cohort user × every product goes through the
                 trees; measured 2026-10-13)
    Limits       below 500 positive pairs the model does not train and scores at
                 random
    Reference    the learner: Chen & Guestrin (2016), thesis key chenguestrin2016;
                 negatives drawn from the unobserved pairs: Pan et al. (2008), thesis
                 key pan2008. The recommender construction around it is from v1.
    Origin       experiments_v2 dne/models/xgb.py @ 35c93b5, same logic except the
                 cap and the stopping signal
    """
    name = "xgboost_strict"
    own_data_score = 2

    def fit(self, network: pd.DataFrame) -> "XGBoostStrict":
        from .neural import one_runtime_only
        one_runtime_only("torch", "xgboost")
        import xgboost
        from sklearn.decomposition import TruncatedSVD

        if self.validation is None:
            raise ValueError("xgboost_strict needs the validation users' histories to know when to stop")

        users = np.sort(network.user_id.unique())
        self.items = np.sort(network.item_id.unique())
        matrix = csr_matrix((np.ones(len(network), dtype=np.float32),
                             (np.searchsorted(users, network.user_id.to_numpy()),
                              np.searchsorted(self.items, network.item_id.to_numpy()))),
                            shape=(len(users), len(self.items)))
        matrix.sum_duplicates()
        matrix.data[:] = 1.0

        n_components = min(SVD_FACTORS, matrix.shape[0] - 1, matrix.shape[1] - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=self.seed)
        svd.fit(matrix)
        self.item_features = svd.components_.T.astype(np.float32)        # products × factors
        network_features = np.asarray(matrix @ self.item_features)        # fold-in, the same for everyone
        focal = self.focal_positions()                                    # E7: the SVD saw every product, the trees see focal pairs only

        self.too_small = int(np.isin(matrix.tocoo().col, focal).sum()) < MIN_POSITIVES
        self.training_log = {"steps": 0, "best_step": 0, "budget": N_TREES, "stopped_early": False}
        if self.too_small:
            self.items, self.item_features = self.items[focal], self.item_features[focal]
            return self

        rng = np.random.RandomState(self.seed)
        X, y = labelled_pairs(matrix, network_features, self.item_features, rng, focal)
        validation_users = np.sort(self.validation.user_id.unique())
        validation_matrix = history_matrix(validation_users, self.validation, self.items)
        validation_features = np.asarray(validation_matrix @ self.item_features)
        X_validation, y_validation = labelled_pairs(validation_matrix, validation_features, self.item_features, rng, focal)
        self.items, self.item_features = self.items[focal], self.item_features[focal]    # scored: the focal products

        self.classifier = xgboost.XGBClassifier(
            n_estimators=N_TREES, max_depth=TREE_DEPTH, learning_rate=LEARNING_RATE,
            subsample=ROW_SAMPLE, colsample_bytree=COLUMN_SAMPLE, eval_metric="logloss",
            early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbosity=0,
            random_state=self.seed, n_jobs=-1)
        self.classifier.fit(X, y, eval_set=[(X_validation, y_validation)], verbose=False)
        trees = self.classifier.get_booster().num_boosted_rounds()
        self.training_log = {"steps": trees, "best_step": int(self.classifier.best_iteration) + 1,
                             "budget": N_TREES, "stopped_early": trees < N_TREES}
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        n_items = len(self.items)
        if self.too_small:
            return np.random.RandomState(self.seed).rand(len(user_ids), n_items)

        owned = history_matrix(user_ids, history, self.items)
        user_features = np.asarray(owned @ self.item_features, dtype=np.float32)
        users_per_batch = max(1, ROWS_PER_PREDICTION_BATCH // n_items)
        scores = np.empty((len(user_ids), n_items))
        for start in range(0, len(user_ids), users_per_batch):
            block = user_features[start:start + users_per_batch]
            features = np.hstack([np.repeat(block, n_items, axis=0),
                                  np.tile(self.item_features, (len(block), 1))]).astype(np.float32)
            probability = self.classifier.predict_proba(features)[:, 1]
            scores[start:start + len(block)] = probability.reshape(len(block), n_items)
        return scores
