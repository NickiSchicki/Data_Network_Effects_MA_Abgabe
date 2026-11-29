"""A model that recommends by product descriptions instead of purchases: tfidf_content.
The class below starts with its model card.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .. import settings
from .base import Model, history_matrix

MAX_WORDS = 50_000
MIN_PRODUCTS_PER_WORD = 2

_vectors_cache: dict = {}     # the vectors do not depend on the training set


def as_text(value) -> str:
    """Metadata fields are strings, lists of strings or missing."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(str(part) for part in value if part is not None)
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value)


def product_texts(domain: str) -> pd.Series:
    """item_id -> title + description + features, one string per product."""
    path = settings.RAW_DATA_DIR / "meta" / f"meta_{domain}.parquet"
    meta = pd.read_parquet(path, columns=["parent_asin", "title", "description", "features"])
    text = (meta["title"].map(as_text) + " " + meta["description"].map(as_text)
            + " " + meta["features"].map(as_text))
    text = pd.Series(text.to_numpy(), index=meta["parent_asin"].to_numpy())
    return text[~text.index.duplicated(keep="first")]


class TfidfContent(Model):
    """tfidf_content: recommends products whose description resembles what the user has.

    What it does
        Every product becomes a vector of the words in its title, description and
        feature list (TF-IDF: a word weighs more if it is frequent in this
        product's text and rare overall). A user's profile is the average vector
        of their products; a product's score is how close its vector is to the
        profile (cosine).

    Where other users' data enter
        Nowhere. The vectors come from the product descriptions, built once from
        the full metadata file, never from interactions. Only the cohort user's
        own products shape their profile. So the model gives the same scores at
        every network size: own-data score 0, the anchor for H3.

    Settings and where they come from
        MAX_WORDS = 50,000              chosen in v2 (the model is new in v2), no tuning
        MIN_PRODUCTS_PER_WORD = 2       chosen in v2, no tuning
        English stop words removed      chosen in v2

    Randomness   none
    Cost         35 s for the largest Video Games cell (timed in v2 on the pod)
    Limits       needs product descriptions; only Video Games has its metadata in
                 this project, so the model does not run in other domains.
                 Products without a description are unknown to it and are ranked
                 like a random known product (amazon/evaluate.py).
    Reference    content-based filtering as in Adomavicius & Tuzhilin (2005),
                 thesis key adomaviciustuzhilin2005; TF-IDF weighting: Salton &
                 Buckley (1988), thesis key saltonbuckley1988
    Origin       experiments_v2 dne/models/exogenous.py @ 35c93b5, same logic
    """
    name = "tfidf_content"
    own_data_score = 0
    domain = settings.PRIMARY_DOMAIN

    def fit(self, network: pd.DataFrame) -> "TfidfContent":
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self.domain not in _vectors_cache:
            texts = product_texts(self.domain)
            items = np.sort(texts.index.to_numpy())
            vectorizer = TfidfVectorizer(max_features=MAX_WORDS, min_df=MIN_PRODUCTS_PER_WORD,
                                         lowercase=True, stop_words="english")
            vectors = vectorizer.fit_transform(texts.loc[items].to_numpy())   # unit length rows
            words = vectorizer.get_feature_names_out()                         # kept for display only
            _vectors_cache[self.domain] = (items, vectors, words)
        self.items, self.item_vectors, self.words = _vectors_cache[self.domain]
        return self      # `network` is not used: nothing is learned from interactions

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        owned = history_matrix(user_ids, history, self.items)

        # average vector of the user's products ...
        counts = np.asarray(owned.sum(axis=1)).ravel()
        inverse = np.divide(1.0, counts, out=np.zeros_like(counts), where=counts > 0)
        profiles = sparse.diags(inverse) @ owned @ self.item_vectors
        # ... scaled to unit length, so that the dot product is the cosine
        lengths = np.sqrt(np.asarray(profiles.multiply(profiles).sum(axis=1)).ravel())
        inverse_length = np.divide(1.0, lengths, out=np.zeros_like(lengths), where=lengths > 0)
        profiles = sparse.diags(inverse_length) @ profiles
        return np.asarray((profiles @ self.item_vectors.T).toarray(), dtype=float)
