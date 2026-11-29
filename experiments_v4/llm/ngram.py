"""Byte n-gram models: the unigram and n-gram rungs of the E3 ladder.

WHAT IT IS
    An n-gram model of order n predicts the next byte from the n − 1 bytes
    before it, by counting how often each continuation followed those bytes
    in the training text. Order 1 (the unigram) ignores the context and
    predicts every byte by its overall frequency: the language-model analogue
    of `popularity` on Amazon.

WHERE OTHER AUTHORS' DATA ENTER
    Only through the counts: every byte sequence in the training stream adds
    one to its count. Nothing is learned beyond counting.

HOW COUNTS BECOME PROBABILITIES (Witten-Bell interpolation)
    A context seen often gives reliable counts; a context seen rarely does
    not, and an unseen continuation would get probability zero (an infinite
    loss). Witten-Bell mixes each order with the next lower one:

        P_n(w | h) = (c(h, w) + T(h) · P_{n−1}(w | h')) / (c(h) + T(h))

    c(h, w): how often byte w followed context h; c(h): how often h was
    followed by anything; T(h): how many different bytes followed h; h' is h
    without its oldest byte. The more different continuations a context has
    seen, the more weight goes to the shorter context. Below order 1 stands
    the uniform guess 1/256, so every byte keeps a probability above zero.
    A context never seen in training is skipped (the lower order decides).
    (Witten and Bell 1991; Chen and Goodman 1999, Section 2.5, Eq. 8.)

SETTINGS
    Orders 3 to 8 are candidates (settings.NGRAM_ORDERS). The order is chosen
    once, on the validation text, at the full network of draw 101, before any
    cohort author is scored. 8 is the upper limit: eight bytes fit into one
    64-bit integer, so a byte sequence is one number and counting is sorting.

THE SEPARATOR
    The separator token (256) is counted as byte 0, which never occurs in the
    cleaned text (checked in notebooks/llm/00_prepare.ipynb), so it stays
    distinguishable. The model therefore predicts one of 256 symbols, the
    transformer one of 257; both give proper probabilities for the same
    sequence of bytes, so their losses are comparable.

SCORED BYTES
    The same as for the transformer: every byte of an author's stream except
    the first. The n-gram looks back up to n − 1 bytes, also across the
    512-byte windows the transformer is scored in.

RANDOMNESS
    None. The same training stream gives the same counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tokenizer import DOC_SEP

UNIFORM = 1.0 / 256


def as_bytes(tokens: np.ndarray) -> np.ndarray:
    """Token ids 0..256 -> bytes 0..255, with the separator as byte 0."""
    tokens = np.asarray(tokens)
    if np.any(tokens == 0):
        raise ValueError("byte 0 occurs in the text; it is reserved for the separator")
    out = tokens.copy()
    out[out == DOC_SEP] = 0
    return out.astype(np.uint8)


def gram_keys(stream: np.ndarray, order: int) -> np.ndarray:
    """Every run of `order` consecutive bytes as one 64-bit number, newest
    byte in the lowest 8 bits. Entry j belongs to the run ending at byte
    j + order − 1. Shifting a key right by 8 bits gives its context."""
    length = len(stream) - order + 1
    keys = np.zeros(max(length, 0), dtype=np.uint64)
    if length <= 0:
        return keys
    for back in range(order):
        keys |= stream[order - 1 - back: len(stream) - back].astype(np.uint64) << np.uint64(8 * back)
    return keys


def lookup(sorted_keys: np.ndarray, values: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """values[k] for every query equal to sorted_keys[k]; 0 where absent."""
    position = np.searchsorted(sorted_keys, queries)
    position = np.minimum(position, len(sorted_keys) - 1)
    found = sorted_keys[position] == queries
    return np.where(found, values[position], 0)


class NGram:
    """Byte n-gram model with Witten-Bell interpolation. order = 1 is the unigram."""

    def __init__(self, order: int):
        if not 1 <= order <= 8:
            raise ValueError("order must be between 1 and 8")
        self.order = order

    def fit(self, tokens: np.ndarray) -> "NGram":
        """Count every run of 1 to `order` bytes in the training stream."""
        stream = as_bytes(tokens)
        self.tables = []
        for order in range(1, self.order + 1):
            grams, counts = np.unique(gram_keys(stream, order), return_counts=True)
            contexts, first = np.unique(grams >> np.uint64(8), return_index=True)
            self.tables.append({
                "grams": grams,                                      # every seen run (h, w)
                "counts": counts,                                    # c(h, w)
                "contexts": contexts,                                # every seen context h
                "context_counts": np.add.reduceat(counts, first),    # c(h)
                "context_types": np.diff(np.append(first, len(grams))),  # T(h)
            })
        return self

    def probabilities(self, streams: list[np.ndarray], order: int | None = None) -> list[np.ndarray]:
        """For each stream: P(byte i | the bytes before it) for every byte i
        except the first. The streams are scored separately (no context
        crosses from one into the next), in one pass for speed. order may be
        lower than the fitted order (used to choose the order)."""
        order = order or self.order
        lengths = np.array([len(s) for s in streams])
        stream = np.concatenate([as_bytes(s) for s in streams])
        # index of every byte within its own stream
        within = np.arange(len(stream)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        positions = np.flatnonzero(within >= 1)
        p = np.full(len(positions), UNIFORM)
        for n in range(1, order + 1):
            table = self.tables[n - 1]
            usable = within[positions] >= n - 1               # enough bytes before i, in its own stream
            keys = np.zeros(len(positions), dtype=np.uint64)
            keys[usable] = gram_keys(stream, n)[positions[usable] - (n - 1)]
            contexts = keys >> np.uint64(8)
            c_h = lookup(table["contexts"], table["context_counts"], contexts)
            t_h = lookup(table["contexts"], table["context_types"], contexts)
            c_hw = lookup(table["grams"], table["counts"], keys)
            seen = usable & (c_h > 0)
            p = np.where(seen, (c_hw + t_h * p) / np.maximum(c_h + t_h, 1), p)
        return np.split(p, np.cumsum(lengths - 1)[:-1])

    def mean_nll(self, tokens: np.ndarray, order: int | None = None) -> float:
        """Mean loss per byte (nats) of one stream, every byte after the first scored once."""
        return float(-np.log(self.probabilities([tokens], order)[0]).mean())

    def score_authors(self, streams: dict[int, np.ndarray]) -> "pd.DataFrame":
        """One row per author: mean loss per byte and the number of scored bytes
        (the same columns as train.score_authors)."""
        authors = sorted(streams)
        probabilities = self.probabilities([streams[a] for a in authors])
        return pd.DataFrame({"author_id": authors,
                             "nll": [float(-np.log(p).mean()) for p in probabilities],
                             "n_bytes": [len(p) for p in probabilities]})
