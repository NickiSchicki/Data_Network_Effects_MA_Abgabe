"""Training sets for the LLM experiments. A "cell" is one training set: text
from part of the network, as one byte stream, and nothing else. The cohort's
own text is never in it (rule B, DESIGN.md Section 3); the models are scored
on the cohort's text after the cutoff, which they have never seen.

E1 and E6 vary how many network authors take part (growth paths).
E2 varies how a fixed number of bytes is split between authors (compositions);
E2c takes the same volume from genuine light authors, whole text each.
E4 varies how old the text is (windows).

The same rules as on Amazon: every random draw starts from a list sorted by
a unique key, and smaller networks are part of larger ones. One addition:
every network author's text is capped at 65,000 bytes (prepare.author_stream),
except in E2, where the bytes per author are what the experiment varies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings
from .prepare import author_seed, author_stream, before_cutoff, texts_by_author


def network_texts(documents: pd.DataFrame, network: np.ndarray) -> pd.Series:
    """author_id -> the author's texts before the cutoff, for the whole
    network at once (built once per site, then reused by every cell)."""
    return texts_by_author(before_cutoff(documents), network)


def stream_of(authors, texts: pd.Series, draw_seed: int, cap: int) -> np.ndarray:
    """The given authors' capped streams, one after the other."""
    parts = [author_stream(texts[author], cap, author_seed(draw_seed, author)) for author in authors]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.uint16)


# ---------------------------------------------------------------- E1, E6
def growth_path(network: np.ndarray, seed: int) -> np.ndarray:
    """One random ordering of the network authors. A network of n authors is
    the first n of this ordering, so every smaller network is part of every
    larger one."""
    return np.random.RandomState(seed).permutation(np.sort(np.asarray(network)))


def network_size(fraction: float, network: np.ndarray) -> int:
    """Number of network authors at a fraction of the full network."""
    return int(round(fraction * len(network)))


def replication_sizes(primary_network: np.ndarray, replication_network: np.ndarray) -> list[int]:
    """E6 network sizes: the same numbers of authors as on the primary site,
    as far as the smaller replication site reaches, then its full network.
    (As on Amazon, only the site should differ, not the network size.)"""
    primary = [network_size(fraction, primary_network) for fraction in settings.FRACTIONS]
    reachable = [size for size in primary if size < len(replication_network)]
    return reachable + [len(replication_network)]


def growth_cell(texts: pd.Series, path: np.ndarray, n_authors: int, draw_seed: int) -> np.ndarray:
    """The first n_authors of the growth path, each capped at 65,000 bytes."""
    return stream_of(path[:n_authors], texts, draw_seed, settings.AUTHOR_CAP)


# ---------------------------------------------------------------- E2
def composition_pool(authors: pd.DataFrame, min_depth: int) -> np.ndarray:
    """Network authors with at least min_depth bytes before the cutoff,
    sorted. Both compositions of a design draw from the same pool, so the
    kind of author stays the same; only how many authors and how much of each
    changes."""
    eligible = authors[(authors.role == "network") & (authors.history_bytes >= min_depth)]
    return np.sort(eligible.author_id.to_numpy())


def composition_cell(texts: pd.Series, pool: np.ndarray,
                     n_authors: int, depth: int, draw_seed: int) -> np.ndarray:
    """Exactly n_authors × depth network bytes: the first n_authors of a
    random order of the pool, depth bytes each.

    For one draw, the authors of a narrow composition are part of the broad
    one, and an author's 25,000 bytes are the beginning of their 50,000.
    """
    order = np.random.RandomState(draw_seed).permutation(np.sort(pool))
    network_part = stream_of(order[:n_authors], texts, draw_seed, depth)
    if len(network_part) != n_authors * depth:
        raise ValueError(f"composition {n_authors} × {depth:,} holds {len(network_part):,} bytes")
    return network_part


def light_authors(authors: pd.DataFrame, max_bytes: int) -> np.ndarray:
    """Network authors with at most max_bytes of text before the cutoff,
    sorted: the pool of E2c."""
    eligible = authors[(authors.role == "network") & (authors.history_bytes <= max_bytes)]
    return np.sort(eligible.author_id.to_numpy())


def light_authors_cell(texts: pd.Series, pool: np.ndarray, volume: int, draw_seed: int) -> np.ndarray:
    """Exactly `volume` bytes from light authors: the pool in a random order,
    each author's whole text (far below the cap), until the volume is
    reached (the last author is cut there). The same rule as an E4 window."""
    return authors_until_volume(texts.loc[pool], volume, draw_seed)


# ---------------------------------------------------------------- E4
def window_start(end: str, months: int) -> str:
    """First day of a window that ends (exclusive) at `end`."""
    return str((pd.Timestamp(end) - pd.DateOffset(months=months)).date())


def window_texts(documents: pd.DataFrame, network: np.ndarray, end: str, months: int) -> pd.Series:
    """author_id -> the author's texts written inside one window, for the
    network authors who wrote anything there."""
    start = window_start(end, months)
    inside = documents[(documents.created >= start) & (documents.created < end)]
    return texts_by_author(inside, network)


def authors_until_volume(texts: pd.Series, volume: int, draw_seed: int) -> np.ndarray:
    """Exactly `volume` bytes: the given authors in a random order, each
    capped at 65,000 bytes, until the volume is reached (the last author is
    cut there). Used by the E4 windows and by E2c."""
    order = np.random.RandomState(draw_seed).permutation(np.sort(texts.index.to_numpy()))
    parts, total = [], 0
    for author in order:
        part = author_stream(texts[author], settings.AUTHOR_CAP, author_seed(draw_seed, author))
        parts.append(part)
        total += len(part)
        if total >= volume:
            break
    if total < volume:
        raise ValueError(f"these authors hold {total:,} bytes after the cap, fewer than {volume:,}")
    return np.concatenate(parts)[:volume]


def window_cell(texts: pd.Series, volume: int, draw_seed: int) -> np.ndarray:
    """Exactly `volume` bytes from one window (authors_until_volume on the
    window's texts)."""
    return authors_until_volume(texts, volume, draw_seed)


# ---------------------------------------------------------------- E4b
def texts_since(documents: pd.DataFrame, network: np.ndarray, delete_before: str) -> pd.Series:
    """author_id -> the author's texts before the cutoff written on or after
    `delete_before`, for the network authors who wrote anything then: the
    network after deleting everything older (DESIGN.md Section 10)."""
    kept = before_cutoff(documents)
    kept = kept[kept.created >= delete_before]
    return texts_by_author(kept, network)


def deletion_cell(texts_kept: pd.Series, draw_seed: int) -> np.ndarray:
    """The whole remaining network, built like the full E1 cell: every
    author in the draw's order, capped at 65,000 bytes."""
    authors = np.sort(texts_kept.index.to_numpy())
    return growth_cell(texts_kept, growth_path(authors, draw_seed), len(authors), draw_seed)
