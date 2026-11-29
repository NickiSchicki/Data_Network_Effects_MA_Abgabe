"""Training sets for the experiments. A "cell" is one training set: the
interactions of some network users, and nothing else. The cohort's history
is never in it (rule B): the models get it as the query when they score.

E1 and E6 vary how many network users take part (growth paths).
E2 varies how a fixed volume is split between users (compositions); E2c
takes the same volume from genuine light users (exactly 5 interactions).
E4 varies how old the data are (windows), at a fixed volume and breadth.
E4b deletes everything older than a date from the full network.

Every random draw starts from a list sorted by a unique key, so the result
depends only on the seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- E1, E6
def growth_path(network: np.ndarray, seed: int) -> np.ndarray:
    """One random ordering of the network users. A network of n users is
    the first n of this ordering, so every smaller network is part of every
    larger one (the networks are nested)."""
    users = np.sort(np.asarray(network))
    return np.random.RandomState(seed).permutation(users)


def network_size(fraction: float, network: np.ndarray) -> int:
    """Number of network users at a fraction of the full network."""
    return int(round(fraction * len(network)))


def growth_cell(train: pd.DataFrame, path: np.ndarray, n_users: int) -> pd.DataFrame:
    """Training set: all interactions of the first n_users of the growth path."""
    return train[train.user_id.isin(set(path[:n_users]))]


# ---------------------------------------------------------------- E2
def composition_pool(train: pd.DataFrame, network: np.ndarray, min_depth: int,
                     max_depth: int | None = None) -> np.ndarray:
    """Network users with at least min_depth (and at most max_depth) training
    interactions, sorted. Both compositions of a design draw from the same
    pool, so the kind of user stays the same; only how many users and how
    much of each changes. E2c's pool is the users with exactly 5
    interactions (min_depth = max_depth = 5): genuine light users."""
    depth = train.user_id.value_counts()
    in_network = set(network)
    chosen = depth[(depth >= min_depth) & (depth <= (max_depth if max_depth is not None else depth.max()))]
    eligible = [user for user in chosen.index if user in in_network]
    return np.sort(np.asarray(eligible))


def composition_cell(train: pd.DataFrame, pool: np.ndarray,
                     n_users: int, depth: int, seed: int) -> pd.DataFrame:
    """Training set with exactly n_users × depth network interactions: the
    first n_users of a random order of the pool, each with depth of their
    interactions, chosen at random.

    Both random orders (of the users, and of each user's interactions) are
    drawn once per seed, independent of n_users and depth. So for one draw,
    the users of a narrow composition are part of the broad one, and a user's
    5 interactions are part of their 10 and 20.
    """
    rng = np.random.RandomState(seed)
    user_order = rng.permutation(np.sort(pool))
    chosen = set(user_order[:n_users])

    pool_rows = train[train.user_id.isin(set(pool))].sort_values(["user_id", "item_id"])
    pool_rows = pool_rows.assign(random_key=rng.rand(len(pool_rows)))
    chosen_rows = pool_rows[pool_rows.user_id.isin(chosen)]
    sampled = (chosen_rows.sort_values(["user_id", "random_key"])
                          .groupby("user_id").head(depth)
                          .drop(columns="random_key"))
    return sampled.reset_index(drop=True)


# ---------------------------------------------------------------- E4
def window_bounds(end: str, months: int) -> tuple[int, int]:
    """Start and end of a window in milliseconds; the end is not included."""
    end_time = pd.Timestamp(end)
    start_time = end_time - pd.DateOffset(months=months)
    return start_time.value // 10**6, end_time.value // 10**6


def window_rows(train: pd.DataFrame, network: np.ndarray, end: str, months: int) -> pd.DataFrame:
    """All network interactions inside one window, sorted by a unique key."""
    start_ms, end_ms = window_bounds(end, months)
    inside = train[(train.timestamp >= start_ms) & (train.timestamp < end_ms)
                   & train.user_id.isin(set(network))]
    return inside.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)


def window_pool(train: pd.DataFrame, network: np.ndarray, end: str, months: int, depth: int) -> np.ndarray:
    """Network users with at least `depth` interactions inside the window,
    sorted: the users a window cell can draw from."""
    return composition_pool(window_rows(train, network, end, months), network, depth)


def window_cell(train: pd.DataFrame, network: np.ndarray, end: str, months: int,
                n_users: int, depth: int, seed: int) -> pd.DataFrame:
    """Training set with exactly n_users × depth network interactions from
    one window: the E2 composition cell, built inside the window (one code
    path). Every window gives the same volume at the same breadth, so the
    windows differ only in the age of their data (DESIGN.md Section 9).
    """
    rows = window_rows(train, network, end, months)
    pool = composition_pool(rows, network, depth)
    return composition_cell(rows, pool, n_users, depth, seed)


# ---------------------------------------------------------------- E4b
def deletion_cell(train: pd.DataFrame, network: np.ndarray, delete_before: str) -> pd.DataFrame:
    """Training set: every network interaction from `delete_before` on, that
    is the full network after deleting everything older (DESIGN.md Section
    10). The same in every draw; the draws vary only the models' own
    randomness."""
    since_ms = pd.Timestamp(delete_before).value // 10**6
    return train[(train.timestamp >= since_ms) & train.user_id.isin(set(network))]
