"""E7 and E7b: data from another domain in the focal domain's training set.

The focal domain is Video Games. A training set of E7 is a Video Games
network (an E1 cell, the "base") plus the Toys or Movies histories of the
base's **bridge users**, the users who also bought in the foreign domain.
The foreign products carry their domain as a prefix in the item id, so
that any training set shows which rows are foreign; the cohort is still
ranked over the Video Games catalogue only, and the cohort's own foreign
histories are never in a training set (DESIGN.md Section 5).

    base      = cells.growth_cell(train, path, n_users)                 the E1 cell
    bridge    = bridge_users(path[:n_users], foreign)                   who also bought there
    foreign   = foreign_histories(foreign, bridge, share, seed)         their foreign rows
    cell      = transfer_cell(base, foreign)                            base plus foreign, in time order
    reference = cells.growth_cell(train, path, reference_size(train, path, len(cell)))
                                                                        own data of the same volume (H6b)

E7b (market entry) keeps a small base and adds foreign data of growing
size: the bridge users' foreign histories first, then foreign-only users
(users with no Video Games history at all) with their whole histories,
until the foreign volume is a multiple of the base's own volume.

Every random draw starts from a list sorted by a unique key, so the result
depends only on the seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings


def namespaced(domain: str, item_ids) -> np.ndarray:
    """Foreign item ids with their domain in front: "Toys_and_Games:B0...".
    The domains share no item id (checked 2026-10-23: none), so the prefix
    only makes the foreign rows recognisable."""
    return np.array([f"{domain}:{item}" for item in item_ids])


def load_foreign(domain: str) -> pd.DataFrame:
    """The foreign domain's training interactions, as 00_prepare wrote them
    (its own 5-core, before the cutoff), with namespaced item ids."""
    foreign = pd.read_parquet(settings.PREPARED_DIR / domain / "train.parquet")
    return foreign.assign(item_id=namespaced(domain, foreign.item_id))


def bridge_users(base_users, foreign: pd.DataFrame) -> np.ndarray:
    """The users of the base network who have a history in the foreign
    domain, sorted."""
    return np.array(sorted(set(base_users) & set(foreign.user_id)))


def foreign_histories(foreign: pd.DataFrame, users: np.ndarray, share: float, seed: int) -> pd.DataFrame:
    """The whole foreign histories of a random `share` of `users` (1.0 = all
    of them; 0.5 = a random half, drawn by the seed)."""
    users = np.sort(np.asarray(users))
    n_chosen = int(round(share * len(users)))
    chosen = set(np.random.RandomState(seed).permutation(users)[:n_chosen])
    return foreign[foreign.user_id.isin(chosen)]


def transfer_cell(base: pd.DataFrame, foreign_rows: pd.DataFrame) -> pd.DataFrame:
    """The base network plus the foreign rows, in time order (the sequence
    models read a user's products by time, whichever domain they are from)."""
    both = pd.concat([base, foreign_rows], ignore_index=True)
    return both.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)


def reference_size(train: pd.DataFrame, path: np.ndarray, target_volume: int) -> int:
    """How many users of the growth path hold, in their own Video Games
    data, the volume closest to `target_volume`: the E1-style cell that
    reaches base plus foreign with own data alone, the reference of H6b.
    Nested draws make it one more prefix of the same order."""
    depth = train.user_id.value_counts()
    cumulative = np.cumsum(depth.reindex(path).to_numpy())
    return int(np.argmin(np.abs(cumulative - target_volume))) + 1


# ---------------------------------------------------------------- E7b
def foreign_only_users(foreign: pd.DataFrame, focal_train: pd.DataFrame) -> np.ndarray:
    """Foreign users who have no Video Games training history at all, sorted."""
    return np.array(sorted(set(foreign.user_id) - set(focal_train.user_id)))


def foreign_until_volume(foreign: pd.DataFrame, bridge: np.ndarray, foreign_only: np.ndarray,
                         volume: int, seed: int) -> pd.DataFrame:
    """Exactly `volume` foreign interactions: the bridge users first, then
    the foreign-only users, each group in a random order, every user with
    their whole foreign history, until the volume is reached. Only the last
    user is cut, by a random choice of their interactions."""
    rng = np.random.RandomState(seed)
    order = np.concatenate([rng.permutation(np.sort(bridge)), rng.permutation(np.sort(foreign_only))])
    per_user = foreign.user_id.value_counts().reindex(order).to_numpy()
    covered = np.cumsum(per_user)
    if covered[-1] < volume:
        raise ValueError(f"the foreign domain holds {covered[-1]:,} interactions of these users, fewer than {volume:,}")
    last = int(np.searchsorted(covered, volume))            # the user with whom the volume is reached
    taken = foreign[foreign.user_id.isin(set(order[:last]))]
    missing = volume - len(taken)
    if missing > 0:
        rows = foreign[foreign.user_id == order[last]].sort_values(["timestamp", "item_id"])
        taken = pd.concat([taken, rows.iloc[np.sort(rng.choice(len(rows), size=missing, replace=False))]])
    return taken.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
