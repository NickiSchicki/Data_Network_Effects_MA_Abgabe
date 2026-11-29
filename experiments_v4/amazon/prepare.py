"""From raw Amazon reviews to the prepared data every experiment starts from.

The steps, in order:

1. load_reviews            one row per review: who, what, when
2. one_row_per_pair        a user reviewing the same item twice is one interaction
3. split_at_cutoff         before the cutoff = training, after = the future
4. k_core                  drop users and items with fewer than 5 interactions
5. target_candidates       who has a usable future interaction (a target)
6. draw_cohort             the fixed evaluation users: 1,000 per stratum
7. draw_validation_users   the users that tell the trained models when to stop (no target needed)
8. network_users           everyone else: the network that grows in the experiments

The notebook notebooks/amazon/00_prepare.ipynb calls these functions one at a
time and shows what each one keeps and removes.

Two rules hold throughout. Every random draw starts from a list sorted by a
unique key, so the result depends only on the seed (in v2 the result once
depended on the order a library returned rows). And the three fixed groups
never mix: a cohort or validation user is never in a network, and a cohort
user's history is never in a training set (rule B, DESIGN.md Section 3).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings


# ---------------------------------------------------------------- 1. load
def load_reviews(domain: str) -> pd.DataFrame:
    """All reviews of a domain, reduced to who (user_id), what (item_id) and
    when (timestamp, milliseconds since 1970).

    Every review counts as one interaction, whatever its rating: the
    construct is "what a user engaged with next", not "what they liked".
    """
    path = settings.RAW_DATA_DIR / f"raw_review_{domain}.parquet"
    reviews = pd.read_parquet(path, columns=["user_id", "parent_asin", "timestamp"])
    reviews = reviews.rename(columns={"parent_asin": "item_id"})
    return reviews


def load_item_titles(domain: str) -> pd.Series | None:
    """Item titles for display only (item_id -> title). Only Video Games has
    its metadata file in this project; for other domains this returns None."""
    path = settings.RAW_DATA_DIR / "meta" / f"meta_{domain}.parquet"
    if not path.exists():
        return None
    meta = pd.read_parquet(path, columns=["parent_asin", "title"])
    return meta.set_index("parent_asin")["title"]


# ---------------------------------------------------------------- 2. pairs
def one_row_per_pair(reviews: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (user, item): the earliest one.

    A user who reviews the same item twice has still interacted with it once.
    The earliest timestamp is kept because the interaction happened then.
    The sort by (timestamp, user_id, item_id) makes the result independent of
    the row order in the file.
    """
    ordered = reviews.sort_values(["timestamp", "user_id", "item_id"], kind="stable")
    pairs = ordered.drop_duplicates(["user_id", "item_id"], keep="first")
    return pairs.reset_index(drop=True)


# ---------------------------------------------------------------- 3. split
def split_at_cutoff(pairs: pd.DataFrame, cutoff: str = settings.CUTOFF):
    """Training data = everything before the cutoff, future = everything after."""
    cutoff_ms = pd.Timestamp(cutoff).value // 10**6
    before = pairs[pairs.timestamp < cutoff_ms].reset_index(drop=True)
    after = pairs[pairs.timestamp >= cutoff_ms].reset_index(drop=True)
    return before, after


# ---------------------------------------------------------------- 4. k-core
def k_core(train: pd.DataFrame, k: int = settings.K_CORE):
    """Remove users and items with fewer than k interactions, and repeat,
    because removing an item can push a user below k and the other way round.

    Applied to the training data only: whether a user or item survives must
    not depend on the future.

    Returns the remaining data and one row per round (what was left after it),
    so the notebook can show how the filter converges.
    """
    current = train
    rounds = []
    round_number = 0
    while True:
        round_number = round_number + 1
        interactions_per_user = current.user_id.value_counts()
        interactions_per_item = current.item_id.value_counts()
        user_ok = current.user_id.map(interactions_per_user) >= k
        item_ok = current.item_id.map(interactions_per_item) >= k
        keep = user_ok & item_ok
        current = current[keep]
        rounds.append({
            "round": round_number,
            "interactions": len(current),
            "users": current.user_id.nunique(),
            "items": current.item_id.nunique(),
            "removed_in_this_round": int((~keep).sum()),
        })
        if keep.all():
            break
    return current.reset_index(drop=True), pd.DataFrame(rounds)


# ---------------------------------------------------------------- 5. targets
def target_candidates(train: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    """Users who have a usable target: their first interaction after the
    cutoff with an item that (a) exists in the training data, so a model can
    rank it, and (b) is new to the user, so it is a real prediction and not a
    repeat of their own history.

    Returns one row per user: user_id, target_item, target_timestamp,
    train_depth (how many training interactions the user has).
    """
    known_items = set(train.item_id.unique())
    history = train.groupby("user_id").item_id.agg(set)
    depth = train.user_id.value_counts()

    usable = future[future.item_id.isin(known_items) & future.user_id.isin(depth.index)]
    usable = usable.sort_values(["timestamp", "user_id", "item_id"], kind="stable")

    is_new_to_user = []
    for user, item in zip(usable.user_id, usable.item_id):
        is_new_to_user.append(item not in history[user])
    new_items = usable[np.array(is_new_to_user, dtype=bool)]

    first = new_items.drop_duplicates("user_id", keep="first")
    candidates = pd.DataFrame({
        "user_id": first.user_id.to_numpy(),
        "target_item": first.item_id.to_numpy(),
        "target_timestamp": first.timestamp.to_numpy(),
    })
    candidates["train_depth"] = candidates.user_id.map(depth).to_numpy()
    return candidates


# ---------------------------------------------------------------- 6. cohort, 7. validation users
def in_stratum(depth: pd.Series, stratum: str) -> pd.Series:
    """True where a user's training depth falls into the stratum (settings.STRATA)."""
    smallest, largest = settings.STRATA[stratum]
    return (depth >= smallest) & ((depth <= largest) if largest is not None else True)


# The order in which the strata are drawn. Low history and warm come first,
# exactly as v3 drew them, so those 2,000 users are the v3 cohort; the
# middle stratum is new in v4 and comes last.
DRAW_ORDER = ["low_history", "warm", "middle"]


def draw_users(candidates: pd.DataFrame, n_per_stratum: int, seed: int) -> pd.DataFrame:
    """n_per_stratum users from every stratum, drawn at random from the
    candidates (users with a usable target).

    Every pool is sorted by (target_timestamp, user_id), a unique key, before
    drawing, so the draw depends only on the seed. Returns user_id, stratum,
    train_depth, target_item, target_timestamp, in the order of the draw.
    """
    rng = np.random.RandomState(seed)
    parts = []
    for stratum in DRAW_ORDER:
        pool = candidates[in_stratum(candidates.train_depth, stratum)]
        pool = pool.sort_values(["target_timestamp", "user_id"]).reset_index(drop=True)
        if len(pool) < n_per_stratum:
            raise ValueError(f"stratum {stratum} has {len(pool)} candidates, fewer than {n_per_stratum}")
        rows = rng.choice(len(pool), size=n_per_stratum, replace=False)
        parts.append(pool.iloc[rows].assign(stratum=stratum))
    drawn = pd.concat(parts, ignore_index=True)
    return drawn[["user_id", "stratum", "train_depth", "target_item", "target_timestamp"]]


def draw_cohort(candidates: pd.DataFrame, train: pd.DataFrame,
                future: pd.DataFrame) -> pd.DataFrame:
    """The fixed evaluation users: N_PER_STRATUM users per stratum.

    Each user also gets the list of their other future items: these are
    masked when ranking, so a model is not punished for ranking a real
    future purchase above the target.
    """
    cohort = draw_users(candidates, settings.N_PER_STRATUM, settings.COHORT_SEED)

    known_items = set(train.item_id.unique())
    target_of = dict(zip(cohort.user_id, cohort.target_item))
    cohort_future = future[future.user_id.isin(target_of.keys())
                           & future.item_id.isin(known_items)]
    future_items_of = cohort_future.groupby("user_id").item_id.agg(lambda s: sorted(set(s)))
    other_future = []
    for user in cohort.user_id:
        items = future_items_of.get(user, [])
        other_future.append([item for item in items if item != target_of[user]])
    cohort["other_future_items"] = other_future
    return cohort


def draw_validation_users(train: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """The validation users: N_VALIDATION_PER_STRATUM per stratum, drawn
    from all training users of the stratum who are not in the cohort.

    Their histories tell the trained models when to stop; they are never
    trained on and never evaluated, so they need no target (after the
    cohort, only 44 warm users with a target are left). The pools are sorted
    by user_id before drawing, so the draw depends only on the seed.
    """
    rng = np.random.RandomState(settings.COHORT_SEED + 1)
    depth = train.user_id.value_counts()
    users = pd.DataFrame({"user_id": np.sort(depth.index.to_numpy())})
    users["train_depth"] = users.user_id.map(depth).to_numpy()
    users = users[~users.user_id.isin(set(cohort.user_id))]
    parts = []
    for stratum in DRAW_ORDER:
        pool = users[in_stratum(users.train_depth, stratum)].reset_index(drop=True)
        rows = rng.choice(len(pool), size=settings.N_VALIDATION_PER_STRATUM, replace=False)
        parts.append(pool.iloc[rows].assign(stratum=stratum))
    return pd.concat(parts, ignore_index=True)[["user_id", "stratum", "train_depth"]]


# ---------------------------------------------------------------- 8. network
def network_users(train: pd.DataFrame, cohort: pd.DataFrame, validation: pd.DataFrame) -> np.ndarray:
    """All training users who are neither in the cohort nor validation
    users, sorted by user_id. The experiments draw their networks from this
    list."""
    fixed = set(cohort.user_id) | set(validation.user_id)
    users = np.sort(train.user_id.unique())
    return np.array([user for user in users if user not in fixed])


# ---------------------------------------------------------------- sensitivity
def cohort_on_other_core(cohort: pd.DataFrame, train: pd.DataFrame,
                         future: pd.DataFrame) -> pd.DataFrame:
    """The same cohort (users, strata, targets) on a training set filtered
    with a different k-core (the 3-core sensitivity, S1).

    Only two columns change: train_depth is counted in the new training set,
    and the other future items are listed again against its catalogue, so
    that every real later purchase the larger catalogue contains is masked,
    as in draw_cohort.
    """
    known_items = set(train.item_id.unique())
    target_of = dict(zip(cohort.user_id, cohort.target_item))
    cohort_future = future[future.user_id.isin(target_of.keys())
                           & future.item_id.isin(known_items)]
    future_items_of = cohort_future.groupby("user_id").item_id.agg(lambda s: sorted(set(s)))
    moved = cohort.copy()
    moved["train_depth"] = moved.user_id.map(train.user_id.value_counts()).to_numpy()
    moved["other_future_items"] = [[item for item in future_items_of.get(user, []) if item != target_of[user]]
                                   for user in moved.user_id]
    return moved


# ---------------------------------------------------------------- profile
def structural_profile(domain: str, train: pd.DataFrame, future: pd.DataFrame) -> dict:
    """The structural profile of a domain, for the description of the domains.

    - catalog size: number of items in the training data
    - turnover: share of post-cutoff interactions on items that do not exist
      in the training data (new products the platform cannot know yet)
    - density: share of all user-item cells that hold an interaction
    - mean depth: interactions per user
    - taste overlap: share of interactions on the 1 % most popular items
      (high = users like the same few items)
    """
    n_users = train.user_id.nunique()
    n_items = train.item_id.nunique()
    n_interactions = len(train)
    known_items = set(train.item_id.unique())
    turnover = 1.0 - future.item_id.isin(known_items).mean()

    popularity = train.item_id.value_counts()
    top_one_percent = max(1, int(round(0.01 * n_items)))
    taste_overlap = popularity.iloc[:top_one_percent].sum() / n_interactions

    return {
        "domain": domain,
        "interactions": n_interactions,
        "users": n_users,
        "catalog_size": n_items,
        "turnover": round(float(turnover), 3),
        "density": float(n_interactions / (n_users * n_items)),
        "mean_depth": round(n_interactions / n_users, 2),
        "taste_overlap": round(float(taste_overlap), 3),
    }


# ---------------------------------------------------------------- save and load
def save_prepared(domain: str, train: pd.DataFrame, cohort: pd.DataFrame,
                  validation: pd.DataFrame) -> None:
    """Write what every later step reads: the training data, the cohort and
    the validation users."""
    folder = settings.PREPARED_DIR / domain
    folder.mkdir(parents=True, exist_ok=True)
    train.to_parquet(folder / "train.parquet", index=False)
    cohort.to_parquet(folder / "cohort.parquet", index=False)
    validation.to_parquet(folder / "validation.parquet", index=False)


class Prepared:
    """The prepared data of one domain, as every run notebook uses it.

    train               all training interactions after the k-core (user_id, item_id, timestamp)
    cohort              the cohort users with their targets (one row per user)
    validation          the validation users (one row per user)
    history             the cohort's own training interactions: the query when they are scored
    validation_history  the validation users' training interactions: the stopping signal
    catalog             every product of the training data, sorted: what every target is ranked against
    network             the network users, sorted: what the experiments draw from
    network_train       the network users' training interactions: the largest possible training set
    """

    def __init__(self, domain: str):
        folder = settings.PREPARED_DIR / domain
        self.domain = domain
        self.train = pd.read_parquet(folder / "train.parquet")
        self.cohort = pd.read_parquet(folder / "cohort.parquet")
        self.validation = pd.read_parquet(folder / "validation.parquet")
        self.history = self.train[self.train.user_id.isin(set(self.cohort.user_id))].reset_index(drop=True)
        self.validation_history = self.train[self.train.user_id.isin(set(self.validation.user_id))].reset_index(drop=True)
        self.catalog = np.sort(self.train.item_id.unique())
        self.network = network_users(self.train, self.cohort, self.validation)
        self.network_train = self.train[self.train.user_id.isin(set(self.network))].reset_index(drop=True)


def load_prepared(domain: str) -> Prepared:
    """Read the prepared data of a domain (see Prepared for what is in it)."""
    return Prepared(domain)
