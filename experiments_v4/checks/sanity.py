"""Sanity checks on the real prepared data and on the stored results.

Each check says in one sentence what it guarantees and why that matters.
The checks on the data and on the growth paths run over every domain whose
prepared data exist, the composition and window checks over Video Games,
and the checks on results over every stored E1 and E6 cell. Checks on
results only look at what has been computed so far.

    python checks/sanity.py

Run from experiments_v4/. Prints one line per check; exits with an error
if any check fails.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3_DIR))

import metrics
from amazon import cells, evaluate, prepare, run, settings

results_of_checks = []


def check(name: str, why: str, passed: bool, detail: str = "") -> None:
    results_of_checks.append(passed)
    status = "ok    " if passed else "FAILED"
    print(f"[{status}] {name}")
    print(f"         why: {why}")
    if detail:
        print(f"         {detail}")


def per_domain(values: dict) -> str:
    """One value per domain, in one line."""
    parts = []
    for domain, value in values.items():
        if isinstance(value, bool):
            parts.append(f"{domain} {'ok' if value else 'FAILED'}")
        elif isinstance(value, int):
            parts.append(f"{domain} {value:,}")
        else:
            parts.append(f"{domain} {value}")
    return ", ".join(parts)


cutoff_ms = pd.Timestamp(settings.CUTOFF).value // 10**6
EXPERIMENT_OF = {domain: "E1" if domain == settings.PRIMARY_DOMAIN else "E6" for domain in settings.ALL_DOMAINS}

data = {}
for domain in settings.ALL_DOMAINS:
    if (settings.PREPARED_DIR / domain / "validation.parquet").exists():
        data[domain] = prepare.load_prepared(domain)
    else:
        print(f"[skip  ] {domain}: not prepared yet (no validation.parquet)")
primary = data[settings.PRIMARY_DOMAIN]
fixed_users = {domain: set(d.cohort.user_id) | set(d.validation.user_id) for domain, d in data.items()}
# the network sizes of E1; E6 grows through the same numbers of users
sizes = [cells.network_size(fraction, primary.network) for fraction in settings.FRACTIONS]

# ---------------------------------------------------------------- data
after_cutoff = {domain: int((d.train.timestamp >= cutoff_ms).sum()) for domain, d in data.items()}
check("no training interaction lies after the cutoff",
      "the models must never see the future they are tested on",
      all(n == 0 for n in after_cutoff.values()), "rows after the cutoff: " + per_domain(after_cutoff))

leaked = {}
for domain, d in data.items():
    pairs = set(zip(d.history.user_id, d.history.item_id))
    leaked[domain] = sum((user, target) in pairs for user, target in zip(d.cohort.user_id, d.cohort.target_item))
check("no cohort user's target is in their own history",
      "a target the model has already seen in the query would be a repeat, not a prediction",
      all(n == 0 for n in leaked.values()), "users affected: " + per_domain(leaked))

unknown = {domain: int((~d.cohort.target_item.isin(set(d.catalog))).sum()) for domain, d in data.items()}
check("every target is a product of the catalogue",
      "a product no model knows cannot be ranked fairly",
      all(n == 0 for n in unknown.values()), "targets outside the catalogue: " + per_domain(unknown))


def strata_ok(users: pd.DataFrame, train: pd.DataFrame, n_per_stratum: int) -> bool:
    depth = train.user_id.value_counts()
    for stratum in settings.STRATA:
        members = users[users.stratum == stratum]
        if len(members) != n_per_stratum:
            return False
        if not prepare.in_stratum(depth.loc[members.user_id], stratum).all():
            return False
    return True


cohort_strata = {domain: strata_ok(d.cohort, d.train, settings.N_PER_STRATUM) for domain, d in data.items()}
check(f"the cohort is {settings.N_PER_STRATUM:,} users per stratum ({', '.join(settings.STRATA)}), "
      "recounted from the training data",
      "H5 compares the strata; a user in the wrong stratum would be compared with the wrong users",
      all(cohort_strata.values()), per_domain(cohort_strata))

validation_strata = {domain: strata_ok(d.validation, d.train, settings.N_VALIDATION_PER_STRATUM)
                     and not (set(d.validation.user_id) & set(d.cohort.user_id)) for domain, d in data.items()}
check(f"the validation users are {settings.N_VALIDATION_PER_STRATUM} per stratum and none of them is in the cohort",
      "the stopping signal must come from users who are neither evaluated nor trained on",
      all(validation_strata.values()), per_domain(validation_strata))

core = {}
for domain, d in data.items():
    per_user = d.train.user_id.value_counts()
    per_item = d.train.item_id.value_counts()
    repeated_pairs = int(d.train.duplicated(["user_id", "item_id"]).sum())
    core[domain] = bool(per_user.min() >= settings.K_CORE and per_item.min() >= settings.K_CORE
                        and repeated_pairs == 0)
check(f"the training data is a {settings.K_CORE}-core: every user and every product has at least "
      f"{settings.K_CORE} interactions, and every (user, product) pair occurs once",
      "the filter decides who forms the network and which products form the catalogue",
      all(core.values()), per_domain(core))

# ---------------------------------------------------------------- rule B and the growth paths
nested, no_fixed, repeatable, cell_clean = {}, {}, {}, {}
for domain, d in data.items():
    nested[domain] = no_fixed[domain] = repeatable[domain] = cell_clean[domain] = True
    for draw in settings.DRAW_SEEDS:
        path = cells.growth_path(d.network, draw)
        previous = set()
        for n_users in sizes:
            users = set(path[:n_users])
            nested[domain] = nested[domain] and previous <= users
            no_fixed[domain] = no_fixed[domain] and not (users & fixed_users[domain])
            previous = users
        repeatable[domain] = repeatable[domain] and np.array_equal(path, cells.growth_path(d.network, draw))
    for n_users in (sizes[0], sizes[-1]):
        cell = cells.growth_cell(d.train, cells.growth_path(d.network, settings.DRAW_SEEDS[0]), n_users)
        cell_clean[domain] = cell_clean[domain] and not (set(cell.user_id) & fixed_users[domain]) \
            and cell.user_id.nunique() == n_users
check("growth paths are nested", "a larger network must contain the smaller one, "
      "so that the only change is the added users", all(nested.values()), per_domain(nested))
check("no cohort or validation user is ever in a network",
      "the three fixed groups never mix: the cohort is evaluated, the validation users stop the training, "
      "only the network grows", all(no_fixed.values()), per_domain(no_fixed))
check("a training set holds the network users' interactions and nothing else (rule B)",
      "the cohort's history is the query, never training data; what a model learns, it learns from others",
      all(cell_clean.values()), per_domain(cell_clean))
check("the same draw gives the same network every time", "every model of a cell must see the same training set",
      all(repeatable.values()), per_domain(repeatable))

# ---------------------------------------------------------------- masking
masking_ok, masking_detail = True, {}
for domain, d in data.items():
    files = sorted((run.RESULTS_DIR / "amazon" / EXPERIMENT_OF[domain] / domain).rglob("*.csv.gz"))
    if not files:
        masking_detail[domain] = "no stored cell yet"
        continue
    catalog = set(d.catalog)
    expected = np.array([len(catalog) - len(m & catalog) for m in evaluate.masked_products(d.cohort, d.history)])
    stored = pd.read_csv(files[0]).set_index("user_id").n_candidates.reindex(d.cohort.user_id).to_numpy()
    same = bool((stored == expected).all())
    masking_ok = masking_ok and same
    masking_detail[domain] = f"{files[0].parent.name}/{files[0].name}" if same else "MISMATCH"
check("own history and other future purchases are left out when ranking",
      "a model must not be rewarded for recommending what the user already has, "
      "nor punished for ranking a real later purchase above the target",
      masking_ok, "checked against " + per_domain(masking_detail))

# ---------------------------------------------------------------- E2 compositions (Video Games)
all_exact, all_nested, from_pool = True, True, True
for name, design in settings.E2_DESIGNS.items():
    pool = cells.composition_pool(primary.train, primary.network, design["pool_min_depth"])
    previous_users = None
    for n_users, depth in design["compositions"]:
        cell = cells.composition_cell(primary.train, pool, n_users, depth, settings.DRAW_SEEDS[0])
        per_user = cell.user_id.value_counts()
        all_exact = all_exact and len(cell) == design["volume"] and (per_user == depth).all()
        from_pool = from_pool and set(cell.user_id) <= set(pool)
        users = set(cell.user_id)
        if previous_users is not None:
            all_nested = all_nested and users <= previous_users
        previous_users = users
check("E2 cells hold exactly the volume, with exactly the depth per user",
      "the compositions may differ only in how the same amount of data is split", all_exact)
check("E2 users come from the pool, and narrow compositions are part of broad ones",
      "the kind of user stays the same across compositions", from_pool and all_nested)

light_pool = cells.composition_pool(primary.train, primary.network, settings.K_CORE, settings.K_CORE)
light_cell = cells.composition_cell(primary.train, light_pool, settings.E2C_LIGHT_USERS, settings.K_CORE, settings.DRAW_SEEDS[0])
light_depth = primary.train.user_id.value_counts().loc[light_cell.user_id.unique()]
check(f"E2c holds the volume of E2a from users with exactly {settings.K_CORE} interactions, their whole history",
      "the newcomer arm must hold the same amount of data as the regulars it is compared with",
      len(light_cell) == settings.E2_DESIGNS["E2a"]["volume"] and bool((light_depth == settings.K_CORE).all())
      and set(light_cell.user_id) <= set(light_pool), f"{len(light_cell):,} interactions from {light_cell.user_id.nunique():,} users")

# ---------------------------------------------------------------- E4 windows (Video Games)
volume = settings.E4_USERS * settings.E4_DEPTH
exact, inside, from_pool, pool_sizes = True, True, True, []
for end in settings.E4_WINDOW_ENDS:
    pool = cells.window_pool(primary.train, primary.network, end, settings.E4_WINDOW_MONTHS, settings.E4_DEPTH)
    cell = cells.window_cell(primary.train, primary.network, end, settings.E4_WINDOW_MONTHS,
                             settings.E4_USERS, settings.E4_DEPTH, settings.DRAW_SEEDS[0])
    start_ms, end_ms = cells.window_bounds(end, settings.E4_WINDOW_MONTHS)
    per_user = cell.user_id.value_counts()
    exact = exact and len(cell) == volume and len(per_user) == settings.E4_USERS and bool((per_user == settings.E4_DEPTH).all())
    inside = inside and bool(cell.timestamp.between(start_ms, end_ms - 1).all())
    from_pool = from_pool and set(cell.user_id) <= set(pool) and len(pool) >= settings.E4_USERS
    pool_sizes.append(len(pool))
check(f"E4 windows give the same volume at the same breadth ({settings.E4_USERS:,} users × {settings.E4_DEPTH}), all from inside the window",
      "the windows may differ only in the age of their data, not in volume or composition",
      exact and inside, f"volume {volume:,}")
check("E4 window users come from the window's pool, which holds enough users in every window",
      "a user with fewer interactions in the window than the depth cannot give that many",
      from_pool, f"pool sizes {pool_sizes}")

# ---------------------------------------------------------------- E4b deletion (Video Games)
cuts_ok, cut_sizes = True, []
for date in settings.E4B_DELETE_BEFORE:
    cell = cells.deletion_cell(primary.train, primary.network, date)
    since_ms = pd.Timestamp(date).value // 10**6
    kept = primary.network_train[primary.network_train.timestamp >= since_ms]
    cuts_ok = cuts_ok and len(cell) == len(kept) and bool((cell.timestamp >= since_ms).all()) and set(cell.user_id) <= set(primary.network)
    cut_sizes.append(len(cell))
check("E4b cells hold every network interaction from the deletion date on, and nothing older",
      "E4b measures what deleting old data costs; a stray older row or a missing newer one would blur that",
      cuts_ok, f"sizes {cut_sizes}")

# ---------------------------------------------------------------- E7 transfer cells (Video Games + Toys, draw 101)
from amazon import transfer
foreign = transfer.load_foreign(settings.OTHER_DOMAINS[0])
path_101 = cells.growth_path(primary.network, settings.DRAW_SEEDS[0])
n_base = cells.network_size(settings.E7_BASES[0], primary.network)
base = cells.growth_cell(primary.train, path_101, n_base)
bridge = transfer.bridge_users(path_101[:n_base], foreign)
foreign_rows = transfer.foreign_histories(foreign, bridge, 1.0, settings.DRAW_SEEDS[0])
e7_cell = transfer.transfer_cell(base, foreign_rows)
fixed_users = set(primary.cohort.user_id) | set(primary.validation.user_id)
is_foreign = e7_cell.item_id.str.startswith(settings.OTHER_DOMAINS[0] + ":")
own_part = e7_cell[~is_foreign].sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True)
check("an E7 cell is the E1 cell plus the bridge users' foreign histories, foreign products namespaced and outside the catalogue",
      "the foreign rows must add to the base, never replace or leak into what is ranked",
      own_part.equals(base.sort_values(["timestamp", "user_id", "item_id"]).reset_index(drop=True))
      and not set(e7_cell.item_id[is_foreign]) & set(primary.catalog)
      and set(e7_cell.user_id[is_foreign]) <= set(bridge),
      f"{len(bridge):,} bridge users, {int(is_foreign.sum()):,} foreign rows")
check("no cohort or validation user's foreign history is in an E7 cell",
      "the question is about other users' data; a cohort user's own foreign history would be their own data",
      not set(e7_cell.user_id) & fixed_users)
reference_n = transfer.reference_size(primary.train, path_101, len(e7_cell))
reference = cells.growth_cell(primary.train, path_101, reference_n)
check("the H6b reference is the E1-style cell closest in volume to base plus foreign",
      "H6b compares foreign data against own data of the same volume",
      abs(len(reference) - len(e7_cell)) <= primary.train.user_id.value_counts().max(),
      f"{reference_n:,} users, {len(reference):,} rows for {len(e7_cell):,}")
n_small = cells.network_size(settings.E7B_BASE, primary.network)
small = cells.growth_cell(primary.train, path_101, n_small)
foreign_only = transfer.foreign_only_users(foreign, primary.train)
e7b_ok = True
for multiple in settings.E7B_FOREIGN_MULTIPLES:
    volume = int(round(multiple * len(small)))
    rows = transfer.foreign_until_volume(foreign, transfer.bridge_users(path_101[:n_small], foreign), foreign_only, volume, settings.DRAW_SEEDS[0])
    e7b_ok = e7b_ok and len(rows) == volume and not set(rows.user_id) & set(primary.train.user_id) - set(path_101[:n_small])
check("E7b foreign volumes are exact multiples of the small base's own volume, from its bridge users and foreign-only users",
      "the market-entry curve is read against the own volume; a user with another Video Games history would be a third kind",
      e7b_ok, f"base {len(small):,} rows, multiples {settings.E7B_FOREIGN_MULTIPLES}")

# ---------------------------------------------------------------- twotower_v2: the batched sampling against the row-by-row reference
from amazon.models import neural
import torch
toy_rng = np.random.default_rng(0)
n_items, batch = 60, 200
forbidden_rows = [np.sort(toy_rng.choice(n_items, size=toy_rng.integers(1, 12), replace=False)) for _ in range(batch)]
forbidden = neural.forbidden_matrix(forbidden_rows, n_items)
targets = torch.from_numpy(toy_rng.integers(0, n_items, batch))
mask_fast = neural.in_batch_mask(targets, forbidden).numpy()
mask_explicit = neural.in_batch_mask_explicit(targets, forbidden_rows).numpy()
tiers = [np.arange(t, n_items, 3) for t in range(3)]
pool_of_row = toy_rng.integers(0, 3, batch)
counts = np.zeros((batch, n_items))
never_owned, in_pool = True, True
for _ in range(200):
    negatives = neural.draw_negatives_batch(toy_rng, 8, n_items, forbidden)
    hard = neural.draw_negatives_batch(toy_rng, 8, n_items, forbidden, tiers, pool_of_row)
    for i in range(batch):
        never_owned = never_owned and not (set(negatives[i]) | set(hard[i])) & set(forbidden_rows[i])
        in_pool = in_pool and set(hard[i]) <= set(tiers[pool_of_row[i]])
    np.add.at(counts, (np.repeat(np.arange(batch), 8), negatives.ravel()), 1)
allowed = np.ones((batch, n_items), dtype=bool)
for i, f in enumerate(forbidden_rows):
    allowed[i, f] = False
expected = 200 * 8 / allowed.sum(axis=1, keepdims=True)                  # per row: every allowed product equally likely
pooled = (counts / expected * allowed).sum(axis=0) / allowed.sum(axis=0)  # per product, pooled over the rows that allow it
spread = float(np.abs(pooled - 1).max())
check("twotower_v2 draws its negatives for a whole batch exactly as the row-by-row reference does",
      "a faster draw must not change what the model learns: never an owned product, hard negatives from the target's tier, "
      "every allowed product equally likely, and the in-batch mask identical",
      bool((mask_fast == mask_explicit).all()) and never_owned and in_pool and spread < 0.1,
      f"mask identical, {int(mask_fast.sum())} masked pairs; largest relative deviation of a product from uniform {spread:.3f}")

# ---------------------------------------------------------------- results (E1 and E6)
random_detail, random_ok, complete_detail, complete_ok, tfidf_ok = {}, True, {}, True, None
for domain, d in data.items():
    stored = run.load_results(EXPERIMENT_OF[domain], domain)
    if stored.empty:
        continue
    stored["auc"] = metrics.auc(stored["rank"], stored["n_candidates"])
    random_cells = stored[stored.platform == "random"].groupby(["n_users", "draw"]).auc.mean()
    if len(random_cells):
        random_ok = random_ok and bool(random_cells.between(0.47, 0.53).all())
        random_detail[domain] = f"{len(random_cells)} cells, mean AUC {random_cells.min():.3f} to {random_cells.max():.3f}"
    tfidf = stored[stored.platform == "tfidf_content"]
    if len(tfidf):
        per_draw = tfidf.groupby(["draw", "user_id"])["rank"].nunique()
        tfidf_ok = bool((per_draw == 1).all())
    complete = stored.groupby(["platform", "n_users", "draw"]).user_id.nunique()
    complete_ok = complete_ok and bool((complete == len(d.cohort)).all())
    complete_detail[domain] = f"{len(complete)} cells"
if random_detail:
    check("random stays at AUC 0.5 at every network size",
          "if a model that knows nothing gained from the network, the evaluation itself would be biased",
          random_ok, per_domain(random_detail))
if tfidf_ok is not None:
    check("tfidf_content gives the same ranks at every network size",
          "it never looks at other users, so a growing network must not change it", tfidf_ok)
if complete_detail:
    check(f"every stored E1 and E6 cell has all {len(primary.cohort):,} cohort users",
          "a cell with missing users would bias the mean", complete_ok, "stored so far: " + per_domain(complete_detail))

logs = pd.concat([run.load_training_logs(EXPERIMENT_OF[domain], domain) for domain in data], ignore_index=True) \
    if data else pd.DataFrame()
if len(logs):
    within = bool((logs.steps <= logs.budget).all())
    at_ceiling = logs.groupby("platform").apply(lambda t: f"{int((~t.stopped_early).sum())} of {len(t)}").to_dict()
    check("no trained model ran past its step budget",
          "the budget is the same at every network size, so no cell trains longer because it is larger",
          within, "cells that reached the ceiling: " + per_domain(at_ceiling))

print()
print(f"{sum(results_of_checks)} of {len(results_of_checks)} checks passed")
if not all(results_of_checks):
    sys.exit(1)
