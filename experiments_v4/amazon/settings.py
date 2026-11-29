"""Every choice of the Amazon instantiation, in one place.

Nothing in this file is computed. If a number in the thesis depends on a
choice, the choice is written down here, with the reason next to it
(DESIGN.md has the longer reasons and the dates).
"""
from pathlib import Path

# ---------------------------------------------------------------- folders
# experiments_v4/ sits inside 04_Code_and_Data/, next to the raw data.
V3_DIR = Path(__file__).resolve().parents[1]       # the name stays from v3; it is this folder
RAW_DATA_DIR = V3_DIR.parent / "data"
PREPARED_DIR = V3_DIR / "data" / "prepared"
TABLES_DIR = V3_DIR / "tables"
FIGURES_DIR = V3_DIR / "figures"

# ---------------------------------------------------------------- domains
# Video Games is the primary domain (H1–H5, H6 as the focal domain of the
# transfer). Toys and Movies are the other domains: the slim replication
# (robustness) and the foreign data of E7.
PRIMARY_DOMAIN = "Video_Games"
OTHER_DOMAINS = ["Toys_and_Games", "Movies_and_TV"]
ALL_DOMAINS = [PRIMARY_DOMAIN] + OTHER_DOMAINS

# ---------------------------------------------------------------- preparation
# Everything before the cutoff is training data, everything after it is the
# future we evaluate on. The models never see the future.
CUTOFF = "2022-01-01"

# Users and items with fewer than 5 training interactions are removed
# (repeated until stable). Below that, there is too little to learn from.
K_CORE = 5

# ---------------------------------------------------------------- the three fixed groups
# Three groups of users are fixed before any experiment and never appear in
# a network (rule B, decided 2026-10-22):
#
#   cohort       the users every model is tested on. Their own history is
#                never part of a training set; it is the query a model gets
#                when it scores them.
#   validation   users whose histories tell the trained models when to stop
#                (early stopping). Never trained on, never evaluated, and
#                they need no target.
#   network      everyone else. What grows in the experiments.
#
# Cohort and validation users come in three strata by the length of their
# training history, 1,000 and 150 users per stratum. The cohort needs users
# with a target (counted 2026-10-22 on Video Games: 1,511 with exactly 5
# interactions, 3,860 with 6–14, 1,044 with 15 or more); the validation users
# are drawn from all training users of a stratum.
COHORT_SEED = 42
STRATA = {                      # name: (smallest depth, largest depth); None = no upper limit
    "low_history": (K_CORE, K_CORE),    # exactly 5 interactions: the few-shot boundary
    "middle": (6, 14),
    "warm": (15, None),
}
N_PER_STRATUM = 1_000           # cohort users per stratum
N_VALIDATION_PER_STRATUM = 150  # validation users per stratum

# ---------------------------------------------------------------- network growth
# Ten random orderings of the network users. A network of fraction f is the
# first f of an ordering, so smaller networks are subsets of larger ones.
# The grid doubles at the small end (198, 397, 793, 1,586, 3,966 users in
# Video Games), where the ignition question lives, and grows in equal steps
# of 20 % at the large end, where H1b compares two equal steps (decided
# 2026-10-22). Network size 0 is chance by construction and needs no cell.
DRAW_SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
FRACTIONS = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

# ---------------------------------------------------------------- E2: composition at a fixed volume
# The same amount of network data, split between many users with little
# history each (broad) or few users with much history each (narrow). Each
# chosen user contributes a random subset of their interactions (not the
# most recent ones, which would mix in H4). Both compositions of a design
# draw from one pool of users with enough history for the deepest
# composition, so the kind of user stays the same (decided 2026-10-22):
#   E2a holds the volume of the 2 % network of E1 (1,586 users, 13,329
#       interactions on average over the draws), E2b the volume of the 10 %
#       network (7,931 users, 66,800 on average), so that the E1 cell of that size
#       is the reference "what growth delivers at the same volume".
#   Pools in Video Games after cohort and validation users: 3,218 users with
#   at least 20 interactions (E2a's broad arm takes 83 % of them), 17,120
#   with at least 10 (E2b's broad arm takes 78 %, its narrow arm 39 %). A
#   20 % volume was planned first (2026-10-22) and is impossible: its broad
#   arm would need 26,600 users with at least 10 interactions (corrected
#   2026-10-23).
E2_DESIGNS = {
    "E2a": {"pool_min_depth": 20, "volume": 13_300,
            "compositions": [(2_660, 5), (1_330, 10), (665, 20)]},
    "E2b": {"pool_min_depth": 10, "volume": 66_500,
            "compositions": [(13_300, 5), (6_650, 10)]},
}
# E2c: the same volume as E2a from genuine light users, 2,660 users with
# exactly 5 interactions and their whole history (pool: 25,258 such network
# users), against the regulars of E2a's narrowest composition (665 × 20, the
# same cells). Here the kind of user changes on purpose: the question is
# whether newcomers' data are worth as much as regulars' data.
E2C_LIGHT_USERS = 2_660

# ---------------------------------------------------------------- E4: age of the data
# Three windows of 24 months each, ending at these dates. Every window
# contributes the same volume at the same breadth: E4_USERS users with
# exactly E4_DEPTH random interactions each from inside the window, the E2
# cell inside a window (decided 2026-10-23). v3 drew whole users, and the
# newest window then had 30 % more users per interaction, so H4 measured
# composition as much as age. The rule for the two numbers: E4_DEPTH is the
# mean depth of the newest window, rounded (2.83 -> 3); E4_USERS is the
# largest round number the newest window allows at that depth (9,200 users
# with at least 3 interactions in 2020-21 -> 9,000). Catalogue coverage
# differs between the windows (1,424 of the 1,520 target products occur in
# 2020-21, 474 in 2016-17) and is reported, and H4 is also tested on the
# cohort users whose target occurs in all three windows.
E4_WINDOW_MONTHS = 24
E4_WINDOW_ENDS = ["2022-01-01", "2020-01-01", "2018-01-01"]
E4_DEPTH = 3
E4_USERS = 9_000

# ---------------------------------------------------------------- E6: the slim replication
# E1 in Toys and Movies with the same absolute network sizes as Video Games,
# 3 draws, every model except tfidf_content, which needs product
# descriptions that only Video Games has (decided 2026-10-23). Each domain
# has its own cohort and validation users, drawn by the same rules, and the
# trained models' step budgets are computed from that domain's full network.
E6_PLATFORMS = ["random", "popularity", "itemknn_svd", "linden", "svd", "xgboost_strict",
                "twotower_v2", "bert4rec"]
E6_DRAW_SEEDS = DRAW_SEEDS[:3]

# ---------------------------------------------------------------- E4b: deleting old data (decided 2026-10-23)
# The full network without the data before each of these dates: what it
# costs to delete data older than two, four, six years. The full network is
# the same in every draw, so five seeds measure the models' own randomness.
E4B_DELETE_BEFORE = ["2020-01-01", "2018-01-01", "2016-01-01"]
E4B_SEEDS = DRAW_SEEDS[:5]

# ---------------------------------------------------------------- E7: data from another domain (decided 2026-10-23)
# Video Games is the focal domain. Base = the Video Games network at a
# fraction (an E1 cell); foreign = the Toys or Movies histories of the
# base's bridge users (users who also bought there), at half and full size.
# The bases by rule: the young base is the 20 % network, the smallest grid
# step with enough bridge users for stable foreign item vectors (about
# 2,600 Toys and 3,500 Movies bridge users; at 5 % about 640); the mature
# base is the largest grid step whose own-data reference for Movies
# (base × 1.52) still fits into the network (0.6).
# The reference for H6b is the E1 cell at the size whose volume equals base
# plus foreign, computed exactly for the E7 draws. The cohort's own foreign
# histories are never in a training set.
E7_BASES = [0.2, 0.6]
E7_FOREIGN_SHARES = [0.5, 1.0]
E7_DRAW_SEEDS = DRAW_SEEDS[:5]
# E7b, market entry: a small own network plus foreign data of growing size,
# the bridge users' foreign histories plus foreign-only users (whole
# histories) until the foreign volume is a multiple of the own volume.
E7B_BASE = 0.02
E7B_FOREIGN_MULTIPLES = [0.25, 1, 4, 16]
