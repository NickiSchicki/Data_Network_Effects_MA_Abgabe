"""Every choice of the language-model instantiation, in one place.

Nothing in this file is computed. Where a number comes from a measurement,
the comment says which (most from the Phase-0 scan of the v2 LLM suite,
experiments_llm/artifacts/phase0/, and the counts in DESIGN.md, Section 7).

The unit of text is the byte: one UTF-8 byte is one token, and every
document ends with one separator token.
"""
from pathlib import Path

# ---------------------------------------------------------------- folders
V3_DIR = Path(__file__).resolve().parents[1]
DUMPS_DIR = V3_DIR.parent / "data" / "stackexchange"
PREPARED_DIR = V3_DIR / "data" / "prepared" / "llm"

# ---------------------------------------------------------------- sites
# The platform is a writing assistant for one Stack Exchange community.
# scifi is the primary site (largest pool of authors); cooking replicates (H6).
PRIMARY_SITE = "scifi.stackexchange.com"
REPLICATION_SITE = "cooking.stackexchange.com"

# ---------------------------------------------------------------- documents
# One document = one post or comment, HTML removed, code blocks removed.
MIN_DOC_CHARS = 100          # shorter documents ("thanks!") are dropped
EXCLUDE_FROM_YEAR = 2024     # the dump ends in March 2024: a partial year

# ---------------------------------------------------------------- past and future
# Training text is written before the cutoff, evaluation text after it.
CUTOFF = "2020-01-01"

# ---------------------------------------------------------------- authors
# Every author's training text is capped at 65,000 bytes, a random subset of
# their documents. Without the cap a few heavy authors would decide how much
# text a network of a given size holds (v2 Phase 0: CV 31 % -> 6 %).
AUTHOR_CAP = 65_000

# The cohort: every author with 4,000 to 16,000 bytes of text after the
# cutoff (enough to measure each author's NLL stably). Their own text before
# the cutoff is never part of a training set (rule B, decided 2026-10-22).
COHORT_BAND = (4_000, 16_000)
COHORT_SEED = 42             # seeds the cohort's fixed document subsample
HISTORY_SPLIT = 4_000        # H5: less than 4,000 bytes of history = low history

# The validation cohort decides when training stops (early stopping). It is
# never part of any training set and never evaluated.
N_VALIDATION_AUTHORS = 150

# ---------------------------------------------------------------- network growth
# Five draws (E6 on cooking runs three, decided 2026-10-22). The same
# fractions as on Amazon: doubling at the small end (101, 202, 405, 810,
# 2,025 authors), where the ignition question lives, equal steps of 20 % at
# the large end, where H1b compares two equal steps.
DRAW_SEEDS = [101, 102, 103, 104, 105]
E6_DRAW_SEEDS = DRAW_SEEDS[:3]
FRACTIONS = [0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]

# ---------------------------------------------------------------- models
# GPT-2 recipe at small scale, trained from scratch for every cell.
# 13 M parameters, Chinchilla-paired training budget (decided 2026-10-09,
# v3 DESIGN Section 7). The 3.35 M rung of v3 was dropped on 2026-10-23
# (results near zero and noisy; ngram stays as the smaller capability).
TRANSFORMER_13M = {"block_size": 512, "n_layer": 4, "n_head": 8, "n_embd": 512, "dropout": 0.1,
                   "max_steps": 16_000}
TRAINING = {"batch_size": 32, "lr": 3e-4, "weight_decay": 0.1, "warmup_steps": 200,
            "grad_clip": 1.0, "eval_every": 250, "patience": 4, "min_delta": 1e-3}

# n-gram rung of E3: the order is chosen once, on the validation cohort, at the
# full network of draw 101, before any evaluation. 8 is the upper limit:
# eight bytes fit into one 64-bit integer.
NGRAM_ORDERS = [3, 4, 5, 6, 7, 8]

# ---------------------------------------------------------------- E2: composition at a fixed volume
# Pools: authors with at least pool_min_depth bytes before the cutoff (not in
# the cohort or the validation cohort). The per-author cap does not apply:
# the depth per author is what E2 varies. The pools of heavy authors are
# small (262 with at least 100k bytes, 480 with at least 50k), so the
# volumes stay as in v3 (decided 2026-10-22); under rule B they are the whole
# training set.
E2_DESIGNS = {
    "E2a": {"pool_min_depth": 100_000, "volume": 6_000_000,
            "compositions": [(240, 25_000), (120, 50_000), (80, 75_000), (60, 100_000)]},
    "E2b": {"pool_min_depth": 50_000, "volume": 11_000_000,
            "compositions": [(440, 25_000), (220, 50_000)]},
}
# E2c: the volume of E2a from genuine light authors, those with at most
# 2,500 bytes before the cutoff (34,723 network authors, 730 bytes each on
# average), their whole text, in a random order until the volume is reached
# (about 8,200 authors), against the 60 heavy authors × 100,000 bytes of E2a
# (the same cells). The kind of author changes on purpose.
E2C_LIGHT_MAX_BYTES = 2_500

# ---------------------------------------------------------------- E4: age of the data
# Three 24-month windows before the cutoff, the same volume each (the smallest
# window holds 27.5 M bytes after the cap, counted 2026-10-09, recounted 2026-10-12).
E4_WINDOW_MONTHS = 24
E4_WINDOW_ENDS = ["2020-01-01", "2018-01-01", "2016-01-01"]
E4_VOLUME = 27_000_000

# ---------------------------------------------------------------- illustration
# Generated text, for showing what the models learned. Never evidence:
# fixed prompts, fixed seed, every cell, all of it stored.
SAMPLE_PROMPTS = ["", "In the original novel, ", "The reason for this is that ",
                  "Is there any canonical explanation for "]
SAMPLE_TOKENS = 300
SAMPLE_TEMPERATURE = 0.8
SAMPLE_SEED = 7

# ---------------------------------------------------------------- E4b: deleting old text (decided 2026-10-23)
# The full network without the text before each of these dates, five seeds.
E4B_DELETE_BEFORE = ["2018-01-01", "2016-01-01", "2014-01-01"]
E4B_SEEDS = DRAW_SEEDS

# ---------------------------------------------------------------- E7: text from another site (decided 2026-10-22/23)
# scifi is the focal site. Base = the scifi network at a fraction (an E1
# cell): young 2,025 authors (5 %), mature 16,196 (40 %); foreign = cooking
# text at half and at the full size of the cooking network's capped text
# (36,970,787 bytes for all 22,113 network authors, counted 2026-10-23, so
# about 18.5 M and 37.0 M), cooking authors in a random order until the
# volume; the share is of the bytes, as the Amazon shares are of the bridge
# users. The reference for H6b is the E1 cell at base plus foreign, read
# from the grid (2,025 + 37 M ≈ the 16,196 cell, 16,196 + 37 M ≈ the 32,393
# cell). Every cooking cell is also scored on the scifi cohort (the pure
# transfer curve) and vice versa.
E7_BASES = [0.05, 0.4]
E7_FOREIGN_SHARES = [0.5, 1.0]
# E7b, market entry: 405 scifi authors (1 %) plus cooking text at four and
# sixteen times the own volume.
E7B_BASE = 0.01
E7B_FOREIGN_MULTIPLES = [4, 16]
