"""Sanity checks of the language-model part, on the real prepared data and on
the stored results (DESIGN.md, Section 7).

Each check says in one sentence what it guarantees and why that matters.
Checks on results only look at what has been computed so far.

    python checks/llm_sanity.py

Run from experiments_v4/. Prints one line per check; exits with an error if
any check fails. Takes about two minutes (it builds the largest training
stream once).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V3_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3_DIR))

from llm import cells, prepare, run, settings, train
from llm.model import ANCHOR_NLL, GPT, GPTConfig
from llm.ngram import NGram
from llm.tokenizer import DOC_SEP, VOCAB_SIZE, decode, encode

results_of_checks = []


def check(name: str, why: str, passed: bool, detail: str = "") -> None:
    results_of_checks.append(passed)
    status = "ok    " if passed else "FAILED"
    print(f"[{status}] {name}")
    print(f"         why: {why}")
    if detail:
        print(f"         {detail}")


site = settings.PRIMARY_SITE
documents, authors = prepare.load_prepared(site)
cohort = prepare.cohort_authors(authors)
network = prepare.network_authors(authors)
validation_authors = set(authors.loc[authors.role == "validation", "author_id"])
texts = cells.network_texts(documents, network)
future = prepare.future_streams(documents, authors)

# ---------------------------------------------------------------- text and tokens
sample = documents.text.sample(2_000, random_state=0)
check("the tokenizer turns every text into bytes and back without loss",
      "the tokenizer is fixed (257 tokens, nothing fitted); any loss would change what the models read",
      VOCAB_SIZE == 257 and all(decode(encode(text)) == text for text in sample),
      "2,000 random documents")

check("byte 0 never occurs in the text",
      "the n-gram model counts the separator as byte 0, so it must be free",
      not documents.text.str.contains("\x00", regex=False).any())

# ---------------------------------------------------------------- who is where
check("cohort, validation authors and network share no author",
      "a cohort author in the network would be counted twice; a validation author in training "
      "would make the stopping criterion depend on the training set",
      not (set(network) & set(cohort.author_id)) and not (set(network) & validation_authors)
      and not (validation_authors & set(cohort.author_id)))

path = cells.growth_path(network, settings.DRAW_SEEDS[0])
check("a growth path is an ordering of exactly the network",
      "every network author can join, and nobody else",
      sorted(path) == sorted(network))

pools_ok = all(set(cells.composition_pool(authors, d["pool_min_depth"])) <= set(network)
               for d in settings.E2_DESIGNS.values())
windows_ok = all(set(cells.window_texts(documents, network, end, settings.E4_WINDOW_MONTHS).index) <= set(network)
                 for end in settings.E4_WINDOW_ENDS)
check("the E2 pools and the E4 window authors are network authors",
      "E2 and E4 change the network only, never the cohort",
      pools_ok and windows_ok)

# ---------------------------------------------------------------- the past only
network_text_bytes = sum(len(text.encode("utf-8")) + 1 for text_list in texts for text in text_list)
check("the network texts are exactly the network authors' documents from before the cutoff",
      "the models must never see the future they are scored on",
      network_text_bytes == int(authors.set_index("author_id").history_bytes.loc[network].sum()),
      f"{network_text_bytes:,} bytes")

full = cells.growth_cell(texts, path, len(network), settings.DRAW_SEEDS[0])
stream_bytes = np.where(full == DOC_SEP, 0, full).astype(np.uint8).tobytes()
network_texts_before = set(prepare.before_cutoff(documents[documents.author_id.isin(set(network))]).text)
rng = np.random.RandomState(1)


def probe_pieces(frame_of_author, how_many=200):
    """80-byte pieces from the middle of random cohort documents: how many
    are in the largest training stream, and how many of those are explained
    by a network author having written the same words before the cutoff."""
    probes, found, explained = 0, 0, 0
    for author in rng.choice(cohort.author_id.to_numpy(), size=how_many, replace=False):
        own = frame_of_author(author).text
        if len(own) == 0:
            continue
        text = own.iloc[rng.randint(len(own))]
        piece = text[len(text) // 2: len(text) // 2 + 80]
        if len(piece.encode("utf-8")) < 80:
            continue
        probes += 1
        if stream_bytes.find(piece.encode("utf-8")) >= 0:
            found += 1
            explained += any(piece in earlier for earlier in network_texts_before)
    return probes, found, explained


probes, found, explained = probe_pieces(lambda a: prepare.after_cutoff(documents[documents.author_id == a]))
check("no text written after the cutoff is in the largest training stream",
      "a direct test of the line above: 80-byte pieces of cohort authors' future documents are searched "
      "in the bytes of the largest E1 training set; a piece may only be there if a network author wrote "
      "the same words before the cutoff (a quotation, for example)",
      found == explained, f"{probes} pieces searched, {found} found, {explained} of them written by the network")

probes, found, explained = probe_pieces(lambda a: prepare.before_cutoff(documents[documents.author_id == a]))
check("no cohort author's own past text is in the largest training stream (rule B)",
      "the cohort's history is never training data; what a model learns, it learns from the network",
      found == explained, f"{probes} pieces searched, {found} found, {explained} of them written by the network")

# ---------------------------------------------------------------- volumes
capped = authors.set_index("author_id").history_bytes_capped
check("no author contributes more than 65,000 bytes to an E1 training set",
      "the cap keeps a few very active authors from deciding how much text a network holds",
      len(full) == capped.loc[network].sum() and int(capped.max()) <= settings.AUTHOR_CAP,
      f"largest E1 stream {len(full):,} bytes = the network's capped text")

e2_ok, e2_cells = True, 0
for design in settings.E2_DESIGNS.values():
    pool = cells.composition_pool(authors, design["pool_min_depth"])
    for draw in settings.DRAW_SEEDS[:2]:
        for n_authors, depth in design["compositions"]:
            e2_cells += 1
            e2_ok &= len(cells.composition_cell(texts, pool, n_authors, depth, draw)) == design["volume"]
check("every E2 composition holds exactly its volume of network bytes",
      "E2 compares splits of the same amount of text; different amounts would mix H2 with H1",
      bool(e2_ok), f"{e2_cells} cells of draws 101 and 102")

light = cells.light_authors(authors, settings.E2C_LIGHT_MAX_BYTES)
light_stream = cells.light_authors_cell(texts, light, settings.E2_DESIGNS["E2a"]["volume"], settings.DRAW_SEEDS[0])
check(f"E2c holds the volume of E2a from authors with at most {settings.E2C_LIGHT_MAX_BYTES:,} bytes",
      "the newcomer arm must hold the same amount of text as the prolific authors it is compared with",
      len(light_stream) == settings.E2_DESIGNS["E2a"]["volume"] and set(light) <= set(network),
      f"{len(light):,} light authors in the pool")

window_ok = True
for end in settings.E4_WINDOW_ENDS:
    start = cells.window_start(end, settings.E4_WINDOW_MONTHS)
    inside = documents[(documents.created >= start) & (documents.created < end)]
    window = cells.window_texts(documents, network, end, settings.E4_WINDOW_MONTHS)
    window_ok &= sum(len(t) for t in window) == len(inside[inside.author_id.isin(set(network))])
    window_ok &= len(cells.window_cell(window, settings.E4_VOLUME, 101)) == settings.E4_VOLUME
check("every E4 window holds the same volume, and only documents from inside the window",
      "E4 compares the age of the text; different amounts or stray documents would blur that",
      bool(window_ok))

deletion_ok = True
before = prepare.before_cutoff(documents)
for date in settings.E4B_DELETE_BEFORE:
    kept = cells.texts_since(documents, network, date)
    expected = before[(before.created >= date) & before.author_id.isin(set(network))]
    deletion_ok &= sum(len(t) for t in kept) == len(expected) and set(kept.index) <= set(network)
check("E4b keeps every network document from the deletion date on, and nothing older",
      "E4b measures what deleting old text costs; a stray older document or a missing newer one would blur that",
      bool(deletion_ok))

# ---------------------------------------------------------------- models
torch.manual_seed(0)
config = GPTConfig(**{k: v for k, v in settings.TRANSFORMER_13M.items() if k != "max_steps"})
untrained = GPT(config).eval()
author = int(cohort.author_id.iloc[0])
untrained_nll = train.mean_nll(untrained, future[author])
check("an untrained transformer scores within 0.1 of ln 257 = 5.549",
      "the chance level is the floor every learning model must beat. Random starting weights are not "
      "exactly uniform: at width 512 the first scores spread by about 0.02 × √512 ≈ 0.45, which costs "
      "about 0.1 nats above the uniform guess",
      abs(untrained_nll - ANCHOR_NLL) < 0.1, f"untrained NLL {untrained_nll:.3f} on author {author}")

x = torch.randn(2, 64, config.n_embd)
attention = untrained.blocks[0].attn
check("the fast attention computes the same as the attention written out step by step",
      "the step-by-step version in model.py is the readable reference; the fast one must not differ",
      torch.allclose(attention(x), attention.attention_explicit(x), atol=1e-5))

ngram = NGram(5).fit(full[:2_000_000])
probe = np.concatenate([[DOC_SEP], encode("The Force is strong with ")]).astype(np.uint16)
total = sum(ngram.probabilities([np.append(probe, DOC_SEP if b == 0 else b).astype(np.uint16)])[0][-1]
            for b in range(256))
check("the n-gram probabilities of the 256 possible next bytes sum to 1",
      "only a proper probability distribution gives a loss comparable to the transformer's",
      abs(total - 1) < 1e-9, f"sum {total:.12f}")

# ---------------------------------------------------------------- stored results
stored = pd.concat([run.load_results(experiment) for experiment in ["E1", "E2", "E3", "E4", "E6"]],
                   ignore_index=True)
if stored.empty:
    print("[skip  ] no stored LLM results yet")
else:
    per_cell = stored.groupby(["experiment", "site", "model", "n_authors", "volume", "composition", "window", "draw"],
                              dropna=False).author_id.nunique()
    cohort_sizes = {site: len(cohort), settings.REPLICATION_SITE: int((prepare.load_prepared(
        settings.REPLICATION_SITE)[1].role == "cohort").sum())}
    expected = per_cell.index.get_level_values("site").map(cohort_sizes)
    check("every stored cell holds every cohort author exactly once",
          "a missing author would change the average and break the pairing between conditions",
          bool((per_cell.to_numpy() == expected).all()) and not stored.duplicated(
              ["experiment", "site", "model", "n_authors", "volume", "composition", "window", "draw", "author_id"]).any(),
          f"{len(per_cell)} cells")
    trained = stored[stored.model != "untrained"]
    untrained = stored[stored.model == "untrained"]
    check("every stored NLL of a trained model is a number between 0 and the chance level",
          "a loss above chance or a missing value points to a broken cell",
          bool(trained.nll.between(0, ANCHOR_NLL).all()),
          f"range {trained.nll.min():.3f} to {trained.nll.max():.3f}")
    check("every stored NLL of the untrained model lies within 0.25 of the chance level",
          "random weights guess near chance: about 0.1 nats above it on average (see above), single "
          "authors and draws spread around that (largest gap on 2026-10-15: 0.164)",
          untrained.empty or bool((untrained.nll - ANCHOR_NLL).abs().lt(0.25).all()),
          f"range {untrained.nll.min():.3f} to {untrained.nll.max():.3f}" if len(untrained) else "no cells")

print()
print(f"{sum(results_of_checks)} of {len(results_of_checks)} checks passed"
      + ("  (TEST RUN results)" if run.TEST_RUN else ""))
if not all(results_of_checks):
    sys.exit(1)
