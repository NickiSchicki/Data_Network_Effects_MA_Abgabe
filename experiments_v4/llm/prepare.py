"""From a raw Stack Exchange dump to the prepared data every LLM experiment
starts from.

The steps, in order:

1. load_documents     one row per post or comment: who, when, the cleaned text
2. author_table       per author: bytes before the cutoff (history) and after (future)
3. assign_roles       cohort, validation authors, network
4. save / load        data/prepared/llm/<site>/documents.parquet, authors.parquet

Then the streams every cell is built from (cells.py uses them):

5. author_stream      one author's text as bytes, capped at a byte budget
6. cohort_history     the cohort's own text before the cutoff (shown for H5; never training data, rule B)
7. validation_stream  the text that decides when training stops
8. future_streams     each cohort author's text after the cutoff (what is scored)

And one fixed example for illustration (9. illustration_example).

The notebook notebooks/llm/00_prepare.ipynb calls these functions one at a
time and shows what each one keeps and removes.

Ported from experiments_llm/lm/data.py (cleaning, cap, per-author seeds);
since v3 the cohort is every author in the band; since v4 its own past text
is never training data (rule B, DESIGN.md Section 3).
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import settings
from .tokenizer import DOC_SEP, encode

SEPARATOR = np.array([DOC_SEP], dtype=np.uint16)


# ---------------------------------------------------------------- 1. documents
CODE_BLOCK = re.compile(r"<(code|pre)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")


def clean_text(body: str) -> str:
    """HTML of a post or comment -> plain text. Code blocks are removed (the
    model learns language, not code), the other tags stripped, entities such
    as &amp; turned back into characters, runs of whitespace into one space."""
    body = CODE_BLOCK.sub(" ", body)
    body = HTML_TAG.sub(" ", body)
    return WHITESPACE.sub(" ", html.unescape(body)).strip()


def dump_rows(path):
    """The <row .../> elements of a dump file, one at a time (the files are
    hundreds of MB, so they are never held in memory as a whole)."""
    for _, element in ET.iterparse(str(path), events=("end",)):
        if element.tag == "row":
            yield element.attrib
            element.clear()


def load_documents(site: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per post or comment: author_id, created, source, source_id,
    text, n_bytes. Also returns how many rows were dropped and why.

    Dropped: rows without an author (deleted accounts, the community user
    -1), documents from the partial year 2024, and documents shorter than
    100 characters after cleaning. n_bytes is the length the model reads:
    the UTF-8 bytes of the text plus one separator.
    """
    site_dir = settings.DUMPS_DIR / site
    rows = []
    funnel = {"rows in the dump": 0, "no author (deleted account or community user)": 0,
              f"written in {settings.EXCLUDE_FROM_YEAR} or later (partial year)": 0,
              f"shorter than {settings.MIN_DOC_CHARS} characters after cleaning": 0}
    reasons = list(funnel)
    sources = [("post", "Posts.xml", "OwnerUserId", "Body"),
               ("comment", "Comments.xml", "UserId", "Text")]
    for source, file_name, author_field, text_field in sources:
        for row in dump_rows(site_dir / file_name):
            funnel[reasons[0]] += 1
            author = row.get(author_field)
            created = row.get("CreationDate", "0000")
            if author is None or author == "-1":
                funnel[reasons[1]] += 1
                continue
            if int(created[:4]) >= settings.EXCLUDE_FROM_YEAR:
                funnel[reasons[2]] += 1
                continue
            text = clean_text(row.get(text_field, ""))
            if len(text) < settings.MIN_DOC_CHARS:
                funnel[reasons[3]] += 1
                continue
            rows.append((int(author), created, source, int(row["Id"]), text, len(encode(text)) + 1))
    documents = pd.DataFrame(rows, columns=["author_id", "created", "source", "source_id", "text", "n_bytes"])
    # a unique key, so every later random draw depends only on its seed
    documents = documents.sort_values(["author_id", "created", "source", "source_id"]).reset_index(drop=True)
    funnel["documents kept"] = len(documents)
    return documents, pd.DataFrame({"rows": funnel})


def before_cutoff(documents: pd.DataFrame) -> pd.DataFrame:
    """Documents written before the cutoff: the only text any model trains on.
    (Dates are ISO strings, which sort like the dates they spell.)"""
    return documents[documents.created < settings.CUTOFF]


def after_cutoff(documents: pd.DataFrame) -> pd.DataFrame:
    """Documents written on or after the cutoff: the only text that is scored."""
    return documents[documents.created >= settings.CUTOFF]


# ---------------------------------------------------------------- 2. authors
def author_table(documents: pd.DataFrame) -> pd.DataFrame:
    """One row per author: bytes before the cutoff (history_bytes, before and
    after the 65k cap) and after it (future_bytes)."""
    history = before_cutoff(documents).groupby("author_id").n_bytes.sum()
    future = after_cutoff(documents).groupby("author_id").n_bytes.sum()
    authors = pd.DataFrame({"history_bytes": history, "future_bytes": future}).fillna(0).astype("int64")
    authors["history_bytes_capped"] = authors.history_bytes.clip(upper=settings.AUTHOR_CAP)
    authors.index.name = "author_id"
    return authors.sort_index().reset_index()


# ---------------------------------------------------------------- 3. roles
def assign_roles(authors: pd.DataFrame) -> pd.DataFrame:
    """Every author gets one role:

    cohort       4,000 to 16,000 bytes after the cutoff: the authors whose
                 future text is scored. All of them, no sample. Their own text
                 before the cutoff is never training data (rule B).
    validation   150 authors drawn from those with 4,000 to 16,000 bytes
                 before the cutoff (and not in the cohort): their text decides
                 when training stops. Never trained on, never scored.
    network      everyone else with text before the cutoff: the network that
                 grows in the experiments.
    unused       text only after the cutoff, outside the band.

    group (cohort only, for H5): low_history below 4,000 bytes of own
    history, warm at or above.
    """
    authors = authors.copy()
    low, high = settings.COHORT_BAND
    in_cohort = (authors.future_bytes >= low) & (authors.future_bytes < high)

    candidates = authors[~in_cohort & (authors.history_bytes >= low) & (authors.history_bytes < high)]
    candidates = np.sort(candidates.author_id.to_numpy())
    rng = np.random.RandomState(settings.COHORT_SEED)
    validation = set(rng.choice(candidates, size=settings.N_VALIDATION_AUTHORS, replace=False))

    authors["role"] = "unused"
    authors.loc[authors.history_bytes > 0, "role"] = "network"
    authors.loc[authors.author_id.isin(validation), "role"] = "validation"
    authors.loc[in_cohort, "role"] = "cohort"

    authors["group"] = None
    authors.loc[in_cohort, "group"] = np.where(
        authors.loc[in_cohort, "history_bytes"] < settings.HISTORY_SPLIT, "low_history", "warm")
    return authors


def network_authors(authors: pd.DataFrame) -> np.ndarray:
    """The network, sorted by author id."""
    return np.sort(authors.loc[authors.role == "network", "author_id"].to_numpy())


def cohort_authors(authors: pd.DataFrame) -> pd.DataFrame:
    """The cohort with its history group, sorted by author id."""
    return authors[authors.role == "cohort"].sort_values("author_id").reset_index(drop=True)


# ---------------------------------------------------------------- 4. save, load
def prepared_dir(site: str):
    return settings.PREPARED_DIR / site


def save_prepared(site: str, documents: pd.DataFrame, authors: pd.DataFrame) -> None:
    folder = prepared_dir(site)
    folder.mkdir(parents=True, exist_ok=True)
    documents.to_parquet(folder / "documents.parquet", index=False)
    authors.to_parquet(folder / "authors.parquet", index=False)


def load_prepared(site: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(documents, authors) as written by notebooks/llm/00_prepare.ipynb."""
    folder = prepared_dir(site)
    if not (folder / "authors.parquet").exists():
        raise FileNotFoundError(f"{folder} is missing: run notebooks/llm/00_prepare.ipynb first")
    return pd.read_parquet(folder / "documents.parquet"), pd.read_parquet(folder / "authors.parquet")


# ---------------------------------------------------------------- 5. one author's bytes
def author_seed(draw_seed: int, author_id: int) -> int:
    """One seed per (draw, author). The same author contributes the same
    documents at every network size of a draw (growth only adds authors);
    another draw draws again. Formula from v2."""
    return (draw_seed * 1_000_003 + int(author_id)) % 2**31


def author_stream(texts: list[str], cap: int | None = None, seed: int | None = None) -> np.ndarray:
    """One author's documents as one byte stream, each followed by a separator.

    Without a cap: all documents, in the given order (time order).
    With a cap: the documents in a random order (seeded), taken until the cap
    is reached, the last one cut at the cap. Random rather than the oldest
    or newest, so a capped author's text is not shifted in time.

    For one seed, the stream under a smaller cap is the beginning of the
    stream under a larger cap (E2 uses this: an author's 25k bytes are part
    of their 50k bytes).
    """
    order = np.arange(len(texts))
    if cap is not None:
        order = np.random.RandomState(seed).permutation(order)
    parts, total = [], 0
    for i in order:
        tokens = encode(texts[i])
        parts += [tokens, SEPARATOR]
        total += len(tokens) + 1
        if cap is not None and total >= cap:
            break
    if not parts:
        return np.empty(0, dtype=np.uint16)
    stream = np.concatenate(parts)
    return stream[:cap] if cap is not None else stream


def texts_by_author(documents: pd.DataFrame, authors) -> pd.Series:
    """author_id -> list of texts (in time order), for the given authors."""
    chosen = documents[documents.author_id.isin(set(authors))]
    return chosen.groupby("author_id").text.agg(list)


# ---------------------------------------------------------------- 6.-8. fixed streams
def cohort_history(documents: pd.DataFrame, authors: pd.DataFrame) -> np.ndarray:
    """The cohort's own text before the cutoff, capped at 65k bytes per
    author, in order of author id. Identical in every cell and draw (seeded
    with COHORT_SEED), like the cohort's history on Amazon."""
    cohort = cohort_authors(authors).author_id.to_numpy()
    texts = texts_by_author(before_cutoff(documents), cohort)
    parts = [author_stream(texts[author], settings.AUTHOR_CAP, author_seed(settings.COHORT_SEED, author))
             for author in cohort if author in texts.index]
    return np.concatenate(parts)


def validation_stream(documents: pd.DataFrame, authors: pd.DataFrame) -> np.ndarray:
    """The validation authors' text before the cutoff, uncapped, in order of
    author id and time. Training stops when the loss on this text stops
    falling. It is the same for every cell, so every cell stops by the same
    criterion."""
    validation = np.sort(authors.loc[authors.role == "validation", "author_id"].to_numpy())
    texts = texts_by_author(before_cutoff(documents), validation)
    return np.concatenate([author_stream(texts[author]) for author in validation])


def future_streams(documents: pd.DataFrame, authors: pd.DataFrame) -> dict[int, np.ndarray]:
    """Per cohort author: their text after the cutoff, uncapped, in time
    order. This is what every model is scored on, the same in every cell."""
    cohort = cohort_authors(authors).author_id.to_numpy()
    texts = texts_by_author(after_cutoff(documents), cohort)
    return {int(author): author_stream(texts[author]) for author in cohort}


# ---------------------------------------------------------------- illustration
def illustration_example(documents: pd.DataFrame, authors: pd.DataFrame) -> dict:
    """One fixed piece of real future text, used in every cell to show what a
    model does with it (never evidence): the first document after the cutoff
    of the first warm cohort author (by id). Fixed before any result exists.

    prompt     its first sentence or so (about 120 characters, cut at a space):
               the model continues it (autocomplete)
    text       the whole document: what the author actually wrote
    tokens     separator + the document's first 400 bytes: the model's loss
               on every byte shows which parts surprised it
    """
    cohort = cohort_authors(authors)
    author = int(cohort[cohort.group == "warm"].author_id.iloc[0])
    text = after_cutoff(documents[documents.author_id == author]).text.iloc[0]
    cut = text.rfind(" ", 0, 120)
    tokens = np.concatenate([SEPARATOR, encode(text)])[:401]
    return {"author_id": author, "text": text, "prompt": text[:cut + 1], "tokens": tokens}
