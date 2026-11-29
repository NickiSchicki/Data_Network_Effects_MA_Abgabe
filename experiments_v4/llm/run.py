"""Running LLM cells: build one training stream, train (or count) a model on
it, score every cohort author, store the result, print one line.

Every cell is stored under results/llm/<experiment>/<site>/<model>/ as

    <condition>.csv.gz        one row per cohort author (the result)
    <condition>.curve.csv     the training curve (transformers only)
    <condition>.samples.csv   text the model writes from fixed prompts and
                              from the start of a real cohort post
                              (transformers only; illustration, not evidence)
    <condition>.surprise.csv  the model's loss on every byte of that post
                              (illustration, not evidence)
    <condition>.pt            the trained weights (transformers only), so
                              that a cell can be scored on another cohort
                              later without training again (new in v4)

A cell whose result file exists is not computed again; delete it to
recompute. Each run appends a line to results/RUNLOG.csv (runlog.py).

TEST RUN. The transformers need a GPU for the real cells. To check that a
notebook works from top to bottom on a laptop, start it with
LLM_TEST_RUN=1: the transformers are replaced by a tiny one (100 steps),
only draws 101 and 102 run, and everything (also the run log) is written
to results_test/, which is not committed. A test run's numbers mean nothing.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import settings, train
from .model import GPT, GPTConfig
from .ngram import NGram

TEST_RUN = os.environ.get("LLM_TEST_RUN") == "1"
RESULTS_DIR = settings.V3_DIR / ("results_test" if TEST_RUN else "results") / "llm"
RUNLOG = RESULTS_DIR.parent / "RUNLOG.csv"     # a test run logs to results_test/RUNLOG.csv
DRAW_SEEDS = [101, 102] if TEST_RUN else settings.DRAW_SEEDS

TINY = {"block_size": 64, "n_layer": 2, "n_head": 2, "n_embd": 32, "dropout": 0.1, "max_steps": 100}
TINY_TRAINING = dict(settings.TRAINING, eval_every=50, warmup_steps=10)

# One transformer (v3 also had transformer_3m and cross_site as models of
# their own; v4 dropped the 3 M rung, and cross_site is the full-network
# cooking cell scored on the science-fiction cohort, E7).
TRANSFORMERS = {"transformer_13m": settings.TRANSFORMER_13M}

# columns of every result file (DESIGN.md, Section 8); the three E7 columns
# are empty elsewhere: source = the site whose network trained the model
# when it is scored on the other site's cohort, foreign = bytes of foreign
# text in the training stream, multiple = the foreign bytes as a multiple
# of the own bytes (E7b)
RESULT_COLUMNS = ["experiment", "site", "model", "n_authors", "volume", "composition",
                  "window", "source", "foreign", "multiple", "draw", "author_id", "group", "nll", "n_bytes"]


def architecture(model_name: str) -> dict:
    return TINY if TEST_RUN else TRANSFORMERS[model_name]


def training_settings() -> dict:
    return TINY_TRAINING if TEST_RUN else settings.TRAINING


def cell_name(condition: dict) -> str:
    """A readable file name for one condition, e.g. n_authors-40491__draw-101."""
    return "__".join(f"{key}-{value}" for key, value in condition.items())


def cell_path(experiment: str, site: str, model_name: str, condition: dict, kind: str = ".csv.gz") -> Path:
    return RESULTS_DIR / experiment / site / model_name / f"{cell_name(condition)}{kind}"


def fit_and_score(model_name: str, stream, validation, future, seed, device, example, ngram_order=None):
    """Train (or count) one model and score the cohort.

    Returns the scores (one row per author) and, for illustration, the
    training curve, the generated texts and the loss on every byte of the
    example text (None where a model has no such thing)."""
    prompts = settings.SAMPLE_PROMPTS + [example["prompt"]]
    if model_name in TRANSFORMERS or model_name == "untrained":
        if model_name == "untrained":
            # the 13 M architecture with its initial weights, never trained
            config = GPTConfig(**{k: v for k, v in architecture("transformer_13m").items() if k != "max_steps"})
            torch.manual_seed(seed)
            model, curve = GPT(config).to(device), None
        else:
            model, curve = train.train(stream, validation, architecture(model_name), seed, device,
                                       training=training_settings())
        scores = train.score_authors(model, future)
        surprise = train.per_byte_nll(model, example["tokens"])
        weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        samples = pd.DataFrame(train.write_samples(model, prompts))
        return scores, curve, samples, surprise, weights
    if model_name in ("unigram", "ngram"):
        model = NGram(1 if model_name == "unigram" else ngram_order).fit(stream)
        surprise = -np.log(model.probabilities([example["tokens"]])[0])
        return model.score_authors(future), None, None, surprise, None
    raise ValueError(f"unknown model {model_name}")


def run_cell(experiment: str, site: str, model_name: str, condition: dict, build_stream,
             validation: np.ndarray, future: dict, groups: pd.Series, seed: int,
             device: torch.device, example: dict, ngram_order: int | None = None) -> dict:
    """Compute one cell (or report that it exists) and print one line.

    build_stream: a function that returns the cell's training stream. It is
    only called if the cell is computed, so a re-run of a finished notebook
    does not build any stream.
    condition: what identifies the cell besides model and site, for example
    {"n_authors": 40491, "draw": 101}. The model's initial weights and the
    order of its training crops come from `seed` (the draw seed).
    example: the fixed illustration text (prepare.illustration_example).
    """
    path = cell_path(experiment, site, model_name, condition)
    label = f"{experiment}  {model_name:16s} " + "  ".join(
        f"{k}={v:,}" if isinstance(v, (int, np.integer)) else f"{k}={v}" for k, v in condition.items())
    if path.exists():
        stored = pd.read_csv(path)
        print(f"{label}   NLL {stored.nll.mean():.3f}   (already computed)")
        return {"status": "existed", "nll": stored.nll.mean()}

    started = time.time()
    stream = build_stream() if build_stream is not None else None
    scores, curve, samples, surprise, weights = fit_and_score(model_name, stream, validation, future, seed, device,
                                                              example, ngram_order)
    seconds = time.time() - started

    result = store_result(experiment, site, model_name, condition, scores, groups)
    if curve is not None:
        curve.to_csv(cell_path(experiment, site, model_name, condition, ".curve.csv"), index=False)
    if samples is not None:
        samples.to_csv(cell_path(experiment, site, model_name, condition, ".samples.csv"), index=False)
    if weights is not None:
        torch.save(weights, cell_path(experiment, site, model_name, condition, ".pt"))
    pd.DataFrame({"position": np.arange(1, len(surprise) + 1), "token": example["tokens"][1:len(surprise) + 1],
                  "nll": surprise}).to_csv(cell_path(experiment, site, model_name, condition, ".surprise.csv"),
                                           index=False)

    stream_note = f"{len(stream) / 1e6:6.1f} M bytes" if stream is not None else " " * 14
    steps_note = f"  {int(curve.step.iloc[-1]):>6,} steps" if curve is not None else ""
    print(f"{label}   {stream_note}{steps_note}   NLL {result.nll.mean():.3f}   {seconds:,.0f} s")
    return {"status": "computed", "nll": result.nll.mean()}


def store_result(experiment, site, model_name, condition, scores, groups) -> pd.DataFrame:
    """Write one cell's result file (one row per cohort author) and return it."""
    result = pd.DataFrame({
        "experiment": experiment,
        "site": site,
        "model": model_name,
        "n_authors": condition.get("n_authors"),
        "volume": condition.get("volume"),
        "composition": condition.get("composition"),
        "window": condition.get("window"),
        "source": condition.get("source"),
        "foreign": condition.get("foreign"),
        "multiple": condition.get("multiple"),
        "draw": condition.get("draw"),
        "author_id": scores.author_id,
        "group": scores.author_id.map(groups),
        "nll": scores.nll,
        "n_bytes": scores.n_bytes,
    })[RESULT_COLUMNS]
    path = cell_path(experiment, site, model_name, condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    return result


def score_stored_cell(experiment: str, site: str, model_name: str, condition: dict, weights_path: Path,
                      future: dict, groups: pd.Series, device: torch.device) -> dict:
    """Score a transformer that another cell trained (its stored weights)
    on this site's cohort: the pure transfer of E7, no training. `site` is
    the site whose cohort is scored; condition["source"] names the site
    whose network trained the model."""
    path = cell_path(experiment, site, model_name, condition)
    label = f"{experiment}  {model_name:16s} " + "  ".join(
        f"{k}={v:,}" if isinstance(v, (int, np.integer)) else f"{k}={v}" for k, v in condition.items())
    if path.exists():
        stored = pd.read_csv(path)
        print(f"{label}   NLL {stored.nll.mean():.3f}   (already computed)")
        return {"status": "existed", "nll": stored.nll.mean()}
    if not Path(weights_path).exists():
        print(f"{label}   skipped: {Path(weights_path).name} does not exist yet")
        return {"status": "missing"}
    started = time.time()
    config = GPTConfig(**{k: v for k, v in architecture(model_name).items() if k != "max_steps"})
    model = GPT(config).to(device)
    model.load_state_dict({key: value.to(device) for key, value in torch.load(weights_path, map_location=device).items()})
    model.eval()
    result = store_result(experiment, site, model_name, condition, train.score_authors(model, future), groups)
    print(f"{label}   NLL {result.nll.mean():.3f}   {time.time() - started:,.0f} s")
    return {"status": "computed", "nll": result.nll.mean()}


def load_results(experiment: str, site: str | None = None) -> pd.DataFrame:
    """All stored cells of an experiment as one table."""
    folder = RESULTS_DIR / experiment
    if site is not None:
        folder = folder / site
    files = sorted(folder.rglob("*.csv.gz"))
    if not files:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def load_side_files(experiment: str, kind: str, site: str | None = None) -> pd.DataFrame:
    """All training curves (kind=".curve.csv"), samples (".samples.csv") or
    per-byte losses (".surprise.csv") of an experiment, with their cell."""
    folder = RESULTS_DIR / experiment
    if site is not None:
        folder = folder / site
    tables = []
    for file in sorted(folder.rglob(f"*{kind}")):
        table = pd.read_csv(file)
        table["model"] = file.parent.name
        table["site"] = file.parent.parent.name
        table["cell"] = file.name[: -len(kind)]
        tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
