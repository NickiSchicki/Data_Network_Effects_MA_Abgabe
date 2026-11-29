"""Running cells: train a model on one training set, rank the cohort's
targets, store the result, print one line.

Every cell is stored as one gzip-compressed CSV (.csv.gz, readable by
pandas and spreadsheet tools) under results/amazon/<experiment>/<domain>/
<platform>/ with one row per cohort user. A model that trains in steps
also leaves a <cell>.training.csv next to it: how many steps it ran, where
its best state was, and whether it stopped early or reached its budget.
A cell whose file already exists is not computed again; delete the file to
recompute it.

Each finished run appends a line to results/RUNLOG.csv: when, on which
machine, with which code, what was computed (runlog.py, shared with the
language models).

One process never runs xgboost_strict and a neural model: torch and xgboost
each bring an OpenMP runtime, and two of them in one process hang or crash.
The notebooks take the models of a run from the PLATFORMS environment
variable, so the neural models get a process of their own
(models/neural.py, one_runtime_only).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import metrics
import runlog
from . import evaluate, settings
from .models import make_model
from .prepare import Prepared

# AMAZON_TEST_RUN=1 reads and writes results_test/ instead of results/ (as
# LLM_TEST_RUN does for the language models): for checking the analysis
# notebooks on a laptop against a few cells; never committed.
TEST_RUN = os.environ.get("AMAZON_TEST_RUN") == "1"
RESULTS_DIR = settings.V3_DIR / ("results_test" if TEST_RUN else "results")

# columns of every result file; the four E7 columns are empty elsewhere
RESULT_COLUMNS = ["experiment", "domain", "platform", "n_users", "volume", "composition",
                  "window", "foreign", "foreign_share", "multiple", "reference_for", "base",
                  "draw", "user_id", "stratum", "rank", "n_candidates"]


def cell_name(condition: dict) -> str:
    """A readable file name for one condition, e.g. n_users-80764__draw-101."""
    parts = [f"{key}-{value}" for key, value in condition.items()]
    return "__".join(parts)


def cell_path(experiment: str, domain: str, platform: str, condition: dict, kind: str = ".csv.gz") -> Path:
    return RESULTS_DIR / "amazon" / experiment / domain / platform / f"{cell_name(condition)}{kind}"


def run_cell(experiment: str, domain: str, platform: str, condition: dict,
             train_cell: pd.DataFrame, data: Prepared, seed: int,
             budget_reference: pd.DataFrame | None = None, focal_items: np.ndarray | None = None) -> dict:
    """Compute one cell (or report that it exists) and print one line.

    condition holds what identifies the cell besides platform and domain,
    for example {"n_users": 80764, "draw": 101}. train_cell is the cell's
    training set (network interactions only). data holds the fixed things:
    the cohort and its history (the query), the validation users' history
    (the stopping signal) and the catalogue. The model and the evaluator
    both use `seed` (the draw seed).
    budget_reference is the training set the two neural models compute
    their step budget from (25 passes over the largest cell of the domain,
    DESIGN.md Section 3): by default the domain's whole network, which is
    the largest E1 cell. E6 passes its own largest cell, because there the
    network grows only to the Video Games sizes.
    focal_items: E7 only, the Video Games catalogue; the training set then
    also holds foreign products, which the models learn from but never score.
    """
    path = cell_path(experiment, domain, platform, condition)
    label = f"{experiment}  {platform:15s} " + "  ".join(f"{k}={v:,}" if isinstance(v, (int, np.integer)) else f"{k}={v}"
                                                       for k, v in condition.items())
    if path.exists():
        stored = pd.read_csv(path)
        mean_auc = metrics.auc(stored["rank"], stored["n_candidates"]).mean()
        print(f"{label}   AUC {mean_auc:.3f}   (already computed)")
        return {"status": "existed", "auc": mean_auc}

    started = time.time()
    if budget_reference is None:
        budget_reference = data.network_train
    model = make_model(platform, seed=seed, validation=data.validation_history,
                       full_network=budget_reference, focal_items=focal_items).fit(train_cell)
    ranks = evaluate.rank_targets(model, data.cohort, data.history, data.catalog, seed=seed)
    seconds = time.time() - started

    result = pd.DataFrame({
        "experiment": experiment,
        "domain": domain,
        "platform": platform,
        "n_users": condition.get("n_users"),
        "volume": condition.get("volume"),
        "composition": condition.get("composition"),
        "window": condition.get("window"),
        "foreign": condition.get("foreign"),               # E7: the foreign domain of the cell
        "foreign_share": condition.get("foreign_share"),   # E7: share of the bridge users whose histories are in
        "multiple": condition.get("multiple"),             # E7b: foreign volume as a multiple of the own volume
        "reference_for": condition.get("reference_for"),   # E7: an own-data cell at base plus foreign volume
        "base": condition.get("base"),                     # E7: the base (own network users) a reference belongs to
        "draw": condition.get("draw"),
        "user_id": ranks["user_id"],
        "stratum": ranks["stratum"],
        "rank": ranks["rank"],
        "n_candidates": ranks["n_candidates"],
    })[RESULT_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)

    training = getattr(model, "training_log", None)
    if training is not None:
        pd.DataFrame([dict(training, seconds=round(seconds, 1))]).to_csv(
            cell_path(experiment, domain, platform, condition, ".training.csv"), index=False)

    mean_auc = metrics.auc(result["rank"], result["n_candidates"]).mean()
    steps_note = f"   {training['steps']:,} steps" if training is not None else ""
    print(f"{label}   AUC {mean_auc:.3f}{steps_note}   {seconds:,.0f} s")
    return {"status": "computed", "auc": mean_auc}


CODE_PATHS = ["amazon", "metrics.py", "stats.py", "runlog.py"]


def start_run() -> dict:
    """Record which code a run starts with (runlog.start_run). Called before
    the first cell, so that commits made while a long run is going cannot be
    credited to it."""
    return runlog.start_run(CODE_PATHS)


def log_run(notebook: str, experiment: str, computed: int, existed: int, start: dict) -> None:
    """Append one line to results/RUNLOG.csv, if this run computed anything
    (runlog.log_run). The models of the run are those in PLATFORMS."""
    runlog.log_run(notebook, experiment, computed, existed, start, os.environ.get("PLATFORMS", "all"),
                   log_file=RESULTS_DIR / "RUNLOG.csv")


def load_results(experiment: str, domain: str | None = None) -> pd.DataFrame:
    """All stored cells of an experiment as one table."""
    folder = RESULTS_DIR / "amazon" / experiment
    if domain is not None:
        folder = folder / domain
    files = sorted(folder.rglob("*.csv.gz"))
    if not files:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def load_training_logs(experiment: str, domain: str | None = None) -> pd.DataFrame:
    """The training logs of an experiment (steps, best step, stopped early),
    one row per cell of a model that trains in steps."""
    folder = RESULTS_DIR / "amazon" / experiment
    if domain is not None:
        folder = folder / domain
    rows = []
    for file in sorted(folder.rglob("*.training.csv")):
        row = pd.read_csv(file).iloc[0].to_dict()
        row.update(platform=file.parent.name, domain=file.parent.parent.name, cell=file.name[:-len(".training.csv")])
        rows.append(row)
    return pd.DataFrame(rows)
