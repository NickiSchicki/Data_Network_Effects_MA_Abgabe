"""Which cells of the 13 M language model trained to the ceiling of 16,000
steps, and how much text each cell held.

The training rule (llm/train.py, llm/settings.py) measures the validation
loss every 250 steps and ends a cell after four measurements in a row that
do not improve the best loss by at least 0.001 nats per byte; 16,000 steps
are the ceiling. Every cell of transformer_13m stored its training curve
(results/llm/<experiment>/<site>/transformer_13m/<cell>.curve.csv, one row
per measurement). This script reads all of them and replays the stopping
rule on the stored losses. The rule keeps the model of the last measurement
that improved by at least 0.001 (the kept checkpoint); the table gives the
lowest measured loss next to it, because a curve can still fall by less than
that.

The stored results name the volume of text for some cells only (E2 and E2c
in full, E7 and E7b the foreign part), so every cell's training text is
built again with the functions the run notebooks used (llm/cells.py, the
loops of notebooks/llm/01, 02, 04, 05 and 06) and its length is taken. With
it the table says how many bytes the training read for every byte of the
cell's text up to its last step (32 crops of 512 bytes per step, drawn at
random, so this is how often a byte was read on average and not a number of
ordered passes).

Writes
    tables/llm_cells_at_budget.csv             one row per cell (177)
    tables/llm_cells_at_budget_summary.csv     one row per condition

    ~/venvs/dne_v3/bin/python scripts/llm_cells_at_budget.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm import cells, prepare, run, settings                      # noqa: E402

TABLES = ROOT / "tables"
MODEL = "transformer_13m"
BUDGET = settings.TRANSFORMER_13M["max_steps"]
BYTES_PER_STEP = settings.TRAINING["batch_size"] * settings.TRANSFORMER_13M["block_size"]
PATIENCE = settings.TRAINING["patience"]
MIN_DELTA = settings.TRAINING["min_delta"]
SCIFI, COOKING = settings.PRIMARY_SITE, settings.REPLICATION_SITE
EXPERIMENTS = ["E1", "E2", "E2c", "E4", "E4b", "E6", "E7", "E7b"]


# ---------------------------------------------------------------- 1. the stored training curves
def replay(curve: pd.DataFrame) -> dict:
    """The stopping rule of train.train on one stored curve."""
    best, best_step, misses = float("inf"), None, 0
    for step, loss in zip(curve.step, curve.validation_nll):
        if loss < best - MIN_DELTA:
            best, best_step, misses = loss, int(step), 0
        else:
            misses += 1
    lowest = curve.loc[curve.validation_nll.idxmin()]
    return {"steps": int(curve.step.iloc[-1]), "step of the kept checkpoint": best_step,
            "validation loss of the kept checkpoint": best,
            "measurements without an improvement of 0.001 at the end": misses,
            "step of the lowest measured loss": int(lowest.step), "lowest measured loss": lowest.validation_nll}


records = []
for experiment in EXPERIMENTS:
    curves = run.load_side_files(experiment, ".curve.csv")
    curves = curves[curves.model == MODEL]
    for (site, cell), curve in curves.groupby(["site", "cell"], sort=True):
        condition, draw = cell.rsplit("__draw-", 1)
        if experiment == "E7b":                    # the foreign bytes differ between the draws of one condition
            condition = condition.split("__foreign-")[0]
        records.append({"experiment": experiment, "site": site, "condition": condition, "draw": int(draw),
                        "cell": cell, **replay(curve)})
table = pd.DataFrame(records)
table["budget"] = BUDGET
table["ran to the budget"] = table.steps == BUDGET
# at the last step both can hold: the budget is reached and the rule would stop
misses = "measurements without an improvement of 0.001 at the end"
table["stopping rule met at the last step"] = table[misses] >= PATIENCE
table["lowest loss at the last measurement"] = table["step of the lowest measured loss"] == table.steps
if not (table["stopping rule met at the last step"] | table["ran to the budget"]).all():
    raise ValueError("a cell ended before the budget without the stopping rule")
if (table[misses] > PATIENCE).any():
    raise ValueError("a cell trained on after the stopping rule was met")


# ---------------------------------------------------------------- 2. the training text of every cell
def site_data(site: str):
    documents, authors = prepare.load_prepared(site)
    network = prepare.network_authors(authors)
    return documents, authors, network, cells.network_texts(documents, network)


documents, authors, network, texts = site_data(SCIFI)
other_documents, other_authors, other_network, other_texts = site_data(COOKING)
DRAWS = run.DRAW_SEEDS
E6_DRAWS = [seed for seed in settings.E6_DRAW_SEEDS if seed in DRAWS]
E4B_SEEDS = [seed for seed in settings.E4B_SEEDS if seed in DRAWS]
volume = {}                                    # (experiment, site, cell name) -> bytes


def note(experiment, site, condition, stream):
    volume[(experiment, site, run.cell_name(condition))] = len(stream)


# E1 (notebook 01): growth paths on science fiction
for draw in DRAWS:
    path = cells.growth_path(network, seed=draw)
    for fraction in settings.FRACTIONS:
        n_authors = cells.network_size(fraction, network)
        note("E1", SCIFI, {"n_authors": n_authors, "draw": draw}, cells.growth_cell(texts, path, n_authors, draw))

# E2 and E2c (notebook 02): a fixed volume split between authors
light = cells.light_authors(authors, settings.E2C_LIGHT_MAX_BYTES)
for design in settings.E2_DESIGNS.values():
    pool = cells.composition_pool(authors, design["pool_min_depth"])
    for draw in DRAWS:
        for n_authors, depth in design["compositions"]:
            note("E2", SCIFI, {"composition": f"{n_authors}x{depth}", "volume": design["volume"], "draw": draw},
                 cells.composition_cell(texts, pool, n_authors, depth, draw))
for draw in DRAWS:
    e2a = settings.E2_DESIGNS["E2a"]["volume"]
    note("E2c", SCIFI, {"composition": "light", "volume": e2a, "draw": draw},
         cells.light_authors_cell(texts, light, e2a, draw))

# E4 and E4b (notebook 04): windows of equal volume, and the network after a deletion
for end in settings.E4_WINDOW_ENDS:
    start = cells.window_start(end, settings.E4_WINDOW_MONTHS)
    label = f"{start[:4]}-{int(end[:4]) - 1}"
    window = cells.window_texts(documents, network, end, settings.E4_WINDOW_MONTHS)
    for draw in DRAWS:
        note("E4", SCIFI, {"window": label, "draw": draw}, cells.window_cell(window, settings.E4_VOLUME, draw))
for date in settings.E4B_DELETE_BEFORE:
    kept = cells.texts_since(documents, network, date)
    for seed in E4B_SEEDS:
        note("E4b", SCIFI, {"window": f"since-{date[:4]}", "draw": seed}, cells.deletion_cell(kept, seed))

# E6 (notebook 05): growth paths on cooking
for draw in E6_DRAWS:
    path = cells.growth_path(other_network, seed=draw)
    for n_authors in cells.replication_sizes(network, other_network):
        note("E6", COOKING, {"n_authors": n_authors, "draw": draw},
             cells.growth_cell(other_texts, path, n_authors, draw))

# E7 and E7b (notebook 06): science-fiction text plus cooking text
cooking_bytes = int(other_authors.set_index("author_id").history_bytes_capped.loc[other_network].sum())
foreign_volumes = [int(round(share * cooking_bytes)) for share in settings.E7_FOREIGN_SHARES]
for draw in DRAWS:
    path = cells.growth_path(network, seed=draw)
    for base_share in settings.E7_BASES:
        n_base = cells.network_size(base_share, network)
        own = cells.growth_cell(texts, path, n_base, draw)
        for foreign_bytes in foreign_volumes:
            note("E7", SCIFI, {"n_authors": n_base, "foreign": foreign_bytes, "draw": draw},
                 np.concatenate([own, cells.authors_until_volume(other_texts, foreign_bytes, draw)]))
    n_entry = cells.network_size(settings.E7B_BASE, network)
    own = cells.growth_cell(texts, path, n_entry, draw)
    for multiple in settings.E7B_FOREIGN_MULTIPLES:
        foreign_bytes = multiple * len(own)
        note("E7b", SCIFI, {"n_authors": n_entry, "multiple": multiple, "foreign": foreign_bytes, "draw": draw},
             np.concatenate([own, cells.authors_until_volume(other_texts, foreign_bytes, draw)]))

keys = list(zip(table.experiment, table.site, table.cell))
if set(keys) != set(volume):
    raise ValueError("the rebuilt cells and the stored curves do not name the same cells")
table["training bytes"] = [volume[key] for key in keys]
table["bytes read per training byte"] = (table.steps * BYTES_PER_STEP / table["training bytes"]).round(2)

columns = ["experiment", "site", "condition", "draw", "training bytes", "steps", "budget", "ran to the budget",
           "step of the kept checkpoint", "measurements without an improvement of 0.001 at the end",
           "stopping rule met at the last step", "validation loss of the kept checkpoint",
           "step of the lowest measured loss", "lowest measured loss", "lowest loss at the last measurement",
           "bytes read per training byte", "cell"]
table = table.sort_values(["experiment", "site", "training bytes", "condition", "draw"])[columns]
table.to_csv(TABLES / "llm_cells_at_budget.csv", index=False)


# ---------------------------------------------------------------- 3. one row per condition
def summarize(group: pd.DataFrame) -> pd.Series:
    at_budget = group[group["ran to the budget"]]
    return pd.Series({
        "cells": len(group),
        "ran to the budget": len(at_budget),
        "training bytes, smallest": group["training bytes"].min(),
        "training bytes, largest": group["training bytes"].max(),
        "steps, smallest": group.steps.min(),
        "steps, largest": group.steps.max(),
        "step of the kept checkpoint, smallest": group["step of the kept checkpoint"].min(),
        "step of the kept checkpoint, largest": group["step of the kept checkpoint"].max(),
        "at the budget with an improvement of 0.001 at the last measurement":
            int((at_budget["measurements without an improvement of 0.001 at the end"] == 0).sum()),
        "at the budget with the lowest loss at the last measurement":
            int(at_budget["lowest loss at the last measurement"].sum()),
        "at the budget with the stopping rule met at the last step":
            int(at_budget["stopping rule met at the last step"].sum()),
    })


summary = (table.groupby(["experiment", "site", "condition"], sort=False).apply(summarize, include_groups=False)
           .reset_index())
summary.to_csv(TABLES / "llm_cells_at_budget_summary.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
at_budget = table[table["ran to the budget"]]
print(f"cells of {MODEL}: {len(table)}, ran the full {BUDGET:,} steps: {len(at_budget)}")
print(f"of these, improved by at least {MIN_DELTA} at the last measurement: "
      f"{int((at_budget['measurements without an improvement of 0.001 at the end'] == 0).sum())}; "
      f"lowest measured loss at the last measurement: {int(at_budget['lowest loss at the last measurement'].sum())}; "
      f"stopping rule met at the last step as well: {int(at_budget['stopping rule met at the last step'].sum())}\n")
print(table.groupby(["experiment", "site"], sort=False)["ran to the budget"].agg(cells="count", at_budget="sum"), "\n")
print(summary.to_string(index=False), "\n")
early = table[~table["ran to the budget"]]
print(f"largest cell that stopped early: {early['training bytes'].max():,} bytes; "
      f"smallest cell that ran to the budget: {at_budget['training bytes'].min():,} bytes\n")
shown = ["experiment", "site", "condition", "draw", "training bytes", "steps", "step of the kept checkpoint"]
print("cells that stopped early although they hold at least as much text as the smallest cell at the budget:")
print(early[early["training bytes"] >= at_budget["training bytes"].min()][shown].to_string(index=False), "\n")
print("cells at the budget for which the stopping rule was met at the last step as well:")
print(at_budget[at_budget["stopping rule met at the last step"]][shown].to_string(index=False), "\n")
print("written:", TABLES / "llm_cells_at_budget.csv", "and", TABLES / "llm_cells_at_budget_summary.csv")
