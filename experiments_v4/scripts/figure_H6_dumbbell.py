"""One figure for H6a and H6b on Amazon: four panels (foreign domain × base),
one line per learning model from the gain of the foreign data (Δ_foreign,
with its 95 % interval, H6a) to the gain of own data of the same volume
(Δ_own, H6b). Replaces amazon_H6a.pdf and amazon_H6b.pdf in the thesis
(decided 2026-10-25). Reads tables/amazon_H6a.csv and
tables/amazon_H6b.csv, writes figures/amazon_H6_dumbbell.pdf.

    ~/venvs/dne_v3/bin/python scripts/figure_H6_dumbbell.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES, FIGURES = HERE / "tables", HERE / "figures"
MODELS = ["itemknn_svd", "svd", "xgboost_strict", "twotower_v2", "bert4rec"]   # linden counts over the focal catalogue only: zero by construction
DOMAINS = [("Toys_and_Games", "Toys"), ("Movies_and_TV", "Movies")]
BASES = [("20% (15,863 users)", "20 % base (15,863 users)"),
         ("60% (47,588 users)", "60 % base (47,588 users)")]
BLUE, GREY, RED = "#4C72B0", "#9E9E9E", "#C44E52"

a = pd.read_csv(TABLES / "amazon_H6a.csv").set_index(["platform", "foreign domain", "base"])
b = pd.read_csv(TABLES / "amazon_H6b.csv").set_index(["platform", "foreign domain", "base"])

# markers that rest on a cell whose training ran to the step budget (tables/amazon_cells_at_budget.csv,
# written by scripts/h6_sensitivity_budget_cells.py): the full foreign cells and the own-data references of E7
budget_marks = set()
budget_file = TABLES / "amazon_cells_at_budget.csv"
if budget_file.exists():
    for row in pd.read_csv(budget_file).itertuples():
        if row.experiment != "E7":
            continue
        parts = dict(p.split("-", 1) for p in row.cell.split("__"))
        if "reference_for" in parts:
            base_n = int(parts["base"]); budget_marks.add((row.model, parts["reference_for"], base_n, "own"))
        elif parts.get("foreign_share") == "1.0":
            base_n = int(parts["n_users"]); budget_marks.add((row.model, parts["foreign"], base_n, "foreign"))
BASE_N = {"20% (15,863 users)": 15863, "60% (47,588 users)": 47588}

plt.rcParams.update({"font.size": 11})
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, sharey=True)
for (domain, domain_label), row in zip(DOMAINS, axes):
    for (base, base_label), ax in zip(BASES, row):
        for y, model in enumerate(MODELS):
            fa, fb = a.loc[(model, domain, base)], b.loc[(model, domain, base)]
            foreign, own = fa.delta, fb["Δ_own"]
            colour = BLUE if fa["foreign helps"] else RED if fa["foreign hurts"] else GREY
            ax.plot([foreign, own], [y, y], color="black", linewidth=1, zorder=1)
            ax.errorbar(foreign, y, xerr=[[foreign - fa.ci_low], [fa.ci_high - foreign]],
                        fmt="o", color=colour, ecolor=colour, capsize=3, markersize=7, zorder=3)
            ax.plot(own, y, marker="D", color="white", markeredgecolor="black", markersize=7, zorder=3)
            for which, x in (("foreign", foreign), ("own", own)):
                if (model, domain, BASE_N[base], which) in budget_marks:
                    ax.annotate("\u2020", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=12, zorder=4)
        ax.axvline(0, color="grey", linestyle=":")
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels(MODELS)
        ax.set_ylim(-0.5, len(MODELS))   # room for the dagger above the top row
        ax.set_title(f"{domain_label} histories, {base_label}", fontsize=11)
        ax.grid(axis="x", color="#EEEEEE")
        ax.set_axisbelow(True)
for ax in axes[1]:
    ax.set_xlabel("Δ AUC against the base")
# legend, once
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=7, label="foreign data: significantly better (H6a holds)"),
           Line2D([], [], marker="o", color=RED, linestyle="", markersize=7, label="foreign data: significantly worse"),
           Line2D([], [], marker="o", color=GREY, linestyle="", markersize=7, label="foreign data: no significant difference"),
           Line2D([], [], marker="D", color="white", markeredgecolor="black", linestyle="", markersize=7,
                  label="own data of the same volume (reference of H6b)")]
if budget_marks:
    handles.append(Line2D([], [], marker="$\u2020$", color="black", linestyle="", markersize=9,
                          label="rests on a cell whose training ran to the step budget"))
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.15, 1, 1))
fig.savefig(FIGURES / "amazon_H6_dumbbell.pdf", metadata={"CreationDate": None})
print("written", FIGURES / "amazon_H6_dumbbell.pdf")
