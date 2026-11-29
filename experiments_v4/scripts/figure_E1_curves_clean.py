"""The E1 growth curves with readable axes: log scale with the grid sizes as
ticks (every second one labelled), the legend sorted by the level at the
full network, the two anchors dashed and named as such. Reads
tables/amazon_E1_levels.csv and tables/llm_E1_levels.csv, writes
figures/amazon_E1_curves_clean.pdf and figures/llm_E1_curves_clean.pdf.
The notebooks keep writing amazon_E1_curves.pdf and llm_E1_curves.pdf; the
thesis uses the clean versions (decided 2026-10-25).

    ~/venvs/dne_v3/bin/python scripts/figure_E1_curves_clean.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES, FIGURES = HERE / "tables", HERE / "figures"
ANCHORS = {"random": "random (no learning)", "tfidf_content": "tfidf_content (no interactions)"}
CROSS_SITE_NLL = None   # the text anchor cross_site is a level, not a curve: drawn from llm_E1_levels if present


def draw(levels, ylabel, xlabel, file_name, lower_is_better=False, anchor_lines=None):
    sizes = [int(c) for c in levels.columns]
    final = levels.iloc[:, -1]
    order = final.sort_values(ascending=lower_is_better).index   # best at the top of the legend
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for model in order:
        y = levels.loc[model].to_numpy()
        if model in ANCHORS:
            ax.plot(sizes, y, linestyle="--", color="grey", marker=".", label=ANCHORS[model])
        else:
            ax.plot(sizes, y, marker="o", markersize=4, label=model)
    for label, value in (anchor_lines or {}).items():
        ax.axhline(value, linestyle="--", color="grey")
        # the label stands at the right end of the line, outside the plot, where no curve crosses it
        ax.annotate(label, xy=(1.02, value), xycoords=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=9, color="grey", annotation_clip=False)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    labelled = {0, 2, 4, 6, 10}                      # every second grid step, without 47,588 / 24,295, which would touch the last label
    ax.set_xticklabels([f"{s:,}" if i in labelled else "" for i, s in enumerate(sizes)], rotation=0)
    ax.set_xticks([], minor=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#EEEEEE")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(FIGURES / file_name, metadata={"CreationDate": None})
    print("written", FIGURES / file_name)


amazon = pd.read_csv(TABLES / "amazon_E1_levels.csv").set_index("platform")
draw(amazon, "mean AUC (higher is better)", "network users (log scale; the grid of E1)", "amazon_E1_curves_clean.pdf")
text = pd.read_csv(TABLES / "llm_E1_levels.csv").set_index("platform")
# the two flat anchors of the ladder, from the thesis text: chance ln 257 = 5.549 lies far above the curves and is left out;
# cross_site (the 13M model trained on cooking, 1.392 nats on scifi) is drawn as a reference line
draw(text, "mean NLL, nats per byte (lower is better)", "network authors (log scale; the grid of E1)",
     "llm_E1_curves_clean.pdf", lower_is_better=True, anchor_lines={"cross_site: trained on\ncooking only (1.392)": 1.392})
