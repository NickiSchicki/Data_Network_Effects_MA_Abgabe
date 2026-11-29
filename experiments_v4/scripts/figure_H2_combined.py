"""H2 and E2c in one picture: per model the breadth effect at the small volume
(E2a), at the large volume (E2b) and the newcomers' effect of equal shape
(E2c), each with its 95 % interval; two panels, Amazon and text. Reads
tables/amazon_H2.csv, amazon_H2c.csv, llm_H2.csv, llm_H2c.csv, writes
figures/H2_combined.pdf. Replaces the two dot plots amazon_H2.pdf and
llm_H2.pdf in the thesis (decided 2026-10-25).

    ~/venvs/dne_v3/bin/python scripts/figure_H2_combined.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
TABLES, FIGURES = HERE / "tables", HERE / "figures"
BLUE, GREY, RED = "#4C72B0", "#9E9E9E", "#C44E52"
OFFSET = {"E2a": 0.22, "E2b": 0.0, "E2c": -0.22}
MARKER = {"E2a": "o", "E2b": "s", "E2c": "^"}


def colour(row, positive, negative):
    return BLUE if row[positive] else RED if row[negative] else GREY


def panel(ax, h2, h2c, order, positive, negative, c_positive, c_negative, xlabel):
    for y, model in enumerate(order):
        for design in ["E2a", "E2b"]:
            r = h2[(h2.platform == model) & h2.design.str.startswith(design)].iloc[0]
            ax.errorbar(r.delta, y + OFFSET[design], xerr=[[r.delta - r.ci_low], [r.ci_high - r.delta]],
                        fmt=MARKER[design], color=colour(r, positive, negative), capsize=2.5, markersize=6.5, zorder=3)
        rc = h2c[h2c.platform == model]
        if len(rc):
            r = rc.iloc[0]
            ax.errorbar(r.delta, y + OFFSET["E2c"], xerr=[[r.delta - r.ci_low], [r.ci_high - r.delta]],
                        fmt=MARKER["E2c"], color=colour(r, c_positive, c_negative), capsize=2.5, markersize=7, zorder=3)
        if y:
            ax.axhline(y - 0.5, color="#EEEEEE", linewidth=0.8)
    ax.axvline(0, color="grey", linestyle=":")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#EEEEEE")
    ax.set_axisbelow(True)


a, ac = pd.read_csv(TABLES / "amazon_H2.csv"), pd.read_csv(TABLES / "amazon_H2c.csv")
ac = ac[ac.contrast.str.startswith("same shape") & (ac.scope == "all users")]
t, tc = pd.read_csv(TABLES / "llm_H2.csv"), pd.read_csv(TABLES / "llm_H2c.csv")
tc = tc[tc.contrast.str.startswith("against the narrowest")]
amazon_order = list(a[a.design.str.startswith("E2a")].sort_values("delta").platform)
text_order = ["unigram", "transformer_13m", "ngram"]

plt.rcParams.update({"font.size": 11})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
panel(ax1, a, ac, amazon_order, "broad better", "narrow better", "newcomers better", "regulars better",
      "Δ AUC")
panel(ax2, t, tc, text_order, "broad better", "narrow better", "light better", "heavy better",
      "Δ nats per byte")
ax1.set_title("Amazon (Video Games)", fontsize=11)
ax2.set_title("Language models (scifi)", fontsize=11)
handles = [Line2D([], [], marker="o", color="black", linestyle="", markersize=6.5, label="E2a: small volume"),
           Line2D([], [], marker="s", color="black", linestyle="", markersize=6.5, label="E2b: large volume"),
           Line2D([], [], marker="^", color="black", linestyle="", markersize=7, label="E2c: newcomers / light authors, same volume"),
           Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=6.5, label="more users significantly better"),
           Line2D([], [], marker="o", color=RED, linestyle="", markersize=6.5, label="fewer, deeper users significantly better"),
           Line2D([], [], marker="o", color=GREY, linestyle="", markersize=6.5, label="no significant difference")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.14, 1, 1))
fig.savefig(FIGURES / "H2_combined.pdf", metadata={"CreationDate": None})
print("written", FIGURES / "H2_combined.pdf")
