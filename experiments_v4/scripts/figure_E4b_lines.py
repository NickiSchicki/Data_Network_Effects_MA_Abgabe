"""E4b as lines: the value of the deleted data per model, against the share of
the network's data that the cut keeps. Positive = the full network is better
than the cut network (deleting hurts), negative = deleting helps. Two panels,
Amazon and text. Reads tables/amazon_H4b.csv and tables/llm_H4b.csv, writes
figures/amazon_E4b_lines.pdf. Replaces the 21-row dot plot amazon_H4b.pdf in
the thesis (decided 2026-10-25). The text shares (27, 58, 84 %) are
the byte shares of the cuts counted in DESIGN.md Section 4 / thesis B.4.

    ~/venvs/dne_v3/bin/python scripts/figure_E4b_lines.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES, FIGURES = HERE / "tables", HERE / "figures"
AMAZON_ORDER = ["twotower_v2", "itemknn_svd", "svd", "linden", "xgboost_strict", "bert4rec", "popularity"]
TEXT_ORDER = ["ngram", "transformer_13m", "unigram"]
TEXT_SHARE = {"since-2018": 0.27, "since-2016": 0.58, "since-2014": 0.84}
COLOURS = plt.rcParams["axes.prop_cycle"].by_key()["color"]

a = pd.read_csv(TABLES / "amazon_H4b.csv")
t = pd.read_csv(TABLES / "llm_H4b.csv")
a["share"] = a["share of the network's data kept"]
t["share"] = t["data kept"].map(TEXT_SHARE)

plt.rcParams.update({"font.size": 11})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
for ax, table, order, unit in [(ax1, a, AMAZON_ORDER, "Δ AUC"), (ax2, t, TEXT_ORDER, "Δ nats per byte")]:
    for i, model in enumerate(order):
        rows = table[table.platform == model].sort_values("share")
        x = list(rows.share * 100) + [100]
        y = list(rows.delta) + [0]
        ax.plot(x, y, color=COLOURS[i % len(COLOURS)], linewidth=1.6, zorder=2, label=model)
        sig = rows.p_bh < 0.05
        ax.scatter(rows.share[sig] * 100, rows.delta[sig], color=COLOURS[i % len(COLOURS)], s=36, zorder=3)
        ax.scatter(rows.share[~sig] * 100, rows.delta[~sig], facecolor="white", edgecolor=COLOURS[i % len(COLOURS)], s=36, zorder=3)
    ax.axhline(0, color="grey", linestyle=":")
    ax.set_xlabel("share of the network's data kept (%)")
    ax.set_ylabel(f"{unit}: full network minus cut network")
    ax.set_xlim(0, 104)
    ax.grid(color="#EEEEEE")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
ax1.set_title("Amazon: data before 2020, 2018, 2016 deleted", fontsize=11)
ax2.set_title("Text: text before 2018, 2016, 2014 deleted", fontsize=11)
ax1.annotate("deleting hurts", xy=(34, 0.265), fontsize=9, color="grey")   # clear of the lines and the legend
ax1.annotate("deleting helps", xy=(55, -0.155), fontsize=9, color="grey")
fig.tight_layout()
fig.savefig(FIGURES / "amazon_E4b_lines.pdf", metadata={"CreationDate": None})
print("written", FIGURES / "amazon_E4b_lines.pdf")
