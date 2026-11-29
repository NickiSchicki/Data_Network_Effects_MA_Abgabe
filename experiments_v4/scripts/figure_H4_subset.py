"""H4 on Amazon in one picture: the newest-minus-oldest window difference on
the whole cohort (circle, with its 95 % interval) and on the 348 users whose
target occurs in all three window cells (diamond, with its interval), joined
by a line per model. Reads tables/amazon_H4.csv, writes
figures/amazon_H4_subset.pdf. Replaces amazon_H4.pdf in the thesis (decided
2026-10-25).

    ~/venvs/dne_v3/bin/python scripts/figure_H4_subset.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parents[1]
TABLES, FIGURES = HERE / "tables", HERE / "figures"
BLUE, GREY, RED = "#4C72B0", "#9E9E9E", "#C44E52"

h4 = pd.read_csv(TABLES / "amazon_H4.csv").set_index("platform").sort_values("delta")
plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for y, (model, r) in enumerate(h4.iterrows()):
    whole_colour = BLUE if r["newer better"] else GREY
    sub_sig = r["subset p_bh"] < 0.05
    sub_colour = (BLUE if r["subset delta"] > 0 else RED) if sub_sig else "white"
    ax.plot([r["subset delta"], r.delta], [y, y], color="black", linewidth=1, zorder=1)
    ax.errorbar(r.delta, y, xerr=[[r.delta - r.ci_low], [r.ci_high - r.delta]], fmt="o", color=whole_colour,
                ecolor=whole_colour, capsize=3, markersize=7, zorder=3)
    ax.errorbar(r["subset delta"], y, xerr=[[r["subset delta"] - r["subset ci_low"]], [r["subset ci_high"] - r["subset delta"]]],
                fmt="D", color=sub_colour, markeredgecolor="black", ecolor="black", capsize=3, markersize=7, zorder=4)
ax.axvline(0, color="grey", linestyle=":")
ax.set_yticks(range(len(h4)))
ax.set_yticklabels(h4.index)
ax.set_xlabel("Δ AUC: newest window (2020–21) minus oldest window (2016–17), equal volume and shape")
ax.grid(axis="x", color="#EEEEEE")
ax.set_axisbelow(True)
handles = [Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=7, label="all 3,000 cohort users: newer significantly better"),
           Line2D([], [], marker="o", color=GREY, linestyle="", markersize=7, label="all 3,000 cohort users: no significant difference"),
           Line2D([], [], marker="D", color="white", markeredgecolor="black", linestyle="", markersize=7,
                  label="348 users whose target every window knows (white: n.s.)"),
           Line2D([], [], marker="D", color=RED, markeredgecolor="black", linestyle="", markersize=7, label="same, older significantly better")]
ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "amazon_H4_subset.pdf", metadata={"CreationDate": None})
print("written", FIGURES / "amazon_H4_subset.pdf")
