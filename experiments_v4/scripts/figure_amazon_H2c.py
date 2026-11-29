"""E2c on Amazon, newcomers minus regulars at the same volume: the figure
fig:res-h2c of the thesis. notebooks/analysis/02_H2.ipynb drew it with an axis
label that ran out of the picture; written 2026-11-26 to draw it again from the
table the notebook saved, with the notebook's own plotting code and the label
on two lines.

    ~/venvs/dne_v3/bin/python scripts/figure_amazon_H2c.py   -> figures/amazon_H2c.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 14})

table = pd.read_csv(HERE / "tables" / "amazon_H2c.csv")
table = table[table.scope == "all users"].reset_index(drop=True)
table.index = table.platform + " · " + table.contrast.str.split(":").str[0]
order = list(table.index)
colors = ["#4C72B0" if table.loc[row, "newcomers better"] else "#9E9E9E" for row in order]

fig, ax = plt.subplots(figsize=(8, 0.6 + 0.45 * len(table)))
ax.errorbar(table["delta"], range(len(order)),
            xerr=[table["delta"] - table["ci_low"], table["ci_high"] - table["delta"]],
            fmt="none", ecolor="black", capsize=3)
ax.scatter(table["delta"], range(len(order)), color=colors, zorder=3, s=40)
ax.axvline(0, color="grey", linestyle=":")
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order)
ax.set_xlabel("Δ AUC, newcomers minus\nregulars (95 % interval)")
fig.tight_layout()
out = HERE / "figures" / "amazon_H2c.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print(f"{len(table)} rows -> {out.relative_to(HERE)}")
