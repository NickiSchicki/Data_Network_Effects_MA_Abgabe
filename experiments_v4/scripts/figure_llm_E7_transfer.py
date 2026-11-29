"""The pure transfer curve on text: the figure fig:res-e7-transfer of the
thesis. notebooks/analysis/06_H6.ipynb drew it with an axis label that ran out
of the picture; written 2026-11-26 to draw it again from the two tables the
notebooks saved (tables/llm_E1_levels.csv for the own network,
tables/llm_E7_transfer.csv for the cooking network), with the notebook's own
plotting code and the label on two lines.

    ~/venvs/dne_v3/bin/python scripts/figure_llm_E7_transfer.py   -> figures/llm_E7_transfer.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 14})

own_curve = pd.read_csv(HERE / "tables" / "llm_E1_levels.csv", index_col="platform")
transfer_curve = pd.read_csv(HERE / "tables" / "llm_E7_transfer.csv", index_col="platform")
own_curve.columns, transfer_curve.columns = own_curve.columns.astype(int), transfer_curve.columns.astype(int)

fig, ax = plt.subplots(figsize=(8, 4.2))
for model, color in [("transformer_13m", "#4C72B0"), ("ngram", "#55A868")]:
    ax.plot(own_curve.columns, own_curve.loc[model], marker="o", color=color, label=f"{model}, own (scifi) network")
    ax.plot(transfer_curve.columns, transfer_curve.loc[model], marker="s", linestyle="--", color=color, label=f"{model}, cooking network")
ax.set_xscale("log")
ax.set_xlabel("network authors (log scale)")
ax.set_ylabel("mean NLL on the scifi cohort\n(lower = better)")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
out = HERE / "figures" / "llm_E7_transfer.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print(f"-> {out.relative_to(HERE)}")
