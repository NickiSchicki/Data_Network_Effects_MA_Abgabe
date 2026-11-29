"""Text per year on the primary Stack Exchange site, the figure fig:rd-llm-years
in Appendix B.3 of the thesis. notebooks/llm/00_prepare.ipynb names this file as
its output but did not leave it in figures/; written 2026-11-25 to draw it from
the prepared data the notebook saved, with the notebook's own plotting code.
The axis label names the month in which the dump ends.

    ~/venvs/dne_v3/bin/python scripts/figure_llm_bytes_per_year.py   -> figures/llm_bytes_per_year.pdf
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from llm import prepare, settings  # noqa: E402

documents, _ = prepare.load_prepared(settings.PRIMARY_SITE)
bytes_per_year = documents.groupby(documents.created.str[:4].astype(int)).n_bytes.sum() / 1e6
colors = ["#4C72B0" if year < 2020 else "#DD8452" for year in bytes_per_year.index]
fig, ax = plt.subplots(figsize=(9, 3))
ax.bar(bytes_per_year.index, bytes_per_year.values, color=colors)
ax.axvline(2019.5, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("year (2024 is excluded: the dump ends in March 2024)")
ax.set_ylabel("million bytes")
fig.tight_layout()
out = HERE / "figures" / "llm_bytes_per_year.pdf"
fig.savefig(out, metadata={"CreationDate": None})
print(f"{settings.PRIMARY_SITE}: {len(bytes_per_year)} years, {bytes_per_year.sum():.1f} million bytes -> {out.relative_to(HERE)}")
print(bytes_per_year.round(1).to_string())
