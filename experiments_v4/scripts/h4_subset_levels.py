"""Mean AUC per E4 window on the fixed H4 subset (the 348 Video Games cohort
users whose target occurs in all three window cells of every draw), per model,
with the subset Δ (newest minus oldest, per-user mean over draws) and the share
of subset users who gain. Written 2026-10-25 because the thesis reads the
subset result of twotower_v2 and amazon_H4.csv holds only its Δ and p.

    ~/venvs/dne_v3/bin/python scripts/h4_subset_levels.py   -> tables/amazon_H4_subset_levels.csv
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402

import analysis  # noqa: E402
from amazon import cells, prepare, run, settings  # noqa: E402

data = prepare.load_prepared(settings.PRIMARY_DOMAIN)
e4 = analysis.add_scores(run.load_results("E4", settings.PRIMARY_DOMAIN))
target_of = data.cohort.set_index("user_id").target_item
covered = set(data.cohort.user_id)
for draw in sorted(e4.draw.unique()):
    for end in settings.E4_WINDOW_ENDS:
        cell = cells.window_cell(data.train, data.network, end, settings.E4_WINDOW_MONTHS,
                                 settings.E4_USERS, settings.E4_DEPTH, int(draw))
        covered &= set(target_of[target_of.isin(set(cell.item_id))].index)
sub = e4[e4.user_id.isin(covered)]
windows = sorted(e4.window.unique())
newest, oldest = windows[-1], windows[0]
rows = []
for platform, s in sub.groupby("platform"):
    per_user = s.groupby(["user_id", "window"]).auc.mean().unstack()
    diff = per_user[newest] - per_user[oldest]
    row = {"platform": platform, "subset n": int(diff.notna().sum())}
    row.update({f"mean AUC {w}": per_user[w].mean() for w in windows})
    row.update({"subset delta": diff.mean(), "subset share gaining": (diff > 0).mean()})
    rows.append(row)
table = pd.DataFrame(rows).set_index("platform")
table.to_csv(settings.TABLES_DIR / "amazon_H4_subset_levels.csv")
print(table.round(3).to_string())
