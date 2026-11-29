"""How often a few franchises are named in the posts of the network authors of
the scifi site, in the newest E4 window (2018-19) and the oldest (2014-15):
posts in the window, posts that contain the name (lower case, plain substring)
and the share. Feeds the sentence on Infinity War and Doctor Who in Appendix
B.4 (H4) of the thesis. Before 2026-11-25 these shares stood only in a styled
output of notebooks/analysis/04_H4.ipynb; this script computes them from the
prepared data the same way.

    ~/venvs/dne_v3/bin/python scripts/llm_H4_window_examples.py   -> tables/llm_H4_window_examples.csv
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402

from amazon import settings as amazon_settings  # noqa: E402
from llm import cells, prepare, settings  # noqa: E402

documents, authors = prepare.load_prepared(settings.PRIMARY_SITE)
network = set(prepare.network_authors(authors))
franchises = ["infinity war", "the last jedi", "harry potter", "star trek", "lord of the rings", "doctor who"]
rows = []
for end in [settings.E4_WINDOW_ENDS[-1], settings.E4_WINDOW_ENDS[0]]:
    start = cells.window_start(end, settings.E4_WINDOW_MONTHS)
    inside = (documents.created >= start) & (documents.created < end) & documents.author_id.isin(network)
    posts = documents.loc[inside, "text"].str.lower()
    window = f"{start[:4]}-{str(int(end[:4]) - 1)[2:]}"
    for name in franchises:
        hits = int(posts.str.contains(name, regex=False).sum())
        rows.append({"franchise": name, "window": window, "posts in the window": len(posts),
                     "posts naming it": hits, "share of posts (%)": 100 * hits / len(posts)})
table = pd.DataFrame(rows).set_index(["franchise", "window"])
table.to_csv(amazon_settings.TABLES_DIR / "llm_H4_window_examples.csv")
print(table.round(2).to_string())
