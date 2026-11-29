"""The two Stack Exchange sites after preparation: documents, bytes before and
after the cutoff, the cohort and its history groups, the validation authors and
the network. Feeds Table tab:rd-sites in Appendix B.3 of the thesis and the
counts in the sentences around it. notebooks/llm/00_prepare.ipynb names this
file as its output but did not leave it on disk; written 2026-11-25 to compute
it from the prepared data the notebook saved, the same way the notebook does.

The notebook's summary holds the cohort history before the 65,000-byte cap;
the thesis table gives it after the cap, so both are here.

    ~/venvs/dne_v3/bin/python scripts/llm_site_summary.py   -> tables/llm_site_summary.csv
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402

from amazon import settings as amazon_settings  # noqa: E402
from llm import prepare, settings  # noqa: E402

summary = {}
for site in [settings.PRIMARY_SITE, settings.REPLICATION_SITE]:
    documents, authors = prepare.load_prepared(site)
    cohort = prepare.cohort_authors(authors)
    network = prepare.network_authors(authors)
    capped = authors.set_index("author_id").history_bytes_capped
    summary[site] = {
        "documents": len(documents),
        "bytes before the cutoff": int(prepare.before_cutoff(documents).n_bytes.sum()),
        "bytes after the cutoff": int(prepare.after_cutoff(documents).n_bytes.sum()),
        "cohort": len(cohort),
        "low_history": int((cohort.group == "low_history").sum()),
        "no history at all": int((cohort.history_bytes == 0).sum()),
        "1 to 3,999 bytes of history": int(((cohort.history_bytes > 0) & (cohort.group == "low_history")).sum()),
        "warm": int((cohort.group == "warm").sum()),
        "cohort history, capped (never training data)": int(cohort.history_bytes_capped.sum()),
        "cohort history, uncapped": int(cohort.history_bytes.sum()),
        "validation": int((authors.role == "validation").sum()),
        "network authors": len(network),
        "network bytes (capped)": int(capped.loc[network].sum()),
    }
summary = pd.DataFrame(summary)
summary.index.name = "quantity"
summary.to_csv(amazon_settings.TABLES_DIR / "llm_site_summary.csv")
print(summary.to_string())
