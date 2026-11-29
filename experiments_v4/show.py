"""Print what is in results/ right now: mean AUC (Amazon) or mean NLL (LLM)
per model and condition.

    python show.py E1                 # Video Games, columns = network users
    python show.py E2                 # columns = composition (users x interactions each)
    python show.py E4                 # columns = window
    python show.py E6 Toys_and_Games
    python show.py llm E1             # language models, scifi; mean NLL (lower is better)
    python show.py llm E6 cooking.stackexchange.com

Works at any time, also during a run. The numbers are averages over the
draws that exist so far; they are for looking, not for deciding (tests and
verdicts are in the analysis notebooks).
"""
import sys

import pandas as pd

import metrics
from amazon import run, settings


def condition_label(results: pd.DataFrame) -> tuple[pd.Series, list]:
    """One readable label per row, and the order of the columns."""
    e7_columns = [c for c in ("source", "foreign", "reference_for") if c in results.columns]
    if e7_columns and results[e7_columns].notna().any().any():                     # E7, E7b, on both platforms
        def label(row):
            if pd.notna(row.get("source")):                                         # text: the pure transfer
                return f"{int(row.n_users):,} from {row.source}"
            if pd.notna(row.get("reference_for")):
                return f"{int(row.n_users):,} own (reference, {row.reference_for})"
            if pd.isna(row.get("foreign")):
                return f"{int(row.n_users):,}"
            if isinstance(row.foreign, str):                                        # Amazon: the foreign domain
                extra = f"×{row.multiple:g}" if pd.notna(row.get("multiple")) else f"share {row.foreign_share:g}"
                return f"{int(row.n_users):,} + {row.foreign} {extra}"
            extra = f" (×{row.multiple:g})" if pd.notna(row.get("multiple")) else ""   # text: foreign bytes
            return f"{int(row.n_users):,} + {row.foreign / 1e6:.1f} M foreign{extra}"
        labels = results.apply(label, axis=1).astype(str)
        return labels, sorted(labels.unique())
    if results["n_users"].notna().any():
        labels = results["n_users"].astype(int)
        return labels, sorted(labels.unique())
    if results["composition"].notna().any():
        labels = results["composition"] + " (" + results["volume"].map("{:,.0f}".format) + ")"
        # broad before narrow: by the number of users before the "x"; a
        # composition without one (the LLM's E2c, "light") has no such number
        order = (results[["volume", "composition"]].drop_duplicates()
                 .assign(users=lambda frame: pd.to_numeric(frame.composition.str.split("x").str[0], errors="coerce"))
                 .sort_values(["volume", "users"], ascending=[True, False]))
        return labels, list(order.composition + " (" + order.volume.map("{:,.0f}".format) + ")")
    labels = results["window"]
    return labels, sorted(labels.unique(), reverse=True)


def table(experiment: str, domain: str) -> pd.DataFrame:
    results = run.load_results(experiment, domain)
    if results.empty:
        return results
    results["auc"] = metrics.auc(results["rank"], results["n_candidates"])
    results["condition"], order = condition_label(results)
    per_cell = results.groupby(["platform", "condition", "draw"]).auc.mean().reset_index()
    means = per_cell.pivot_table(index="platform", columns="condition", values="auc", aggfunc="mean")
    means = means[[column for column in order if column in means.columns]]
    means.insert(0, "draws", per_cell.groupby("platform").draw.nunique())
    return means.round(3)


def llm_table(experiment: str, site: str) -> pd.DataFrame:
    """The same table for the language models: mean NLL per byte."""
    from llm import run as llm_run
    results = llm_run.load_results(experiment, site)
    if results.empty:
        return results
    results = results.rename(columns={"n_authors": "n_users", "model": "platform"})
    results["condition"], order = condition_label(results)
    per_cell = results.groupby(["platform", "condition", "draw"]).nll.mean().reset_index()
    means = per_cell.pivot_table(index="platform", columns="condition", values="nll", aggfunc="mean")
    means = means[[column for column in order if column in means.columns]]
    means.insert(0, "draws", per_cell.groupby("platform").draw.nunique())
    return means.round(3)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "llm":
        from llm import settings as llm_settings
        experiment = sys.argv[2] if len(sys.argv) > 2 else "E1"
        site = sys.argv[3] if len(sys.argv) > 3 else llm_settings.PRIMARY_SITE
        result = llm_table(experiment, site)
        print(f"no results for {experiment} / {site} yet" if result.empty
              else f"{experiment} · {site} · mean NLL per byte (lower is better)\n{result.to_string()}")
        sys.exit(0)
    experiment = sys.argv[1] if len(sys.argv) > 1 else "E1"
    domain = sys.argv[2] if len(sys.argv) > 2 else settings.PRIMARY_DOMAIN
    result = table(experiment, domain)
    if result.empty:
        print(f"no results for {experiment} / {domain} yet")
    else:
        print(f"{experiment} · {domain} · mean AUC")
        print(result.to_string())
