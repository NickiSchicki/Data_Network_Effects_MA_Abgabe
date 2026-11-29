"""Which cells trained to their step budget, and what the H6 tests of
bert4rec look like without them.

The stopping rule (Appendix B.2.4) ends a cell after four validation
measurements without improvement; the budget is a ceiling that the rule
should make irrelevant. The stored training logs show that 3 of the 381
bert4rec cells ran to the budget. This script lists every such cell across
all experiments and models that train in steps, with the cell's AUC
against the other draws of the same cell, and then repeats the H6a and H6b
tests of Section 5.8 for bert4rec (the same functions as notebook
analysis/06_H6: analysis.compare_conditions, analysis.per_user_gain,
stats.compare_paired, stats.ratio_interval, Benjamini-Hochberg within the
capability) once with every cell, as the rule counts them, and once without
the draws in which a budget cell sits in the arms of that comparison.

Writes tables/amazon_cells_at_budget.csv and
tables/amazon_H6_sensitivity_budget_cells.csv.

    ~/venvs/dne_v3/bin/python scripts/h6_sensitivity_budget_cells.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analysis, metrics, stats                                   # noqa: E402
from amazon import cells, prepare, run, settings                   # noqa: E402

TABLES = settings.TABLES_DIR
DOMAINS = ["Video_Games", "Toys_and_Games", "Movies_and_TV", "Video_Games_3core"]
EXPERIMENTS = ["E1", "E2", "E2c", "E4", "E4b", "E6", "E7", "E7b", "S1"]


def condition_of(cell_name: str) -> dict:
    """The condition encoded in a cell name, without the draw and without the
    volume, which differs between draws of the same condition."""
    parts = dict(p.split("-", 1) for p in cell_name.split("__"))
    draw = int(parts.pop("draw"))
    parts.pop("volume", None)
    if "reference_for" in parts:          # a reference's size is chosen per draw to match the volume
        parts.pop("n_users", None)
    return parts, draw


# ---------------------------------------------------------------- 1. cells at the budget
rows = []
for exp in EXPERIMENTS:
    for domain in DOMAINS:
        try:
            logs = run.load_training_logs(exp, domain)
        except Exception:
            continue
        if len(logs) == 0:
            continue
        logs = logs.copy()
        logs["experiment"], logs["domain"] = exp, domain
        rows.append(logs)
logs = pd.concat(rows, ignore_index=True)
at_budget = logs[~logs.stopped_early].copy()
counts = logs.groupby("platform").stopped_early.agg(cells="count", at_budget=lambda s: int((~s).sum()))
print("cells of the models that train in steps, and how many ran to the budget:\n", counts, "\n")

records = []
for row in at_budget.itertuples():
    folder = ROOT / "results/amazon" / row.experiment / row.domain / row.platform
    stem = row.cell
    cond, draw = condition_of(stem)
    this = pd.read_csv(folder / f"{stem}.csv.gz")
    this_auc = float(metrics.auc(this["rank"], this.n_candidates).mean())
    others = []
    for f in sorted(folder.glob("*.csv.gz")):
        c, d = condition_of(f.stem.replace(".csv", ""))
        if c == cond and d != draw:
            o = pd.read_csv(f); others.append(float(metrics.auc(o["rank"], o.n_candidates).mean()))
    records.append({"experiment": row.experiment, "domain": row.domain, "model": row.platform, "cell": stem, "draw": draw,
                    "steps": int(row.steps), "budget": int(row.budget), "best validation loss": round(float(row.best_validation_loss), 3),
                    "AUC of this cell": round(this_auc, 4), "AUC, other draws of the same cell (mean)": round(float(np.mean(others)), 4) if others else np.nan,
                    "other draws": len(others)})
budget_table = pd.DataFrame(records)
budget_table.to_csv(TABLES / "amazon_cells_at_budget.csv", index=False)
print("cells that ran to the budget:\n", budget_table.to_string(), "\n")

# ---------------------------------------------------------------- 2. H6 for bert4rec without them
MODEL = "bert4rec"
data = prepare.load_prepared(settings.PRIMARY_DOMAIN)
SIZE_OF = {fraction: cells.network_size(fraction, data.network) for fraction in settings.FRACTIONS}
BASES = {share: SIZE_OF[share] for share in settings.E7_BASES}
e1 = analysis.add_scores(run.load_results("E1", settings.PRIMARY_DOMAIN))
e7 = analysis.add_scores(run.load_results("E7", settings.PRIMARY_DOMAIN))
e1_e7 = e1[e1.draw.isin(settings.E7_DRAW_SEEDS)]
budget_e7 = budget_table[(budget_table.experiment == "E7") & (budget_table.model == MODEL)]


def arms_of(base_n, domain):
    """As in notebook 06_H6: base (E1 cells of the E7 draws), half and full (foreign), reference (own data of the same volume)."""
    foreign = e7[(e7.foreign == domain) & (e7.n_users == base_n) & e7.reference_for.isna() & (e7.platform == MODEL)]
    reference = e7[(e7.reference_for == domain) & (e7.base == base_n) & (e7.platform == MODEL)]
    base = e1_e7[(e1_e7.n_users == base_n) & (e1_e7.platform == MODEL)]
    return pd.concat([base.assign(condition="base"),
                      foreign.assign(condition=foreign.foreign_share.map({0.5: "half", 1.0: "full"})),
                      reference.assign(condition="reference")], ignore_index=True)


def budget_draws(base_n, domain, conditions):
    """Draws in which a budget cell sits in one of the given arms of this base and domain."""
    draws = set()
    for row in budget_e7.itertuples():
        cond, draw = condition_of(row.cell)
        if "reference_for" in cond:
            if cond["reference_for"] == domain and int(cond["base"]) == base_n and "reference" in conditions:
                draws.add(draw)
        elif cond.get("foreign") == domain and int(cond["n_users"]) == base_n:
            arm = {"0.5": "half", "1.0": "full"}[cond["foreign_share"]]
            if arm in conditions:
                draws.add(draw)
    return sorted(draws)


out = []
for variant in ["all cells (the rule)", "without the budget cells"]:
    h6a, h6b = [], []
    for domain in settings.OTHER_DOMAINS:
        for share, base_n in BASES.items():
            frame = arms_of(base_n, domain)
            base_label = f"{share:.0%} ({base_n:,} users)"
            # H6a: full against base
            drop = budget_draws(base_n, domain, {"full"}) if variant.startswith("without") else []
            f = frame[~frame.draw.isin(drop) & frame.condition.isin(["base", "full"])]
            t = analysis.compare_conditions(f, "condition", "full", "base", platforms=[MODEL]).iloc[0]
            h6a.append({"variant": variant, "test": "H6a: full foreign data - base", "foreign domain": domain, "base": base_label,
                        "draws dropped": " ".join(map(str, drop)) or "-", "draws": int(t["draws"]), "delta": t["delta"], "ci_low": t["ci_low"],
                        "ci_high": t["ci_high"], "p": t["p"], "mde": t["mde"], "delta_per_draw": t["delta_per_draw"]})
            # the half arm, descriptive
            drop_h = budget_draws(base_n, domain, {"half"}) if variant.startswith("without") else []
            fh = frame[~frame.draw.isin(drop_h) & frame.condition.isin(["base", "half"])]
            th = analysis.compare_conditions(fh, "condition", "half", "base", platforms=[MODEL]).iloc[0]
            h6a.append({"variant": variant, "test": "half foreign data - base (descriptive)", "foreign domain": domain, "base": base_label,
                        "draws dropped": " ".join(map(str, drop_h)) or "-", "draws": int(th["draws"]), "delta": th["delta"], "ci_low": th["ci_low"],
                        "ci_high": th["ci_high"], "p": th["p"], "mde": th["mde"], "delta_per_draw": th["delta_per_draw"]})
            # H6b: own-data gain against foreign gain, paired per user
            drop_b = budget_draws(base_n, domain, {"full", "reference"}) if variant.startswith("without") else []
            fb = frame[~frame.draw.isin(drop_b)]
            d_foreign = analysis.per_user_gain(fb, "condition", "full", "base")
            d_own = analysis.per_user_gain(fb, "condition", "reference", "base")
            users = d_foreign.index.intersection(d_own.index)
            paired = stats.compare_paired(d_own[users].to_numpy(), d_foreign[users].to_numpy())
            ratio = stats.ratio_interval(d_foreign[users].to_numpy(), d_own[users].to_numpy())
            h6b.append({"variant": variant, "test": "H6b: own-data gain - foreign gain", "foreign domain": domain, "base": base_label,
                        "draws dropped": " ".join(map(str, drop_b)) or "-", "draws": int(fb.draw.nunique()),
                        "Δ_own": float(d_own[users].mean()), "Δ_foreign": float(d_foreign[users].mean()),
                        "delta": paired["delta"], "ci_low": paired["ci_low"], "ci_high": paired["ci_high"], "p": paired["p"], "mde": paired["mde"],
                        "ratio foreign / own": ratio["ratio"], "ratio ci_low": ratio["ci_low"], "ratio ci_high": ratio["ci_high"]})
    a = pd.DataFrame(h6a); b = pd.DataFrame(h6b)
    main = a.test.str.startswith("H6a")
    a.loc[main, "p_bh"] = stats.bh(a.loc[main, "p"].to_numpy())           # BH within the capability's four tests, as in 06_H6
    a["foreign helps"] = (a.p_bh < stats.ALPHA) & (a.delta > 0)
    a["foreign hurts"] = (a.p_bh < stats.ALPHA) & (a.delta < 0)
    b["p_bh"] = stats.bh(b["p"].to_numpy())
    b["own better"] = (b.p_bh < stats.ALPHA) & (b.delta > 0)
    b["foreign better"] = (b.p_bh < stats.ALPHA) & (b.delta < 0)
    out += [a, b]
sens = pd.concat(out, ignore_index=True)
sens.insert(0, "model", MODEL)
sens.to_csv(TABLES / "amazon_H6_sensitivity_budget_cells.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
show = ["variant", "test", "foreign domain", "base", "draws dropped", "draws", "Δ_own", "Δ_foreign", "delta", "ci_low", "ci_high", "p_bh",
        "ratio foreign / own", "ratio ci_low", "ratio ci_high", "foreign helps", "foreign hurts", "own better", "foreign better"]
print(sens[[c for c in show if c in sens.columns]].round(4).to_string())

# how the count "own data better in n of 24" changes
h6b_all = pd.read_csv(TABLES / "amazon_H6b.csv")
learners = ["itemknn_svd", "svd", "xgboost_strict", "twotower_v2", "bert4rec", "linden"]
rule = h6b_all[h6b_all.platform.isin(learners)]
sens_b = sens[(sens.variant == "without the budget cells") & sens.test.str.startswith("H6b")]
n_rule = int(rule["own better"].sum())
others = rule[rule.platform != MODEL]
n_sens = int(others["own better"].sum()) + int(sens_b["own better"].sum())
print(f"\nown data significantly better: {n_rule} of {len(rule)} combinations by the rule, {n_sens} of {len(rule)} with bert4rec's tests taken without the budget cells")
print(f"foreign data significantly better: {int(rule['foreign better'].sum())} by the rule, {int(others['foreign better'].sum()) + int(sens_b['foreign better'].sum())} with the sensitivity")
