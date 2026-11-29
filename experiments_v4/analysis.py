"""Steps the analysis notebooks share. The statistics themselves are in
stats.py; this file only prepares the comparisons.

The central step is compare_conditions: for every model, the same users under
two conditions (two network sizes, two compositions, two windows), averaged
per user over the draws, then compared with stats.compare_paired. It also
returns Δ per draw, so a reader can see whether all draws agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import metrics
import stats


def llm_scores(results: pd.DataFrame) -> pd.DataFrame:
    """Language-model results in the shape the steps below expect: model ->
    platform, author_id -> user_id, group -> stratum, n_authors -> n_users,
    site -> domain. Two scores where higher is better:

    neg_nll  −NLL: the tests compare it, so that a positive Δ means "better"
             as with AUC
    skill    1 − NLL / ln 257: 0 = guessing uniformly, 1 = always right; the
             bounded analogue of Gini, used for the elasticity
    """
    results = results.rename(columns={"model": "platform", "author_id": "user_id", "group": "stratum",
                                      "n_authors": "n_users", "site": "domain"}).copy()
    results["neg_nll"] = -results["nll"]
    results["skill"] = 1 - results["nll"] / np.log(257)
    return results


def add_scores(results: pd.DataFrame) -> pd.DataFrame:
    """AUC and Gini per row, and the top-10 metrics for the sensitivity
    tables, all computed from the stored rank (metrics.py)."""
    results = results.copy()
    results["auc"] = metrics.auc(results["rank"], results["n_candidates"])
    results["gini"] = metrics.gini(results["rank"], results["n_candidates"])
    results["hit_at_10"] = metrics.hit_at_10(results["rank"])
    results["hit_at_50"] = metrics.hit_at_k(results["rank"], 50)
    results["hit_at_100"] = metrics.hit_at_k(results["rank"], 100)
    results["ndcg_at_10"] = metrics.ndcg_at_10(results["rank"])
    results["mrr"] = metrics.mrr(results["rank"])
    return results


def stratum_weights(train: pd.DataFrame) -> dict:
    """The share of every stratum among all training users of a domain: the
    population weights of the sensitivity next to the stratum-balanced
    cohort mean (DESIGN.md Section 12, point 8)."""
    from amazon import prepare, settings
    depth = train.user_id.value_counts()
    return {stratum: float(prepare.in_stratum(depth, stratum).mean()) for stratum in settings.STRATA}


def weighted_delta(differences: pd.Series, stratum_of: pd.Series, weights: dict) -> dict:
    """Δ with the strata weighted as in the population instead of equally:
    the mean difference per stratum, weighted by `weights`, with a 95 %
    bootstrap interval (users resampled within each stratum)."""
    groups = {stratum: differences[stratum_of[differences.index] == stratum].to_numpy() for stratum in weights}
    rng = np.random.RandomState(stats.BOOTSTRAP_SEED)
    point = sum(weights[s] * groups[s].mean() for s in weights)
    resampled = np.empty(stats.BOOTSTRAP_SAMPLES)
    for b in range(stats.BOOTSTRAP_SAMPLES):
        resampled[b] = sum(weights[s] * groups[s][rng.randint(0, len(groups[s]), len(groups[s]))].mean() for s in weights)
    return {"delta_weighted": float(point), "ci_low": float(np.percentile(resampled, 2.5)),
            "ci_high": float(np.percentile(resampled, 97.5)),
            **{f"delta {s}": float(groups[s].mean()) for s in weights}}


def equivalent_size(curve: pd.Series, target: float) -> float:
    """The network size at which a growth curve (mean score by size, rising)
    reaches `target`, interpolated linearly in log(size) between the two
    grid points around it. NaN if the curve never reaches it, 0 if it is
    above the target already at its smallest size... which the smallest
    grid size reports as itself. The exchange rate "algorithm against
    data" and the ignition point are read from it (DESIGN.md Section 11)."""
    curve = curve.sort_index()
    sizes, levels = curve.index.to_numpy(dtype=float), curve.to_numpy(dtype=float)
    if levels[0] >= target:
        return float(sizes[0])
    for k in range(1, len(sizes)):
        if levels[k] >= target:
            share = (target - levels[k - 1]) / (levels[k] - levels[k - 1])
            return float(np.exp(np.log(sizes[k - 1]) + share * (np.log(sizes[k]) - np.log(sizes[k - 1]))))
    return float("nan")


def per_user(results: pd.DataFrame, condition_column: str, condition_value, metric: str = "auc") -> pd.Series:
    """One value per user: the metric under one condition, averaged over the draws."""
    rows = results[results[condition_column] == condition_value]
    return rows.groupby("user_id")[metric].mean()


def per_draw_delta(results: pd.DataFrame, condition_column: str, high, low, metric: str = "auc") -> list[float]:
    """Δ = mean(high) − mean(low) within each draw."""
    deltas = []
    for draw, rows in results.groupby("draw"):
        high_mean = rows.loc[rows[condition_column] == high, metric].mean()
        low_mean = rows.loc[rows[condition_column] == low, metric].mean()
        deltas.append(float(high_mean - low_mean))
    return deltas


def compare_conditions(results: pd.DataFrame, condition_column: str, high, low,
                       metric: str = "auc", platforms=None) -> pd.DataFrame:
    """For every model: Δ = high − low over the same users, with p, MDE,
    interval and Δ per draw. p-values are not yet corrected (see stats.bh).
    A model without results under both conditions gets no row (it is not
    computed yet; it must not look like "no difference")."""
    rows = []
    if platforms is None:
        platforms = sorted(results.platform.unique())
    for platform in platforms:
        own = results[results.platform == platform]
        high_values = per_user(own, condition_column, high, metric)
        low_values = per_user(own, condition_column, low, metric)
        users = high_values.index.intersection(low_values.index)
        if len(users) == 0:
            continue
        comparison = stats.compare_paired(high_values[users].to_numpy(), low_values[users].to_numpy())
        draw_deltas = per_draw_delta(own, condition_column, high, low, metric)
        comparison["platform"] = platform
        comparison["draws"] = len(draw_deltas)
        comparison["delta_per_draw"] = " ".join(f"{value:+.3f}" for value in draw_deltas)
        comparison["all_draws_same_sign"] = bool(len(set(np.sign(draw_deltas))) == 1)
        rows.append(comparison)
    if not rows:
        return pd.DataFrame(columns=["delta", "ci_low", "ci_high", "p", "mde", "n", "draws", "delta_per_draw",
                                     "all_draws_same_sign"], index=pd.Index([], name="platform"))
    return pd.DataFrame(rows).set_index("platform")


def correct_and_decide(table: pd.DataFrame, direction: int) -> pd.DataFrame:
    """Benjamini-Hochberg over the rows, then the decision of the one rule:
    counts if p_BH < 0.05 and Δ points in the expected direction
    (direction = +1: Δ > 0 expected, −1: Δ < 0 expected)."""
    table = table.copy()
    table["p_bh"] = stats.bh(table["p"].to_numpy())
    table["counts"] = (table["p_bh"] < stats.ALPHA) & (np.sign(table["delta"]) == direction)
    return table


def per_user_gain(results: pd.DataFrame, condition_column: str, high, low,
                  metric: str = "auc") -> pd.Series:
    """Per user: metric at high minus metric at low, each averaged over the draws."""
    return per_user(results, condition_column, high, metric) - per_user(results, condition_column, low, metric)


def elasticity_per_draw(results: pd.DataFrame, size_column: str = "n_users", metric: str = "gini") -> list[dict]:
    """For each draw: the elasticity of the mean score on network size."""
    out = []
    for draw, rows in results.groupby("draw"):
        curve = rows.groupby(size_column)[metric].mean()
        fit = stats.elasticity(curve.index.to_numpy(), curve.to_numpy())
        fit["draw"] = draw
        out.append(fit)
    return out


def existence(e1: pd.DataFrame, platforms, metric: str = "auc") -> pd.DataFrame:
    """H1a for every model: largest against smallest network, corrected over
    the models. Column E = the larger network is significantly better.
    Every analysis notebook recomputes this, so none depends on another.
    For the language models: metric="neg_nll"."""
    sizes = sorted(e1.n_users.dropna().unique())
    table = compare_conditions(e1, "n_users", max(sizes), min(sizes), metric=metric, platforms=platforms)
    return correct_and_decide(table, direction=+1).rename(columns={"counts": "E"})


def equal_steps(results: pd.DataFrame, start, middle, end, metric: str = "auc",
                size_column: str = "n_users") -> dict:
    """H1b for one model: the per-user gain of the second step (middle -> end)
    against that of the first (start -> middle), same users. Δ < 0 = the
    second step adds less (diminishing returns)."""
    first = per_user_gain(results, size_column, middle, start, metric)
    second = per_user_gain(results, size_column, end, middle, metric)
    comparison = stats.compare_paired(second.to_numpy(), first[second.index].to_numpy())
    deltas = []
    for draw, rows in results.groupby("draw"):
        means = rows.groupby(size_column)[metric].mean()
        deltas.append(float((means[end] - means[middle]) - (means[middle] - means[start])))
    comparison.update({"first step gain": float(first.mean()), "second step gain": float(second.mean()),
                       "delta_per_draw": " ".join(f"{value:+.3f}" for value in deltas),
                       "all_draws_same_sign": len(set(np.sign(deltas))) == 1})
    return comparison


def increment_profile(results: pd.DataFrame, metric: str = "auc", size_column: str = "n_users") -> pd.DataFrame:
    """H1b, descriptive: the gain of every step of the E1 grid for one model.

    The H1b test compares two equal steps in the upper part of the network
    (20 % -> 60 % against 60 % -> 100 %). This table shows every step, so the
    lower end of the curve is visible too: a classical network effect would
    start flat or convex there (the ignition threshold), a data effect gains
    most on its first users. The steps have different widths (the first adds
    4 % of the network, the last 20 %), so the gain is also given per 10 % of
    the largest network. The step gains add up to the H1a gain, because the
    same users are in every cell; the notebook checks that.
    """
    sizes = sorted(results[size_column].unique())
    largest = sizes[-1]
    rows = []
    for small, large in zip(sizes[:-1], sizes[1:]):
        gain = per_user_gain(results, size_column, large, small, metric)
        draw_deltas = per_draw_delta(results, size_column, large, small, metric)
        step_width = (large - small) / largest
        rows.append({
            "from": small,
            "to": large,
            "step width": step_width,
            "gain": float(gain.mean()),
            "gain per 10 % of network": float(gain.mean()) / step_width * 0.1,
            "share_gaining": float((gain > 0).mean()),
            "all_draws_same_sign": bool(len(set(np.sign(draw_deltas))) == 1),
        })
    table = pd.DataFrame(rows)
    table["share of total gain"] = table["gain"] / table["gain"].sum()
    return table


def gain_by_group(results: pd.DataFrame, high, low, metric: str = "auc", size_column: str = "n_users",
                  group_a: str = "warm", group_b: str = "low_history") -> dict:
    """H5 for one model: per-user gain (low -> high network), group a against
    group b (two groups of different users, stats.compare_groups).
    Δ > 0 = group a gains more."""
    gain = per_user_gain(results, size_column, high, low, metric)
    group_of = results.drop_duplicates("user_id").set_index("user_id").stratum
    a, b = gain[group_of[gain.index] == group_a], gain[group_of[gain.index] == group_b]
    comparison = stats.compare_groups(a.to_numpy(), b.to_numpy())
    deltas = []
    for draw, rows in results.groupby("draw"):
        by_user = rows.pivot_table(index="user_id", columns=size_column, values=metric)
        draw_gain = by_user[high] - by_user[low]
        groups = group_of[draw_gain.index]
        deltas.append(float(draw_gain[groups == group_a].mean() - draw_gain[groups == group_b].mean()))
    comparison.update({f"gain {group_b.replace('_', ' ')}": float(b.mean()), f"gain {group_a}": float(a.mean()),
                       "delta_per_draw": " ".join(f"{value:+.3f}" for value in deltas),
                       "all_draws_same_sign": len(set(np.sign(deltas))) == 1})
    return comparison
