"""The statistics of the study, on one page.

Every comparison follows one rule (DESIGN.md, Section 4):

1. Per user, average the outcome over the draws (ten on Video Games, five on text).
2. Test whether the mean difference over users could be chance:
   - the same users under two conditions: sign-flip permutation test
   - two groups of different users (only H5): permutation of the group labels
3. Correct the p-values with Benjamini-Hochberg across the models of a
   hypothesis (many models are tested at once, so some would pass by chance).

A difference counts if p_BH < 0.05 and it points in the direction the
hypothesis predicts. Reported with every decision: the difference Δ, its 95 %
bootstrap interval, the smallest difference the comparison could have
detected (MDE), and for paired comparisons the share of users who gain.

The test is about the mean because everything that is reported is a mean
(Δ, its interval, the MDE, the share of the growth gain), and the hypotheses
speak of the performance for the cohort. A rank test (Wilcoxon) asks whether
the typical user gains; where many users gain a little and a few lose a lot,
it can disagree with the mean (decided 2026-10-12, DESIGN.md Section 4).

checks/stats_examples.py runs every function on a small example worked out by
hand.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from scipy import stats as scipy_stats

ALPHA = 0.05
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0
PERMUTATIONS = 20_000      # random rearrangements when there are too many to list all
EXACT_UP_TO = 65_536       # up to this many, every rearrangement is listed (exact p)
PERMUTATION_SEED = 0
Z_FOR_MDE = 2.8      # 1.96 (two-sided 5 % test) + 0.84 (80 % power)


# ---------------------------------------------------------------- comparisons
def sign_flip_p(differences) -> float:
    """Two-sided p-value of a sign-flip permutation test on the mean.

    If the condition made no difference, each user's difference would be as
    likely positive as negative. So flip the signs at random and see how often
    the mean of the flipped differences is at least as far from 0 as the
    observed mean. With at most 16 users every one of the 2^n sign patterns
    is listed (exact p); otherwise 20,000 random patterns, p = (k + 1) / (N + 1).
    """
    d = np.asarray(differences, dtype=float)
    observed = abs(d.mean()) - 1e-12
    n = len(d)
    if 2 ** n <= EXACT_UP_TO:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        return float((np.abs((signs * d).mean(axis=1)) >= observed).mean())
    rng = np.random.RandomState(PERMUTATION_SEED)
    at_least, done = 0, 0
    while done < PERMUTATIONS:
        size = min(1_000, PERMUTATIONS - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, n))
        at_least += int((np.abs(signs @ d / n) >= observed).sum())
        done += size
    return (at_least + 1) / (PERMUTATIONS + 1)


def label_permutation_p(group_a, group_b) -> float:
    """Two-sided p-value of a permutation test on the difference of two means.

    If the groups did not differ, any split of all values into groups of the
    same sizes would be as likely as the observed one. Count how often a split
    gives a difference of means at least as large as the observed one. Exact
    over all splits when there are at most 65,536; otherwise 20,000 random
    splits, p = (k + 1) / (N + 1).
    """
    a, b = np.asarray(group_a, dtype=float), np.asarray(group_b, dtype=float)
    values = np.concatenate([a, b])
    total, n_a, n = values.sum(), len(a), len(values)
    observed = abs(a.mean() - b.mean()) - 1e-12

    def difference(sum_a):
        return np.abs(sum_a / n_a - (total - sum_a) / (n - n_a))

    if comb(n, n_a) <= EXACT_UP_TO:
        sums = np.array([values[list(chosen)].sum() for chosen in combinations(range(n), n_a)])
        return float((difference(sums) >= observed).mean())
    rng = np.random.RandomState(PERMUTATION_SEED)
    at_least = sum(int(difference(values[rng.permutation(n)[:n_a]].sum()) >= observed)
                   for _ in range(PERMUTATIONS))
    return (at_least + 1) / (PERMUTATIONS + 1)


def compare_paired(high, low) -> dict:
    """The same users under two conditions (for example a large and a small
    network). Δ = mean(high − low), tested with sign_flip_p.

    MDE = 2.8 × SD(differences) / √n: the smallest Δ this comparison finds
    with 80 % probability. share_gaining: the share of users whose
    difference is above 0 (the typical user, next to the average).
    d = Δ / SD(differences), Cohen's d for paired values (d_z in Lakens
    2013). It is reported, not used in the decision: it grows with how
    precisely a single user is measured, not only with the size of Δ.
    """
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    differences = high - low
    p_value = 1.0 if np.all(differences == 0) else sign_flip_p(differences)
    ci_low, ci_high = bootstrap_mean_interval(differences)
    return {
        "delta": float(differences.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p": p_value,
        "mde": Z_FOR_MDE * float(differences.std(ddof=1)) / np.sqrt(len(differences)),
        "d": float(differences.mean() / differences.std(ddof=1)) if differences.std(ddof=1) > 0 else float("nan"),
        "share_gaining": float((differences > 0).mean()),
        "n": len(differences),
    }


def compare_groups(group_a, group_b) -> dict:
    """Two groups of different users. Δ = mean(a) − mean(b), tested with
    label_permutation_p.

    MDE = 2.8 × √(SD_a² / n_a + SD_b² / n_b).
    d = Δ / pooled SD, Cohen's d for two groups (d_s in Lakens 2013),
    reported and not used in the decision.
    """
    group_a = np.asarray(group_a, dtype=float)
    group_b = np.asarray(group_b, dtype=float)
    p_value = label_permutation_p(group_a, group_b)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    resampled = []
    for _ in range(BOOTSTRAP_SAMPLES):
        mean_a = group_a[rng.randint(0, len(group_a), len(group_a))].mean()
        mean_b = group_b[rng.randint(0, len(group_b), len(group_b))].mean()
        resampled.append(mean_a - mean_b)
    standard_error = np.sqrt(group_a.var(ddof=1) / len(group_a) + group_b.var(ddof=1) / len(group_b))
    pooled_sd = np.sqrt(((len(group_a) - 1) * group_a.var(ddof=1) + (len(group_b) - 1) * group_b.var(ddof=1))
                        / (len(group_a) + len(group_b) - 2))
    return {
        "delta": float(group_a.mean() - group_b.mean()),
        "ci_low": float(np.percentile(resampled, 2.5)),
        "ci_high": float(np.percentile(resampled, 97.5)),
        "p": p_value,
        "mde": Z_FOR_MDE * float(standard_error),
        "d": float((group_a.mean() - group_b.mean()) / pooled_sd),
        "n": len(group_a) + len(group_b),
    }


def ratio_interval(numerators, denominators) -> dict:
    """A ratio of two means over the same users (for example Δ_foreign /
    Δ_own), with a 95 % bootstrap interval: the users are resampled 2,000
    times and the ratio of the two means computed each time. The point
    estimate is the ratio of the full means. Undefined (NaN) where the
    denominator's mean is not positive."""
    numerators = np.asarray(numerators, dtype=float)
    denominators = np.asarray(denominators, dtype=float)
    if denominators.mean() <= 0:
        return {"ratio": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    ratios = np.empty(BOOTSTRAP_SAMPLES)
    for b in range(BOOTSTRAP_SAMPLES):
        rows = rng.randint(0, len(numerators), len(numerators))
        denominator = denominators[rows].mean()
        ratios[b] = numerators[rows].mean() / denominator if denominator > 0 else np.nan
    return {"ratio": float(numerators.mean() / denominators.mean()),
            "ci_low": float(np.nanpercentile(ratios, 2.5)), "ci_high": float(np.nanpercentile(ratios, 97.5))}


def bootstrap_mean_interval(values) -> tuple[float, float]:
    """95 % interval of a mean: resample the values 2,000 times with
    replacement and take the 2.5th and 97.5th percentile of the means."""
    values = np.asarray(values, dtype=float)
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    for b in range(BOOTSTRAP_SAMPLES):
        means[b] = values[rng.randint(0, len(values), len(values))].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- many tests at once
def bh(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values.

    Sort the m p-values; the k-th smallest is multiplied by m / k; then each
    adjusted value is lowered to the smallest adjusted value above it, so the
    order stays the same. Controls the expected share of false findings among
    all findings at 5 %.
    """
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    scaled = p_values[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


# ---------------------------------------------------------------- H3
def friedman(matrix) -> dict:
    """Do several models differ on the same users? matrix: users × models.

    Friedman test: rank the models within each user, then check whether some
    model is ranked high or low more often than chance would give.
    """
    matrix = np.asarray(matrix, dtype=float)
    columns = [matrix[:, j] for j in range(matrix.shape[1])]
    result = scipy_stats.friedmanchisquare(*columns)
    return {"statistic": float(result.statistic), "p": float(result.pvalue)}


def jonckheere_statistic(values, groups) -> float:
    """Over all pairs of values from a lower and a higher group: how often the
    value from the higher group is larger (ties count one half)."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    total = 0.0
    levels = np.sort(np.unique(groups))
    for i, lower in enumerate(levels):
        for higher in levels[i + 1:]:
            for a in values[groups == lower]:
                for b in values[groups == higher]:
                    if b > a:
                        total += 1.0
                    elif b == a:
                        total += 0.5
    return total


def jonckheere(values, groups) -> dict:
    """One-sided exact Jonckheere-Terpstra test: do the values rise with the
    group (here: own-data score 0, 1, 2)?

    The p-value is the share of all ways to split the values into groups of
    the observed sizes that give a statistic at least as large as the
    observed one. With few values this list is short enough to go through
    completely (9 Amazon models in groups of 2, 1 and 6: 252 ways; the
    5 text models in groups of 2, 1 and 2: 30 ways).
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    observed = jonckheere_statistic(values, groups)
    levels = np.sort(np.unique(groups))
    sizes = [int((groups == level).sum()) for level in levels]

    def assignments(remaining, size_index):
        """Every way to fill the groups, in order, from the remaining positions."""
        if size_index == len(sizes) - 1:
            yield [tuple(remaining)]
            return
        for chosen in combinations(remaining, sizes[size_index]):
            rest = [position for position in remaining if position not in chosen]
            for tail in assignments(rest, size_index + 1):
                yield [chosen] + tail

    at_least_as_large, total = 0, 0
    for split in assignments(list(range(len(values))), 0):
        relabelled = np.empty(len(values), dtype=groups.dtype)
        for level, positions in zip(levels, split):
            relabelled[list(positions)] = level
        total += 1
        if jonckheere_statistic(values, relabelled) >= observed - 1e-12:
            at_least_as_large += 1
    expected_total = 1
    remaining = len(values)
    for size in sizes:
        expected_total *= comb(remaining, size)
        remaining -= size
    assert total == expected_total
    return {"statistic": observed, "p": at_least_as_large / total, "splits": total}


# ---------------------------------------------------------------- H1b
def elasticity(sizes, scores) -> dict:
    """Slope of log(score) on log(network size): how many percent the score
    rises when the network grows by one percent. Only sizes with a positive
    score enter (the logarithm of zero or less is undefined)."""
    sizes = np.asarray(sizes, dtype=float)
    scores = np.asarray(scores, dtype=float)
    usable = scores > 0
    if usable.sum() < 3:
        return {"elasticity": np.nan, "r2": np.nan, "points": int(usable.sum())}
    fit = scipy_stats.linregress(np.log(sizes[usable]), np.log(scores[usable]))
    return {"elasticity": float(fit.slope), "r2": float(fit.rvalue ** 2), "points": int(usable.sum())}


def mean_interval_over_draws(values) -> tuple[float, float, float]:
    """Mean of a few per-draw values and its 95 % t-interval."""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half_width = float(scipy_stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half_width, mean + half_width
