"""Every function of stats.py on a small example worked out by hand.

    python checks/stats_examples.py

Run from experiments_v3/. Exits with an error if a result differs from the
hand calculation.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats

failures = []


def expect(name, got, wanted, tolerance=1e-9):
    ok = abs(got - wanted) <= tolerance
    failures.append(not ok)
    print(f"[{'ok    ' if ok else 'FAILED'}] {name}: got {got:.6g}, by hand {wanted:.6g}")


# Benjamini-Hochberg: p = 0.01, 0.04, 0.03, 0.20 (m = 4)
# sorted 0.01, 0.03, 0.04, 0.20 -> × 4/1, 4/2, 4/3, 4/4 = 0.04, 0.06, 0.0533, 0.20
# monotone from the top: 0.04, 0.0533, 0.0533, 0.20 -> back in the original order
adjusted = stats.bh([0.01, 0.04, 0.03, 0.20])
for got, wanted, label in zip(adjusted, [0.04, 0.16 / 3, 0.16 / 3, 0.20], ["0.01", "0.04", "0.03", "0.20"]):
    expect(f"BH of p = {label}", got, wanted)

# Paired comparison of five users: differences 0.10, 0.20, -0.05, 0.15, 0.30
high = np.array([0.70, 0.80, 0.55, 0.75, 0.90])
low = np.array([0.60, 0.60, 0.60, 0.60, 0.60])
result = stats.compare_paired(high, low)
expect("paired: Δ = mean of the differences", result["delta"], 0.14)
# sign flips: the absolute differences 0.10 0.20 0.05 0.15 0.30 sum to 0.80; flipping a subset with
# sum S gives a total of 0.80 - 2S. |0.80 - 2S| >= 0.70 holds for S = 0, S = 0.05, S = 0.75, S = 0.80:
# 4 of the 32 sign patterns -> p = 4/32
expect("paired: exact sign-flip p = 4/32", result["p"], 4 / 32)
expect("paired: share of users gaining = 4/5", result["share_gaining"], 0.8)
differences = high - low
expect("paired: MDE = 2.8 × SD / √5", result["mde"], 2.8 * differences.std(ddof=1) / np.sqrt(5))
# deviations from 0.14: -0.04 0.06 -0.19 0.01 0.16, squares sum to 0.067 -> SD = √(0.067 / 4)
expect("paired: Cohen's d = 0.14 / SD", result["d"], 0.14 / np.sqrt(0.067 / 4))

# Two groups: a = 3, 4, 5 and b = 1, 2, 3 -> Δ = 4 - 2 = 2
result = stats.compare_groups([3, 4, 5], [1, 2, 3])
expect("groups: Δ = difference of the means", result["delta"], 2.0)
# all 20 ways to put three of the values 1 2 3 3 4 5 into group a: the difference of means is
# (2 S_a - 18) / 3, at least 2 in size when S_a >= 12 or S_a <= 6: {3,4,5} twice, {1,2,3} twice
# -> 4 of 20 -> p = 4/20
expect("groups: exact label-permutation p = 4/20", result["p"], 4 / 20)
# both groups have variance 1, so the pooled SD is 1 and d = Δ / 1
expect("groups: Cohen's d = 2 / pooled SD 1", result["d"], 2.0)

# Jonckheere-Terpstra: values 1, 2 in group 0, 3 in group 1, 4, 5 in group 2.
# Every value of a higher group is larger: pairs (0,1): 2, (0,2): 4, (1,2): 2 -> statistic 8.
# Only the observed split reaches 8, out of 5! / (2! 1! 2!) = 30 splits -> p = 1/30.
result = stats.jonckheere([1, 2, 3, 4, 5], [0, 0, 1, 2, 2])
expect("Jonckheere: statistic", result["statistic"], 8.0)
expect("Jonckheere: exact p = 1/30", result["p"], 1 / 30)

# Elasticity: score = 0.1 × size^0.5 -> slope 0.5, perfect fit
sizes = np.array([10, 100, 1000, 10000])
result = stats.elasticity(sizes, 0.1 * sizes ** 0.5)
expect("elasticity of a square-root curve", result["elasticity"], 0.5)
expect("R² of a perfect fit", result["r2"], 1.0)

# Friedman on 4 users × 3 models where model 3 is always best and model 1 always worst:
# rank sums 4, 8, 12 -> statistic 12 / (4·3·4) × (16 + 64 + 144) − 3·4·4 = 8.0
matrix = np.array([[1, 2, 3], [2, 3, 4], [1, 5, 9], [0, 1, 2]])
expect("Friedman statistic", stats.friedman(matrix)["statistic"], 8.0)

print()
print(f"{len(failures) - sum(failures)} of {len(failures)} examples agree with the hand calculation")
if any(failures):
    sys.exit(1)
