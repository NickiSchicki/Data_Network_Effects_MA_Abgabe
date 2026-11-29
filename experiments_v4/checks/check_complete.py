"""Count the stored result cells against the full v4 grid, experiment by
experiment and model by model, so that nothing is torn down before every
cell is back (DESIGN.md Section 13). The grid comes from the settings, so
it stays in step with them.

    python checks/check_complete.py            # results/
    python checks/check_complete.py results_test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amazon import settings as amazon_settings       # noqa: E402
from amazon.models import MODELS                      # noqa: E402
from llm import settings as llm_settings              # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
if not root.is_absolute():
    root = Path(__file__).resolve().parents[1] / root

# ---------------------------------------------------------------- Amazon
draws = len(amazon_settings.DRAW_SEEDS)
cpu_models = [name for name in MODELS if name not in ("twotower_v2", "bert4rec")]
per_model = {
    "E1": len(amazon_settings.FRACTIONS) * draws,
    "E2": sum(len(d["compositions"]) for d in amazon_settings.E2_DESIGNS.values()) * draws,
    "E2c": draws,
    "E4": len(amazon_settings.E4_WINDOW_ENDS) * draws,
    "E4b": len(amazon_settings.E4B_DELETE_BEFORE) * len(amazon_settings.E4B_SEEDS),
    "E7": len(amazon_settings.E7_BASES) * len(amazon_settings.OTHER_DOMAINS)
          * (len(amazon_settings.E7_FOREIGN_SHARES) + 1) * len(amazon_settings.E7_DRAW_SEEDS),
    "E7b": len(amazon_settings.OTHER_DOMAINS) * len(amazon_settings.E7B_FOREIGN_MULTIPLES) * len(amazon_settings.E7_DRAW_SEEDS),
}
expected = {}
for experiment, n in per_model.items():
    for model in MODELS:
        expected[f"amazon/{experiment}/{amazon_settings.PRIMARY_DOMAIN}/{model}"] = n
for domain in amazon_settings.OTHER_DOMAINS:
    for model in amazon_settings.E6_PLATFORMS:
        expected[f"amazon/E6/{domain}/{model}"] = len(amazon_settings.FRACTIONS) * len(amazon_settings.E6_DRAW_SEEDS)
for model in cpu_models:
    expected[f"amazon/S1/{amazon_settings.PRIMARY_DOMAIN}_3core/{model}"] = 2 * draws

# ---------------------------------------------------------------- language models
scifi, cooking = llm_settings.PRIMARY_SITE, llm_settings.REPLICATION_SITE
llm_draws = len(llm_settings.DRAW_SEEDS)
sizes = len(llm_settings.FRACTIONS)
cooking_sizes = 9                                     # cells.replication_sizes: 8 scifi sizes that fit, then the full cooking network
ladder = ["unigram", "ngram"]
expected[f"llm/E1/{scifi}/transformer_13m"] = sizes * llm_draws
expected[f"llm/E3/{scifi}/untrained"] = llm_draws
for model in ladder:
    expected[f"llm/E3/{scifi}/{model}"] = sizes * llm_draws
for model in ["transformer_13m"] + ladder:
    expected[f"llm/E2/{scifi}/{model}"] = sum(len(d["compositions"]) for d in llm_settings.E2_DESIGNS.values()) * llm_draws
    expected[f"llm/E2c/{scifi}/{model}"] = llm_draws
    expected[f"llm/E4/{scifi}/{model}"] = len(llm_settings.E4_WINDOW_ENDS) * llm_draws
    expected[f"llm/E4b/{scifi}/{model}"] = len(llm_settings.E4B_DELETE_BEFORE) * len(llm_settings.E4B_SEEDS)
    expected[f"llm/E6/{cooking}/{model}"] = cooking_sizes * len(llm_settings.E6_DRAW_SEEDS)
for model in ["transformer_13m", "ngram"]:
    transfer_to_scifi = cooking_sizes * len(llm_settings.E6_DRAW_SEEDS)
    mixed = len(llm_settings.E7_BASES) * len(llm_settings.E7_FOREIGN_SHARES) * llm_draws
    expected[f"llm/E7/{scifi}/{model}"] = transfer_to_scifi + mixed
    expected[f"llm/E7/{cooking}/{model}"] = sizes * llm_draws
    expected[f"llm/E7b/{scifi}/{model}"] = len(llm_settings.E7B_FOREIGN_MULTIPLES) * llm_draws

# ---------------------------------------------------------------- count
missing, total = [], 0
for folder, n in expected.items():
    found = len(list((root / folder).glob("*.csv.gz")))
    total += found
    if found != n:
        missing.append(f"{folder}: {found} of {n}")
extra = sorted({str(p.parent.relative_to(root)) for p in root.rglob("*.csv.gz")
                if str(p.parent.relative_to(root)) not in expected})
print(f"{root}: cells found {total:,} of {sum(expected.values()):,} expected")
print("incomplete:", "none" if not missing else "")
for line in missing:
    print("   ", line)
print("cells outside the grid:", extra or "none")
weights = len(list(root.rglob("*.pt")))
trained = sum(len(list((root / f).glob("*.csv.gz"))) for f in expected if "transformer_13m" in f)
transfer = sum(1 for p in root.rglob("transformer_13m/source-*.csv.gz"))
print(f"stored weights: {weights} for {trained - transfer} trained transformer cells ({transfer} transfer cells scored stored weights)")
