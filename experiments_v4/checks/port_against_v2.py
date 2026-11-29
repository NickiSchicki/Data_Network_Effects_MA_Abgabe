"""Do the ported models give the same results as v2?

On the largest Video Games cell (the whole network, draw 101), every CPU
model is trained twice on the same training set: once with the v3 code, once
with the original v2 code (experiments_v2/dne/models). Both are evaluated with
the v3 evaluator. The ranks per user must be identical. The stored v2 cell is
shown next to it: it was computed on the GPU pod with other library versions,
so ranks of models with many ties can differ there while the mean AUC agrees.

Two settings were changed on purpose after the port (2026-10-13, DESIGN.md
Section 8): the confidence of als and the cap on xgboost's training pairs.
For this comparison the v3 model runs with the v2 value of that setting, so
the check still shows that the rest of the code computes the same.

    python checks/port_against_v2.py            # all CPU models
    python checks/port_against_v2.py linden     # one model

Run from experiments_v3/. Needs experiments_v2 next to it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V3_DIR = Path(__file__).resolve().parents[1]
V2_DIR = V3_DIR.parent / "experiments_v2"
sys.path.insert(0, str(V3_DIR))
sys.path.insert(1, str(V2_DIR))

import metrics
from amazon import cells, evaluate, prepare
from amazon.models import boosting, factorization, make_model
from dne.models import get_platform

CPU_MODELS = ["random", "popularity", "tfidf_content", "itemknn_svd", "linden",
              "ease", "als", "svd", "xgboost_strict"]
V2_PARAMS = {"itemknn_svd": {"n_components": 128}, "linden": {"top_k": 500}, "ease": {"lambda": 500}}
# (module, setting, value in v2) for the settings v3 changed on purpose
V2_SETTING = {"als": (factorization, "ALS_ALPHA", 1.0),
              "xgboost_strict": (boosting, "MAX_POSITIVES", 100_000)}


def v3_with_v2_setting(name, cell):
    """The v3 model, fitted with the v2 value of a setting v3 changed on purpose."""
    if name not in V2_SETTING:
        return make_model(name, 101).fit(cell)
    module, setting, v2_value = V2_SETTING[name]
    v3_value = getattr(module, setting)
    setattr(module, setting, v2_value)
    try:
        return make_model(name, 101).fit(cell)
    finally:
        setattr(module, setting, v3_value)


class V2Model:
    """Gives a v2 platform the v3 interface (score instead of score_users)."""

    def __init__(self, platform):
        self.platform = platform
        self.items = platform.items
        self.name = platform.name

    def score(self, user_ids, train):
        return self.platform.score_users(user_ids, train)


def main(models):
    train, cohort = prepare.load_prepared("Video_Games")
    catalog = np.sort(train.item_id.unique())
    network = prepare.network_users(train, cohort)
    cell = cells.growth_cell(train, cohort, cells.growth_path(network, 101), len(network))

    rows = []
    for name in models:
        v3 = evaluate.rank_targets(v3_with_v2_setting(name, cell), cohort, cell, catalog, 101)
        v2_platform = get_platform(name, params=V2_PARAMS.get(name), seed=101).fit(cell)
        v2 = evaluate.rank_targets(V2Model(v2_platform), cohort, cell, catalog, 101)
        stored = pd.read_parquet(V2_DIR / "artifacts" / "45fd6a5b568a078a" / "E1"
                                 / f"{name}__draw-101__frac-1p0.parquet")
        stored = stored[stored.protocol == "full_ranking"].set_index("user_id")
        stored_rank = stored.pos_rank.reindex(v3.user_id).to_numpy()
        rows.append({
            "model": name,
            "same rank as v2 code": f"{(v3['rank'].to_numpy() == v2['rank'].to_numpy()).mean():.1%}",
            "AUC v3": round(metrics.auc(v3['rank'], v3.n_candidates).mean(), 4),
            "AUC stored v2 cell": round(metrics.auc(stored.pos_rank, stored.n_candidates).mean(), 4),
            "same rank as stored cell": f"{(v3['rank'].to_numpy() == stored_rank).mean():.1%}",
        })
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or CPU_MODELS)
