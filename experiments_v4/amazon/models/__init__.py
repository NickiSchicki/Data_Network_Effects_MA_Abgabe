"""The nine models ("platforms") of the Amazon instantiation.

Own-data score (H3): 0 = learns nothing from the interactions,
1 = only counts them, 2 = learns representations of the products.

| name           | file              | score | where it runs        |
|----------------|-------------------|-------|----------------------|
| random         | baselines.py      | 0     | anywhere             |
| popularity     | baselines.py      | 1     | anywhere             |
| tfidf_content  | content.py        | 0     | anywhere (VG only)   |
| itemknn_svd    | factorization.py  | 2     | anywhere             |
| svd            | factorization.py  | 2     | anywhere             |
| linden         | neighbours.py     | 2     | anywhere             |
| xgboost_strict | boosting.py       | 2     | anywhere             |
| twotower_v2    | neural.py         | 2     | GPU                  |
| bert4rec       | neural.py         | 2     | GPU                  |

v3 also had `ease` and `als`; both were dropped on 2026-10-22 (DESIGN.md
Section 3). Every model takes the validation users' histories; the three
that train in steps use them to decide when to stop.
"""
from .baselines import Popularity, Random
from .boosting import XGBoostStrict
from .content import TfidfContent
from .factorization import SVD, ItemKNNSVD
from .neighbours import Linden
from .neural import BERT4Rec, TwoTowerV2

MODELS = {
    "random": Random,
    "popularity": Popularity,
    "tfidf_content": TfidfContent,
    "itemknn_svd": ItemKNNSVD,
    "linden": Linden,
    "svd": SVD,
    "xgboost_strict": XGBoostStrict,
    "twotower_v2": TwoTowerV2,
    "bert4rec": BERT4Rec,
}


def make_model(name: str, seed: int, validation=None, full_network=None, focal_items=None):
    """A fresh, untrained model."""
    return MODELS[name](seed=seed, validation=validation, full_network=full_network, focal_items=focal_items)
