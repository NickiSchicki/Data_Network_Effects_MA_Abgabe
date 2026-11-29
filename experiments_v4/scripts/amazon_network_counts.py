"""Counts of the Video Games network that Chapter 4 and DESIGN.md name:
the volume of every E1 cell per draw, and the bridge users of E7 with their
Toys and Movies histories. Written 2026-11-18 because the first count of the
bridge users (2026-10-22) was taken on the v3 split with a cohort of 2,000,
and the mean volume of the 10 % network was stated as 66,700.

    ~/venvs/dne_v3/bin/python scripts/amazon_network_counts.py
        -> tables/amazon_E1_volumes.csv, tables/amazon_E7_bridge_counts.csv
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pandas as pd  # noqa: E402

from amazon import cells, prepare, settings, transfer  # noqa: E402

data = prepare.load_prepared(settings.PRIMARY_DOMAIN)
network_volume = len(data.network_train)
depth = data.network_train.user_id.value_counts()

# E1: volume of every cell (network size x draw)
rows = []
for seed in settings.DRAW_SEEDS:
    path = cells.growth_path(data.network, seed)
    for fraction in settings.FRACTIONS:
        n_users = cells.network_size(fraction, data.network)
        rows.append({"fraction": fraction, "n_users": n_users, "draw": seed,
                     "interactions": int(depth.reindex(path[:n_users]).sum())})
volumes = pd.DataFrame(rows)
volumes.to_csv(HERE / "tables" / "amazon_E1_volumes.csv", index=False)
summary = volumes.groupby(["fraction", "n_users"]).interactions.agg(["mean", "min", "max"]).round(1)
print(f"network: {len(data.network):,} users, {network_volume:,} interactions")
print(summary.to_string())

# E7: bridge users in the whole network and on draw 101 at 5 % and 20 %
rows = []
path = cells.growth_path(data.network, settings.DRAW_SEEDS[0])
for domain in ["Toys_and_Games", "Movies_and_TV"]:
    foreign = pd.read_parquet(settings.PREPARED_DIR / domain / "train.parquet")
    foreign_depth = foreign.user_id.value_counts()
    for scope, users in [("network", data.network),
                         ("draw 101, 5 %", path[:cells.network_size(0.05, data.network)]),
                         ("draw 101, 20 %", path[:cells.network_size(0.2, data.network)])]:
        bridge = transfer.bridge_users(users, foreign)
        own = foreign[foreign.user_id.isin(set(bridge))]
        rows.append({"domain": domain, "scope": scope, "network_users": len(users),
                     "bridge_users": len(bridge), "foreign_interactions": len(own),
                     "foreign_items": own.item_id.nunique(), "domain_items": foreign.item_id.nunique(),
                     "per_bridge_user": round(len(own) / len(bridge), 1),
                     "domain_mean_depth": round(len(foreign) / foreign.user_id.nunique(), 1),
                     "share_of_network_volume": round(len(own) / network_volume, 4)})
    rows.append({"domain": domain, "scope": "cohort", "network_users": len(data.cohort),
                 "bridge_users": len(set(data.cohort.user_id) & set(foreign.user_id))})
bridge_counts = pd.DataFrame(rows)
bridge_counts.to_csv(HERE / "tables" / "amazon_E7_bridge_counts.csv", index=False)
print(bridge_counts.to_string(index=False))
