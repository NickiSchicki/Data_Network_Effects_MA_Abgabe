"""Does the v3 LLM code compute what the v2 code computed?

    python checks/llm_port_against_v2.py

Run from experiments_v3/ with the dne_v3 environment. Three comparisons on
the real scifi data:

1. documents: v3 prepare.load_documents against v2's prepared document table
2. streams: a capped author stream, built by v3 and by v2's _author_stream
3. training: a small transformer trained by v3 and by v2 on the same bytes
   with the same seed (CPU, 60 steps) gives the same weights, the same
   training curve and the same per-author loss

Exits with an error if anything differs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V3 = Path(__file__).resolve().parents[1]
V2 = V3.parent / "experiments_llm"
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V3.parent / "experiments_v2"))   # v2's lm imports the shared dne package

from llm import prepare, settings, train as v3_train          # noqa: E402
from lm import data as v2_data, train as v2_train, model as v2_model   # noqa: E402

failures = []


def report(name, ok, detail=""):
    failures.append(not ok)
    print(f"[{'ok    ' if ok else 'FAILED'}] {name} {detail}")


# 1. documents
documents, authors = prepare.load_prepared(settings.PRIMARY_SITE)
v2_documents = pd.read_parquet(next((V2 / "artifacts" / "prepared").glob("docs_scifi*.parquet")))
key = ["author_id", "created", "text"]
a = (v2_documents.assign(author_id=v2_documents.author_id.astype(int))
     .rename(columns={"tokens": "n_bytes"})[key + ["n_bytes"]].sort_values(key).reset_index(drop=True))
b = documents[key + ["n_bytes"]].sort_values(key).reset_index(drop=True)
report("documents identical to v2", a.equals(b), f"({len(b):,} rows)")

# 2. one capped author stream (the network author with the most text)
network = authors[authors.role == "network"]
author = int(network.sort_values("history_bytes").author_id.iloc[-1])
texts = prepare.texts_by_author(prepare.before_cutoff(documents), [author])[author]
v3_stream = prepare.author_stream(texts, settings.AUTHOR_CAP, prepare.author_seed(101, author))
v2_stream = v2_data._author_stream(texts, settings.AUTHOR_CAP,
                                   np.random.RandomState(v2_data._author_seed(101, str(author))))
report("capped author stream identical to v2", np.array_equal(v3_stream, v2_stream),
       f"(author {author}, {len(v3_stream):,} bytes)")

# 3. training a small model on the same bytes with the same seed
tiny = {"block_size": 64, "n_layer": 2, "n_head": 2, "n_embd": 32, "dropout": 0.1, "max_steps": 60}
tiny_training = dict(settings.TRAINING, eval_every=20, warmup_steps=10)
validation = prepare.validation_stream(documents, authors)[:20_000]
torch.set_num_threads(1)
model_v3, curve_v3 = v3_train.train(v3_stream, validation, tiny, seed=101,
                                    device=torch.device("cpu"), training=tiny_training)
model_v2, history_v2 = v2_train.train_lm(
    v2_stream, validation,
    v2_model.GPTConfig(**{k: v for k, v in tiny.items() if k != "max_steps"}),
    v2_train.TrainConfig(max_steps=60, **{k: v for k, v in tiny_training.items()}),
    seed=101, device=torch.device("cpu"))
same_weights = all(torch.equal(p, q) for p, q in zip(model_v3.state_dict().values(),
                                                     model_v2.state_dict().values()))
report("trained weights identical to v2", same_weights)
report("training curve identical to v2",
       np.allclose(curve_v3.validation_nll.to_numpy(), [h["val_nll"] for h in history_v2], rtol=0, atol=0),
       f"({len(curve_v3)} checks, last validation nll {curve_v3.validation_nll.iloc[-1]:.4f})")
future = prepare.future_streams(documents, authors)
some = dict(list(future.items())[:5])
nll_v3 = v3_train.score_authors(model_v3, some).nll.to_numpy()
nll_v2 = np.array([v2_train.mean_nll(model_v2, s) for _, s in sorted(some.items())])
report("per-author loss identical to v2", np.array_equal(nll_v3, nll_v2), f"(5 authors, {nll_v3.round(4)})")

print()
print(f"{len(failures) - sum(failures)} of {len(failures)} comparisons agree with v2")
if any(failures):
    sys.exit(1)
