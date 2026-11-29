"""Two neural models, trained on a GPU (a CPU works for tiny tests only): twotower_v2
and bert4rec. Each class below starts with its model card. Device: CUDA if
available, otherwise CPU (never Apple MPS, which overheated the laptop in the pilot).

Both models train in steps with the same rule (DESIGN.md Section 3, decided
2026-10-22): a budget of steps that is the same at every network size and
composition; every K steps the loss on the validation users' histories is
measured; after PATIENCE checks without an improvement training stops, and
the weights of the best check are kept. The budget is a ceiling, not a
target: a cell that stops early has converged, and no cell trains longer
because it is larger. The budget of both models is 25 passes over the data
of the largest Video Games cell. What one step is differs between the two
models (1,024 next-item examples against 256 sequences with about 2,500
masked positions), so steps are never compared across models. The budget
is computed from the domain's full network (budget_steps), so the rule
holds word for word in every domain: Video Games 14,375 and 7,750 steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Model, history_sequences

# ---------------------------------------------------------------- twotower_v2
TT_EMBEDDING_DIM = 128
TT_HIDDEN = 256
TT_DROPOUT = 0.1
TT_BATCH = 1024
TT_LEARNING_RATE = 1e-3
TT_WEIGHT_DECAY = 1e-5
TT_HISTORY_LENGTH = 50
TT_RANDOM_NEGATIVES = 32
TT_HARD_NEGATIVES = 32
TT_VALIDATION_NEGATIVES = 64
TT_PASSES = 25                  # the budget: 25 passes over the largest cell (v3's maximum)
TT_CHECK_EVERY = 250
TT_PATIENCE = 4
TT_MIN_IMPROVEMENT = 1e-4

# ---------------------------------------------------------------- bert4rec
B4R_SEQUENCE_LENGTH = 50
B4R_WIDTH = 64
B4R_HEADS = 2
B4R_LAYERS = 2
B4R_DROPOUT = 0.1
B4R_MASK_SHARE = 0.2
B4R_BATCH = 256
B4R_LEARNING_RATE = 1e-3
B4R_WEIGHT_DECAY = 1e-5
B4R_SCORING_BATCH = 256
B4R_PASSES = 25                 # the same ceiling as twotower_v2
B4R_CHECK_EVERY = 50
B4R_PATIENCE = 4
B4R_MIN_IMPROVEMENT = 1e-4


def one_runtime_only(other: str, this: str) -> None:
    """torch and xgboost each bring their own OpenMP runtime. Two of them in
    one process hang or crash (seen on the Mac on 2026-10-23: torch after
    xgboost deadlocks, xgboost after torch segfaults). So one process never
    runs both: the neural models get a process of their own
    (PLATFORMS=twotower_v2,bert4rec), as the pod lanes of v3 did."""
    import sys
    if other in sys.modules:
        raise RuntimeError(f"{this} cannot run in a process that has already used {other}: "
                           f"run the neural models in their own process (PLATFORMS=twotower_v2,bert4rec)")


def prepare_torch(seed: int):
    """Seed torch and pick the device (CUDA if available, else CPU)."""
    one_runtime_only("xgboost", "torch")
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch, device


class EarlyStopping:
    """Stops training when the loss on the validation users stops falling.

    check(loss, model, step) records a validation loss. It returns True
    when `patience` checks in a row brought no improvement of at least
    `min_improvement`. The weights of the best check are kept and put back
    into the model by restore()."""

    def __init__(self, patience: int, min_improvement: float):
        self.patience, self.min_improvement = patience, min_improvement
        self.best_loss, self.best_step, self.best_state, self.strikes = float("inf"), 0, None, 0

    def check(self, loss: float, model, step: int) -> bool:
        if loss < self.best_loss - self.min_improvement:
            self.best_loss, self.best_step, self.strikes = loss, step, 0
            self.best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            return False
        self.strikes += 1
        return self.strikes >= self.patience

    def restore(self, model, device) -> None:
        if self.best_state is not None:
            model.load_state_dict({key: value.to(device) for key, value in self.best_state.items()})


def budget_steps(n_examples: int, batch: int, passes: int) -> int:
    """The step budget of a domain: `passes` passes over the examples of the
    largest cell (the whole network), in batches of `batch`."""
    return passes * int(np.ceil(n_examples / batch))


def training_log(steps: int, budget: int, stopper: EarlyStopping, **more) -> dict:
    """What run.py stores next to the cell: how long the model trained."""
    return dict(steps=steps, best_step=stopper.best_step, budget=budget,
                stopped_early=steps < budget, best_validation_loss=round(stopper.best_loss, 5), **more)


def draw_negatives(rng: np.random.Generator, n: int, n_items: int,
                   pool: np.ndarray | None, forbidden: np.ndarray) -> np.ndarray:
    """n product indices that are not in `forbidden` (the user's own products,
    sorted). pool=None draws from all products, otherwise from `pool` (a
    popularity tier, for hard negatives). Rejection sampling, with an explicit
    list as fallback after 8 rounds."""
    if pool is not None and len(pool) == 0:
        pool = None

    def allowed_only(candidates):
        if len(forbidden) == 0:
            return candidates
        positions = np.minimum(np.searchsorted(forbidden, candidates), len(forbidden) - 1)
        return candidates[forbidden[positions] != candidates]

    drawn = np.empty(0, dtype=np.int64)
    for _ in range(8):
        still_needed = n - len(drawn)
        if pool is None:
            candidates = rng.integers(0, n_items, size=2 * still_needed)
        else:
            candidates = pool[rng.integers(0, len(pool), size=2 * still_needed)]
        drawn = np.concatenate([drawn, allowed_only(candidates.astype(np.int64))])[:n]
        if len(drawn) == n:
            return drawn
    base = np.arange(n_items) if pool is None else np.unique(pool)
    allowed = np.setdiff1d(base, forbidden)
    if len(allowed) == 0 and pool is not None:
        allowed = np.setdiff1d(np.arange(n_items), forbidden)
    if len(allowed) == 0:
        return rng.integers(0, n_items, size=n)
    return np.concatenate([drawn, rng.choice(allowed, size=n - len(drawn), replace=True)])


def forbidden_matrix(forbidden_rows: list, n_items: int):
    """(B, n_items) sparse 0/1 matrix: a 1 where batch row i owns the
    product. One lookup table for a whole batch, so that the negatives
    and the in-batch mask are checked at once instead of row by row
    (the row-by-row versions below are the readable reference; a check in
    checks/sanity.py shows both give the same)."""
    from scipy.sparse import csr_matrix
    lengths = [len(forbidden) for forbidden in forbidden_rows]
    rows = np.repeat(np.arange(len(forbidden_rows)), lengths)
    columns = np.concatenate(forbidden_rows) if sum(lengths) else np.empty(0, dtype=np.int64)
    return csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, columns)), shape=(len(forbidden_rows), n_items))


def draw_negatives_batch(rng: np.random.Generator, n: int, n_items: int, forbidden,
                         pools: list | None = None, pool_of_row: np.ndarray | None = None) -> np.ndarray:
    """n product indices per batch row that the row's user does not own,
    for the whole batch at once: the same draw as draw_negatives (uniform
    over the allowed products, with replacement), done in a few array
    operations instead of one call per row.

    forbidden: the forbidden_matrix of the batch. pools=None draws from all
    products; otherwise pools[pool_of_row[i]] is row i's pool (the
    popularity tier of its target, for the hard negatives). Every round
    draws 2n candidates per unfinished row, drops the owned ones and keeps
    the first that are still needed; after 8 rounds the rare rest falls
    back to draw_negatives.
    """
    B = forbidden.shape[0]
    out = np.empty((B, n), dtype=np.int64)
    filled = np.zeros(B, dtype=np.int64)
    for _ in range(8):
        unfinished = np.flatnonzero(filled < n)
        if len(unfinished) == 0:
            return out
        if pools is None:
            candidates = rng.integers(0, n_items, size=(len(unfinished), 2 * n))
        else:
            candidates = np.empty((len(unfinished), 2 * n), dtype=np.int64)
            tiers = pool_of_row[unfinished]
            for tier in np.unique(tiers):
                members = np.flatnonzero(tiers == tier)
                pool = pools[tier] if len(pools[tier]) else np.arange(n_items)
                candidates[members] = pool[rng.integers(0, len(pool), size=(len(members), 2 * n))]
        owned = np.asarray(forbidden[np.repeat(unfinished, 2 * n), candidates.ravel()]).reshape(len(unfinished), 2 * n) > 0
        for k, row in enumerate(unfinished):
            allowed = candidates[k][~owned[k]]
            take = min(len(allowed), n - filled[row])
            out[row, filled[row]:filled[row] + take] = allowed[:take]
            filled[row] += take
    for row in np.flatnonzero(filled < n):
        forbidden_sorted = np.sort(forbidden[row].indices.astype(np.int64))
        pool = None if pools is None else pools[pool_of_row[row]]
        out[row, filled[row]:] = draw_negatives(rng, n - filled[row], n_items, pool, forbidden_sorted)
    return out


def in_batch_mask(targets, forbidden):
    """(B, B) mask: entry (i, j) is True if batch row j's target is one of
    row i's own products. Those in-batch negatives are not used.
    forbidden: the forbidden_matrix of the batch."""
    import torch

    target_array = targets.detach().cpu().numpy().astype(np.int64)
    mask = forbidden[:, target_array].toarray() > 0
    return torch.from_numpy(mask).to(targets.device)


def in_batch_mask_explicit(targets, forbidden_rows):
    """in_batch_mask written out row by row: the readable reference."""
    import torch

    target_array = targets.detach().cpu().numpy().astype(np.int64)
    mask = np.zeros((len(target_array), len(target_array)), dtype=bool)
    for i, forbidden in enumerate(forbidden_rows):
        if len(forbidden) == 0:
            continue
        positions = np.minimum(np.searchsorted(forbidden, target_array), len(forbidden) - 1)
        mask[i] = forbidden[positions] == target_array
    return torch.from_numpy(mask).to(targets.device)


def next_item_examples(sequences: dict) -> tuple[list, list]:
    """From each user's product sequence (oldest first): one example per
    position after the first, "the previous up to 50 products, then this
    one". Returns the examples (history, target, user number) and, per user
    number, their products sorted (never used as negatives for them)."""
    examples, forbidden_of_user = [], []
    for user_number, user in enumerate(sorted(sequences)):
        sequence = sequences[user]
        forbidden_of_user.append(np.unique(np.asarray(sequence, dtype=np.int64)))
        for position in range(1, len(sequence)):
            start = max(0, position - TT_HISTORY_LENGTH)
            examples.append((sequence[start:position], sequence[position], user_number))
    return examples, forbidden_of_user


class TwoTowerV2(Model):
    """twotower_v2: a neural network that turns users and products into vectors and matches them.

    What it does
        One tower turns a user's last 50 products into a vector, the other turns a
        product into a vector; the score is how close the two are. It is trained
        on examples "these products, then this one": the real next product must
        score higher than 32 random products, 32 products of similar popularity
        ("hard" negatives) and the other products in the same batch. Every 250
        steps the same kind of examples, built from the validation users'
        histories, are scored against 64 fixed random products; training stops
        when that loss stops falling (at most 14,375 steps in Video Games).

    Where other users' data enter
        In both towers and in the product vectors, which are trained on the
        purchase sequences of the network users. The cohort user's own last 50
        products are the input when they are scored.

    Settings and where they come from
        TT_EMBEDDING_DIM = 128, TT_HIDDEN = 256, TT_DROPOUT = 0.1, TT_BATCH = 1024,
        TT_LEARNING_RATE = 1e-3, TT_WEIGHT_DECAY = 1e-5, TT_HISTORY_LENGTH = 50,
        32 random + 32 hard negatives       the v1 "A2" recipe (exp_dne_robustness.py),
                                            set by hand, no tuning grid recorded
        negatives never include the user's own products   fixed in v2
        TT_PASSES = 25                      the budget: 25 passes over the largest
                                            cell of the domain (14,375 steps in Video
                                            Games), v3's maximum of 25 epochs (DESIGN.md
                                            Section 3); v3 counted epochs, so larger
                                            cells trained longer
        TT_CHECK_EVERY = 250, TT_PATIENCE = 4,
        TT_MIN_IMPROVEMENT = 1e-4           v3's patience and threshold; the check
                                            is by steps now, on the validation users
                                            (v3 held back 5 % of the cell's examples)

    Randomness   starting weights, negatives, batch order, all seeded with the
                 draw seed. On a GPU some operations may still vary in the last
                 digits (deterministic mode is requested, but only as a warning).
    Cost         the most expensive model. The negatives of a batch are drawn in
                 a few array operations (draw_negatives_batch, forbidden_matrix),
                 since 2026-10-23: row by row they cost 38 ms per step on the
                 CPU, 9 minutes per full-budget cell before the GPU did anything
    Limits       with a small network most validation products are unknown, so
                 the stopping signal rests on fewer examples there (the number
                 is stored in the training log)
    Reference    two-tower retrieval as in Covington, Adams & Sargin (2016),
                 thesis key covington2016
    Origin       experiments_v2 dne/models/twotower.py @ 35c93b5, same model;
                 v4 changed how long it trains and what it stops on
    """
    name = "twotower_v2"
    own_data_score = 2

    def fit(self, network: pd.DataFrame) -> "TwoTowerV2":
        torch, device = prepare_torch(self.seed)
        nn = torch.nn
        rng = np.random.default_rng(self.seed)
        if self.validation is None or self.full_network is None:
            raise ValueError("twotower_v2 needs the validation users' histories (to know when to stop) "
                             "and the full network (for its step budget)")
        budget = budget_steps(len(self.full_network) - self.full_network.user_id.nunique(), TT_BATCH, TT_PASSES)

        self.items = np.sort(network.item_id.unique())
        n_items = len(self.items)

        class Towers(nn.Module):
            def __init__(self):
                super().__init__()
                self.item_emb = nn.Embedding(n_items, TT_EMBEDDING_DIM)
                nn.init.xavier_uniform_(self.item_emb.weight)
                self.user_mlp = nn.Sequential(nn.Linear(TT_EMBEDDING_DIM, TT_HIDDEN), nn.GELU(),
                                              nn.Dropout(TT_DROPOUT), nn.Linear(TT_HIDDEN, TT_EMBEDDING_DIM))
                self.item_mlp = nn.Sequential(nn.Linear(TT_EMBEDDING_DIM, TT_HIDDEN), nn.GELU(),
                                              nn.Dropout(TT_DROPOUT), nn.Linear(TT_HIDDEN, TT_EMBEDDING_DIM))

            def user_vector(self, history, padding):
                embedded = self.item_emb(history.clamp(min=0)) * (~padding).unsqueeze(-1).float()
                count = (~padding).sum(dim=1, keepdim=True).clamp(min=1).float()
                return nn.functional.normalize(self.user_mlp(embedded.sum(dim=1) / count), dim=-1)

            def item_vector(self, ids):
                return nn.functional.normalize(self.item_mlp(self.item_emb(ids)), dim=-1)

        model = Towers().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=TT_LEARNING_RATE,
                                      weight_decay=TT_WEIGHT_DECAY)
        self.torch, self.device, self.model = torch, device, model

        # popularity tiers (deciles of purchase counts) for the hard negatives
        purchases = np.zeros(n_items)
        np.add.at(purchases, np.searchsorted(self.items, network.item_id.to_numpy()), 1.0)
        tier_edges = np.percentile(purchases, np.linspace(0, 100, 11))
        tier_of_item = np.digitize(purchases, tier_edges[1:-1])
        items_in_tier = [np.where(tier_of_item == tier)[0] for tier in range(10)]

        # training examples from the network, validation examples from the validation users
        examples, forbidden_of_user = next_item_examples(history_sequences(network, self.items))
        validation_examples, validation_forbidden = next_item_examples(
            history_sequences(self.validation, self.items))
        stopper = EarlyStopping(TT_PATIENCE, TT_MIN_IMPROVEMENT)
        self.training_log = training_log(0, budget, stopper, validation_examples=len(validation_examples))
        if len(examples) == 0 or len(validation_examples) == 0:
            model.eval()
            self.items_all, self.scored_ids = self.items, self.focal_positions()
            self.items = self.items[self.scored_ids]
            return self

        def batch_of(chunk, forbidden_list):
            histories = torch.full((len(chunk), TT_HISTORY_LENGTH), -1, dtype=torch.long)
            for i, (history, _, _) in enumerate(chunk):
                length = min(len(history), TT_HISTORY_LENGTH)
                histories[i, :length] = torch.tensor(history[:length], dtype=torch.long)
            targets = torch.tensor([example[1] for example in chunk], dtype=torch.long)
            forbidden_rows = [forbidden_list[example[2]] for example in chunk]
            return histories.to(device), targets.to(device), forbidden_rows

        batch_size = min(TT_BATCH, len(examples))
        shuffle_generator = torch.Generator().manual_seed(self.seed)

        def endless_batches():
            """Training batches without end: a new random order on every pass."""
            while True:
                order = torch.randperm(len(examples), generator=shuffle_generator).numpy()
                for start in range(0, len(order) - batch_size + 1, batch_size):
                    yield batch_of([examples[j] for j in order[start:start + batch_size]], forbidden_of_user)

        # the validation negatives are drawn once, so every check scores the same thing
        validation_batches = []
        for start in range(0, len(validation_examples), TT_BATCH):
            histories, targets, forbidden_rows = batch_of(validation_examples[start:start + TT_BATCH],
                                                          validation_forbidden)
            negatives = np.empty((len(forbidden_rows), TT_VALIDATION_NEGATIVES), dtype=np.int64)
            for i, forbidden in enumerate(forbidden_rows):
                negatives[i] = draw_negatives(rng, TT_VALIDATION_NEGATIVES, n_items, None, forbidden)
            validation_batches.append((histories, targets, torch.from_numpy(negatives).to(device)))

        def validation_loss() -> float:
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for histories, targets, negatives in validation_batches:
                    B = targets.size(0)
                    user = model.user_vector(histories, histories == -1)
                    positive = model.item_vector(targets)
                    negative_vectors = model.item_vector(negatives.reshape(-1)).reshape(B, TT_VALIDATION_NEGATIVES, -1)
                    logits = torch.cat([(user * positive).sum(-1).unsqueeze(1),
                                        (user.unsqueeze(1) * negative_vectors).sum(-1)], dim=1)
                    labels = torch.zeros(B, dtype=torch.long, device=device)
                    total += nn.functional.cross_entropy(logits, labels, reduction="sum").item()
                    count += B
            model.train()
            return total / count

        stream = endless_batches()
        steps = 0
        model.train()
        for step in range(1, budget + 1):
            histories, targets, forbidden_rows = next(stream)
            padding = histories == -1
            B = targets.size(0)
            user = model.user_vector(histories, padding)
            positive = model.item_vector(targets)

            forbidden = forbidden_matrix(forbidden_rows, n_items)
            random_negatives = draw_negatives_batch(rng, TT_RANDOM_NEGATIVES, n_items, forbidden)
            tiers = tier_of_item[targets.cpu().numpy()]
            hard_negatives = draw_negatives_batch(rng, TT_HARD_NEGATIVES, n_items, forbidden, items_in_tier, tiers)
            random_negatives = torch.from_numpy(random_negatives).to(device)
            hard_negatives = torch.from_numpy(hard_negatives).to(device)
            batch_negatives = targets.unsqueeze(0).expand(B, -1)

            random_vectors = model.item_vector(random_negatives.reshape(-1)).reshape(B, TT_RANDOM_NEGATIVES, -1)
            hard_vectors = model.item_vector(hard_negatives.reshape(-1)).reshape(B, TT_HARD_NEGATIVES, -1)
            batch_vectors = model.item_vector(batch_negatives.reshape(-1)).reshape(B, B, -1)

            positive_score = (user * positive).sum(-1)
            random_scores = (user.unsqueeze(1) * random_vectors).sum(-1)
            hard_scores = (user.unsqueeze(1) * hard_vectors).sum(-1)
            batch_scores = (user.unsqueeze(1) * batch_vectors).sum(-1)
            batch_scores = batch_scores.masked_fill(in_batch_mask(targets, forbidden), -1e9)

            logits = torch.cat([positive_score.unsqueeze(1), random_scores, hard_scores, batch_scores], dim=1)
            loss = nn.functional.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps = step

            if step % TT_CHECK_EVERY == 0 and stopper.check(validation_loss(), model, step):
                break

        stopper.restore(model, device)
        model.eval()
        self.training_log = training_log(steps, budget, stopper, validation_examples=len(validation_examples))
        self.items_all = self.items                      # the embedding table covers every product
        self.scored_ids = self.focal_positions()         # E7: only the focal ones are scored
        self.items = self.items[self.scored_ids]
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        torch, device, model = self.torch, self.device, self.model
        user_ids = np.asarray(user_ids)
        last_products = {user: sequence[-TT_HISTORY_LENGTH:]
                         for user, sequence in history_sequences(history, self.items_all).items()}

        with torch.no_grad():
            item_vectors = []
            for start in range(0, len(self.scored_ids), TT_BATCH):
                ids = torch.from_numpy(self.scored_ids[start:start + TT_BATCH]).to(device)
                item_vectors.append(model.item_vector(ids).cpu().numpy())
            item_vectors = np.concatenate(item_vectors, axis=0)

            user_vectors = np.zeros((len(user_ids), item_vectors.shape[1]), dtype=np.float32)
            rows_with_history = [r for r, user in enumerate(user_ids) if user in last_products]
            for start in range(0, len(rows_with_history), TT_BATCH):
                chunk = rows_with_history[start:start + TT_BATCH]
                histories = torch.full((len(chunk), TT_HISTORY_LENGTH), -1, dtype=torch.long)
                for i, r in enumerate(chunk):
                    products = last_products[user_ids[r]]
                    histories[i, :len(products)] = torch.tensor(products, dtype=torch.long)
                histories = histories.to(device)
                vectors = model.user_vector(histories, histories == -1)
                for i, r in enumerate(chunk):
                    user_vectors[r] = vectors[i].cpu().numpy()

        return (user_vectors @ item_vectors.T).astype(np.float32)


def masked_copy(tokens: list, mask_token: int, rng: np.random.RandomState) -> tuple[list, list]:
    """One training example of bert4rec: the sequence padded to 50, with a
    random 20 % of its products replaced by the mask token; the labels say
    which product was there (0 = nothing to predict)."""
    padded = [0] * (B4R_SEQUENCE_LENGTH - len(tokens)) + list(tokens)
    masked, labels = padded.copy(), [0] * B4R_SEQUENCE_LENGTH
    for i, token in enumerate(padded):
        if token != 0 and rng.random() < B4R_MASK_SHARE:
            labels[i] = token
            masked[i] = mask_token
    return masked, labels


class BERT4Rec(Model):
    """bert4rec: a small transformer that reads a user's purchases in order and guesses the next one.

    What it does
        Each user's products form a sequence, like the words of a sentence. In
        training, 20 % of the positions are hidden and the model learns to fill
        them in from the rest. Every 50 steps it fills in the validation users'
        sequences, hidden once at fixed positions; training stops when that loss
        stops falling (at most 7,750 steps in Video Games). To recommend, it adds one hidden
        position after the last product and ranks every product by how well it
        fits there.

    Where other users' data enter
        In the product embeddings and the transformer, trained on the sequences
        of the network users. The cohort user's own sequence is the input when
        they are scored.

    Settings and where they come from
        B4R_WIDTH = 64, B4R_LAYERS = 2    best cell of the v1 grid (width 32-256 ×
                                          1-4 layers) on sampled Hit@10 (0.175),
                                          results/statistical/bert4rec/
                                          phase4_hyperparam_grid.csv
        B4R_HEADS = 2, B4R_DROPOUT = 0.1, B4R_MASK_SHARE = 0.2,
        B4R_SEQUENCE_LENGTH = 50, B4R_BATCH = 256     v1 constants, no tuning record
        output layer shares the product embeddings   fixed in v2 (v1 trained an
                                          output layer it then did not use)
        B4R_PASSES = 25                   the budget: 25 passes over the largest
                                          cell of the domain (one sequence per user,
                                          batches of 256: 7,750 steps in Video Games),
                                          the same ceiling as twotower_v2 (DESIGN.md
                                          Section 3). v3 trained to a target of
                                          1,500 steps with a floor of 5 epochs, so
                                          larger cells trained longer
        B4R_CHECK_EVERY = 50, B4R_PATIENCE = 4,
        B4R_MIN_IMPROVEMENT = 1e-4        early stopping is new in v4; patience and
                                          threshold as for twotower_v2

    Randomness   starting weights, which positions are hidden, batch order, all
                 seeded with the draw seed; on a GPU the last digits may vary (see
                 twotower_v2)
    Cost         44 s for the largest Video Games cell on the GPU (timed in v2,
                 with v3's rule)
    Limits       with a small network most validation products are unknown, so
                 the stopping signal rests on fewer sequences there
    Reference    Sun et al. (2019), thesis key sun2019
    Origin       experiments_v2 dne/models/bert4rec.py @ 35c93b5, same model;
                 v4 changed how long it trains and added the stopping rule
    """
    name = "bert4rec"
    own_data_score = 2

    def fit(self, network: pd.DataFrame) -> "BERT4Rec":
        torch, device = prepare_torch(self.seed)
        nn = torch.nn
        self.torch, self.device = torch, device
        if self.validation is None or self.full_network is None:
            raise ValueError("bert4rec needs the validation users' histories (to know when to stop) "
                             "and the full network (for its step budget)")
        budget = budget_steps(self.full_network.user_id.nunique(), B4R_BATCH, B4R_PASSES)

        self.items = np.sort(network.item_id.unique())
        self.items_all = self.items              # the vocabulary covers every product
        n_items = len(self.items)
        self.mask_token = n_items + 1           # 0 = padding, 1..n_items = products
        vocabulary = n_items + 2
        mask_token = self.mask_token
        sequences = list(self.sequences(network).values())
        validation_sequences = list(self.sequences(self.validation).values())
        seed = int(self.seed)
        self.scored_ids = self.focal_positions()         # E7: only the focal products are scored
        self.items = self.items[self.scored_ids]

        class Transformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.item_emb = nn.Embedding(vocabulary, B4R_WIDTH, padding_idx=0)
                self.pos_emb = nn.Embedding(B4R_SEQUENCE_LENGTH, B4R_WIDTH)
                self.emb_norm = nn.LayerNorm(B4R_WIDTH)
                self.emb_drop = nn.Dropout(B4R_DROPOUT)
                layer = nn.TransformerEncoderLayer(d_model=B4R_WIDTH, nhead=B4R_HEADS,
                                                   dim_feedforward=B4R_WIDTH * 4, dropout=B4R_DROPOUT,
                                                   batch_first=True, norm_first=True)
                self.transformer = nn.TransformerEncoder(layer, num_layers=B4R_LAYERS)
                self.out_norm = nn.LayerNorm(B4R_WIDTH)
                self.out = nn.Linear(B4R_WIDTH, vocabulary)
                self.out.weight = self.item_emb.weight          # shared, as in Sun et al. 2019

            def encode(self, tokens):
                positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
                embedded = self.emb_drop(self.emb_norm(self.item_emb(tokens) + self.pos_emb(positions)))
                return self.out_norm(self.transformer(embedded, src_key_padding_mask=(tokens == 0)))

        class MaskedSequences(torch.utils.data.Dataset):
            """Each network sequence with random positions hidden, new ones every time."""

            def __init__(self):
                self.rng = np.random.RandomState(seed)

            def __len__(self):
                return len(sequences)

            def __getitem__(self, index):
                masked, labels = masked_copy(sequences[index][-B4R_SEQUENCE_LENGTH:], mask_token, self.rng)
                return torch.LongTensor(masked), torch.LongTensor(labels)

        model = Transformer().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=B4R_LEARNING_RATE, weight_decay=B4R_WEIGHT_DECAY)
        loss_function = nn.CrossEntropyLoss(ignore_index=0)
        self.model = model

        # the validation sequences are hidden once, so every check fills in the same positions
        fixed_rng = np.random.RandomState(seed + 1)
        pairs = [masked_copy(sequence[-B4R_SEQUENCE_LENGTH:], mask_token, fixed_rng) for sequence in validation_sequences]
        validation_masked = torch.LongTensor([masked for masked, _ in pairs]).to(device) if pairs else None
        validation_labels = torch.LongTensor([labels for _, labels in pairs]).to(device) if pairs else None
        n_validation_positions = int((validation_labels != 0).sum()) if pairs else 0

        stopper = EarlyStopping(B4R_PATIENCE, B4R_MIN_IMPROVEMENT)
        self.training_log = training_log(0, budget, stopper, validation_positions=n_validation_positions)
        if len(sequences) == 0 or n_validation_positions == 0:
            model.eval()
            return self

        def validation_loss() -> float:
            model.eval()
            total = 0.0
            with torch.no_grad():
                for start in range(0, len(validation_masked), B4R_SCORING_BATCH):
                    masked = validation_masked[start:start + B4R_SCORING_BATCH]
                    labels = validation_labels[start:start + B4R_SCORING_BATCH]
                    is_masked = labels != 0
                    if is_masked.any():
                        logits = model.out(model.encode(masked)[is_masked])
                        total += nn.functional.cross_entropy(logits, labels[is_masked], reduction="sum").item()
            model.train()
            return total / n_validation_positions

        loader = torch.utils.data.DataLoader(MaskedSequences(), batch_size=B4R_BATCH, shuffle=True,
                                             num_workers=0, generator=torch.Generator().manual_seed(seed))

        def endless_batches():
            while True:
                for batch in loader:
                    yield batch

        stream = endless_batches()
        steps = 0
        model.train()
        for step in range(1, budget + 1):
            masked, labels = next(stream)
            masked, labels = masked.to(device), labels.to(device)
            is_masked = labels != 0
            if is_masked.any():
                loss = loss_function(model.out(model.encode(masked)[is_masked]), labels[is_masked])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            steps = step

            if step % B4R_CHECK_EVERY == 0 and stopper.check(validation_loss(), model, step):
                break

        stopper.restore(model, device)
        model.eval()
        self.training_log = training_log(steps, budget, stopper, validation_positions=n_validation_positions)
        return self

    def score(self, user_ids: np.ndarray, history: pd.DataFrame) -> np.ndarray:
        torch = self.torch
        user_ids = np.asarray(user_ids)
        n_items = len(self.items)
        sequences = self.sequences(history)
        scored_tokens = torch.from_numpy(self.scored_ids + 1).to(self.device)

        # each row: the user's last products, then the mask token to fill in
        rows = np.zeros((len(user_ids), B4R_SEQUENCE_LENGTH), dtype=np.int64)
        for r, user in enumerate(user_ids):
            tokens = sequences.get(user, [])[-(B4R_SEQUENCE_LENGTH - 1):] + [self.mask_token]
            rows[r, -len(tokens):] = tokens

        scores = np.empty((len(user_ids), n_items), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(user_ids), B4R_SCORING_BATCH):
                batch = torch.from_numpy(rows[start:start + B4R_SCORING_BATCH]).to(self.device)
                last_position = self.model.encode(batch)[:, -1, :]
                logits = self.model.out(last_position)
                scores[start:start + B4R_SCORING_BATCH] = logits[:, scored_tokens].cpu().numpy()
        return scores

    def sequences(self, frame: pd.DataFrame) -> dict:
        """user_id -> the user's known products as tokens (column + 1 in the
        full product list), oldest first."""
        return {user: [column + 1 for column in columns]
                for user, columns in history_sequences(frame, self.items_all).items()}
