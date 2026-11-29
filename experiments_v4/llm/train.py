"""Training one cell's transformer, and scoring the cohort with it.

train()          a fresh model, trained on the cell's byte stream, stopped
                 when the loss on the validation text stops falling
mean_nll()       average loss over a stream, every byte scored once
score_authors()  one row per cohort author: nll and the number of scored bytes
per_byte_nll()   the loss of every byte of a short text (illustration only)
write_samples()  text the model writes from fixed prompts (illustration only)

Training recipe (settings.TRAINING, from v2): AdamW with learning rate 3e-4
and weight decay 0.1 on the weight matrices, 200 warm-up steps, then a
constant rate; batches of 32 random 512-byte crops; gradients clipped at
1.0. Every 250 steps the loss on the validation text is measured; after 4
checks without an improvement of at least 0.001 nats training stops, and
the best checkpoint is kept.

The rate is constant after the warm-up (decided 2026-10-23, DESIGN.md
Section 3). v2 and v3 decayed it along a cosine over the whole budget of
16,000 steps, so a cell that stopped early trained at nearly the full rate
and a cell that ran to the end got the full decay (in v3 worth about 0.017
nats on the large networks, more than the gain between the two largest
ones). Every cell is now trained by the same rule whatever its stopping
step; the price is the same for every cell.

Device: a CUDA GPU if there is one, otherwise the CPU. Apple's MPS is not
used (the v1 pilot overheated the laptop). On the GPU, deterministic() makes
the same seed give the same model; it needs CUBLAS_WORKSPACE_CONFIG=:4096:8
set before Python starts. Matrix products on the GPU use TF32 (see below).

Ported from experiments_llm/lm/train.py and lm/runner.py (v2), unchanged in
the computation except TF32.
"""
from __future__ import annotations

import contextlib
import os

import numpy as np
import pandas as pd
import torch

from . import settings
from .model import GPT, GPTConfig
from .tokenizer import DOC_SEP, decode, encode

# TF32 for matrix products on the GPU (decided 2026-10-14, DESIGN.md Section 7):
# inputs rounded to 10 mantissa bits, sums kept in float32. 1.55 times faster
# for the 13 M model on the L40S; still deterministic. No effect on the CPU.
torch.backends.cuda.matmul.allow_tf32 = True


def pick_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


@contextlib.contextmanager
def deterministic(device: torch.device):
    """Inside this block, torch refuses operations that could give different
    numbers from the same seed (instead of silently using them)."""
    if device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("start Python with CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                           "(cuBLAS reads it once, when it starts)")
    was_enabled = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(was_enabled)


def learning_rate(step: int, max_steps: int, training: dict) -> float:
    """Linear warm-up, then the full rate until the end (no decay, so that
    every cell is treated alike whatever step it stops at). max_steps is
    kept in the signature so that the training loop reads as before."""
    lr, warmup = training["lr"], training["warmup_steps"]
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr


def random_crops(tokens: torch.Tensor, block: int, batch: int, generator: torch.Generator):
    """Endless batches of random crops. x = tokens[i : i+block], y = the same
    shifted by one: position t learns to predict byte t+1."""
    n = len(tokens) - block
    assert n > 0, "stream shorter than one block"
    while True:
        starts = torch.randint(n, (batch,), generator=generator)
        x = torch.stack([tokens[i:i + block] for i in starts])
        y = torch.stack([tokens[i + 1:i + 1 + block] for i in starts])
        yield x, y


@torch.no_grad()
def mean_nll(model: GPT, tokens: np.ndarray, batch_size: int = 32) -> float:
    """Mean loss per byte (nats) over a stream. The stream is cut into
    windows of block_size bytes that do not overlap, plus one shorter window
    for the rest, so every byte after the first is scored exactly once."""
    device = next(model.parameters()).device
    block = model.cfg.block_size
    t = torch.from_numpy(np.asarray(tokens).astype(np.int64))
    model.eval()
    n_windows = (len(t) - 1) // block
    total, count = 0.0, 0
    if n_windows > 0:
        full = t[:n_windows * block + 1]
        xs, ys = full[:-1].view(n_windows, block), full[1:].view(n_windows, block)
        for s in range(0, n_windows, batch_size):
            x, y = xs[s:s + batch_size].to(device), ys[s:s + batch_size].to(device)
            _, loss = model(x, y)
            total += float(loss) * x.numel()
            count += x.numel()
    rest = len(t) - 1 - n_windows * block
    if rest > 0:
        x = t[n_windows * block:-1].unsqueeze(0).to(device)
        y = t[n_windows * block + 1:].unsqueeze(0).to(device)
        _, loss = model(x, y)
        total += float(loss) * rest
        count += rest
    assert count == len(t) - 1
    return total / count


def train(train_tokens: np.ndarray, validation_tokens: np.ndarray, architecture: dict,
          seed: int, device: torch.device | None = None,
          training: dict | None = None) -> tuple[GPT, pd.DataFrame]:
    """Train one cell's model from scratch. Returns the model (best
    checkpoint) and the training curve (one row per validation check).

    seed sets the initial weights (torch.manual_seed) and, with seed + 1,
    the order of the random crops."""
    device = device or pick_device()
    training = training or settings.TRAINING
    max_steps = architecture["max_steps"]
    config = GPTConfig(**{k: v for k, v in architecture.items() if k != "max_steps"})

    torch.manual_seed(seed)
    model = GPT(config).to(device)
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": matrices, "weight_decay": training["weight_decay"]},
                                   {"params": others, "weight_decay": 0.0}], lr=training["lr"])
    crops = random_crops(torch.from_numpy(np.asarray(train_tokens).astype(np.int64)),
                         config.block_size, training["batch_size"],
                         torch.Generator().manual_seed(seed + 1))

    curve, best_nll, best_state, strikes = [], float("inf"), None, 0
    for step in range(max_steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, max_steps, training)
        x, y = next(crops)
        model.train()
        _, loss = model(x.to(device), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
        optimizer.step()

        if (step + 1) % training["eval_every"] == 0 or step == max_steps - 1:
            validation_nll = mean_nll(model, validation_tokens, training["batch_size"])
            curve.append({"step": step + 1, "train_loss": loss.item(), "validation_nll": validation_nll})
            if validation_nll < best_nll - training["min_delta"]:
                best_nll, strikes = validation_nll, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                strikes += 1
                if strikes >= training["patience"]:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(curve)


def score_authors(model, streams: dict[int, np.ndarray]) -> pd.DataFrame:
    """One row per cohort author: the mean loss per byte on their own text
    after the cutoff (nll, lower is better) and how many bytes were scored."""
    rows = [{"author_id": author, "nll": mean_nll(model, stream), "n_bytes": len(stream) - 1}
            for author, stream in sorted(streams.items())]
    return pd.DataFrame(rows)


@torch.no_grad()
def per_byte_nll(model: GPT, tokens: np.ndarray) -> np.ndarray:
    """The loss of every byte after the first, in one window (at most
    block_size + 1 tokens). For illustration: which bytes surprised the model."""
    device = next(model.parameters()).device
    t = torch.from_numpy(np.asarray(tokens[: model.cfg.block_size + 1]).astype(np.int64)).unsqueeze(0).to(device)
    model.eval()
    logits, _ = model(t[:, :-1])
    losses = torch.nn.functional.cross_entropy(logits[0], t[0, 1:], reduction="none")
    return losses.cpu().numpy()


def write_samples(model: GPT, prompts: list[str]) -> list[dict]:
    """Text the model writes from fixed prompts. Illustration, never
    evidence: prompts and seed are fixed before any result is seen, every
    cell is sampled, everything is kept.

    Each prompt starts with the separator (a document begins), so an empty
    prompt gives a text from scratch. Written on the CPU with a generator of
    its own, after the cohort is scored, so it cannot change the cell's
    numbers."""
    model = model.to("cpu").eval()
    out = []
    for i, prompt in enumerate(prompts):
        prefix = np.concatenate([[DOC_SEP], encode(prompt)]).astype(np.int64)
        idx = torch.from_numpy(prefix).unsqueeze(0)
        generator = torch.Generator().manual_seed(settings.SAMPLE_SEED + i)
        full = model.generate(idx, settings.SAMPLE_TOKENS, settings.SAMPLE_TEMPERATURE, generator)
        out.append({"prompt": prompt, "text": decode(full[0, len(prefix):].numpy())})
    return out
