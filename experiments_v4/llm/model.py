"""The transformer: a small GPT, trained from scratch in every cell.

WHAT IT IS
    A decoder-only transformer in the GPT-2 arrangement (Radford et al.
    2019), at the scale of Karpathy's nanoGPT. It reads up to 512 bytes and
    gives, for every position, a probability for each of the 257 possible
    next tokens.

WHERE OTHER AUTHORS' DATA ENTER
    Only through training: every weight is learned from the cell's byte
    stream, the network's text (never the cohort's own past text, rule B).
    At prediction time the model sees only the preceding bytes of the text
    it scores; it does not know who wrote them.

SETTINGS AND ORIGIN
    13 M parameters: 4 layers, 8 heads, width 512, context 512 bytes
    (settings.TRANSFORMER_13M; the capacity variant of v2). The 3.35 M rung
    of v3 was dropped in v4 (DESIGN.md Section 3). Dropout 0.1. Weights of
    the input embedding and the output layer are shared (GPT-2).

RANDOMNESS
    The initial weights come from torch.manual_seed(draw seed), so the
    draws start from different initialisations and the network sizes of one
    draw from the same one.

WHY FROM SCRATCH
    A pretrained model would bring text from outside the cell into every
    cell. Training from scratch keeps the training data the only thing that
    differs between cells of one draw.

CHANCE LEVEL
    With the small initial weights an untrained model predicts nearly the
    same probability for every token, so its loss starts near ln 257 = 5.549
    nats per byte, the loss of guessing uniformly.

ORIGIN
    Ported from experiments_llm/lm/model.py (v2), unchanged in the
    computation. The fast attention kernel is used for speed; the same
    computation written out step by step is attention_explicit(), and
    checks/llm_sanity.py checks that both give the same numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import VOCAB_SIZE

ANCHOR_NLL = math.log(VOCAB_SIZE)   # 5.549: loss of a uniform guess over 257 tokens


@dataclass
class GPTConfig:
    block_size: int = 512     # context length in bytes
    n_layer: int = 4
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1
    vocab_size: int = VOCAB_SIZE


class CausalSelfAttention(nn.Module):
    """Every position asks a question (query), says what it holds (key) and
    offers content (value). The weights are softmax(q·kᵀ/√d), with all
    positions after the asking one masked out: the model predicts the next
    byte, so it must not see it. The width is split into n_head heads that
    run side by side."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_size = cfg.n_embd // cfg.n_head
        self.query = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.key = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.value = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(batch, time, width) -> (batch, head, time, head_size)."""
        B, T, C = t.shape
        return t.view(B, T, self.n_head, self.head_size).transpose(1, 2)

    def _merge_heads(self, t: torch.Tensor) -> torch.Tensor:
        """(batch, head, time, head_size) -> (batch, time, width)."""
        B, H, T, S = t.shape
        return t.transpose(1, 2).contiguous().view(B, T, H * S)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(x))
        v = self._split_heads(self.value(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(self._merge_heads(y))

    def attention_explicit(self, x: torch.Tensor) -> torch.Tensor:
        """forward() written out step by step (without dropout)."""
        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(x))
        v = self._split_heads(self.value(x))
        T = q.shape[2]
        # 1) how well every query matches every key, scaled by 1/√head_size
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)
        # 2) a position may look only at itself and the past
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))
        # 3) each row becomes weights that sum to 1
        weights = F.softmax(scores, dim=-1)
        # 4) weighted average of the values
        return self.proj(self._merge_heads(weights @ v))


class MLP(nn.Module):
    """After attention, each position on its own: widen to 4×, GELU, back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.expand = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.act = nn.GELU()
        self.contract = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.contract(self.act(self.expand(x))))


class Block(nn.Module):
    """Attention, then MLP, each added to its input (residual connection),
    each after a layer norm (pre-norm, as in GPT-2)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight      # shared weights (GPT-2)

        # small initial weights: the first predictions are close to uniform
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        # the two layers that write into the residual stream start smaller,
        # so its variance does not grow with depth (GPT-2, Section 2.3)
        residual_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.contract.weight, mean=0.0, std=residual_std)

    def n_params(self) -> int:
        """Number of parameters (the shared embedding counted once)."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (batch, time) token ids. Returns the scores for the next
        token at every position and, with targets, the mean loss in nats."""
        B, T = idx.shape
        assert T <= self.cfg.block_size
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 generator: torch.Generator | None = None) -> torch.Tensor:
        """Write max_new_tokens more bytes, one at a time, each drawn from
        the predicted distribution. For illustration only."""
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            probabilities = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probabilities, 1, generator=generator)], dim=1)
        return idx
