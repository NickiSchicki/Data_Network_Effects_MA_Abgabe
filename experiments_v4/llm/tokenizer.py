"""Text to numbers: one UTF-8 byte is one token.

The vocabulary is the 256 possible byte values plus one separator token that
marks where a document ends. Nothing is fitted on any data, so every cell,
draw and site reads its text through exactly the same tokenizer. (A fitted
vocabulary such as BPE would carry statistics of its training text into
every condition.)

Ported from experiments_llm/lm/tokenizer.py, unchanged.
"""
from __future__ import annotations

import numpy as np

DOC_SEP = 256        # the separator token: "a document ends here"
VOCAB_SIZE = 257     # 256 byte values + the separator


def encode(text: str) -> np.ndarray:
    """The UTF-8 bytes of one text as token ids 0..255."""
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.uint16)


def decode(tokens) -> str:
    """Token ids back to text; a separator becomes a line break."""
    out, buffer = [], []
    for token in np.asarray(tokens):
        if token == DOC_SEP:
            out.append(bytes(buffer).decode("utf-8", errors="replace"))
            buffer = []
        else:
            buffer.append(int(token))
    out.append(bytes(buffer).decode("utf-8", errors="replace"))
    return "\n".join(out)
