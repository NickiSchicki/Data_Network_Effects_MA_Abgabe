"""Showing what a language model does with text (for the notebooks; nothing
here enters any result).

surprise_html     a text with every character shaded by how surprised the
                  model was by it (its loss on that character)
samples_side_by_side   the texts two models wrote from the same prompts
"""
from __future__ import annotations

import html

import pandas as pd

from .tokenizer import DOC_SEP

MAX_SHADE_NLL = 6.0     # a loss of 6 nats or more is drawn fully red


def characters_with_loss(surprise: pd.DataFrame) -> list[tuple[str, float]]:
    """Bytes back to characters. A character of several bytes (é, —) gets the
    sum of its bytes' losses."""
    out, buffer, loss = [], [], 0.0
    for token, nll in zip(surprise.token, surprise.nll):
        if token == DOC_SEP:
            continue
        buffer.append(int(token))
        loss += float(nll)
        try:
            character = bytes(buffer).decode("utf-8")
        except UnicodeDecodeError:
            if len(buffer) < 4:
                continue
            character = "?"
        out.append((character, loss))
        buffer, loss = [], 0.0
    return out


def surprise_html(surprise: pd.DataFrame, title: str) -> str:
    """The text, each character on a red background as strong as the model's
    loss on it: white = expected, red = surprising."""
    spans = []
    for character, loss in characters_with_loss(surprise):
        shade = min(loss / MAX_SHADE_NLL, 1.0)
        spans.append(f'<span style="background: rgba(214, 39, 40, {shade:.2f})">{html.escape(character)}</span>')
    mean = surprise.nll.mean()
    return (f'<div style="margin: 0.6em 0"><b>{html.escape(title)}</b> '
            f'(mean loss on this text: {mean:.2f} nats per byte)<br>'
            f'<div style="font-family: monospace; line-height: 1.6; max-width: 60em">{"".join(spans)}</div></div>')


def samples_side_by_side(left: pd.DataFrame, right: pd.DataFrame, left_label: str, right_label: str) -> pd.DataFrame:
    """One row per prompt: what each of two models wrote after it."""
    table = pd.DataFrame({"prompt": left.prompt.fillna("").map(lambda p: repr(p) if p else "(empty: a new document)"),
                          left_label: left.text.values, right_label: right.text.values})
    return table.set_index("prompt")
