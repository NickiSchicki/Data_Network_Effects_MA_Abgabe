"""The test of H2 with the statistics of the decision rule, as two LaTeX
tables for the appendix of the results chapter (2026-11-09). The first gives
per model and volume the difference, its interval, p_BH, the MDE, Cohen's d,
the share of users gaining and the number of draws that point the way of the
mean. The second gives the ratio of the difference to the E1 gain up to the
same volume with its bootstrap interval, which the design chapter promises
for every model on both platforms.

Reads tables/amazon_H2.csv and tables/llm_H2.csv and prints the two tabular
bodies, which are pasted into results.tex, so that no number of the tables is
typed by hand.

    ~/venvs/dne_v3/bin/python scripts/h2_latex.py              # print
    ~/venvs/dne_v3/bin/python scripts/h2_latex.py --out DIR    # h2_full.tex, h2_ratio.tex
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"

GROUPS = [
    ("amazon", "E2a", r"Amazon, E2a (AUC points, volume of the 2\,\% network)"),
    ("amazon", "E2b", r"Amazon, E2b (AUC points, volume of the 10\,\% network)"),
    ("llm", "E2a", "Language models, E2a (nats per byte, 6 million bytes)"),
    ("llm", "E2b", "Language models, E2b (nats per byte, 11 million bytes)"),
]
HEAD = (r"Model & $\Delta$ & 95\,\% interval & $p_{\mathrm{BH}}$ & MDE & of $G$ & $d$ & gaining & draws \\")


def decimals(key: str, model: str) -> int:
    if key == "amazon":
        return 3
    return 5 if model == "unigram" else 4      # the unigram differences are a hundredth of the others


def signed(v: float, d: int) -> str:
    return f"${v:+.{d}f}$"


def percent(v: float) -> str:
    p = 100 * v
    return (f"{p:.1f}" if abs(p) >= 1 else f"{p:.2f}") + r"\,\%"


def draws_with_sign(row) -> str:
    """How many draws differ in the direction of the mean; the csv stores the per-draw differences signed."""
    signs = [tok[0] for tok in row.delta_per_draw.split()]
    assert len(signs) == row.draws and set(signs) <= {"+", "-"}, row.platform
    k = signs.count("+" if row.delta > 0 else "-")
    assert (k == row.draws) == bool(row.all_draws_same_sign), row.platform
    return f"{k} of {row.draws}"


def line(key: str, row) -> str:
    d = decimals(key, row.platform)
    name = r"\m{" + row.platform.replace("_", r"\_") + "}"
    p = "$<0.001$" if row.p_bh < 0.001 else f"{row.p_bh:.3f}"
    cells = [name, signed(row.delta, d),
             f"$[{row.ci_low:+.{d}f},\\,{row.ci_high:+.{d}f}]$", p,
             f"{row.mde:.{d}f}", percent(row["mde as share of growth gain"]),
             signed(row.d, 2), f"{100 * row.share_gaining:.0f}\\,\\%", draws_with_sign(row)]
    return " & ".join(cells) + r" \\"


def table() -> str:
    data = {k: pd.read_csv(TABLES / f"{k}_H2.csv") for k in ("amazon", "llm")}
    out = [r"\begin{tabular}{@{}l r c r r r r r r@{}}", r"\toprule", HEAD, r"\midrule"]
    for i, (key, design, title) in enumerate(GROUPS):
        rows = data[key][data[key].design.str.startswith(design)]
        assert len(rows) == (7 if key == "amazon" else 3), (key, design)
        if i:
            out.append(r"\addlinespace")
        out.append(r"\multicolumn{9}{@{}l}{\textit{" + title + r"}} \\")
        out += [line(key, r) for _, r in rows.iterrows()]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def ratio_cells(key: str, row) -> list[str]:
    """The ratio to the E1 gain in percent and its 95 % interval."""
    d = 1 if key == "amazon" or row.platform == "unigram" else 2    # the ratios of the two larger language models are a tenth of the others
    lo, hi = 100 * row["ratio ci_low"], 100 * row["ratio ci_high"]
    assert lo <= 100 * row["ratio to E1 gain at equal volume"] <= hi, row.platform
    return [f"${100 * row['ratio to E1 gain at equal volume']:.{d}f}$\\,\\%",
            f"$[{lo:.{d}f},\\,{hi:.{d}f}]$"]


def ratio_table() -> str:
    data = {k: pd.read_csv(TABLES / f"{k}_H2.csv") for k in ("amazon", "llm")}
    out = [r"\begin{tabular}{@{}l r c r c@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{E2a} & \multicolumn{2}{c}{E2b} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Model & of E1 & 95\,\% interval & of E1 & 95\,\% interval \\", r"\midrule"]
    for i, (key, title) in enumerate((("amazon", "Amazon"), ("llm", "Language models"))):
        a, b = (data[key][data[key].design.str.startswith(e)].set_index("platform") for e in ("E2a", "E2b"))
        assert list(a.index) == list(b.index) and len(a) == (7 if key == "amazon" else 3), key
        if i:
            out.append(r"\addlinespace")
        out.append(r"\multicolumn{5}{@{}l}{\textit{" + title + r"}} \\")
        for model in a.index:
            ra, rb = a.loc[model].copy(), b.loc[model].copy()
            ra["platform"] = rb["platform"] = model
            name = r"\m{" + model.replace("_", r"\_") + "}"
            out.append(" & ".join([name] + ratio_cells(key, ra) + ratio_cells(key, rb)) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "h2_full.tex").write_text(table() + "\n")
        (args.out / "h2_ratio.tex").write_text(ratio_table() + "\n")
    else:
        print(table())
        print()
        print(ratio_table())
