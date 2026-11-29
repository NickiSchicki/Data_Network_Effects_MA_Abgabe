"""The regression of scripts/regression_tables.py as LaTeX tables for the
thesis: one compact table per platform for Section 5.10 (the quantities of
the hypotheses as functions of the coefficients) and one table per platform
with every coefficient for Appendix C.

Reads tables/{amazon,llm}_regression.csv and tables/{amazon,llm}_regression_H3.csv
and prints the tabular bodies, which are pasted into results.tex, so that no
number of those tables is typed by hand. A row named here that is not in the
table is an error, never a silent gap.

    ~/venvs/dne_v3/bin/python scripts/regression_latex.py              # print
    ~/venvs/dne_v3/bin/python scripts/regression_latex.py --out DIR    # one .tex per table
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"

MODELS = {"amazon": ["popularity", "itemknn_svd", "linden", "svd", "xgboost_strict", "twotower_v2", "bert4rec"],
          "llm": ["unigram", "ngram", "transformer_13m"]}
HEAD = {"itemknn_svd": r"\mcell{itemknn\\\_svd}", "xgboost_strict": r"\mcell{xgboost\\\_strict}",
        "twotower_v2": r"\mcell{twotower\\\_v2}", "transformer_13m": r"\mcell{transformer\\\_13m}"}
DECIMALS = {"amazon": 4, "llm": 5}          # AUC; nats per byte
# entries that rest on cells whose training ran to the step budget (tables/amazon_cells_at_budget.csv):
# the Toys half and full cells of bert4rec at the 20 % base (draws 103 and 105) are inputs to the foreign
# terms; the Movies reference cell of draw 101 is a check, not an input to the regression.
BUDGET_MARK = {("amazon", "bert4rec", "Toys@20%")}

# the compact table: (label, block, term in the csv, kind); kind est = platform decimals, ratio = 2 decimals
MAIN = {
    "amazon": [
        ("Growth along the network (E1)", [
            (r"growth gain $G$, 198 $\to$ 79,314 users", "H1a", "growth gain G (largest - smallest network)", "est"),
            (r"\quad per doubling of the volume", "H1a", "mean gain per doubling of the volume", "est"),
            (r"\quad step 20 $\to$ 60\,\% of the network", "H1b", "first step (20 -> 60 % of the network)", "est"),
            (r"\quad step 60 $\to$ 100\,\%", "H1b", "second step (60 -> 100 %)", "est"),
        ]),
        ("More users at a fixed volume (E2)", [
            (r"per doubling of users, 13,300 interactions", "H2", "breadth per doubling of users at the small volume (13,300 interactions)", "est"),
            (r"per doubling of users, 66,500 interactions", "H2", "breadth per doubling of users at the large volume (66,500 interactions)", "est"),
            (r"interaction, large $-$ small volume", "H2", "breadth per doubling, large - small volume (interaction with the volume)", "est"),
            (r"newcomers $-$ regulars, $2{,}660 \times 5$ (E2c)", "E2c", "newcomers - regulars at the same shape (2,660 x 5) (paired)", "est"),
        ]),
        ("Age of the data (E4, E4b)", [
            (r"newest $-$ oldest window", "H4", "newest - oldest window", "est"),
            (r"data since 2016 only, beyond their volume", "E4b", "since-2016: level of the cut network beyond its volume", "est"),
        ]),
        ("Foreign data (E7)", [
            (r"Toys at the 20\,\% base, marginal value", "H6a", "Toys@20%: marginal value of foreign data, per log unit of added volume", "est"),
            (r"\quad exchange rate foreign / own", "H6b", "Toys@20%: marginal exchange rate foreign / own (beta_F1 / g'(base))", "ratio"),
            (r"Movies at the 20\,\% base, marginal value", "H6a", "Movies@20%: marginal value of foreign data, per log unit of added volume", "est"),
            (r"\quad exchange rate foreign / own", "H6b", "Movies@20%: marginal exchange rate foreign / own (beta_F1 / g'(base))", "ratio"),
            (r"Toys at the 60\,\% base, marginal value", "H6a", "Toys@60%: marginal value of foreign data, per log unit of added volume", "est"),
            (r"\quad exchange rate foreign / own", "H6b", "Toys@60%: marginal exchange rate foreign / own (beta_F1 / g'(base))", "ratio"),
            (r"Movies at the 60\,\% base, marginal value", "H6a", "Movies@60%: marginal value of foreign data, per log unit of added volume", "est"),
            (r"\quad exchange rate foreign / own", "H6b", "Movies@60%: marginal exchange rate foreign / own (beta_F1 / g'(base))", "ratio"),
        ]),
        ("Low-history users (E1, H5)", [
            (r"$G$, low-history users", "H5", "growth gain, low_history users", "est"),
            (r"$G$, warm users", "H5", "growth gain, warm users", "est"),
            (r"difference", "H5", "gain low_history - gain warm", "est"),
        ]),
    ],
    "llm": [
        ("Growth along the network (E1)", [
            (r"growth gain $G$, 101 $\to$ 40,491 authors", "H1a", "growth gain G (largest - smallest network)", "est"),
            (r"\quad per doubling of the volume", "H1a", "mean gain per doubling of the volume", "est"),
            (r"\quad step 20 $\to$ 60\,\% of the network", "H1b", "first step (20 -> 60 % of the network)", "est"),
            (r"\quad step 60 $\to$ 100\,\%", "H1b", "second step (60 -> 100 %)", "est"),
        ]),
        ("More authors at a fixed volume (E2)", [
            (r"per doubling of authors, 6 MB", "H2", "breadth per doubling of users at the small volume (6 million bytes)", "est"),
            (r"per doubling of authors, 11 MB", "H2", "breadth per doubling of users at the large volume (11 million bytes)", "est"),
            (r"interaction, large $-$ small volume", "H2", "breadth per doubling, large - small volume (interaction with the volume)", "est"),
            (r"light authors $-$ 240 regulars (E2c)", "E2c", "light authors - composition with 240 authors (paired)", "est"),
            (r"light authors $-$ 60 heavy authors (E2c)", "E2c", "light authors - composition with 60 authors (paired)", "est"),
        ]),
        ("Age of the text (E4, E4b)", [
            (r"newest $-$ oldest window", "H4", "newest - oldest window", "est"),
            (r"text since 2014 only, beyond its volume", "E4b", "since-2014: level of the cut network beyond its volume", "est"),
        ]),
        ("Foreign text (E7)", [
            (r"cooking at the 5\,\% base, marginal value", "H6a", "cooking@5%: marginal value of foreign data, per log unit of added volume", "est"),
            (r"\quad exchange rate foreign / own", "H6b", "cooking@5%: marginal exchange rate foreign / own (beta_F1 / g'(base))", "ratio"),
            (r"cooking at the 40\,\% base, marginal value", "H6a", "cooking@40%: marginal value of foreign data, per log unit of added volume", "est"),
            (r"\quad exchange rate foreign / own", "H6b", "cooking@40%: marginal exchange rate foreign / own (beta_F1 / g'(base))", "ratio"),
        ]),
        ("Low-history authors (E1, H5)", [
            (r"$G$, low-history authors", "H5", "growth gain, low_history users", "est"),
            (r"$G$, warm authors", "H5", "growth gain, warm users", "est"),
            (r"difference", "H5", "gain low_history - gain warm", "est"),
        ]),
    ],
}


def num(v: float, d: int) -> str:
    s = f"{abs(v):,.{d}f}".replace(",", "{,}")
    return f"$-{s}$" if v < 0 else s


def head(models) -> str:
    return " & ".join([""] + [HEAD.get(m, r"\m{" + m.replace("_", r"\_") + "}") for m in models]) + r" \\"


def lookup(df, model, block, term, optional=False):
    """The row; None when the model has no row of that block at all (unigram has no E7 cells) or, for
    the coefficient table, no such term."""
    hit = df[(df.model == model) & (df.block == block) & (df.term == term)]
    if len(hit) == 0 and (optional or not ((df.model == model) & (df.block == block)).any()):
        return None
    if len(hit) != 1:
        raise KeyError(f"{model}: {block} / {term!r}: {len(hit)} rows")
    return hit.iloc[0]


def cell(h, dec: int, se: bool = False, mark: str = "", zero: bool = False) -> str:
    if h is None:
        return "--" if not se else ""
    if zero:                                                  # zero by construction: the model does not read the foreign data
        return "" if se else "0"
    if se:
        return "(" + num(h.se, dec).strip("$") + ")"
    return num(h.estimate, dec) + (r"\textsuperscript{" + mark + "}" if mark else "")


def budget_mark(key: str, model: str, term: str) -> str:
    return "b" if any(k == key and m == model and f in term for k, m, f in BUDGET_MARK) else ""


def zero_keys(df, model) -> set:
    """Foreign (domain, base) keys whose first coefficient is zero for this model: the model does not read
    the foreign data, so every quantity of that key is zero by construction and is printed as 0."""
    c = df[(df.model == model) & (df.block == "coefficient")]
    f = c[c.term.str.startswith("foreign_") & ~c.term.str.endswith("_sq")]
    keys = {t[8:] for t, e, se in zip(f.term, f.estimate, f.se) if abs(e) < 1e-6 and abs(se) < 1e-6}
    e = c[c.term.str.startswith("entry_")]                   # E7b: one level per multiple, zero on its own
    return keys | {t for t, est, se in zip(e.term, e.estimate, e.se) if abs(est) < 1e-6 and abs(se) < 1e-6}


def is_zero(zeros: dict, model: str, term: str) -> bool:
    return term in zeros[model] or any(term.startswith(k) or f"foreign_{k}" == term.split("_sq")[0] for k in zeros[model])


def main_table(key: str) -> str:
    df = pd.read_csv(TABLES / f"{key}_regression.csv")
    models = MODELS[key]
    n = len(models) + 1
    d = DECIMALS[key]
    zeros = {m: zero_keys(df, m) for m in models}
    out = [r"\begin{tabular}{@{}l " + " ".join("r" * len(models)) + "@{}}", r"\toprule", head(models), r"\midrule"]
    for group, rows in MAIN[key]:
        out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + group + r"}} \\")
        for label, block, term, kind in rows:
            hits = [lookup(df, m, block, term) for m in models]
            dec = 2 if kind == "ratio" else d
            out.append(label + " & " + " & ".join(cell(h, dec, mark=budget_mark(key, m, term), zero=is_zero(zeros, m, term)) for h, m in zip(hits, models)) + r" \\")
            out.append(" & " + " & ".join(cell(h, dec, se=True, zero=is_zero(zeros, m, term)) for h, m in zip(hits, models)) + r" \\")
        out.append(r"\addlinespace[3pt]")
    out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{Fit}} \\")
    fits = [lookup(df, m, "fit", "R2 of the cell means") for m in models]
    out.append(r"$R^2$ of the cell means & " + " & ".join(f"{h.estimate:.3f}" for h in fits) + r" \\")
    counts = [re.match(r"(\d+) cells x (\d+) users", h.note) for h in fits]
    out.append("cells & " + " & ".join(f"{int(c.group(1)):,}" for c in counts) + r" \\")
    unit = "users" if key == "amazon" else "authors"
    out.append(unit + " & " + " & ".join(f"{int(c.group(2)):,}" for c in counts) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def coef_label(term: str, key: str) -> str:
    m = re.fullmatch(r"g: (.*) -> (.*)", term)
    if m:
        return rf"$\theta$, {m.group(1)} $\to$ {m.group(2)}"
    if term in ("D_E2a", "D_E2b"):
        return f"level of the {term[2:]} pool (broadest composition)"
    m = re.fullmatch(r"breadth_(E2[ab])(?:_p(\d))?", term)
    if m:
        return f"breadth, {m.group(1)}" + ("" if not m.group(2) else f" (power {m.group(2)})")
    if term == "D_E2c":
        return "level of the E2c pool (" + ("newcomers" if key == "amazon" else "light authors") + ")"
    if term == "D_E4":
        return "level of the E4 pool, newest window"
    m = re.fullmatch(r"window_(.*)", term)
    if m:
        return "window " + m.group(1).replace("-", "--")
    m = re.fullmatch(r"cut_since-(\d+)", term)
    if m:
        return f"network cut, data since {m.group(1)} only"
    m = re.fullmatch(r"foreign_(.*)@(\d+)%(_sq)?", term)
    if m:
        return rf"foreign {m.group(1)}, {m.group(2)}\,\% base, " + (r"$x^2$" if m.group(3) else r"$x$")
    m = re.fullmatch(r"entry_(.*)@(\d+)%_x(.*)", term)
    if m:
        return rf"entry, {m.group(1)}, {m.group(2)}\,\% base, {m.group(3)}$\times$ own volume"
    raise KeyError(term)


def coefficient_table(key: str, sources=None) -> str:
    """Every coefficient, or those of the given source experiments (the Amazon table is split in two)."""
    df = pd.read_csv(TABLES / f"{key}_regression.csv")
    models = MODELS[key]
    d = DECIMALS[key]
    coef = df[df.block == "coefficient"]
    if sources is not None:
        coef = coef[coef.source.isin(sources)]
    terms = list(dict.fromkeys(coef.term.tolist()))                                 # union over the models, in csv order
    zeros = {m: zero_keys(df, m) for m in models}
    out = [r"\begin{tabular}{@{}l " + " ".join("r" * len(models)) + "@{}}", r"\toprule", head(models), r"\midrule"]
    last = None
    for term in terms:
        src = df[(df.block == "coefficient") & (df.term == term)].source.iloc[0]
        if src != last:
            out.append(r"\multicolumn{" + str(len(models) + 1) + r"}{@{}l}{\textit{" + src + r"}} \\")
            last = src
        hits = [lookup(df, m, "coefficient", term, optional=True) for m in models]
        out.append(coef_label(term, key) + " & " + " & ".join(cell(h, d, mark=budget_mark(key, m, term), zero=is_zero(zeros, m, term)) for h, m in zip(hits, models)) + r" \\")
        out.append(" & " + " & ".join(cell(h, d, se=True, zero=is_zero(zeros, m, term)) for h, m in zip(hits, models)) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def h3_line(key: str) -> str:
    h = pd.read_csv(TABLES / f"{key}_regression_H3.csv").iloc[0]
    return f"% H3 Wald test ({key}): chi2({int(h.df)}) = {h.statistic:,.1f}, p = {h.p:.3g}; models {h.models}; gains {h.gains}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    pieces = {}
    for key in MODELS:
        pieces[f"regression_main_{key}"] = main_table(key)
    pieces["regression_coefficients_amazon_1"] = coefficient_table("amazon", ["E1", "E2", "E2c", "E4", "E4b"])
    pieces["regression_coefficients_amazon_2"] = coefficient_table("amazon", ["E7", "E7b"])
    pieces["regression_coefficients_llm"] = coefficient_table("llm")
    for name, body in pieces.items():
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.tex").write_text(body + "\n")
        else:
            print(f"% ---- {name}\n{body}\n")
    for key in MODELS:
        print(h3_line(key))
