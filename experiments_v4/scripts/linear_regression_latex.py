"""The regressions of scripts/linear_regression.py as the LaTeX tables of the
thesis: one table per platform for Section 5.3 (the slopes per hypothesis and,
since 2026-11-25, the fit of the whole equation of scripts/joint_regression.py
instead of the fit of the growth regression alone) and one per platform for
Appendix H (every regression with its slope, its fit and its number of cells).

Reads tables/{amazon,llm}_linear_regression.csv and *_linear_regression_H3.csv
and prints the tabular bodies, which are pasted into results.tex, so that no
number of those tables is typed by hand. A row named here that is not in the
table is an error, never a silent gap.

    ~/venvs/dne_v3/bin/python scripts/linear_regression_latex.py              # print
    ~/venvs/dne_v3/bin/python scripts/linear_regression_latex.py --out DIR    # one .tex per table
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"

MODELS = {"amazon": ["popularity", "itemknn_svd", "linden", "svd", "xgboost_strict", "twotower_v2", "bert4rec"],
          "llm": ["unigram", "ngram", "transformer_13m"]}
HEAD = {"itemknn_svd": r"\mcell{\m{itemknn}\\\m{\_svd}}", "xgboost_strict": r"\mcell{\m{xgboost}\\\m{\_strict}}",
        "twotower_v2": r"\mcell{\m{twotower}\\\m{\_v2}}", "transformer_13m": r"\mcell{\m{transformer}\\\m{\_13m}}"}
DECIMALS = {"amazon": 4, "llm": 5}          # AUC; nats per byte
# the Toys half and full cells of bert4rec at the 20 % base ran to the step budget (tables/amazon_cells_at_budget.csv)
BUDGET_MARK = {("amazon", "bert4rec", "15,863"), ("amazon", "bert4rec", "E7 15863:")}
FOREIGN = "per doubling of the volume with foreign data"

# the stars widen the columns, so the long part of a label sits in its group line (2026-11-21)
MAIN = {
    "amazon": [
        ("Growth along the network (E1, H1)", [
            ("per doubling of the volume", "H1", "per doubling of the volume along the growth path")]),
        ("More users at a fixed volume (E2, H2), per doubling of users", [
            ("at 13,300 interactions", "H2", "per doubling of users at the small volume (13,300 interactions)"),
            ("at 66,500 interactions", "H2", "per doubling of users at the large volume (66,500 interactions)")]),
        ("Age of the data (E4, H4), two years older", [
            ("at 27,000 interactions", "H4", "per window of two years older data")]),
        ("Low-history users (E1, H5), per doubling of the volume", [
            ("low-history users", "H5", "per doubling of the volume, low_history users"),
            ("warm users", "H5", "per doubling of the volume, warm users"),
            ("difference", "H5", "low_history - warm")]),
        ("Foreign data (E7, H6), per doubling with foreign data", [
            (r"at the 20\,\% base", "H6", FOREIGN + ", 20 % base (15,863 users)"),
            (r"at the 60\,\% base", "H6", FOREIGN + ", 60 % base (47,588 users)")]),
    ],
    "llm": [
        ("Growth along the network (E1, H1)", [
            ("per doubling of the volume", "H1", "per doubling of the volume along the growth path")]),
        ("More authors at a fixed volume (E2, H2), per doubling of authors", [
            (r"at 6\,MB", "H2", "per doubling of users at the small volume (6 million bytes)"),
            (r"at 11\,MB", "H2", "per doubling of users at the large volume (11 million bytes)")]),
        ("Age of the text (E4, H4), two years older", [
            (r"at 27\,MB", "H4", "per window of two years older data")]),
        ("Low-history authors (E1, H5), per doubling of the volume", [
            ("low-history authors", "H5", "per doubling of the volume, low_history users"),
            ("warm authors", "H5", "per doubling of the volume, warm users"),
            ("difference", "H5", "low_history - warm")]),
        ("Foreign text (E7, H6), per doubling with cooking text", [
            (r"at the 5\,\% base", "H6", FOREIGN + ", 5 % base (2,025 users)"),
            (r"at the 40\,\% base", "H6", FOREIGN + ", 40 % base (16,196 users)")]),
    ],
}
# the joint table: the same rows without H5, which splits the users
JOINT = {key: [(g, rows) for g, rows in groups if rows[0][1] != "H5"] for key, groups in MAIN.items()}
STARS_NOTE = r"* $p < 0.05$, ** $p < 0.01$, *** $p < 0.001$."
FIT = [(r"$R^2$ of the cell means", "R2 of the cell means"),
       (r"$R^2$ of the single users", "R2 of the single users (with their levels)"),
       (r"$R^2$ within users", "R2 within users")]


def fit_rows(key):
    """The fit rows; on text the units are authors."""
    unit = "users" if key == "amazon" else "authors"
    return [(label.replace("users", unit), term) for label, term in FIT]
REGRESSIONS = {
    "amazon": [("E1", r"E1, growth path, slope in $\ln V$"),
               ("E2a", r"E2a, 13,300 interactions, slope in $\ln u$"),
               ("E2b", r"E2b, 66,500 interactions, slope in $\ln u$"),
               ("E4", r"E4, 27,000 interactions, slope per two years of age"),
               ("E7 15863", r"E7, 20\,\% base and its E1 cells, slope in $x$"),
               ("E7 47588", r"E7, 60\,\% base and its E1 cells, slope in $x$")],
    "llm": [("E1", r"E1, growth path, slope in $\ln V$"),
            ("E2a", r"E2a, 6\,MB, slope in $\ln u$"),
            ("E2b", r"E2b, 11\,MB, slope in $\ln u$"),
            ("E4", r"E4, 27\,MB, slope per two years of age"),
            ("E7 2025", r"E7, 5\,\% base and its E1 cells, slope in $x$"),
            ("E7 16196", r"E7, 40\,\% base and its E1 cells, slope in $x$")],
}


def num(v: float, d: int) -> str:
    s = f"{abs(v):,.{d}f}".replace(",", "{,}")
    return f"$-{s}$" if v < 0 and float(s.replace("{,}", "")) != 0 else s


def head(models) -> str:
    return " & ".join([""] + [HEAD.get(m, r"\m{" + m.replace("_", r"\_") + "}") for m in models]) + r" \\"


def lookup(df, model, block, term):
    """The row; None when the model has no such row (unigram has no E7 cells)."""
    hit = df[(df.model == model) & (df.block == block) & (df.term == term)]
    if len(hit) == 0 and (block in ("H6", "regression") or not ((df.model == model) & (df.block == block)).any()):
        return None
    if len(hit) != 1:
        raise KeyError(f"{model}: {block} / {term!r}: {len(hit)} rows")
    return hit.iloc[0]


def cell(h, d: int, se: bool = False, mark: str = "") -> str:
    if h is None:
        return "" if se else "--"
    if se:
        return "(" + num(h.se, d).strip("$").lstrip("-") + ")"
    return num(h.estimate, d) + (r"\textsuperscript{" + mark + "}" if mark else "")


def mark(key, model, term):
    return "b" if any(k == key and m == model and f in term for k, m, f in BUDGET_MARK) else ""


def star_of(h):
    return "" if h is None or "stars" not in h.index or pd.isna(h.stars) else h.stars


def rows_of(df, key, models, label, block, term, with_stars=False):
    d = DECIMALS[key]
    hits = [lookup(df, m, block, term) for m in models]
    marks = [",".join(x for x in [star_of(h) if with_stars else "", mark(key, m, term)] if x) for h, m in zip(hits, models)]
    return [label + " & " + " & ".join(cell(h, d, mark=k) for h, k in zip(hits, marks)) + r" \\",
            " & " + " & ".join(cell(h, d, se=True) for h in hits) + r" \\"]


def plain_row(df, models, label, term, fmt):
    hits = [lookup(df, m, "regression", term) for m in models]
    return label + " & " + " & ".join("--" if h is None else fmt(h.estimate) for h in hits) + r" \\"


def note(key: str, n: int) -> str:
    unit = "user" if key == "amazon" else "author"
    return r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{In parentheses: the standard error, clustered by " + unit + r" and by cell.}} \\"


def main_table(key: str) -> str:
    df = pd.read_csv(TABLES / f"{key}_linear_regression.csv")
    models = MODELS[key]
    n = len(models) + 1
    out = [r"\begin{tabular}{@{}l " + " ".join("r" * len(models)) + "@{}}", r"\toprule", head(models), r"\midrule"]
    for group, rows in MAIN[key]:
        out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + group + r"}} \\")
        for label, block, term in rows:
            out += rows_of(df, key, models, label, block, term, with_stars=True)
        out.append(r"\addlinespace[3pt]")
    # the fit is that of the whole equation (all experiments), not of the growth regression alone (2026-11-25)
    joint = pd.read_csv(TABLES / f"{key}_joint_regression.csv")
    fit = lambda term, fmt: " & ".join(fmt(lookup(joint, m, "fit", term).estimate) for m in models)
    out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{Fit of the whole equation (all experiments)}} \\")
    for label, term in fit_rows(key):
        term = "R2 of the cell means, all cells" if term == "R2 of the cell means" else term
        out.append(label + " & " + fit(term, lambda v: f"{v:.3f}") + r" \\")
    out.append("cells & " + fit("cells", lambda v: f"{int(v):,}") + r" \\")
    out.append(("users" if key == "amazon" else "authors") + " & " + fit("users", lambda v: f"{int(v):,}") + r" \\")
    out += [r"\bottomrule", note(key, n),
            r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + STARS_NOTE + r"}} \\", r"\end{tabular}"]
    return "\n".join(out)


def regression_table(key: str) -> str:
    df = pd.read_csv(TABLES / f"{key}_linear_regression.csv")
    models = MODELS[key]
    n = len(models) + 1
    out = [r"\begin{tabular}{@{}l " + " ".join("r" * len(models)) + "@{}}", r"\toprule", head(models), r"\midrule"]
    for i, (name, title) in enumerate(REGRESSIONS[key]):
        if i:
            out.append(r"\addlinespace[3pt]")
        out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + title + r"}} \\")
        out += rows_of(df, key, models, "slope", "regression", f"{name}: slope", with_stars=True)
        for label, term in fit_rows(key):
            out.append(plain_row(df, models, label, f"{name}: {term}", lambda v: f"{v:.3f}"))
        out.append(plain_row(df, models, "cells", f"{name}: cells", lambda v: f"{int(v):,}"))
    out += [r"\bottomrule", note(key, n),
            r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + STARS_NOTE + r"}} \\", r"\end{tabular}"]
    return "\n".join(out)


def joint_table(key: str) -> str:
    """The joint regression of scripts/joint_regression.py: the slopes per doubling with stars, and its fit."""
    df = pd.read_csv(TABLES / f"{key}_joint_regression.csv")
    models = MODELS[key]
    n, d = len(models) + 1, DECIMALS[key]
    out = [r"\begin{tabular}{@{}l " + " ".join("r" * len(models)) + "@{}}", r"\toprule", head(models), r"\midrule"]
    for group, rows in JOINT[key]:                       # H5 splits the users, which one equation does not
        out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + group + r"}} \\")
        for label, block, term in rows:
            hits = [lookup(df, m, block, term) for m in models]
            marks = [",".join(x for x in [("" if h is None or pd.isna(h.stars) else h.stars), mark(key, m, term)] if x)
                     for h, m in zip(hits, models)]
            out.append(label + " & " + " & ".join(cell(h, d, mark=k) for h, k in zip(hits, marks)) + r" \\")
            out.append(" & " + " & ".join(cell(h, d, se=True) for h in hits) + r" \\")
        out.append(r"\addlinespace[3pt]")
    out.append(r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{Fit of the equation, $R^2$}} \\")
    fit = lambda term, fmt: " & ".join(fmt(lookup(df, m, "fit", term).estimate) for m in models)
    unit_pl = "users" if key == "amazon" else "authors"
    # short labels: the first column must not grow wider than the slope rows (2026-11-25)
    for label, term in [("cell means, all cells", "R2 of the cell means, all cells"),
                        ("cell means, in experiments", "R2 of the cell means within the experiments"),
                        ("single " + unit_pl, "R2 of the single users (with their levels)"),
                        ("within " + unit_pl, "R2 within users")]:
        out.append(label + " & " + fit(term, lambda v: f"{v:.3f}") + r" \\")
    out.append("cells & " + fit("cells", lambda v: f"{int(v):,}") + r" \\")
    out.append(("users" if key == "amazon" else "authors") + " & " + fit("users", lambda v: f"{int(v):,}") + r" \\")
    unit = "user" if key == "amazon" else "author"
    out += [r"\bottomrule",
            r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{In parentheses: the standard error, clustered by " + unit
            + r" and by cell.}} \\",
            r"\multicolumn{" + str(n) + r"}{@{}l}{\textit{" + STARS_NOTE + r"}} \\",
            r"\end{tabular}"]
    return "\n".join(out)


def h3_line(key: str) -> str:
    h = pd.read_csv(TABLES / f"{key}_linear_regression_H3.csv").iloc[0]
    return f"% H3 Wald test ({key}): chi2({int(h.df)}) = {h.statistic:,.1f}, p = {h.p:.3g}; models {h.models}; growth {h.growth}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    pieces = {}
    for key in MODELS:
        pieces[f"linear_regression_main_{key}"] = main_table(key)
        pieces[f"linear_regression_regressions_{key}"] = regression_table(key)
        pieces[f"joint_regression_{key}"] = joint_table(key)
    for name, body in pieces.items():
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.tex").write_text(body + "\n")
        else:
            print(f"% ---- {name}\n{body}\n")
    for key in MODELS:
        print(h3_line(key))
