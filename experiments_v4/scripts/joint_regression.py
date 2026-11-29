"""The regressions of scripts/linear_regression.py as one equation per capability
(DESIGN.md §11, 2026-11-21; built on the first version of 2026-11-13).

    y_ic = alpha_i,b(c) + bV ln V_c + bU_p ln u_c + bA age_c + bF_b x_c
           + draw levels per block + e_ic

on all cells of E1, E2a, E2b, E4 and E7 together. y is the AUC of cohort user
i in cell c (Amazon) or minus the NLL in nats per byte of cohort author i
(text). A block is one experiment: E1, E2a, E2b, E4, and each E7 base together
with the E1 cells of that size from the E7 draws (its twins, against which the
foreign data are measured). alpha_i,b is a level per user and block, as in the
separate regressions. Every slope comes from one block and is zero outside it:

bV    E1: ln of the volume along the growth path (users and volume grow
      together there).                                                  H1
bU_p  E2: ln of the number of users inside one E2 volume p.             H2
bA    E4: age in windows of two years (0 = newest window).              H4
bF_b  E7: x = ln(1 + V_F / V_own) at base b, Toys and Movies together.  H6

Every block has draw levels of its own, since a draw of one experiment is not
a draw of another. The slopes of E2, E4 and E7 are therefore those of the
separate regressions; the growth slope is that of E1 without the twins, which
belong to their base. The first version of 2026-11-13 had one level per user
and shared the draw levels across the experiments; checked on 2026-11-21,
that left each experiment's own draw and user differences in the residuals
and moved the standard errors by a factor of up to three.

Standard errors two ways, by user and by cell, as in linear_regression.py.
The p-value of a slope is two-sided from a t distribution with the residual
degrees of freedom of its block, cells less the slope, the draw levels and the
block level (G - k for few groups, Angrist and Pischke 2009, Section 8.2); * p < 0.05, ** p < 0.01,
*** p < 0.001, not corrected for the number of comparisons. The decisions of
the thesis remain those of the rule. R2 of the cell means twice: over all
cells (the level differences between the experiments count as explained) and
within the experiments (they do not). Since 2026-11-25 also the two R2 of
the single observations, defined as in linear_regression.py: of the single
users with their levels (the R2 of the equation as it is fitted) and within
users (after the user levels are taken out).

    ~/venvs/dne_v3/bin/python scripts/joint_regression.py            # print
    ~/venvs/dne_v3/bin/python scripts/joint_regression.py --write    # + tables/*_joint_regression.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import regression_tables as rt                      # noqa: E402
import linear_regression as lr                      # noqa: E402
from amazon import settings as aset                 # noqa: E402
from llm import settings as lset                    # noqa: E402

LN2 = np.log(2.0)


def design_matrix(cells):
    """Slopes and draw levels per block; the block of every cell; the cells that carry each slope."""
    d = cells.design
    block = d.astype(str).copy()
    for base in sorted(cells.loc[d == "E7", "u"].astype(int).unique()):
        e7 = (d == "E7") & (cells.u == base)
        twins = (d == "E1") & (cells.u == base) & cells.draw.isin(set(cells.loc[e7, "draw"]))
        block[e7 | twins] = f"base_{base}"
    X = pd.DataFrame(index=cells.index)
    carry = {}
    X["ln_volume"] = np.where(block == "E1", np.log(cells.V.astype(float)), 0.0)
    carry["ln_volume"] = int((block == "E1").sum())
    for p in ["E2a", "E2b"]:
        X[f"ln_users_{p}"] = np.where(block == p, np.log(cells.u.astype(float)), 0.0)
        carry[f"ln_users_{p}"] = int((block == p).sum())
    start = pd.to_numeric(cells.window.astype(str).str[:4], errors="coerce")
    X["age"] = np.where(block == "E4", (start[d == "E4"].max() - start) / 2.0, 0.0)
    carry["age"] = int((block == "E4").sum())
    xF = np.log1p(cells.V_F.fillna(0).astype(float) / cells.V.astype(float))
    for b in sorted(x for x in block.unique() if x.startswith("base_")):
        base = int(b.split("_")[1])
        X[f"foreign_{base}"] = np.where((block == b) & (d == "E7"), xF, 0.0)
        carry[f"foreign_{base}"] = int((block == b).sum())
    for b in block.unique():                                # draw levels within each block, its first draw = reference
        in_b = block == b
        for dr in sorted(cells.loc[in_b, "draw"].unique())[1:]:
            X[f"draw_{b}_{dr}"] = (in_b & (cells.draw == dr)).astype(float)
    params = {}                                             # slope plus the draw levels of its block
    for name in carry:
        b = block[X[name].to_numpy() != 0].iloc[0] if (X[name] != 0).any() else None
        params[name] = 1 + sum(1 for c in X.columns if b is not None and c.startswith(f"draw_{b}_"))
    return X, block.to_numpy(), carry, params


class JointFit:
    """OLS with a level per user and block on the balanced panel (users x cells), SE two ways.

    Demeaning every user within every block removes the user-block levels; each
    regressor lives in one block, so it is demeaned within that block. The slope
    then depends on the cell means only, as in the separate regressions."""

    def __init__(self, Y, X, block):
        n, C = Y.shape
        Xv = X.to_numpy(dtype=float)
        Yd, Xd = Y.astype(float).copy(), Xv.copy()
        for b in np.unique(block):
            m = block == b
            Yd[:, m] -= Yd[:, m].mean(axis=1, keepdims=True)
            Xd[m] -= Xd[m].mean(axis=0)
        keep = Xd.std(axis=0) > 1e-12
        self.names = [c for c, k in zip(X.columns, keep) if k]
        Xd = Xd[:, keep]
        N, k = n * C, len(self.names)
        A_inv = np.linalg.pinv(n * (Xd.T @ Xd))
        self.beta = A_inv @ (Xd.T @ Yd.sum(axis=0))
        E = Yd - (Xd @ self.beta)[None, :]
        w = Xd @ A_inv
        small = (N - 1) / (N - k)
        IF_user, IF_cell = E @ w, E.sum(axis=0)[:, None] * w
        V_user = n / (n - 1) * small * IF_user.T @ IF_user
        V_cell = C / (C - 1) * small * IF_cell.T @ IF_cell
        V = V_user + V_cell - N / (N - k) * lr.het(E, w, E, w)
        self.se_user = np.sqrt(np.diag(V_user))
        self.se2 = np.sqrt(np.where(np.diag(V) > 0, np.diag(V), np.clip(np.diag(V_user + V_cell), 0, None)))
        # fit of the cell means: over all cells (the block levels count as explained) and within the blocks
        ybar = Y.mean(axis=0)
        r = (ybar - np.array([ybar[block == b].mean() for b in block])) - Xd @ self.beta
        within = sum(((ybar[block == b] - ybar[block == b].mean()) ** 2).sum() for b in np.unique(block))
        self.r2_all = 1 - (r @ r) / ((ybar - ybar.mean()) ** 2).sum()
        self.r2_blocks = 1 - (r @ r) / within
        # fit of the single observations, as in linear_regression.py: with the user levels and within users
        Yf = Y.astype(float)
        self.r2_users = 1 - (E ** 2).sum() / ((Yf - Yf.mean()) ** 2).sum()
        self.r2_within = 1 - (E ** 2).sum() / (Yd ** 2).sum()
        self.n_users, self.n_cells = n, C

    def idx(self, name):
        return self.names.index(name)

    def coef(self, name):
        return self.beta[self.idx(name)] if name in self.names else np.nan

    def se_of(self, name):
        return self.se2[self.idx(name)] if name in self.names else np.nan


def fit(panel_m, y):
    Y, cells = rt.prepare_cells(panel_m, y)
    X, block, carry, params = design_matrix(cells)
    f = JointFit(Y.to_numpy(), X, block)
    f.carry, f.params = carry, params
    return f


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def run(key, panel, info, models, fractions):
    panel = panel[panel.design.isin(lr.DESIGNS)]
    share = {n: f"{100 * fr:g} %" for n, fr in zip(info["sizes"], fractions)}
    separate = pd.read_csv(ROOT / f"tables/{key}_linear_regression.csv")
    rows = []
    for m in models:
        f = fit(panel[panel.platform == m], info["y"])

        def add(block, term, name=None, scale=1.0, sep_term=None, value=None):
            if name is None:
                rows.append({"model": m, "block": block, "term": term, "estimate": value})
                return
            est, se = f.coef(name) * scale, f.se_of(name) * scale
            df = f.carry[name] - f.params[name] - 1
            exact_zero = abs(f.coef(name)) < 1e-12
            p = np.nan if exact_zero or not se > 0 else float(2 * sps.t.sf(abs(est / se), df))
            sep = separate[(separate.model == m) & (separate.term == sep_term)].estimate
            rows.append({"model": m, "block": block, "term": term, "estimate": est, "se": se,
                         "se_user": f.se_user[f.idx(name)] * scale, "df": df, "p": p, "stars": stars(p),
                         "separate_estimate": float(sep.iloc[0]) if len(sep) else np.nan})

        add("H1", "per doubling of the volume along the growth path", "ln_volume", LN2,
            "per doubling of the volume along the growth path")
        for p, label in info["e2_labels"].items():
            add("H2", f"per doubling of users at the {label}", f"ln_users_{p}", LN2, f"per doubling of users at the {label}")
        add("H4", "per window of two years older data", "age", 1.0, "per window of two years older data")
        for n in [n for n in f.names if n.startswith("foreign_")]:
            base = int(n.split("_")[1])
            term = f"per doubling of the volume with foreign data, {share[base]} base ({base:,} users)"
            add("H6", term, n, LN2, term)
        add("fit", "R2 of the cell means, all cells", value=f.r2_all)
        add("fit", "R2 of the cell means within the experiments", value=f.r2_blocks)
        add("fit", "R2 of the single users (with their levels)", value=f.r2_users)
        add("fit", "R2 within users", value=f.r2_within)
        add("fit", "cells", value=float(f.n_cells))
        add("fit", "users", value=float(f.n_users))
    return pd.DataFrame(rows)


def show(table, models):
    t = table[table.block != "level"].copy()
    t["cell"] = [f"{e:+.5f}{s} ({se:.5f})" if pd.notna(se) else f"{e:.3f}"
                 for e, s, se in zip(t.estimate, t.stars.fillna(""), t.se)]
    order = list(dict.fromkeys(t.term))
    print(t.pivot(index="term", columns="model", values="cell").reindex(order)[models].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for key, build, models, fractions in (("amazon", rt.amazon_panel, rt.AMAZON_MODELS, aset.FRACTIONS),
                                          ("llm", rt.llm_panel, rt.LLM_MODELS, lset.FRACTIONS)):
        panel, info = build(models)
        table = run(key, panel, info, models, fractions)
        print(f"\n==== {key} ({info['y']}) ====")
        show(table, models)
        s = table.dropna(subset=["separate_estimate"])
        print("largest difference to the separate regressions:", float((s.estimate - s.separate_estimate).abs().max()))
        if args.write:
            table.to_csv(ROOT / f"tables/{key}_joint_regression.csv", index=False)


if __name__ == "__main__":
    main()
