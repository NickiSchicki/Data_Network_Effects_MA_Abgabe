"""The main hypotheses as linear regressions, one per experiment and capability
(DESIGN.md §11, 2026-11-13).

Each regression uses only the cells of its experiment,

    y_ic = alpha_i + beta x_c + delta_d(c) + e_ic,

with y the AUC of cohort user i in cell c (Amazon) or minus the NLL in nats
per byte of cohort author i (text), alpha_i a fixed effect per user, delta a
level per draw, and x the one property the experiment varies:

E1         x = ln V along the growth path. Users and volume grow together
           there, so beta ln 2 is the gain per doubling of the network.     H1
E2a, E2b   x = ln u at one fixed volume, one regression per volume.          H2
E4         x = age in windows of two years (0 = newest), at the one E4
           volume.                                                           H4
E7 base b  x = ln(1 + V_F / V_own) on the E7 cells of base b and the E1
           cells of that size from the same draws (x = 0), the twins. On
           Amazon Toys and Movies together. Own data of the same added
           volume move ln V by the same x, so beta ln 2 is the gain when
           foreign data double the volume.                                   H6

H5 is the E1 regression on the low-history and on the warm users apart, H3
a Wald test of equal E1 slopes across the learning capabilities (the same
users and the same cells stand behind every model, so the covariance comes
from their scores). Since every regression holds one experiment, no level per
pool is needed: the user effects take it. Left out: E2c, E4b, E7b, E6, S1.

Standard errors clustered two ways, by user (A5) and by cell (DESIGN.md §11,
2026-11-21): x varies only between cells, and the users of one cell are all
scored by the same trained model, so they share its chance (the Moulton
problem, Angrist and Pischke 2009, Section 8.2). The two-way covariance is
V_user + V_cell - V_het (Cameron, Gelbach and Miller 2011), each with the
small-sample factor G/(G-1) (N-1)/(N-k); where V_het makes the variance of a
slope negative (slopes that are exactly zero), V_het is left out, and in the
joint covariance of the H3 test negative eigenvalues are set to zero.
The tables keep the SE clustered by user alone (se_user) and the classical SE
of the regression of the cell means on x and the draw levels (se_grouped,
Angrist and Pischke's grouped estimation, residual df = cells - k - 1) next to
it. Since 2026-11-21 every slope also carries a two-sided p-value from a t
distribution with the residual cell degrees of freedom, cells less the slope,
the draw levels and the constant (G - k for few groups, Angrist and Pischke
2009, Section 8.2), and a star (* p < 0.05, ** p < 0.01, *** p < 0.001), not corrected for the
number of comparisons; the decisions remain those of the rule. Per regression
three R2: of the cell means, of the single users with their levels, and
within users.

    ~/venvs/dne_v3/bin/python scripts/linear_regression.py            # print
    ~/venvs/dne_v3/bin/python scripts/linear_regression.py --write    # + tables/*_linear_regression*.csv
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
import regression_tables as rt                      # noqa: E402  (panels and the clustered estimator)
from amazon import settings as aset                 # noqa: E402
from llm import settings as lset                    # noqa: E402

LN2 = np.log(2.0)
DESIGNS = ["E1", "E2a", "E2b", "E4", "E7"]


def regressions(cells):
    """(name, cell mask, x) for every regression of one capability."""
    d = cells.design
    start = pd.to_numeric(cells.window.astype(str).str[:4], errors="coerce")
    out = [("E1", d == "E1", np.log(cells.V.astype(float))),
           ("E2a", d == "E2a", np.log(cells.u.astype(float))),
           ("E2b", d == "E2b", np.log(cells.u.astype(float))),
           ("E4", d == "E4", (start[d == "E4"].max() - start) / 2.0)]
    xF = np.log1p(cells.V_F.fillna(0).astype(float) / cells.V.astype(float))
    for base in sorted(cells.loc[d == "E7", "u"].astype(int).unique()):
        e7 = (d == "E7") & (cells.u == base)
        twins = (d == "E1") & (cells.u == base) & cells.draw.isin(set(cells.loc[e7, "draw"]))
        out.append((f"E7 {base}", e7 | twins, xF))
    return [(name, mask.to_numpy(), x) for name, mask, x in out if mask.any()]


def fit_one(Y, cells, mask, x):
    Ys, cs = Y.loc[:, mask], cells[mask]
    X = pd.DataFrame({"slope": np.asarray(x, dtype=float)[mask]}, index=cs.index)
    for dr in sorted(cs.draw.unique())[1:]:
        X[f"draw_{dr}"] = (cs.draw == dr).astype(float)
    f = rt.Fit(Ys.to_numpy(), X)
    f.users, f.cells = list(Ys.index), list(Ys.columns)
    return finish(f, Ys.to_numpy(), X)


def finish(f, Yv, X):
    """R2 three ways, the two-way covariance (by user and by cell) and the SE of the grouped regression."""
    # the cell means average the noise of every user away; a single user's outcome does not
    cell_fit = X[f.names].to_numpy() @ f.beta
    Yd = Yv - Yv.mean(axis=1, keepdims=True)
    resid = Yd - (cell_fit - cell_fit.mean())[None, :]
    f.r2_users = 1 - (resid ** 2).sum() / ((Yv - Yv.mean()) ** 2).sum()
    f.r2_within = 1 - (resid ** 2).sum() / (Yd ** 2).sum()

    # two-way clustering, by user and by cell: beta - b = sum over users and cells of e_ic w_c
    Xd = X[f.names].to_numpy(dtype=float); Xd = Xd - Xd.mean(axis=0)
    n, C = Yv.shape; N, k = n * C, len(f.names)
    small = (N - 1) / (N - k)
    f.E = Yd - (Xd @ f.beta)[None, :]                     # residuals, users x cells
    f.w = Xd @ f.A_inv                                     # cells x k
    f.IF_user = f.E @ f.w                                  # users x k
    f.IF_cell = f.E.sum(axis=0)[:, None] * f.w             # cells x k
    f.c_user, f.c_cell, f.c_het = n / (n - 1) * small, C / (C - 1) * small, N / (N - k)
    V_uc = f.c_user * f.IF_user.T @ f.IF_user + f.c_cell * f.IF_cell.T @ f.IF_cell
    V = V_uc - f.c_het * het(f.E, f.w, f.E, f.w)
    f.cov2 = V
    # where the difference is not positive (slopes that are exactly zero), the het term is left out
    f.se2 = np.sqrt(np.where(np.diag(V) > 0, np.diag(V), np.clip(np.diag(V_uc), 0, None)))

    # grouped estimation: the regression of the cell means on x and the draw levels
    r = (Yv.mean(axis=0) - Yv.mean()) - Xd @ f.beta
    f.se_grouped = np.sqrt((r @ r) / (C - k - 1) * np.diag(np.linalg.inv(Xd.T @ Xd)))
    return f


def stars(p):
    """* p < 0.05, ** p < 0.01, *** p < 0.001; nothing where there is no p."""
    if not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def het(E1, w1, E2, w2):
    """sum over users and cells of e1_ic e2_ic w1_c w2_c' (the observations themselves)."""
    return (w1 * (E1 * E2).sum(axis=0)[:, None]).T @ w2


def psd(V):
    """A joint two-way covariance can lose definiteness; negative eigenvalues are set to zero
    (Cameron, Gelbach and Miller 2011)."""
    V = (V + V.T) / 2
    lam, Q = np.linalg.eigh(V)
    return (Q * np.clip(lam, 0, None)) @ Q.T


def twoway_se(f, name):
    return f.se2[f.idx(name)] if name in f.names else np.nan


def run(key, panel, info, models, fractions):
    panel = panel[panel.design.isin(DESIGNS)]
    share = {n: f"{100 * fr:g} %" for n, fr in zip(info["sizes"], fractions)}
    lo, hi = info["groups"][0], info["groups"][-1]
    rows, growth = [], {}
    for m in models:
        pm = panel[panel.platform == m]
        Y, cells = rt.prepare_cells(pm, info["y"])

        def add(block, term, est, se, note="", f=None, scale=1.0):
            """se is the two-way SE; with the fit f also the SE by user alone and that of the grouped regression."""
            su = f.se_of("slope") * scale if f is not None else np.nan
            sg = f.se_grouped[f.idx("slope")] * scale if f is not None and "slope" in f.names else np.nan
            rows.append({"model": m, "block": block, "term": term, "estimate": est, "se": se,
                         "se_user": su, "se_grouped": sg, "note": note,
                         "df": f.n_cells - len(f.names) - 1 if f is not None else np.nan})

        def slope(f, scale=1.0):
            return f.coef("slope") * scale, twoway_se(f, "slope") * scale

        fits = {name: fit_one(Y, cells, mask, x) for name, mask, x in regressions(cells)}
        growth[m] = fits["E1"]
        for name, f in fits.items():
            add("regression", f"{name}: slope", *slope(f), f=f)
            add("regression", f"{name}: R2 of the cell means", f.r2_cells, np.nan)
            add("regression", f"{name}: R2 of the single users (with their levels)", f.r2_users, np.nan)
            add("regression", f"{name}: R2 within users", f.r2_within, np.nan)
            add("regression", f"{name}: cells", float(f.n_cells), np.nan)
            add("regression", f"{name}: users", float(f.n_users), np.nan)
        e1 = fits["E1"]
        add("H1", "per doubling of the volume along the growth path", *slope(e1, LN2), f=e1, scale=LN2)
        for p, label in info["e2_labels"].items():
            add("H2", f"per doubling of users at the {label}", *slope(fits[p], LN2), f=fits[p], scale=LN2)
        add("H4", "per window of two years older data", *slope(fits["E4"]), f=fits["E4"])
        g = {}
        for grp in (lo, hi):
            users = pm.loc[pm.stratum == grp, "user_id"].unique()
            Yg, cg = rt.prepare_cells(pm, info["y"], users)
            g[grp] = fit_one(Yg, cg, (cg.design == "E1").to_numpy(), np.log(cg.V.astype(float)))
            add("H5", f"per doubling of the volume, {grp} users", *slope(g[grp], LN2), f"{len(users)} users", f=g[grp], scale=LN2)
        # disjoint users, but the same cells: the two slopes share the chance of the trained models
        a, b_ = g[lo], g[hi]
        assert a.cells == b_.cells
        j = a.idx("slope")
        cov_cells = a.c_cell * float(a.IF_cell[:, j] @ b_.IF_cell[:, j])
        var = twoway_se(a, "slope") ** 2 + twoway_se(b_, "slope") ** 2 - 2 * cov_cells
        se_user_diff = float(np.hypot(a.se_of("slope"), b_.se_of("slope"))) * LN2
        rows.append({"model": m, "block": "H5", "term": f"{lo} - {hi}", "estimate": (a.coef("slope") - b_.coef("slope")) * LN2,
                     "se": float(np.sqrt(max(var, 0.0))) * LN2, "se_user": se_user_diff, "se_grouped": np.nan,
                     "note": "disjoint users, same cells", "df": a.n_cells - len(a.names) - 1})
        for name, f in fits.items():
            if name.startswith("E7 "):
                base = int(name.split()[1])
                add("H6", f"per doubling of the volume with foreign data, {share[base]} base ({base:,} users)",
                    *slope(f, LN2), f=f, scale=LN2)
    table = pd.DataFrame(rows)
    table["t"] = table.estimate / table.se
    # p two-sided from t with the residual cell df, cells - slope - draw levels - 1 (G - k for few groups,
    # Angrist and Pischke 2009, Section 8.2); no p for exact zeros
    ok = table.se.gt(0) & table.estimate.abs().gt(1e-12) & table.df.notna()
    table["p"] = np.where(ok, 2 * sps.t.sf(table.t.abs().where(ok, 0), table.df.where(ok, 1)), np.nan)
    table["stars"] = [stars(v) for v in table.p]

    learners = [m for m in models if m not in ("popularity", "unigram")]
    f0 = growth[learners[0]]
    assert all(growth[m].users == f0.users and growth[m].cells == f0.cells for m in learners)
    j = f0.idx("slope")
    U = np.column_stack([growth[m].IF_user[:, j] for m in learners]) * LN2
    Cc = np.column_stack([growth[m].IF_cell[:, j] for m in learners]) * LN2
    H = np.array([[float(het(growth[p].E, growth[p].w[:, [j]], growth[q].E, growth[q].w[:, [j]])[0, 0]) for q in learners]
                  for p in learners]) * LN2 ** 2
    cov = psd(f0.c_user * U.T @ U + f0.c_cell * Cc.T @ Cc - f0.c_het * H)
    b = np.array([growth[m].coef("slope") * LN2 for m in learners])
    R = np.eye(len(learners))[:-1] - np.eye(len(learners))[1:]
    W = float((R @ b) @ np.linalg.inv(R @ cov @ R.T) @ (R @ b)); df = len(learners) - 1
    h3 = pd.DataFrame([{"platform": key, "test": "equal growth per doubling of the volume across the learning models (Wald, clustered by user and by cell)",
                        "statistic": W, "df": df, "p": float(sps.chi2.sf(W, df)), "models": ", ".join(learners),
                        "growth": ", ".join(f"{v:.5f}" for v in b)}])
    return table, h3


def show(table, models):
    t = table.copy()
    t["cell"] = [f"{e:+.5f} ({s:.5f})" if pd.notna(s) else f"{e:.3f}" for e, s in zip(t.estimate, t.se)]
    order = list(dict.fromkeys(t.term))
    print(t.pivot(index="term", columns="model", values="cell").reindex(order)[models].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for key, build, models, fractions in (("amazon", rt.amazon_panel, rt.AMAZON_MODELS, aset.FRACTIONS),
                                          ("llm", rt.llm_panel, rt.LLM_MODELS, lset.FRACTIONS)):
        panel, info = build(models)
        table, h3 = run(key, panel, info, models, fractions)
        print(f"\n==== {key} ({info['y']}) ====")
        show(table, models)
        print(h3.to_string(index=False))
        if args.write:
            table.to_csv(ROOT / f"tables/{key}_linear_regression.csv", index=False)
            h3.to_csv(ROOT / f"tables/{key}_linear_regression_H3.csv", index=False)


if __name__ == "__main__":
    main()
