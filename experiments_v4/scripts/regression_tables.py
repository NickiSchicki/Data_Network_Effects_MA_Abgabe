"""The results of the experiments as one regression per model.

    y_ic = alpha_i + g(V_c) + breadth terms + design and contrast terms + draw effects + e_ic

y is the AUC of cohort user i in cell c (Amazon) or minus the NLL in nats per
byte of cohort author i in cell c (text); alpha_i is a fixed effect per user.

g(V)      the growth curve: a linear spline in ln V with a knot at every
          network size of the E1 grid. Its coefficients theta_k are the
          gains between neighbouring sizes (the increment profile of H1b);
          their sum is the growth gain G of H1a.                      [E1]
breadth   b = ln(users) - ln(users the growth path has at the same volume),
          zero on the growth path by construction. Its slope at b = 0 is
          the breadth effect of H2, one per E2 volume (a polynomial of the
          degree the compositions allow, so the E2 contrasts are exact). [E2]
D_E2a, D_E2b, D_E2c, D_E4   a level per design (the pools differ)
window dummies, newest window = reference                             [E4]
cut dummies   one per deletion: the level of the cut network beyond what
          its smaller volume predicts                                 [E4b]
foreign   beta_F1 * x + beta_F2 * x^2 with x = ln(1 + V_F / V_own), one pair
          per foreign domain and base; beta_F1 is the marginal value of
          foreign data at the base, and beta_F1 / g'(base) the marginal
          exchange rate of H6b                                        [E7]
entry dummies  one per foreign multiple at the market-entry base      [E7b]
draw effects (seeds), and at every base size of E7 and E7b one contrast of
          the base cells of the E7 draws against those of the other draws,
          carried by the foreign cells too, so that the foreign terms are
          measured against the base cells of their own draws, as in Section
          5.8, while g at the base stays the mean over all draws.

Every arm sits at one x: E1 cells at their knot, E4b cuts and foreign arms at
the mean over their draws, so that every arm's parameters fit its mean exactly.

Every term is identified by exactly one experiment, and every treatment arm
has as many parameters as the design gives it points, so the equation
reproduces the cell means of every arm and the contrasts of Chapter 5
exactly; it adds the common scale, the standard errors of one estimator,
the decomposition of the deletion effects, and the exchange rates as
ratios of coefficients.

The panel is balanced (every cohort user is in every cell), so the user
effects do not move the coefficients; the standard errors are clustered by
user, the unit of inference of the thesis (assumption A5). The volume of an
E1 cell is not stored; it is recomputed with the growth path of the run
(cells.growth_path, seed = draw) and reproduces the stored volumes of E4b
and of the E7 references exactly.

    ~/venvs/dne_v3/bin/python scripts/regression_tables.py            # print
    ~/venvs/dne_v3/bin/python scripts/regression_tables.py --write    # + tables/*_regression*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import metrics                                                                        # noqa: E402
from amazon import cells as acells, prepare as aprep, run as arun, settings as aset  # noqa: E402
from llm import cells as lcells, prepare as lprep, settings as lset                  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
AMAZON_MODELS = ["popularity", "itemknn_svd", "linden", "svd", "xgboost_strict", "twotower_v2", "bert4rec"]
LLM_MODELS = ["unigram", "ngram", "transformer_13m"]
LN2 = np.log(2.0)


# =============================================================== regression
class Fit:
    """OLS with user fixed effects on a balanced panel, in matrix form.

    Y: users x cells. X: cells x k (no constant: the user effects absorb it).
    With every user in every cell, demeaning by user subtracts the same
    cell-mean vector from every X row, so the estimate equals the OLS of the
    cell means on X; the user dimension only enters the clustered variance.
    """

    def __init__(self, Y: np.ndarray, X: pd.DataFrame):
        X = X.loc[:, X.std(axis=0) > 1e-12]
        self.names = list(X.columns)
        Xv = X.to_numpy(dtype=float)
        Xd = Xv - Xv.mean(axis=0)
        Yd = Y - Y.mean(axis=1, keepdims=True)
        n_users, n_cells = Y.shape
        A = n_users * (Xd.T @ Xd)
        self.A_inv = np.linalg.pinv(A)
        self.beta = self.A_inv @ (Xd.T @ Yd.sum(axis=0))
        E = Yd - (Xd @ self.beta)[None, :]
        self.scores = E @ Xd                                   # users x k
        G, k, N = n_users, len(self.names), n_users * n_cells
        self.factor = (G / (G - 1)) * ((N - 1) / (N - k))
        self.cov = self.A_inv @ (self.scores.T @ self.scores) @ self.A_inv * self.factor
        self.se = np.sqrt(np.clip(np.diag(self.cov), 0, None))
        ybar = Y.mean(axis=0); yhat = Xv @ self.beta
        self.r2_cells = 1 - np.sum((ybar - ybar.mean() - (yhat - yhat.mean())) ** 2) / np.sum((ybar - ybar.mean()) ** 2)
        self.n_users, self.n_cells = n_users, n_cells

    def idx(self, name):
        return self.names.index(name)

    def coef(self, name):
        return self.beta[self.idx(name)] if name in self.names else np.nan

    def se_of(self, name):
        return self.se[self.idx(name)] if name in self.names else np.nan

    def derived(self, fun):
        """Value and delta-method SE of a scalar function of the coefficients."""
        value = fun(self.beta)
        grad = np.zeros(len(self.beta))
        for j in range(len(self.beta)):
            h = 1e-6 * max(1.0, abs(self.beta[j]))
            up = self.beta.copy(); up[j] += h
            dn = self.beta.copy(); dn[j] -= h
            grad[j] = (fun(up) - fun(dn)) / (2 * h)
        return float(value), float(np.sqrt(max(grad @ self.cov @ grad, 0.0)))


def paired(Y, idx_a, idx_b):
    """Mean over users of (mean over cells a - mean over cells b), SE clustered by user."""
    d = Y[:, idx_a].mean(axis=1) - Y[:, idx_b].mean(axis=1)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


class Spline:
    """Linear spline in ln V with knots at the E1 grid; g(knot_0) = 0."""

    def __init__(self, knots_lnV, knots_lnu, sizes):
        self.k = np.asarray(knots_lnV, dtype=float)
        self.lnu = np.asarray(knots_lnu, dtype=float)
        self.segment_names = [f"g: {sizes[i]:,} -> {sizes[i + 1]:,}" for i in range(len(sizes) - 1)]

    def basis(self, x):
        x = np.asarray(x, dtype=float)[:, None]
        lo, hi = self.k[:-1][None, :], self.k[1:][None, :]
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0)

    def lnu_natural(self, x):
        return np.interp(np.asarray(x, dtype=float), self.k, self.lnu)


# =============================================================== panels
def cell_id(frame, parts):
    out = frame[parts[0]].astype(str)
    for p in parts[1:]:
        col = frame[p]
        col = col.fillna(-1) if col.dtype.kind in "fi" else col.fillna("")
        out = out + "|" + col.astype(str)
    return out


def amazon_volumes(domain: str, draws, sizes):
    train = pd.read_parquet(ROOT / f"data/prepared/{domain}/train.parquet")
    cohort = pd.read_parquet(ROOT / f"data/prepared/{domain}/cohort.parquet")
    validation = pd.read_parquet(ROOT / f"data/prepared/{domain}/validation.parquet")
    network = aprep.network_users(train, cohort, validation)
    depth = train.user_id.value_counts()
    vol = {}
    for draw in draws:
        path = acells.growth_path(network, draw)
        cum = np.cumsum(depth.reindex(path).fillna(0).to_numpy())
        for n in sizes:
            vol[(n, draw)] = int(cum[n - 1])
    net_train = train[train.user_id.isin(set(network))]
    cuts = {}
    for date in aset.E4B_DELETE_BEFORE:
        kept = net_train[net_train.timestamp >= pd.Timestamp(date).value // 10**6]
        cuts[f"since-{date[:4]}"] = (kept.user_id.nunique(), len(kept))
    return vol, cuts, network


def amazon_panel(models):
    train = pd.read_parquet(ROOT / "data/prepared/Video_Games/train.parquet")
    cohort = pd.read_parquet(ROOT / "data/prepared/Video_Games/cohort.parquet")
    validation = pd.read_parquet(ROOT / "data/prepared/Video_Games/validation.parquet")
    network = aprep.network_users(train, cohort, validation)
    sizes = [acells.network_size(f, network) for f in aset.FRACTIONS]
    draws = list(range(101, 111))
    vol, cuts, _ = amazon_volumes("Video_Games", draws, sizes)

    def load(exp):
        d = arun.load_results(exp, "Video_Games")
        return d[d.platform.isin(models)].copy()

    e1, e2, e2c, e4, e4b, e7, e7b = (load(x) for x in ["E1", "E2", "E2c", "E4", "E4b", "E7", "E7b"])
    e1["design"] = "E1"; e1["u"] = e1.n_users.astype(int); e1["V"] = [vol[(n, d)] for n, d in zip(e1.u, e1.draw.astype(int))]
    for f in (e2, e2c):
        f["u"] = f.composition.str.split("x").str[0].astype(int); f["V"] = f.volume.astype(int)
    e2["design"] = np.where(e2.volume.astype(int) == 13300, "E2a", "E2b"); e2c["design"] = "E2c"
    e4["design"] = "E4"; e4["u"] = aset.E4_USERS; e4["V"] = e4.volume.astype(int)
    e4b["design"] = "E4b"; e4b["cut"] = e4b.window; e4b["V"] = e4b.volume.astype(int); e4b["u"] = [cuts[c][0] for c in e4b.cut]
    refs = e7[e7.reference_for.notna()].copy()
    refs["design"] = "E7ref"; refs["u"] = refs.n_users.astype(int); refs["V"] = refs.volume.astype(int)
    refs["foreign_key"] = refs.reference_for.str.split("_").str[0] + "@" + refs.base.astype(int).map({15863: "20%", 47588: "60%"})
    e7 = e7[e7.reference_for.isna()].copy()
    for f, name in ((e7, "E7"), (e7b, "E7b")):
        f["design"] = name; f["u"] = f.n_users.astype(int)
        f["V_own"] = [vol[(n, d)] for n, d in zip(f.u, f.draw.astype(int))]
        f["V_F"] = f.volume.astype(int) - f["V_own"]; f["V"] = f["V_own"]
        f["share"] = f.foreign_share.fillna(f.multiple).astype(float)
        f["foreign_key"] = f.foreign.str.split("_").str[0] + "@" + f.u.map({1586: "2%", 15863: "20%", 47588: "60%"})
    panel = pd.concat([e1, e2, e2c, e4, e4b, e7, e7b, refs], ignore_index=True)
    for col in ["V_F", "share", "cut", "foreign_key"]:
        if col not in panel: panel[col] = np.nan
    panel["V_F"] = panel.V_F.fillna(0)
    panel["cell"] = cell_id(panel, ["design", "window", "composition", "u", "V", "V_F", "foreign", "draw"])
    panel["auc"] = metrics.auc(panel["rank"], panel.n_candidates)
    panel["hit10"] = metrics.hit_at_k(panel["rank"], 10); panel["hit50"] = metrics.hit_at_k(panel["rank"], 50)
    panel["ndcg10"] = metrics.ndcg_at_10(panel["rank"]); panel["mrr"] = metrics.mrr(panel["rank"])
    info = {"sizes": sizes, "draws": draws, "vol": vol, "cuts": cuts, "groups": ["low_history", "middle", "warm"], "y": "auc",
            "e2_labels": {"E2a": "small volume (13,300 interactions)", "E2b": "large volume (66,500 interactions)"},
            "e2c": ("newcomers - regulars at the same shape (2,660 x 5)", [("E2a", 2660)])}
    return panel, info


def llm_volumes(site: str, draws, sizes):
    authors = pd.read_parquet(ROOT / f"data/prepared/llm/{site}/authors.parquet")
    network = lprep.network_authors(authors)
    capped = authors.set_index("author_id").history_bytes_capped
    vol = {}
    for draw in draws:
        path = lcells.growth_path(network, draw)
        cum = np.cumsum(capped.reindex(path).fillna(0).to_numpy())
        for n in sizes:
            vol[(n, draw)] = int(cum[n - 1])
    return vol, authors, network


def llm_panel(models):
    site = "scifi.stackexchange.com"
    base = ROOT / "results/llm"

    def load(exp):
        files = sorted((base / exp / site).rglob("*.csv.gz"))
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        return d[d.model.isin(models)].copy()

    authors = pd.read_parquet(ROOT / f"data/prepared/llm/{site}/authors.parquet")
    network = lprep.network_authors(authors)
    sizes = [lcells.network_size(f, network) for f in lset.FRACTIONS]
    draws = list(range(101, 106))
    vol, _, _ = llm_volumes(site, draws, sizes)
    e1 = pd.concat([load("E1"), load("E3")], ignore_index=True)
    e1 = e1[e1.n_authors.notna()].copy()
    e1["design"] = "E1"; e1["u"] = e1.n_authors.astype(int); e1["V"] = [vol[(n, d)] for n, d in zip(e1.u, e1.draw.astype(int))]
    e2 = load("E2"); e2["u"] = e2.composition.str.split("x").str[0].astype(int); e2["V"] = e2.volume.astype(int)
    e2["design"] = np.where(e2.volume.astype(int) == 6_000_000, "E2a", "E2b")
    e2c = load("E2c"); e2c["design"] = "E2c"; e2c["V"] = e2c.volume.astype(int)
    pool = lcells.light_authors(authors, lset.E2C_LIGHT_MAX_BYTES); hb = authors.set_index("author_id").history_bytes
    light_n = {}
    for draw in draws:
        order = np.random.RandomState(draw).permutation(np.sort(pool))
        light_n[draw] = int(np.searchsorted(np.cumsum(hb.reindex(order).to_numpy()), 6_000_000)) + 1
    e2c["u"] = [light_n[d] for d in e2c.draw.astype(int)]
    e4 = load("E4"); e4["design"] = "E4"; e4["V"] = lset.E4_VOLUME; e4["u"] = np.nan   # breadth not controlled on text; absorbed by the window dummies
    e4b = load("E4b"); e4b["design"] = "E4b"; e4b["cut"] = e4b.window
    docs = pd.read_parquet(ROOT / f"data/prepared/llm/{site}/documents.parquet")
    kept = {}
    for date in lset.E4B_DELETE_BEFORE:
        texts = lcells.texts_since(docs, network, date)
        kept[f"since-{date[:4]}"] = (len(texts), len(lcells.deletion_cell(texts, 101)))
    e4b["u"] = [kept[c][0] for c in e4b.cut]; e4b["V"] = [kept[c][1] for c in e4b.cut]
    e7 = load("E7"); e7 = e7[e7.foreign.notna()].copy(); e7["design"] = "E7"
    e7b = load("E7b"); e7b["design"] = "E7b"
    for f in (e7, e7b):
        f["u"] = f.n_authors.astype(int); f["V_own"] = [vol[(n, d)] for n, d in zip(f.u, f.draw.astype(int))]
        f["V_F"] = f.foreign.astype(int); f["V"] = f["V_own"]
        f["foreign_key"] = "cooking@" + f.u.map({405: "1%", 2025: "5%", 16196: "40%"})
    e7["share"] = np.where(e7.V_F > 30_000_000, 1.0, 0.5); e7b["share"] = e7b.multiple.astype(float)
    panel = pd.concat([e1, e2, e2c, e4, e4b, e7, e7b], ignore_index=True)
    for col in ["V_F", "share", "foreign_key", "cut"]:
        if col not in panel: panel[col] = np.nan
    panel["V_F"] = panel.V_F.fillna(0)
    panel = panel.rename(columns={"author_id": "user_id", "model": "platform", "group": "stratum"})
    panel["cell"] = cell_id(panel, ["design", "window", "composition", "u", "V", "V_F", "draw"])
    panel["negnll"] = -panel.nll
    info = {"sizes": sizes, "draws": draws, "vol": vol, "cuts": kept, "light_n": light_n, "groups": ["low_history", "warm"], "y": "negnll",
            "e2_labels": {"E2a": "small volume (6 million bytes)", "E2b": "large volume (11 million bytes)"},
            "e2c": ("light authors - composition", [("E2a", 240), ("E2a", 60)])}
    return panel, info


# =============================================================== one model
def prepare_cells(panel_m, y, users=None):
    pm = panel_m if users is None else panel_m[panel_m.user_id.isin(users)]
    Y = pm.pivot_table(index="user_id", columns="cell", values=y)
    assert not np.isnan(Y.to_numpy()).any(), "unbalanced panel"
    cols = ["design", "draw", "u", "V", "V_F", "window", "cut", "foreign_key", "share"]
    cells = pm.drop_duplicates("cell").set_index("cell").loc[Y.columns, [c for c in cols if c in pm.columns]].copy()
    return Y, cells


def build_X(cells, sizes, vol, draws):
    knots = np.array([np.log(np.mean([vol[(n, d)] for d in draws if (n, d) in vol])) for n in sizes])
    sp = Spline(knots, np.log(np.array(sizes, dtype=float)), sizes)
    size_knot = dict(zip(sizes, knots))
    on_grid = cells.design.isin(["E1", "E7", "E7b"]) & cells.u.isin(sizes)
    x = np.where(on_grid, cells.u.map(size_knot).astype(float), np.log(cells.V.astype(float)))
    if "cut" in cells:                                      # one x per cut arm (its mean over the draws), as the E1 cells sit at
        m = (cells.design == "E4b").to_numpy()              # their knot: the arm's dummy then fits its mean exactly and the
        xs = pd.Series(x, index=cells.index)                # per-draw volumes do not pull on the growth curve
        xs[m] = xs[m].groupby(cells.loc[m, "cut"]).transform("mean")
        x = xs.to_numpy()
    cells["x"] = x
    X = pd.DataFrame(sp.basis(x), index=cells.index, columns=sp.segment_names)
    lnu = np.log(cells.u.astype(float))
    breadth = np.where(on_grid | lnu.isna(), 0.0, lnu - sp.lnu_natural(x))
    cells["breadth"] = breadth
    for d in ["E2a", "E2b"]:
        m = (cells.design == d).to_numpy()
        if m.any():
            X[f"D_{d}"] = m.astype(float)                       # the level of the broadest arm beyond the growth path
            b0 = float(breadth[m].max())                        # polynomial centred at the broadest composition
            degree = min(int(cells.loc[m, "u"].nunique()) - 1, 3)
            for p in range(1, degree + 1):
                X[f"breadth_{d}" + ("" if p == 1 else f"_p{p}")] = np.where(m, (breadth - b0) ** p, 0.0)
    for d in ["E2c", "E4"]:
        X[f"D_{d}"] = (cells.design == d).astype(float)
    if "window" in cells:
        wins = sorted(cells.loc[cells.design == "E4", "window"].dropna().unique())
        for w in wins[:-1]:
            X[f"window_{w}"] = ((cells.design == "E4") & (cells.window == w)).astype(float)
    if "cut" in cells:
        for c in sorted(cells.loc[cells.design == "E4b", "cut"].dropna().unique()):
            X[f"cut_{c}"] = ((cells.design == "E4b") & (cells.cut == c)).astype(float)
    xF = np.log1p(cells.V_F.fillna(0).astype(float) / cells.V.astype(float))
    if "foreign_key" in cells:                              # one x_F per foreign arm (domain, base, share), for the same reason
        m = (cells.design == "E7").to_numpy()
        xs = pd.Series(xF.to_numpy(), index=cells.index)
        xs[m] = xs[m].groupby([cells.loc[m, "foreign_key"], cells.loc[m, "share"]]).transform("mean")
        xF = xs.to_numpy()
    cells["xF"] = xF
    if "foreign_key" in cells:
        for key in sorted(cells.loc[cells.design == "E7", "foreign_key"].dropna().unique()):
            m = ((cells.foreign_key == key) & (cells.design == "E7")).to_numpy()
            X[f"foreign_{key}"] = np.where(m, xF, 0.0)
            if cells.loc[m, "share"].nunique() > 1:
                X[f"foreign_{key}_sq"] = np.where(m, xF ** 2, 0.0)
        for key in sorted(cells.loc[cells.design == "E7b", "foreign_key"].dropna().unique()):
            for mult in sorted(cells.loc[(cells.foreign_key == key) & (cells.design == "E7b"), "share"].unique()):
                X[f"entry_{key}_x{mult:g}"] = ((cells.foreign_key == key) & (cells.design == "E7b") & (cells.share == mult)).astype(float)
    for dr in sorted(cells.draw.unique())[1:]:
        X[f"draw_{dr}"] = (cells.draw == dr).astype(float)
    # the base cells of the E7 draws against the base cells of the other draws, one contrast per base size of
    # E7 and E7b, carried by the foreign cells too: the foreign terms are then measured against the base
    # cells of their own draws, as Section 5.8 measures them, while g at the base stays the mean over all
    # draws (the contrast sums to zero over the base cells). Without it the foreign terms were measured
    # against the curve, and the base cells of the E7 draws alone sit a little above or below it: for
    # popularity, whose ranking the foreign data cannot change, that offset of 0.003 AUC became a
    # "marginal value" of 0.018. On text every draw is an E7 draw and no contrast is needed.
    bases = sorted(set(cells.loc[cells.design.isin(["E7", "E7b"]), "u"].dropna().astype(int)))
    for base in bases:
        at_base = (cells.design == "E1") & (cells.u == base)
        pool = cells.design.isin(["E7", "E7b"]) & (cells.u == base)
        e7_draws = set(cells.loc[pool, "draw"])
        in_e7 = (at_base & cells.draw.isin(e7_draws)).to_numpy()
        other = (at_base & ~cells.draw.isin(e7_draws)).to_numpy()
        if other.sum() == 0:
            continue
        X[f"base{base}_E7draws"] = np.where(in_e7 | pool.to_numpy(), 1.0, np.where(other, -in_e7.sum() / other.sum(), 0.0))
    return X, sp


def fit_model(panel_m, y, info, users=None):
    Y, cells = prepare_cells(panel_m, y, users)
    cells = cells[cells.design != "E7ref"]                     # the references are a check, not an input to g
    Y = Y[cells.index]
    X, sp = build_X(cells, info["sizes"], info["vol"], info["draws"])
    fit = Fit(Y.to_numpy(), X)
    fit.spline, fit.cells, fit.Y = sp, cells, Y
    return fit


def g_at(fit, x):
    """g(x) as a function of the coefficient vector."""
    b = fit.spline.basis(np.array([x]))[0]
    pos = [(i, fit.idx(n)) for i, n in enumerate(fit.spline.segment_names) if n in fit.names]
    return lambda beta: sum(beta[j] * b[i] for i, j in pos)


def breadth_poly(fit, design):
    """The breadth polynomial of a design as a function of (beta, b), centred at the broadest arm."""
    terms = [(fit.idx(n), 1 if n == f"breadth_{design}" else int(n.split("_p")[1]))
             for n in fit.names if n == f"breadth_{design}" or n.startswith(f"breadth_{design}_p")]
    b0 = float(fit.cells.loc[fit.cells.design == design, "breadth"].max())
    return lambda beta, b: sum(beta[j] * (b - b0) ** p for j, p in terms)


def rows_for(fit, label, info):
    k = fit.spline.k
    rows = []

    def add(block, term, est, se, source, note=""):
        rows.append({"model": label, "block": block, "term": term, "estimate": est, "se": se,
                     "t": (est / se) if (se and se > 0) else np.nan, "source": source, "note": note})

    for n in fit.names:
        if n.startswith(("draw_", "base")):
            continue
        src = ("E1" if n.startswith("g:") else "E2" if n.startswith(("breadth", "D_E2a", "D_E2b")) else "E2c" if n == "D_E2c"
               else "E4" if n.startswith(("D_E4", "window")) else "E4b" if n.startswith("cut") else "E7" if n.startswith("foreign") else "E7b")
        add("coefficient", n, fit.coef(n), fit.se_of(n), src)
    # H1a, H1b
    G, Gse = fit.derived(lambda b: g_at(fit, k[-1])(b) - g_at(fit, k[0])(b))
    add("H1a", "growth gain G (largest - smallest network)", G, Gse, "E1")
    span = np.log2(np.exp(k[-1] - k[0]))
    add("H1a", "mean gain per doubling of the volume", G / span, Gse / span, "E1")
    i20, i60, i100 = 6, 8, 10
    s1, s1se = fit.derived(lambda b: g_at(fit, k[i60])(b) - g_at(fit, k[i20])(b))
    s2, s2se = fit.derived(lambda b: g_at(fit, k[i100])(b) - g_at(fit, k[i60])(b))
    add("H1b", "first step (20 -> 60 % of the network)", s1, s1se, "E1"); add("H1b", "second step (60 -> 100 %)", s2, s2se, "E1")
    r, rse = fit.derived(lambda b: (g_at(fit, k[i100])(b) - g_at(fit, k[i60])(b)) / (g_at(fit, k[i60])(b) - g_at(fit, k[i20])(b)))
    add("H1b", "second step as share of the first", r, rse, "E1")
    # H2: breadth per design
    chords = {}
    for d, lab in info["e2_labels"].items():
        if f"breadth_{d}" not in fit.names:
            continue
        sub = fit.cells[fit.cells.design == d]
        bmax, bmin = float(sub.breadth.max()), float(sub.breadth.min())
        poly = breadth_poly(fit, d)
        chords[d] = lambda b, poly=poly, bmax=bmax, bmin=bmin: (poly(b, bmax) - poly(b, bmin)) / (bmax - bmin)
        v, s = fit.derived(lambda b, poly=poly, bmax=bmax, bmin=bmin: poly(b, bmax) - poly(b, bmin))
        add("H2", f"{d}: broadest - narrowest composition", v, s, "E2")
        v, s = fit.derived(lambda b, ch=chords[d]: ch(b) * LN2)
        add("H2", f"breadth per doubling of users at the {lab}", v, s, "E2", "chord between the broadest and the narrowest composition")
    if {"E2a", "E2b"} <= set(chords):
        v, s = fit.derived(lambda b: (chords["E2b"](b) - chords["E2a"](b)) * LN2)
        add("H2", "breadth per doubling, large - small volume (interaction with the volume)", v, s, "E2")
    Y = fit.Y.to_numpy(); cells = fit.cells.reset_index()
    col = lambda mask: list(np.where(mask.to_numpy())[0])
    # E2c (paired, as in Chapter 5)
    if (cells.design == "E2c").any():
        title, refs = info["e2c"]
        for d, uu in refs:
            v, s = paired(Y, col(cells.design == "E2c"), col((cells.design == d) & (cells.u == uu)))
            name = title if len(refs) == 1 else f"{title} with {uu:,} authors"
            add("E2c", f"{name} (paired)", v, s, "E2c")
    # H4
    wins = [n for n in fit.names if n.startswith("window_")]
    for w in wins:
        add("H4", f"{w[7:]} - newest window", fit.coef(w), fit.se_of(w), "E4")
    if wins:
        add("H4", "newest - oldest window", -fit.coef(wins[0]), fit.se_of(wins[0]), "E4")
    # E4b: the cut dummies are the level of the cut network beyond its volume
    draws_all = sorted(fit.cells.loc[fit.cells.design == "E1", "draw"].unique())
    for c in [n for n in fit.names if n.startswith("cut_")]:
        cut_cells = fit.cells[(fit.cells.design == "E4b") & (fit.cells.cut == c[4:])]
        cut = cut_cells.iloc[0]
        # Table 5.9 takes the full network over all its draws and the cut over its own: the draw effects of
        # the two sets differ, and the difference is part of that number
        d_all = [fit.idx(f"draw_{d}") for d in draws_all if f"draw_{d}" in fit.names]
        d_cut = [fit.idx(f"draw_{d}") for d in sorted(cut_cells.draw.unique()) if f"draw_{d}" in fit.names]
        draw_part = lambda b, d_all=d_all, d_cut=d_cut, n_all=len(draws_all), n_cut=cut_cells.draw.nunique(): (
            sum(b[j] for j in d_all) / n_all - sum(b[j] for j in d_cut) / n_cut)
        v, s = fit.derived(lambda b, c=c, cut=cut, draw_part=draw_part: g_at(fit, k[-1])(b) - g_at(fit, cut.x)(b) - b[fit.idx(c)] + draw_part(b))
        add("E4b", f"{c[4:]}: full - cut network (as the E4b table)", v, s, "E4b", "volume part - level beyond volume + draw effects (all draws against the cut's draws)")
        v, s = fit.derived(lambda b, cut=cut: g_at(fit, k[-1])(b) - g_at(fit, cut.x)(b))
        add("E4b", f"{c[4:]}: of which the smaller volume (from g)", v, s, "E4b")
        v, s = paired(Y, col((cells.design == "E1") & (cells.u == info["sizes"][-1])), col(cells.cell.isin(cut_cells.index)))
        add("E4b", f"{c[4:]}: full network (all draws) - cut network, paired over users (E4b table)", v, s, "E4b")
        add("E4b", f"{c[4:]}: level of the cut network beyond its volume", fit.coef(c), fit.se_of(c), "E4b",
            f"{int(cut.u):,} users, {int(cut.V):,} interactions kept; breadth {cut.breadth:+.2f} log units above the growth path")
        if "E2b" in chords:
            v, s = fit.derived(lambda b, c=c, cut=cut: b[fit.idx(c)] - chords["E2b"](b) * cut.breadth)
            add("E4b", f"{c[4:]}: beyond volume and breadth (breadth valued at the large-volume chord)", v, s, "E4b")
    # H6a / H6b
    for n in [m for m in fit.names if m.startswith("foreign_") and not m.endswith("_sq")]:
        key = n[8:]
        add("H6a", f"{key}: marginal value of foreign data, per log unit of added volume", fit.coef(n), fit.se_of(n), "E7")
        sub = fit.cells[(fit.cells.foreign_key == key) & (fit.cells.design == "E7")]
        base_x = float(sub.x.iloc[0]); seg = int(np.clip(np.searchsorted(k, base_x, side="right") - 1, 0, len(k) - 2))
        slope_name = fit.spline.segment_names[seg]
        v, s = fit.derived(lambda b, n=n, seg=seg, slope_name=slope_name: b[fit.idx(n)] / (b[fit.idx(slope_name)] / (k[seg + 1] - k[seg])))
        add("H6b", f"{key}: marginal exchange rate foreign / own (beta_F1 / g'(base))", v, s, "E7")
        gain = lambda b, x, n=n: b[fit.idx(n)] * x + (b[fit.idx(n + "_sq")] * x ** 2 if n + "_sq" in fit.names else 0.0)
        for share in sorted(sub.share.unique()):
            xF = float(sub.loc[sub.share == share, "xF"].mean())
            v, s = fit.derived(lambda b, xF=xF: gain(b, xF)); add("H6a", f"{key}, foreign share {share:g}: gain from the foreign data", v, s, "E7")
            sc = sub[sub.share == share]
            v, s = paired(Y, col(cells.cell.isin(sc.index)), col((cells.design == "E1") & (cells.u == sc.u.iloc[0]) & cells.draw.isin(sc.draw.unique())))
            add("H6a", f"{key}, foreign share {share:g}: gain from the foreign data, paired on the same seeds (H6 table)", v, s, "E7")
            own, own_se = fit.derived(lambda b, xF=xF: g_at(fit, base_x + xF)(b) - g_at(fit, base_x)(b))
            add("H6b", f"{key}, foreign share {share:g}: own-data gain of the same volume (from g)", own, own_se, "E7")
            v, s = fit.derived(lambda b, xF=xF: gain(b, xF) / (g_at(fit, base_x + xF)(b) - g_at(fit, base_x)(b)))
            add("H6b", f"{key}, foreign share {share:g}: exchange rate foreign / own", v, s, "E7")
    for n in [m for m in fit.names if m.startswith("entry_")]:
        key, mult = n[6:].rsplit("_x", 1)
        add("E7b", f"{key}, {mult} x own volume: gain from the foreign data", fit.coef(n), fit.se_of(n), "E7b")
    return rows


def reference_check(panel_m, fit, label, info):
    """E7 own-data reference cells against the fitted growth curve at their volume."""
    rows = []
    refs = panel_m[panel_m.design == "E7ref"]
    if refs.empty:
        return rows
    Y, cells = prepare_cells(panel_m, info["y"])
    means = Y.mean(axis=0)
    smallest = float(np.mean([means[c] for c in cells.index[(cells.design == "E1") & (cells.u == info["sizes"][0])]]))
    for key, sub in refs.drop_duplicates("cell").groupby("foreign_key"):
        obs = float(np.mean([means[c] for c in sub.cell]))
        curve = smallest + float(np.mean([g_at(fit, np.log(v))(fit.beta) for v in sub.V]))
        rows.append({"model": label, "check": "E7 reference cells vs the E1 curve", "term": key, "estimate": obs - curve, "se": np.nan,
                     "note": f"reference mean {obs:.4f}, curve {curve:.4f}, {len(sub)} cells"})
    return rows


def wald_equal_gains(fits, models):
    C, S, Gs = [], [], []
    for m in models:
        f = fits[m]; k = f.spline.k
        fun = lambda b, f=f, k=k: g_at(f, k[-1])(b) - g_at(f, k[0])(b)
        grad = np.zeros(len(f.beta))
        for j in range(len(f.beta)):
            h = 1e-6 * max(1.0, abs(f.beta[j])); up = f.beta.copy(); up[j] += h; dn = f.beta.copy(); dn[j] -= h
            grad[j] = (fun(up) - fun(dn)) / (2 * h)
        C.append(grad @ f.A_inv); S.append(f.scores); Gs.append(fun(f.beta))
    Sall = np.hstack(S); Cmat = np.zeros((len(models), Sall.shape[1])); pos = 0
    for i, c in enumerate(C):
        Cmat[i, pos:pos + len(c)] = c; pos += len(c)
    covG = Cmat @ (Sall.T @ Sall) @ Cmat.T * fits[models[0]].factor
    Gs = np.array(Gs); R = np.eye(len(models))[:-1] - np.eye(len(models))[1:]
    W = float((R @ Gs) @ np.linalg.inv(R @ covG @ R.T) @ (R @ Gs)); df = len(models) - 1
    return {"test": "equal growth gains across the learning models (Wald, clustered by user)", "statistic": W, "df": df,
            "p": float(1 - sps.chi2.cdf(W, df)), "models": ", ".join(models), "gains": ", ".join(f"{g:.4f}" for g in Gs)}


def run_platform(key, panel, info, models, write):
    y = info["y"]
    rows, checks, fits = [], [], {}
    for m in models:
        pm = panel[panel.platform == m]
        fit = fit_model(pm, y, info); fits[m] = fit
        rows += rows_for(fit, m, info)
        rows.append({"model": m, "block": "fit", "term": "R2 of the cell means", "estimate": fit.r2_cells, "se": np.nan, "t": np.nan, "source": "", "note": f"{fit.n_cells} cells x {fit.n_users} users"})
        gains = {}
        for grp in info["groups"]:
            users = pm.loc[pm.stratum == grp, "user_id"].unique()
            fg = fit_model(pm, y, info, users=users)
            gains[grp] = fg.derived(lambda b, fg=fg: g_at(fg, fg.spline.k[-1])(b) - g_at(fg, fg.spline.k[0])(b))
            rows.append({"model": m, "block": "H5", "term": f"growth gain, {grp} users", "estimate": gains[grp][0], "se": gains[grp][1],
                         "t": gains[grp][0] / gains[grp][1], "source": "E1", "note": f"{len(users)} users"})
        lo, hi = info["groups"][0], info["groups"][-1]
        d = gains[lo][0] - gains[hi][0]; s = float(np.hypot(gains[lo][1], gains[hi][1]))
        rows.append({"model": m, "block": "H5", "term": f"gain {lo} - gain {hi}", "estimate": d, "se": s, "t": d / s, "source": "E1", "note": "disjoint groups"})
        checks += reference_check(pm, fit, m, info)
    table = pd.DataFrame(rows)
    learners = [m for m in models if m not in ("popularity", "unigram")]
    h3 = pd.DataFrame([dict(platform=key, **wald_equal_gains(fits, learners))])
    if write:
        table.to_csv(ROOT / f"tables/{key}_regression.csv", index=False)
        h3.to_csv(ROOT / f"tables/{key}_regression_H3.csv", index=False)
    return table, h3, fits, pd.DataFrame(checks)


def growth_only_panel(d, u_col, vol):
    d = d.copy(); d["design"] = "E1"; d["u"] = d[u_col].astype(int)
    d["V"] = [vol[(n, dr)] for n, dr in zip(d.u, d.draw.astype(int))]; d["V_F"] = 0
    for c in ["window", "cut", "foreign_key", "share"]:
        d[c] = np.nan
    d["cell"] = cell_id(d, ["design", "u", "V", "draw"])
    return d


def wide(table, blocks):
    t = table[table.block.isin(blocks)].copy()
    t["cell"] = t.apply(lambda r: f"{r.estimate:+.4f} ({r.se:.4f})" if pd.notna(r.se) else f"{r.estimate:.4f}", axis=1)
    return t.pivot(index=["block", "term"], columns="model", values="cell")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--skip-amazon", action="store_true")
    args = ap.parse_args()
    if not args.skip_amazon:
        panel, info = amazon_panel(AMAZON_MODELS)
        print("Amazon panel:", len(panel), "rows;", panel.cell.nunique(), "cells per model")
        table, h3, fits, checks = run_platform("amazon", panel, info, AMAZON_MODELS, args.write)
        print("\n==== Amazon, Video Games (AUC) ====")
        for blocks in (["coefficient", "fit"], ["H1a", "H1b", "H2", "E2c", "H4", "E4b"], ["H6a", "H6b", "E7b"], ["H5"]):
            print(wide(table, blocks).to_string()); print()
        print(h3.to_string())
        rob = []
        for domain in ["Toys_and_Games", "Movies_and_TV"]:
            d = arun.load_results("E6", domain); d = d[d.platform.isin(AMAZON_MODELS)].copy()
            sizes = sorted(d.n_users.astype(int).unique()); draws = sorted(d.draw.unique())
            vol, _, _ = amazon_volumes(domain, draws, sizes)
            d = growth_only_panel(d, "n_users", vol); d["auc"] = metrics.auc(d["rank"], d.n_candidates)
            inf = {"sizes": sizes, "draws": draws, "vol": vol}
            for m in AMAZON_MODELS:
                pm = d[d.platform == m]
                if pm.empty: continue
                f = fit_model(pm, "auc", inf)
                G, Gse = f.derived(lambda b, f=f: g_at(f, f.spline.k[-1])(b) - g_at(f, f.spline.k[0])(b))
                rob.append({"platform": "amazon", "check": domain, "model": m, "term": "growth gain G", "estimate": G, "se": Gse, "note": f"{len(sizes)} sizes x {len(draws)} draws"})
        s1 = arun.load_results("S1", "Video_Games_3core"); s1 = s1[s1.platform.isin(AMAZON_MODELS)].copy(); s1["auc"] = metrics.auc(s1["rank"], s1.n_candidates)
        for m in AMAZON_MODELS:
            pm = s1[s1.platform == m]
            if pm.empty: continue
            Y = pm.pivot_table(index="user_id", columns=["n_users", "draw"], values="auc")
            lv = Y.columns.get_level_values(0)
            v, s = paired(Y.to_numpy(), [i for i, n in enumerate(lv) if n == lv.max()], [i for i, n in enumerate(lv) if n == lv.min()])
            rob.append({"platform": "amazon", "check": "S1 3-core", "model": m, "term": "largest - smallest network (paired)", "estimate": v, "se": s, "note": f"{lv.min():,} vs {lv.max():,} users"})
        for metric in ["hit10", "hit50", "ndcg10", "mrr"]:
            for m in AMAZON_MODELS:
                f = fit_model(panel[panel.platform == m], metric, info)
                G, Gse = f.derived(lambda b, f=f: g_at(f, f.spline.k[-1])(b) - g_at(f, f.spline.k[0])(b))
                rob.append({"platform": "amazon", "check": f"metric {metric}", "model": m, "term": "growth gain G", "estimate": G, "se": Gse, "note": ""})
                for d, lab in info["e2_labels"].items():
                    rob.append({"platform": "amazon", "check": f"metric {metric}", "model": m, "term": f"breadth per doubling of users at the {lab}",
                                "estimate": f.coef(f"breadth_{d}") * LN2, "se": f.se_of(f"breadth_{d}") * LN2, "note": ""})
        rob = pd.concat([pd.DataFrame(rob), checks.assign(platform="amazon")], ignore_index=True)
        print("\n==== robustness and checks ====")
        print(rob.round(4).to_string())
        if args.write:
            rob.to_csv(ROOT / "tables/amazon_regression_robustness.csv", index=False)
    if not args.skip_llm:
        panel, info = llm_panel(LLM_MODELS)
        print("\nText panel:", len(panel), "rows; cells per model:", panel.groupby("platform").cell.nunique().to_dict(),
              "; E4b kept (authors, bytes):", info["cuts"], "; light authors per draw:", info["light_n"])
        table, h3, fits, checks = run_platform("llm", panel, info, LLM_MODELS, args.write)
        print("\n==== Text, scifi (-NLL, nats per byte, higher = better) ====")
        for blocks in (["coefficient", "fit"], ["H1a", "H1b", "H2", "E2c", "H4", "E4b"], ["H6a", "H6b", "E7b"], ["H5"]):
            print(wide(table, blocks).to_string()); print()
        print(h3.to_string())
        site = "cooking.stackexchange.com"
        files = sorted((ROOT / "results/llm/E6" / site).rglob("*.csv.gz"))
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True); d = d[d.model.isin(LLM_MODELS) & d.n_authors.notna()].copy()
        sizes = sorted(d.n_authors.astype(int).unique()); draws = sorted(d.draw.unique())
        vol, _, _ = llm_volumes(site, draws, sizes)
        d = growth_only_panel(d, "n_authors", vol).rename(columns={"author_id": "user_id", "model": "platform"}); d["negnll"] = -d.nll
        rob = []
        for m in LLM_MODELS:
            f = fit_model(d[d.platform == m], "negnll", {"sizes": sizes, "draws": draws, "vol": vol})
            G, Gse = f.derived(lambda b, f=f: g_at(f, f.spline.k[-1])(b) - g_at(f, f.spline.k[0])(b))
            rob.append({"platform": "llm", "check": "cooking", "model": m, "term": "growth gain G", "estimate": G, "se": Gse, "note": f"{len(sizes)} sizes x {len(draws)} draws"})
        rob = pd.DataFrame(rob)
        print("\n==== robustness ====")
        print(rob.round(5).to_string())
        if args.write:
            rob.to_csv(ROOT / "tables/llm_regression_robustness.csv", index=False)


if __name__ == "__main__":
    main()
