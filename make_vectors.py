"""make_vectors.py: builds stocks.csv and managers.csv (16 numbers each) for HW4.

reads only data/*.csv and external.parquet (sec edgar company profiles), runs offline.
usage: python make_vectors.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import re
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CUTOFF = "2026-03-02"   # only holdings public by this date
K = 16                  # embedding size
TAU = 4.0               # cosine temperature in the training loss
LAM_U, LAM_E, LAM_W = 1e-3, 1e-1, 2e-1
GAMMA = 1.0             # weight of the feature-only (cold start) loss
MU = 10.0               # holds vector lengths near 1, since the loss only sees angles
SEED = 0
ITERS = 6000            # adam steps; the step size decays to almost zero so runs settle at the same point
LR = 0.03
ALPHA = 0.7             # weight of the shared new-listing direction in a cold listing vector
IPO_W = 3.0             # extra weight on pairs involving 2025 listings, the only examples of ipo buying
BIAS_POOL = 10.0        # pulls established-stock biases toward their mean, so some popularity stays in the cosine

US_STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM "
                "NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())

# words in the supplied company names that carry sector or listing-type information
NAMEWORDS = {
    "therapeutics": "bio", "pharma": "bio", "pharmaceuticals": "bio", "biosciences": "bio", "biomedical": "bio",
    "medicines": "bio", "bio": "bio", "medical": "med", "health": "med", "imaging": "med", "dental": "med",
    "bancshares": "bank", "bancgroup": "bank", "bancorp": "bank", "bank": "bank", "bancompany": "bank",
    "financial": "bank", "avidbank": "bank", "mining": "mine", "metal": "mine", "metals": "mine", "silver": "mine",
    "gold": "mine", "earths": "mine", "resources": "mine", "energy": "energy", "power": "energy",
    "infrastructure": "infra", "aerospace": "aero", "defense": "aero", "space": "aero", "technologies": "tech",
    "systems": "tech", "ltd": "foreignco", "plc": "foreignco", "limited": "foreignco", "holdings": "holding",
    "group": "group", "corp": "corp", "inc": "inc",
}


def sic_groups(sic):
    # sic code -> list of group labels (2-digit code, a few themed groups, sic division)
    s = int(sic); g2 = s // 100; g3 = s // 10
    out = [f"d2_{g2}"]
    if g3 == 283: out.append("pharma_bio")
    if g3 in (384, 385, 382, 380): out.append("medtech_instr")
    if g3 in (367, 357, 366, 369): out.append("semis_hw")
    if g3 == 737: out.append("software")
    if g3 in (602, 603, 612, 616): out.append("banks_lending")
    if g2 in (60, 61, 62, 67): out.append("fin_other")
    if g2 in (63, 64): out.append("insurance")
    if g2 in (10, 12, 13, 14, 29): out.append("resources")
    if g2 == 49: out.append("utilities")
    if g2 == 37: out.append("aero_auto")
    if g2 == 80: out.append("health_services")
    if 52 <= g2 <= 59: out.append("retail")
    if 1 <= g2 <= 9: div = "agri"
    elif g2 <= 14: div = "mining"
    elif g2 <= 17: div = "construct"
    elif g2 <= 39: div = "manuf"
    elif g2 <= 49: div = "transutil"
    elif g2 <= 51: div = "wholesale"
    elif g2 <= 59: div = "retaildiv"
    elif g2 <= 67: div = "finance"
    else: div = "services"
    out.append("div_" + div)
    return out


def stock_features(companies, ext):
    ext = ext.set_index("stock_id")
    rows = {}
    for r in companies.itertuples():
        x = ext.loc[r.stock_id]
        f = {"bias": 1.0}
        for g in sic_groups(x.sic):
            f[g] = 1.0
        loc = x.biz_loc if isinstance(x.biz_loc, str) else None
        if x.reg_form == "F-1" or loc is None or loc not in US_STATES:
            f["foreign"] = 1.0
        if r.status != "established":
            f["new_listing"] = 1.0
        for t in re.findall(r"[a-z]+", str(r.company_name).lower()):
            if t in NAMEWORDS:
                f["nm_" + NAMEWORDS[t]] = 1.0
        rows[r.stock_id] = f
    X = pd.DataFrame(rows).T.fillna(0.0)
    keep = (X.sum() >= 2) | (X.columns == "bias")      # drop labels seen only once
    X = X.loc[:, keep]
    return X[sorted(X.columns)]


def unit_rows(A):
    n = np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-9)
    return A / n, n


def fit(Y, Wt, X, warm, teach, perturb=0.0, tie=None, bias_ridge=0.0):
    """cosine logistic factorisation.
    p(y_ms = 1) = sigmoid(tau * cos(u_m, v_s) + b_s), v_s = e_s + x_s W (e_s only for warm stocks).
    a second loss term trains v_s = x_s W alone on warm stocks, so the feature path works for cold stocks.
    stocks in `tie` have their biases pulled toward a shared mean (bias_ridge), or fully tied if bias_ridge is 0."""
    rng = np.random.default_rng(SEED)
    n_m, n_s = Y.shape; p = X.shape[1]
    shapes = [(n_m, K), (n_s, K), (p, K), (n_s,)]
    sizes = [int(np.prod(s)) for s in shapes]
    th0 = np.concatenate([rng.normal(0, .1, sizes[0]), np.zeros(sizes[1]), rng.normal(0, .1, sizes[2]), np.zeros(sizes[3])])

    def unpack(th):
        parts = np.split(th, np.cumsum(sizes)[:-1])
        return [a.reshape(s) for a, s in zip(parts, shapes)]

    def term(U, V, b, Wp):
        Uh, Un = unit_rows(U); Vh, Vn = unit_rows(V); Cs = Uh @ Vh.T
        Z = TAU * Cs + b[None, :]; P = 1 / (1 + np.exp(-Z))
        L = (Wp * (np.logaddexp(0, Z) - Y * Z)).sum()
        G = Wp * (P - Y) * TAU
        dU = (G @ Vh - (G * Cs).sum(1, keepdims=True) * Uh) / Un
        dV = (G.T @ Uh - (G * Cs).sum(0)[:, None] * Vh) / Vn
        return L, dU, dV, (Wp * (P - Y)).sum(0)

    def f(th):
        U, E, W, b = unpack(th); E = E * warm[:, None]
        L, dU, dV, db = term(U, E + X @ W, b, Wt)
        dE = dV * warm[:, None]; dW = X.T @ dV
        L2, dU2, dV2, db2 = term(U, X @ W, b, Wt * teach[None, :] * GAMMA)
        L += L2; dU += dU2; dW += X.T @ dV2; db += db2
        L += LAM_U * (U ** 2).sum() + LAM_E * (E ** 2).sum() + LAM_W * (W ** 2).sum()
        dU += 2 * LAM_U * U; dE += 2 * LAM_E * E; dW += 2 * LAM_W * W
        # cosine ignores length, so without this the penalties shrink every vector toward zero
        for A, kind in ((U, "u"), (E + X @ W, "v"), (X @ W, "x")):
            r = (A ** 2).sum(1) - 1.0
            L += MU * (r ** 2).sum()
            dA = 4 * MU * r[:, None] * A
            if kind == "u": dU += dA
            elif kind == "v": dE += dA * warm[:, None]; dW += X.T @ dA
            else: dW += X.T @ dA
        if tie is not None and tie.any():
            if bias_ridge > 0:   # pull these biases toward their shared mean
                r = b[tie] - b[tie].mean(); L += bias_ridge * (r ** 2).sum(); db[tie] += 2 * bias_ridge * r
            else:
                db[tie] = db[tie].mean()   # tied stocks share one bias value
        return L, np.concatenate([dU.ravel(), dE.ravel(), dW.ravel(), db])

    th0 = th0 + perturb * np.random.default_rng(99).normal(size=th0.size)   # only used to test stability
    # adam with a cosine-decaying step size, plain numpy so every machine follows the same path
    th = th0.copy(); m1 = np.zeros_like(th); m2 = np.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, ITERS + 1):
        L, g = f(th)
        lr = LR * 0.5 * (1 + np.cos(np.pi * t / ITERS)) + 1e-6
        m1 = b1 * m1 + (1 - b1) * g; m2 = b2 * m2 + (1 - b2) * g * g
        th = th - lr * (m1 / (1 - b1 ** t)) / (np.sqrt(m2 / (1 - b2 ** t)) + eps)
        if t % 1000 == 0:
            print(f"  step {t}: loss {L:.3f}, grad norm {np.linalg.norm(g):.4f}")
    # polish to an exact stationary point so small numerical differences between machines vanish
    res = minimize(f, th, jac=True, method="L-BFGS-B",
                   options={"maxiter": 50000, "maxfun": 200000, "ftol": 0.0, "gtol": 1e-10, "maxcor": 50})
    g = f(res.x)[1]
    res.message = f"adam {ITERS} steps, then l-bfgs {res.nit} steps: {res.message}; grad norm {np.linalg.norm(g):.2e}"
    U, E, W, b = unpack(res.x)
    return U, E * warm[:, None], W, res


def main(perturb=0.0, out_dir=HERE):
    H = pd.read_csv(os.path.join(DATA, "holdings.csv"))
    C = pd.read_csv(os.path.join(DATA, "companies.csv"))
    M = pd.read_csv(os.path.join(DATA, "manager_info.csv"))
    ext = pd.read_parquet(os.path.join(HERE, "external.parquet"))
    mids, sids = M.manager_id.tolist(), C.stock_id.tolist()
    midx = {m: i for i, m in enumerate(mids)}; sidx = {s: i for i, s in enumerate(sids)}
    listed = C.set_index("stock_id").listing_date.fillna("1900-01-01")
    status = C.set_index("stock_id").status

    # 1. holdings public by the cutoff
    Hv = H[H.filing_date <= CUTOFF]
    print(f"holdings rows visible by {CUTOFF}: {len(Hv)} of {len(H)}; quarters: {sorted(Hv.quarter_end.unique())}")

    # 2. target: share of the manager's quarters (after the stock listed) in which it held the stock
    mq = Hv.groupby("manager_id").quarter_end.unique()
    lastq = Hv.groupby("manager_id").quarter_end.max()
    Y = np.zeros((len(mids), len(sids)))
    for (m, s), n in Hv.groupby(["manager_id", "stock_id"]).size().items():
        elig = sum(1 for q in mq[m] if q >= listed[s])
        Y[midx[m], sidx[s]] = n / max(elig, n)
    Wt = np.zeros_like(Y)
    for m in mids:
        if m in lastq.index:
            Wt[midx[m], (listed.reindex(sids).values <= lastq[m])] = 1.0
    warm = np.array([status[s] != "ipo_2026" and Y[:, sidx[s]].sum() > 0 for s in sids])
    Wt[:, ~warm] = 0.0
    isnew = np.array([status[s] != "established" for s in sids])
    Wt[:, isnew] *= IPO_W
    print(f"warm stocks: {warm.sum()}, cold stocks (feature vector only): {(~warm).sum()}; positive pairs: {(Y > 0).sum()}")

    # 3. stock features from edgar profiles and company names
    X = stock_features(C, ext).loc[sids]
    print(f"stock features: {X.shape[1]} columns")

    # 4. fit
    U, E, W, res = fit(Y, Wt, X.values, warm, warm.copy(), perturb, tie=~isnew, bias_ridge=BIAS_POOL)
    print(f"optimiser: {res.message} | iterations {res.nit} | loss {res.fun:.3f}")
    V = E + X.values @ W
    V[~warm] = X.values[~warm] @ W

    # 5. shrink each cold listing toward the average direction of listings that already have holders
    proto = unit_rows(V[warm & isnew])[0].mean(0)
    proto /= np.linalg.norm(proto)
    V[~warm] = ALPHA * proto + (1 - ALPHA) * unit_rows(V[~warm])[0]
    print(f"cold listings shrunk toward the prototype of {int((warm & isnew).sum())} held listings (alpha {ALPHA})")

    # 6. the loss is unchanged by rotating every vector the same way, so fix one rotation:
    # principal axes of all unit vectors, each axis signed so its third moment is positive
    A = np.vstack([unit_rows(U)[0], unit_rows(V)[0]])
    evals, evecs = np.linalg.eigh(A.T @ A)
    R = evecs[:, ::-1]
    sgn = np.sign(((A @ R) ** 3).sum(0)); sgn[sgn == 0] = 1.0
    R = R * sgn
    U, V = U @ R, V @ R
    print("canonical rotation applied; axis variances: " + " ".join(f"{e:.2f}" for e in evals[::-1][:4]) + " ...")

    # 7. write tables
    cols = [f"d{j}" for j in range(1, K + 1)]
    sv = pd.DataFrame(V, columns=cols); sv.insert(0, "stock_id", sids)
    mv = pd.DataFrame(U, columns=cols); mv.insert(0, "manager_id", mids)
    sv.to_csv(os.path.join(out_dir, "stocks.csv"), index=False, float_format="%.10f")
    mv.to_csv(os.path.join(out_dir, "managers.csv"), index=False, float_format="%.10f")
    print(f"wrote stocks.csv {sv.shape} and managers.csv {mv.shape}")
    print("min row norm stocks %.4f managers %.4f" % (np.linalg.norm(V, axis=1).min(), np.linalg.norm(U, axis=1).min()))


if __name__ == "__main__":
    main()
