"""2／3 盤題的大驗證集：用 g1 的單盤查詢（每人最多 5 盤其餘棋局）組成多盤查詢，
測試「平均 + w·逐盤最像（mx）」在 B4 正式設定（同色 0.3）上的效果。python g23_exp.py"""
import os, numpy as np
from common import CACHE, Games
from tfidf2 import csls
from sims_color import same_color, pool
G1D = os.path.join(CACHE, "g1")
V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True); cp = V["cand2_p"]; cand = V["cand2"]
tr = Games("train"); G1 = np.load(os.path.join(G1D, "val1g.npz")); gq, gp = G1["q"], G1["qp"]
nc = cp.max() + 1
z = lambda M: (M - M.mean()) / M.std(); zn = lambda C: (C - np.nanmean(C)) / np.nanstd(C)
rng = np.random.default_rng(3)
Q = {}
for m in [1, 2, 3]:
    rows, lab = [], []
    for k in range(nc):
        idx = rng.permutation(np.where(gp == k)[0])
        for r in range(0, len(idx) - m + 1, m) if m > 1 else range(len(idx)):
            rows.append(idx[r:r + m] if m > 1 else idx[r:r + 1]); lab.append(k)
    Q[m] = (rows, np.array(lab))


def mats(n, m):
    E = np.load(os.path.join(G1D, f"{n}.npz")); ec, eq = E["ec"], E["eq"]
    rows, lab = Q[m]; sel = np.concatenate(rows); own = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    e = eq[sel]; B = pool(e, own, len(rows)) @ pool(ec, cp, nc).T
    C = same_color(ec, cp, tr.color[cand], e, own, tr.color[gq[sel]], len(rows))
    order = np.argsort(cp, kind="stable"); G = (e @ ec[order].T).reshape(len(e), nc, -1).max(2)
    MX = np.stack([G[own == i].mean(0) for i in range(len(rows))])
    return B, C, MX, lab


def score(M, lab):
    r = np.argsort(-M, 1)[:, :5]
    return np.array([np.exp(-np.where(rr == t)[0][0]) if t in rr else 0.0 for rr, t in zip(r, lab)])


rb = np.random.default_rng(0)
ci = lambda d: f"{d.mean():+.4f} [{np.percentile([d[rb.integers(0, len(d), len(d))].mean() for _ in range(500)], 5):+.4f},{np.percentile([d[rb.integers(0, len(d), len(d))].mean() for _ in range(500)], 95):+.4f}]"
B4 = ["b1", "b2", "b4", "b5"]
for m in [1, 2, 3]:
    M = [mats(n, m) for n in B4]; lab = M[0][3]
    comb = lambda w: sum(z(csls(z(B) + 0.3 * np.where(np.isnan(zn(C)), z(B), zn(C)) + w * z(X), 5)) for B, C, X, _ in M)
    base = score(comb(0), lab); print(f"m={m} n={len(lab)} base {base.mean():.4f}", flush=True)
    for w in [0.2, 0.3, 0.5, 0.8]:
        s = score(comb(w), lab); print(f"  mx {w}: {s.mean():.4f} {ci(s - base)}", flush=True)
