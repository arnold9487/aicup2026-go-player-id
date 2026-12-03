"""單盤題專用實驗。
1. 大型單盤驗證集：用 val2 的 600 位候選（各 10 盤候選棋局），把每人其餘棋局各取最多 5 盤當單盤查詢（約 3000 題）。
2. 比對方式：平均指紋（現行）vs 逐盤相似度的 max / top-k 平均 / softmax 加權，另加同色版本。
python g1_exp.py b1 b2 b4 b5   （存 cache/g1/{name}.npz：候選與查詢的逐盤嵌入）"""
import os, sys, numpy as np, torch
from common import Games, CACHE
from nn2 import SeqStyle, embed2
from seqfeat import SeqSampler

G1 = os.path.join(CACHE, "g1"); os.makedirs(G1, exist_ok=True)
V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
tr = Games("train")
cand, cp = V["cand2"], V["cand2_p"]
vpath = os.path.join(G1, "val1g.npz")
if not os.path.exists(vpath):
    rng = np.random.default_rng(7)
    used = set(cand.tolist()) | set(np.concatenate(list(V["q2"])).tolist())
    q, qp = [], []
    for k in range(cp.max() + 1):
        pl = tr.player[cand[cp == k][0]]
        rest = [i for i in np.where(tr.player == pl)[0] if i not in used]
        for i in rng.permutation(rest)[:5]:
            q.append(i); qp.append(k)
    np.savez(vpath, q=np.array(q), qp=np.array(qp))
Z = np.load(vpath); q, qp = Z["q"], Z["qp"]
print("single-game queries", len(q))

S = SeqSampler(tr, 256)
for name in sys.argv[1:]:
    out = os.path.join(G1, f"{name}.npz")
    if os.path.exists(out):
        continue
    ck = torch.load(os.path.join(os.path.dirname(CACHE), "models", f"{name}_best.pt"), map_location="cuda")
    a = ck["args"]; m = SeqStyle(a["d"], a["layers"], T=a["T"]).cuda(); m.load_state_dict(ck["model"])
    np.savez(out, ec=embed2(m, S, cand).astype(np.float32), eq=embed2(m, S, q).astype(np.float32))
    print("saved", name, flush=True)


def score(M):
    r = np.argsort(-M, 1)[:, :5]
    return np.array([np.exp(-np.where(rr == t)[0][0]) if t in rr else 0.0 for rr, t in zip(r, qp)])


def csls(M, k=5):
    rq = np.sort(M, 1)[:, -k:].mean(1, keepdims=True); rc = np.sort(M, 0)[-k:].mean(0, keepdims=True)
    return 2 * M - rq - rc


z = lambda M: (M - M.mean()) / M.std()
n_c = cp.max() + 1
colc, colq = tr.color[cand], tr.color[q]


def variants(ec, eq):
    G = eq @ ec.T                                    # 查詢 × 候選盤
    Gr = G.reshape(len(q), n_c, 10) if (np.diff(cp) >= 0).all() and np.bincount(cp).min() == 10 else None
    P = np.zeros((n_c, ec.shape[1])); np.add.at(P, cp, ec); P /= np.linalg.norm(P, axis=1, keepdims=True)
    out = {"mean": eq @ P.T}
    srt = np.sort(Gr, 2)
    out["max"] = srt[:, :, -1]
    out["top3"] = srt[:, :, -3:].mean(2)
    out["top5"] = srt[:, :, -5:].mean(2)
    for tau in [0.05, 0.1]:
        w = np.exp((Gr - Gr.max(2, keepdims=True)) / tau); out[f"soft{tau}"] = (w * Gr).sum(2) / w.sum(2)
    # 同色：只和同色候選盤比的平均指紋
    same = (colq[:, None, None] == colc.reshape(n_c, 10)[None])           # [Q, C, 10]
    num = (Gr * same).sum(2); den = same.sum(2)
    out["samecol_meanpair"] = np.where(den > 0, num / np.maximum(den, 1), Gr.mean(2))
    return out


names = sys.argv[1:]
R = {}
for name in names:
    E = np.load(os.path.join(G1, f"{name}.npz"))
    for k, M in variants(E["ec"], E["eq"]).items():
        R.setdefault(k, []).append(z(csls(M)))
base = score(sum(R["mean"]) / len(names))
print(f"{'mean (current)':22s} {base.mean():.4f}")
rng = np.random.default_rng(0)
def ci(d):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    return f"{d.mean():+.4f} [{np.percentile(bs, 5):+.4f},{np.percentile(bs, 95):+.4f}]"
for k in R:
    if k == "mean": continue
    s = score(sum(R[k]) / len(names)); print(f"{k:22s} {s.mean():.4f} {ci(s - base)}")
for k in ["max", "top3", "samecol_meanpair"]:
    for w in [0.3, 0.5, 1.0]:
        s = score(sum(R["mean"]) / len(names) + w * sum(R[k]) / len(names)); print(f"mean+{w}*{k:16s} {s.mean():.4f} {ci(s - base)}")
