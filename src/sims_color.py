"""新題型的「同色指紋」相似度：黑棋盤只跟黑棋盤比、白棋盤只跟白棋盤比。
python sims_color.py b1 fb1:last ...  →  cache/sims/{name}_sc_{val2,pub2,priv2}.npy"""
import os, sys
import numpy as np, torch
from common import Games, CACHE, ROOT, load_queries
from nn2 import SeqStyle, embed2
from seqfeat import SeqSampler
OUT = os.path.join(CACHE, "sims")


def pool(e, o, n):
    P = np.zeros((n, e.shape[1])); np.add.at(P, o, e)
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)


def same_color(ec, cp, ccol, eq, own, qcol, nq):
    nc = cp.max() + 1
    M = np.zeros((nq, nc)); cnt = np.zeros((nq, nc))
    for col in (0, 1):
        mq, mc = qcol == col, ccol == col
        if mq.sum() == 0 or mc.sum() == 0: continue
        wq = np.bincount(own[mq], minlength=nq)[:, None]; wc = (np.bincount(cp[mc], minlength=nc) > 0)[None]
        M += wq * wc * (pool(eq[mq], own[mq], nq) @ pool(ec[mc], cp[mc], nc).T); cnt += wq * wc
    S = M / np.maximum(cnt, 1)
    S[cnt == 0] = np.nan  # 沒有同色棋局可比 → 之後補該列平均
    return S.astype(np.float32)


if __name__ == "__main__":
    tr = Games("train"); V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
    for spec in sys.argv[1:]:
        name, kind = (spec.split(":") + ["best"])[:2]
        ck = torch.load(os.path.join(ROOT, "models", f"{name}_{kind}.pt"), map_location="cuda"); a = ck["args"]
        model = SeqStyle(a["d"], a["layers"], T=a["T"]).cuda(); model.load_state_dict(ck["model"])
        St = SeqSampler(tr, a["T"])
        cand, cp, qs = V["cand2"], V["cand2_p"], list(V["q2"])
        qg = np.concatenate(qs); own = np.repeat(np.arange(len(qs)), [len(q) for q in qs])
        np.save(os.path.join(OUT, f"{name}_sc_val2.npy"),
                same_color(embed2(model, St, cand), cp, tr.color[cand], embed2(model, St, qg), own, tr.color[qg], len(qs)))
        for t in ["pub2", "priv2"]:
            c = Games(f"{t}_cand"); pid, cown = np.unique(c.player, return_inverse=True)
            q, qid, qidx = load_queries(t)
            qg = np.concatenate(qidx); own = np.repeat(np.arange(len(qidx)), [len(x) for x in qidx])
            S = same_color(embed2(model, SeqSampler(c, a["T"]), np.arange(len(c))), cown, c.color,
                           embed2(model, SeqSampler(q, a["T"]), qg), own, q.color[qg], len(qidx))
            np.save(os.path.join(OUT, f"{name}_sc_{t}.npy"), S)
            print(name, t, S.shape, "nan frac", float(np.isnan(S).mean()), "color", np.bincount(c.color), np.bincount(q.color), flush=True)
