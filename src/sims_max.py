"""新題型的「逐盤最像」相似度：每盤查詢棋局取它和候選人各盤的最大相似度（mx）與前 3 名平均（t3），再對查詢各盤平均。
python sims_max.py b1 fb1:last ...  →  cache/sims/{name}_mx_{t}.npy、{name}_t3_{t}.npy，t = val2, pub2, priv2；另存 g1（單盤大驗證集）。"""
import os, sys
import numpy as np, torch
from common import Games, CACHE, ROOT, load_queries
from nn2 import SeqStyle, embed2
from seqfeat import SeqSampler
OUT = os.path.join(CACHE, "sims")


def maxsim(ec, cp, eq, own, nq):
    nc = cp.max() + 1
    order = np.argsort(cp, kind="stable"); cnt = np.bincount(cp, minlength=nc)
    G = eq @ ec[order].T
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    MX = np.full((len(eq), nc), -1.0, np.float32); T3 = np.full((len(eq), nc), -1.0, np.float32)
    for j in range(nc):
        blk = np.sort(G[:, starts[j]:starts[j] + cnt[j]], 1)
        MX[:, j] = blk[:, -1]; T3[:, j] = blk[:, -3:].mean(1)
    agg = lambda M: np.stack([M[own == i].mean(0) for i in range(nq)]).astype(np.float32)
    return agg(MX), agg(T3)


if __name__ == "__main__":
    tr = Games("train"); V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
    G1 = np.load(os.path.join(CACHE, "g1", "val1g.npz"))
    for spec in sys.argv[1:]:
        name, kind = (spec.split(":") + ["best"])[:2]
        ck = torch.load(os.path.join(ROOT, "models", f"{name}_{kind}.pt"), map_location="cuda"); a = ck["args"]
        model = SeqStyle(a["d"], a["layers"], T=a["T"]).cuda(); model.load_state_dict(ck["model"])
        St = SeqSampler(tr, a["T"])
        cand, cp, qs = V["cand2"], V["cand2_p"], list(V["q2"])
        ec = embed2(model, St, cand)
        for tag, qlist in [("val2", qs), ("g1", [np.array([i]) for i in G1["q"]])]:
            qg = np.concatenate(qlist); own = np.repeat(np.arange(len(qlist)), [len(q) for q in qlist])
            mx, t3 = maxsim(ec, cp, embed2(model, St, qg), own, len(qlist))
            np.save(os.path.join(OUT, f"{name}_mx_{tag}.npy"), mx); np.save(os.path.join(OUT, f"{name}_t3_{tag}.npy"), t3)
        for t in ["pub2", "priv2"]:
            c = Games(f"{t}_cand"); pid, cown = np.unique(c.player, return_inverse=True)
            q, qid, qidx = load_queries(t)
            qg = np.concatenate(qidx); own = np.repeat(np.arange(len(qidx)), [len(x) for x in qidx])
            mx, t3 = maxsim(embed2(model, SeqSampler(c, a["T"]), np.arange(len(c))), cown,
                            embed2(model, SeqSampler(q, a["T"]), qg), own, len(qidx))
            np.save(os.path.join(OUT, f"{name}_mx_{t}.npy"), mx); np.save(os.path.join(OUT, f"{name}_t3_{t}.npy"), t3)
        print("done", name, flush=True)
