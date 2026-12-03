"""改良統計方法：驗證分數 + 產生提交檔 + 存相似度矩陣（供後續融合）。"""
import os
import numpy as np
from common import Games, CACHE, score_ranks, load_queries
from tfidf2 import TfidfModel, csls
from submit_baseline import write_sub

OUT = os.path.join(CACHE, "sims"); os.makedirs(OUT, exist_ok=True)
tr = Games("train")
M = TfidfModel(tr)
V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
tot = []
for w in ["1", "2"]:
    S = M.sim(tr, V["cand" + w], V["cand" + w + "_p"], tr, list(V["q" + w]))
    np.save(os.path.join(OUT, f"tfidf_val{w}.npy"), S.astype(np.float32))
    s = score_ranks(np.argsort(-csls(S), 1)[:, :5], V["q" + w + "_p"])[0]
    tot.append(s); print(f"val{w} {s:.4f}")
print("avg", np.mean(tot))

rows = []
for tag in ["pub", "pub2", "priv", "priv2"]:
    c = Games(f"{tag}_cand")
    pid, own = np.unique(c.player, return_inverse=True)
    q, qid, qidx = load_queries(tag)
    S = M.sim(c, np.arange(len(c)), own, q, qidx)
    np.save(os.path.join(OUT, f"tfidf_{tag}.npy"), S.astype(np.float32))
    np.save(os.path.join(OUT, f"pid_{tag}.npy"), pid)
    r = np.argsort(-csls(S), 1)[:, :5]
    rows += [[a] + list(pid[b]) for a, b in zip(qid, r)]
write_sub(rows, "sub02_tfidf_csls.csv")
