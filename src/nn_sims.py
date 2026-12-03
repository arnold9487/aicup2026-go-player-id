"""用訓練好的 Transformer 算驗證/測試相似度矩陣並存檔。python nn_sims.py ../models/s1_best.pt s1 [--test]"""
import os, sys
import numpy as np
import torch
from common import Games, CACHE, score_ranks, load_queries
from nn2 import SeqStyle, embed2
from seqfeat import SeqSampler
from tfidf2 import csls

ck_path, tag_name = sys.argv[1], sys.argv[2]
do_test = "--test" in sys.argv
OUT = os.path.join(CACHE, "sims")
ck = torch.load(ck_path, map_location="cuda")
a = ck["args"]
model = SeqStyle(a["d"], a["layers"], T=a["T"]).cuda()
model.load_state_dict(ck["model"])
print("step", ck["step"])


def sim_of(Sc, cidx, cown, Sq, qidx_list):
    ec = embed2(model, Sc, cidx)
    n_c = cown.max() + 1
    Pc = np.zeros((n_c, ec.shape[1])); np.add.at(Pc, cown, ec)
    Pc /= np.linalg.norm(Pc, axis=1, keepdims=True)
    eq = embed2(model, Sq, np.concatenate(qidx_list))
    own = np.repeat(np.arange(len(qidx_list)), [len(q) for q in qidx_list])
    Pq = np.zeros((len(qidx_list), ec.shape[1])); np.add.at(Pq, own, eq)
    Pq /= np.linalg.norm(Pq, axis=1, keepdims=True)
    return (Pq @ Pc.T).astype(np.float32)


tr = Games("train"); St = SeqSampler(tr, a["T"])
V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
for w in ["1", "2"]:
    S = sim_of(St, V["cand" + w], V["cand" + w + "_p"], St, list(V["q" + w]))
    np.save(os.path.join(OUT, f"{tag_name}_val{w}.npy"), S)
    for nm, M in [("cos", S), ("csls", csls(S))]:
        print(f"val{w} {nm} {score_ranks(np.argsort(-M, 1)[:, :5], V['q' + w + '_p'])[0]:.4f}")

if do_test:
    for t in ["pub", "pub2", "priv", "priv2"]:
        c = Games(f"{t}_cand"); pid, own = np.unique(c.player, return_inverse=True)
        assert (pid == np.load(os.path.join(OUT, f"pid_{t}.npy"), allow_pickle=True)).all()
        q, qid, qidx = load_queries(t)
        S = sim_of(SeqSampler(c, a["T"]), np.arange(len(c)), own, SeqSampler(q, a["T"]), qidx)
        np.save(os.path.join(OUT, f"{tag_name}_{t}.npy"), S)
    print("test sims saved")
