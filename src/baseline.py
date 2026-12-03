"""統計特徵 baseline：TF-IDF + 玩家輪廓 cosine 相似度。在本地驗證題上算分。"""
import os, time
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from common import Games, CACHE, score_ranks
from feats import featurize


def tfidf_fit(X):
    df = np.asarray((X > 0).sum(0)).ravel()
    return np.log((1 + X.shape[0]) / (1 + df)).astype(np.float32) + 1


def transform(X, idf, sub=True):
    X = X.copy()
    if sub:
        X.data = np.log1p(X.data)
    return normalize(X @ sp.diags(idf), copy=False)


def profiles(Xg, owner, n_owner):
    """把每盤的（已正規化）向量依玩家加總再正規化。"""
    M = sp.csr_matrix((np.ones(len(owner)), (owner, np.arange(len(owner)))), shape=(n_owner, len(owner)))
    return normalize(M @ Xg)


def rank(Pc, Pq):
    S = (Pq @ Pc.T).toarray()
    return np.argsort(-S, 1)[:, :5], S


def evaluate(tr, idf, V, cand, cand_p, qs, q_p, n_c, label):
    Xc = transform(featurize(tr, cand), idf)
    Pc = profiles(Xc, cand_p, n_c)
    qflat = np.concatenate(qs); qown = np.repeat(np.arange(len(qs)), [len(q) for q in qs])
    Xq = transform(featurize(tr, qflat), idf)
    Pq = profiles(Xq, qown, len(qs))
    r, _ = rank(Pc, Pq)
    s, t1 = score_ranks(r, q_p)
    nq = np.array([len(q) for q in qs])
    per = {int(k): round(score_ranks(r[nq == k], q_p[nq == k])[0], 3) for k in np.unique(nq)}
    print(f"{label}: score {s:.4f} top1 {t1:.4f} by #games {per}")
    return s


if __name__ == "__main__":
    t0 = time.time()
    tr = Games("train")
    V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
    # IDF 用一份隨機 20 萬盤估計
    rng = np.random.default_rng(0)
    idf = tfidf_fit(featurize(tr, rng.choice(len(tr), 200000, replace=False)))
    print("idf ready", round(time.time() - t0))
    s1 = evaluate(tr, idf, V, V["cand1"], V["cand1_p"], list(V["q1"]), V["q1_p"], 400, "val1")
    s2 = evaluate(tr, idf, V, V["cand2"], V["cand2_p"], list(V["q2"]), V["q2_p"], 600, "val2")
    print(f"overall {(s1 + s2) / 2:.4f}  time {time.time() - t0:.0f}s")
