"""改良版統計方法：TF-IDF（群組加權）+ 中心化 cos + CSLS。回傳 [Q, Ncand] 相似度矩陣。"""
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from feats import featurize, G_OPEN, G_RESP, G_PAIR, G_LEN, G_OPENX, G_PAIRX, DIM
from baseline import tfidf_fit, transform

WEIGHTS = {"open": (G_OPEN, G_RESP, 2.0), "pair": (G_PAIR, G_LEN, 3.0),
           "openx": (G_OPENX, G_PAIRX, 0.0), "pairx": (G_PAIRX, DIM, 0.0)}  # 不分執色：實驗無效，關閉


class TfidfModel:
    def __init__(self, train_games, n_ref=200000, seed=0):
        ref = np.random.default_rng(seed).choice(len(train_games), n_ref, replace=False)
        Xref = featurize(train_games, ref)
        self.idf = tfidf_fit(Xref)
        gw = np.ones(DIM, np.float32)
        for a, b, w in WEIGHTS.values():
            gw[a:b] = w
        self.gw = sp.diags(gw)
        self.mu = np.asarray(self._vec(Xref).mean(0)).ravel()

    def _vec(self, X):
        return normalize(transform(X, self.idf) @ self.gw)

    def _prof(self, X, own, n):
        M = sp.csr_matrix((np.ones(len(own)), (own, np.arange(len(own)))), shape=(n, len(own)))
        return sp.diags(1 / np.bincount(own, minlength=n)) @ M @ self._vec(X)

    def sim(self, cg, cidx, cown, qg, qidx_list):
        """cg/qg: Games；cidx: 候選棋局 index；cown: 對應候選編號；qidx_list: 每題的棋局 index 列表。"""
        n_c = cown.max() + 1
        Pc = self._prof(featurize(cg, cidx), cown, n_c)
        qown = np.repeat(np.arange(len(qidx_list)), [len(q) for q in qidx_list])
        Pq = self._prof(featurize(qg, np.concatenate(qidx_list)), qown, len(qidx_list))
        mu = self.mu
        qm, cm, mm = Pq @ mu, Pc @ mu, mu @ mu
        dot = (Pq @ Pc.T).toarray() - qm[:, None] - cm[None, :] + mm
        nq = np.sqrt(np.asarray(Pq.multiply(Pq).sum(1)).ravel() - 2 * qm + mm)
        nc = np.sqrt(np.asarray(Pc.multiply(Pc).sum(1)).ravel() - 2 * cm + mm)
        return dot / nq[:, None] / nc[None, :]


def csls(S, k=10):
    rq = np.sort(S, 1)[:, -k:].mean(1, keepdims=True)
    rc = np.sort(S, 0)[-k:].mean(0, keepdims=True)
    return 2 * S - rq - rc
