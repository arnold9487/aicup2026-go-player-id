"""用統計 baseline 對四份測試題產生提交檔。"""
import os
import numpy as np
import pandas as pd
from common import Games, load_queries, SUB
from feats import featurize
from baseline import tfidf_fit, transform, profiles, rank


def predict_tag(tag, idf):
    c = Games(f"{tag}_cand")
    pid, owner = np.unique(c.player, return_inverse=True)
    Pc = profiles(transform(featurize(c), idf), owner, len(pid))
    q, qid, qidx = load_queries(tag)
    qown = np.repeat(np.arange(len(qidx)), [len(x) for x in qidx])
    Pq = profiles(transform(featurize(q, np.concatenate(qidx)), idf), qown, len(qidx))
    r, S = rank(Pc, Pq)
    return qid, pid[r], S, pid


def write_sub(rows, name):
    os.makedirs(SUB, exist_ok=True)
    df = pd.DataFrame(rows, columns=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
    # 格式檢查
    assert len(df) == 1600 and df.question_id.is_unique
    for _, r in df.iterrows():
        pre = r.question_id.split("_q_")[0] + "_p_"
        tops = list(r[1:])
        assert len(set(tops)) == 5 and all(t.startswith(pre) for t in tops), r
    path = os.path.join(SUB, name)
    df.to_csv(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    tr = Games("train")
    idf = tfidf_fit(featurize(tr, np.random.default_rng(0).choice(len(tr), 200000, replace=False)))
    rows = []
    for tag in ["pub", "pub2", "priv", "priv2"]:
        qid, tops, _, _ = predict_tag(tag, idf)
        rows += [[a] + list(b) for a, b in zip(qid, tops)]
    write_sub(rows, "sub01_tfidf_baseline.csv")
