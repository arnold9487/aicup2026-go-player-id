import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
SUB = os.path.join(ROOT, "submissions")
SCORES = np.exp(-np.arange(5))  # 1, .368, .135, .050, .018


class Games:
    def __init__(self, name):
        z = np.load(os.path.join(CACHE, name + ".npz"), allow_pickle=True)
        self.moves, self.offsets = z["moves"], z["offsets"]
        self.first, self.hd, self.color = z["first"], z["hd"], z["color"]
        self.player, self.game = z["player"], z["game"]

    def __len__(self):
        return len(self.first)

    def get(self, i):
        return self.moves[self.offsets[i]:self.offsets[i + 1]]

    def own_parity(self, i):
        """該玩家下的手在序列中的奇偶 (0 = 第 0,2,4..手)。"""
        return int(self.color[i] != self.first[i])

    def hashes(self):
        return np.array([hash(self.get(i).tobytes()) for i in range(len(self))])


def load_queries(tag):
    q = Games(tag + "_query")
    qid = np.load(os.path.join(CACHE, tag + "_qid.npy"))
    qidx = np.load(os.path.join(CACHE, tag + "_qidx.npy"), allow_pickle=True)
    return q, qid, list(qidx)


def score_ranks(ranked, truth):
    """ranked: [Q, >=5] 預測的候選 index；truth: [Q]。回傳官方公式平均分與 top1。"""
    s = []
    for r, t in zip(ranked, truth):
        hit = np.where(np.asarray(r[:5]) == t)[0]
        s.append(SCORES[hit[0]] if len(hit) else 0.0)
    s = np.array(s)
    top1 = np.mean([r[0] == t for r, t in zip(ranked, truth)])
    return s.mean(), top1
