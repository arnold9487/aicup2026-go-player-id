"""從訓練集切出保留玩家，照官方格式出兩組本地驗證題。

val1（模仿原測試集）：400 位候選，各 100 盤執黑；400 題，查詢 5/10/15/20 盤執黑，與候選互斥。
val2（模仿新增測試集）：600 位候選，各 10 盤黑白混合；400 題，查詢 1/2/3/5 盤黑白混合。
保留玩家（val1+val2 全部候選）不可用於訓練神經網路 -> 存 holdout_players.npy。
"""
import os
import numpy as np
from common import Games, CACHE

rng = np.random.default_rng(2026)
tr = Games("train")
players = tr.player
uniq, inv = np.unique(players, return_inverse=True)
idx_by_p = [[] for _ in uniq]
for i, p in enumerate(inv):
    idx_by_p[p].append(i)
idx_by_p = [np.array(x) for x in idx_by_p]
nblack = np.array([(tr.color[x] == 0).sum() for x in idx_by_p])
ntot = np.array([len(x) for x in idx_by_p])

# val1：需 >=120 盤執黑
elig1 = np.where(nblack >= 120)[0]
print("eligible val1 players", len(elig1))
p1 = rng.choice(elig1, 400, replace=False)
cand1, cp1, q1 = [], [], []
nq = np.repeat([5, 10, 15, 20], 100)
rng.shuffle(nq)
qplayers1 = rng.choice(400, 400, replace=True)  # 同一玩家可能對應多題
used = {}
for k, pi in enumerate(p1):
    b = idx_by_p[pi][tr.color[idx_by_p[pi]] == 0]
    b = rng.permutation(b)
    cand1.append(b[:100]); cp1 += [k] * 100
    used[k] = b[100:]
for qi in range(400):
    k = qplayers1[qi]
    pool = used[k]
    q1.append(rng.choice(pool, min(nq[qi], len(pool)), replace=False))

# val2：其餘玩家中需 >=15 盤
rest = np.setdiff1d(np.where(ntot >= 15)[0], p1)
p2 = rng.choice(rest, 600, replace=False)
cand2, cp2, q2 = [], [], []
nq2 = np.repeat([1, 2, 3, 5], 100)
rng.shuffle(nq2)
qplayers2 = rng.choice(600, 400, replace=False)
pool2 = {}
for k, pi in enumerate(p2):
    g = rng.permutation(idx_by_p[pi])
    cand2.append(g[:10]); cp2 += [k] * 10
    pool2[k] = g[10:]
for qi in range(400):
    k = qplayers2[qi]
    q2.append(rng.choice(pool2[k], nq2[qi], replace=False))

np.savez(os.path.join(CACHE, "val.npz"),
         cand1=np.concatenate(cand1), cand1_p=np.array(cp1), q1=np.array(q1, dtype=object), q1_p=qplayers1,
         cand2=np.concatenate(cand2), cand2_p=np.array(cp2), q2=np.array(q2, dtype=object), q2_p=qplayers2,
         allow_pickle=True)
hold = np.concatenate([uniq[p1], uniq[p2]])
np.save(os.path.join(CACHE, "holdout_players.npy"), hold)
print("holdout players", len(hold), "holdout games", ntot[p1].sum() + ntot[p2].sum())
