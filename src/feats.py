"""每盤棋 -> 稀疏詞袋特徵（只看該玩家自己的手）。"""
import numpy as np
import scipy.sparse as sp
from numba import njit

NOPEN = 30          # 前 30 手（自己的）逐手落點
NPH = 6             # 階段桶
# 各特徵群的起始 offset
G_OPEN = 0                                   # color(2) * k(30) * pos(362)
G_RESP = G_OPEN + 2 * NOPEN * 362            # phase * (dx,dy) 相對對手上一手, 19*19 + 1(對手 pass/無)
G_POS = G_RESP + NPH * 362                   # phase * pos
G_SELF = G_POS + NPH * 362                   # phase * (dx,dy) 相對自己上一手
G_PAIR = G_SELF + NPH * 362                  # 前 8 次交換: (對手落點, 自己應手) 雜湊
PAIR_BINS = 1 << 18
G_LEN = G_PAIR + PAIR_BINS                   # 對局長度桶、讓子
G_OPENX = G_LEN + 64                         # 不分執色的開局: k(30) * pos(362)
G_PAIRX = G_OPENX + NOPEN * 362              # 不分執色的前 8 次交換雜湊
DIM = G_PAIRX + PAIR_BINS
COLORLESS = True


@njit(cache=True)
def _disp(a, b):
    if a >= 361 or b >= 361:
        return 361
    dr = a // 19 - b // 19
    dc = a % 19 - b % 19
    dr = min(9, max(-9, dr)) + 9
    dc = min(9, max(-9, dc)) + 9
    return dr * 19 + dc


@njit(cache=True)
def _game_tokens(m, par, col, hd, out):
    n = 0
    k = 0
    for t in range(par, len(m), 2):
        p = m[t]
        ph = min(k // 20, NPH - 1)
        if k < NOPEN:
            out[n] = G_OPEN + (col * NOPEN + k) * 362 + p; n += 1
            if COLORLESS:
                out[n] = G_OPENX + k * 362 + p; n += 1
        prev = m[t - 1] if t >= 1 else 361
        out[n] = G_RESP + ph * 362 + _disp(p, prev); n += 1
        out[n] = G_POS + ph * 362 + p; n += 1
        if t >= 2:
            out[n] = G_SELF + ph * 362 + _disp(p, m[t - 2]); n += 1
        if k < 8 and t >= 1:
            h = (np.int64(prev) * 1000003 + p * 7919 + k * 31 + col) % PAIR_BINS
            out[n] = G_PAIR + h; n += 1
            if COLORLESS:
                h2 = (np.int64(prev) * 1000003 + p * 7919 + k * 31) % PAIR_BINS
                out[n] = G_PAIRX + h2; n += 1
        k += 1
    out[n] = G_LEN + min(len(m) // 25, 20); n += 1
    out[n] = G_LEN + 32 + min(hd, 9) + 10 * col; n += 1
    return n


def featurize(g, idx=None):
    """回傳 CSR [len(idx), DIM]，值為計數。"""
    if idx is None:
        idx = np.arange(len(g))
    rows, cols = [], []
    buf = np.empty(4000, np.int64)
    for r, i in enumerate(idx):
        m = g.get(i).astype(np.int64)
        n = _game_tokens(m, g.own_parity(i), int(g.color[i]), int(g.hd[i]), buf)
        cols.append(buf[:n].copy())
        rows.append(np.full(n, r, np.int64))
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(idx), DIM))
    X.sum_duplicates()
    return X
