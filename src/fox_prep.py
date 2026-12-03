"""把 Fox 棋譜（external/fox/*/x/**/*.sgf）轉成和 cache/train.npz 相同格式，接在官方訓練集後面。

用法：python fox_prep.py [--min 20] [--cap 100]
輸出：cache/train_fox.npz（前段 = 原 train.npz，後段 = Fox，player 前綴 fox_）
篩選：19 路、無讓子（HA 0 且無 AB）、至少 50 手、排除名稱含 AI 的帳號、重複棋局（檔名）只留一份。
每盤棋拆成黑、白兩筆（各算給該方玩家）。每位玩家至少 --min 盤，最多隨機取 --cap 盤。
"""
import os, re, sys, glob, argparse
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
FOX = os.path.join(ROOT, "external", "fox")

MOVE_RE = re.compile(rb";([BW])\[([a-s]{0,2})\]")
PB_RE, PW_RE = re.compile(rb"PB\[([^\]]*)\]"), re.compile(rb"PW\[([^\]]*)\]")
HA_RE, SZ_RE = re.compile(rb"HA\[(\d+)\]"), re.compile(rb"SZ\[(\d+)\]")


def parse_file(path):
    try:
        s = open(path, "rb").read()
    except OSError:
        return None
    sz = SZ_RE.search(s)
    if sz and sz.group(1) != b"19":
        return None
    ha = HA_RE.search(s)
    if (ha and ha.group(1) != b"0") or b"AB[" in s:
        return None
    pb, pw = PB_RE.search(s), PW_RE.search(s)
    if not pb or not pw:
        return None
    pb, pw = pb.group(1), pw.group(1)
    if not pb or not pw or pb == pw or b"AI" in pb.upper() or b"AI" in pw.upper():
        return None
    ms = MOVE_RE.findall(s)
    if len(ms) < 50:
        return None
    mv = np.array([361 if len(c) != 2 else (c[1] - 97) * 19 + (c[0] - 97) for _, c in ms], np.int16)
    first = 0 if ms[0][0] == b"B" else 1
    return os.path.basename(path), pb.hex(), pw.hex(), first, mv


def work(paths):
    return [r for r in map(parse_file, paths) if r is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=20)
    ap.add_argument("--cap", type=int, default=100)
    a = ap.parse_args()
    files = glob.glob(os.path.join(FOX, "*", "x", "**", "*.sgf"), recursive=True)
    print("files", len(files), flush=True)
    chunks = [files[i:i + 5000] for i in range(0, len(files), 5000)]
    seen, recs = set(), []
    with Pool(12) as p:
        for k, res in enumerate(p.imap_unordered(work, chunks)):
            for r in res:
                if r[0] not in seen:
                    seen.add(r[0]); recs.append(r)
            if k % 50 == 0:
                print(k, len(chunks), len(recs), flush=True)
    print("games kept", len(recs), flush=True)
    # 每筆 (game idx, side, name)
    gi = np.repeat(np.arange(len(recs)), 2)
    side = np.tile([0, 1], len(recs)).astype(np.int8)
    names = np.array([x for r in recs for x in (r[1], r[2])])
    up, inv, cnt = np.unique(names, return_inverse=True, return_counts=True)
    print("players", len(up), "with >=min", (cnt >= a.min).sum(), flush=True)
    rng = np.random.default_rng(0)
    keep = []
    order = np.argsort(inv, kind="stable")
    for idx in np.split(order, np.cumsum(cnt)[:-1]):
        if len(idx) >= a.min:
            keep.append(idx if len(idx) <= a.cap else rng.choice(idx, a.cap, replace=False))
    keep = np.sort(np.concatenate(keep))
    print("fox entries", len(keep), "players", len(np.unique(inv[keep])), flush=True)

    base = np.load(os.path.join(CACHE, "train.npz"), allow_pickle=True)
    mv = [base["moves"]]; off = list(base["offsets"]); last = off[-1]
    first, hd, color = list(base["first"]), list(base["hd"]), list(base["color"])
    player, game = list(base["player"]), list(base["game"])
    for e in keep:
        r = recs[gi[e]]
        mv.append(r[4]); last += len(r[4]); off.append(last)
        first.append(r[3]); hd.append(0); color.append(side[e])
        player.append("fox_" + names[e]); game.append("fox_" + r[0])
    np.savez(os.path.join(CACHE, "train_fox.npz"), moves=np.concatenate(mv), offsets=np.array(off, np.int64),
             first=np.array(first, np.int8), hd=np.array(hd, np.int8), color=np.array(color, np.int8),
             player=np.array(player), game=np.array(game))
    print("saved train_fox.npz", len(first), flush=True)


if __name__ == "__main__":
    main()
