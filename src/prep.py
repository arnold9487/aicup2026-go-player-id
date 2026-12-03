"""把所有 CSV 的 SGF 解析成緊湊的 numpy 格式，存到 cache/。

每個 split 存一個 npz：
  moves   int16 [總手數]   座標 0..360 (= row*19+col)，361 = pass
  offsets int64 [盤數+1]  第 i 盤的手在 moves[offsets[i]:offsets[i+1]]
  first   int8  [盤數]    第一手的顏色 0=B 1=W
  hd      int8  [盤數]    讓子數
  color   int8  [盤數]    「該玩家」執色 0=B 1=W
  player  str   [盤數]    玩家代號
  game    str   [盤數]
測試題另外存 qid / q_games（每題對應的 game index 列表）。
"""
import os, re, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "aicup2026_go_training_v1.1", "training")
TEST = os.path.join(ROOT, "aicup2026_player_identification_v2_tests_20261108_fix_readme", "tests")
CACHE = os.path.join(ROOT, "cache")

MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HD_RE = re.compile(r"HD\[(\d+)\]")


def parse(sgf):
    ms = MOVE_RE.findall(sgf)
    out = np.empty(len(ms), np.int16)
    for i, (_, c) in enumerate(ms):
        out[i] = 361 if len(c) != 2 else (ord(c[1]) - 97) * 19 + (ord(c[0]) - 97)
    first = 0 if (not ms or ms[0][0] == "B") else 1
    m = HD_RE.search(sgf)
    return out, first, int(m.group(1)) if m else 0


def pack(sgfs, colors, players, games, path):
    mv, off, fi, hd = [], [0], [], []
    for s in sgfs:
        a, f, h = parse(s)
        mv.append(a); off.append(off[-1] + len(a)); fi.append(f); hd.append(h)
    np.savez(path, moves=np.concatenate(mv), offsets=np.array(off, np.int64),
             first=np.array(fi, np.int8), hd=np.array(hd, np.int8),
             color=np.array([0 if c == "B" else 1 for c in colors], np.int8),
             player=np.array(players), game=np.array(games))
    print("saved", path, len(sgfs))


def main():
    os.makedirs(CACHE, exist_ok=True)
    # 訓練集：合併 10 檔，附 rank
    dfs = []
    for r in ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]:
        d = pd.read_csv(os.path.join(TRAIN, f"train_{r}.csv"), dtype=str)
        d["game_id"] = r + "_" + d["game_id"]
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    pack(df.sgf_content, df.color, df.player_id, df.game_id, os.path.join(CACHE, "train.npz"))
    np.save(os.path.join(CACHE, "train_rank.npy"), df["rank"].values.astype(str))

    for tag, cand, test in [("pub", "player_identification_candidates_public.csv", "player_identification_test_public.csv"),
                            ("priv", "player_identification_candidates_private.csv", "player_identification_test_private.csv"),
                            ("pub2", "player_identification_candidates2_public.csv", "player_identification_test2_public.csv"),
                            ("priv2", "player_identification_candidates2_private.csv", "player_identification_test2_private.csv")]:
        c = pd.read_csv(os.path.join(TEST, cand), dtype=str, keep_default_na=False)
        pack(c.sgf_content, c.color, c.player_id, c.game_id, os.path.join(CACHE, f"{tag}_cand.npz"))
        t = pd.read_csv(os.path.join(TEST, test), dtype=str, keep_default_na=False)
        sgfs, cols, qidx, qid = [], [], [], []
        for _, row in t.iterrows():
            n = int(row.num_games)
            idx = []
            for i in range(1, n + 1):
                idx.append(len(sgfs)); sgfs.append(row[f"sgf_{i}"]); cols.append(row[f"color_{i}"])
            qidx.append(idx); qid.append(row.question_id)
        pack(sgfs, cols, [""] * len(sgfs), [""] * len(sgfs), os.path.join(CACHE, f"{tag}_query.npz"))
        np.save(os.path.join(CACHE, f"{tag}_qid.npy"), np.array(qid))
        np.save(os.path.join(CACHE, f"{tag}_qidx.npy"), np.array(qidx, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
