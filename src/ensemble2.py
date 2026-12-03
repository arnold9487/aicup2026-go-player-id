"""兩組融合：新式模型（集合損失，b 系列）與舊式模型（c/f 系列）各自等權平均後，再以 WB : 1-WB 混合。
python ensemble2.py out.csv --new b1 fb1 --old f1 f2 f3 c1 ... [--wb 0.5]
原題型：加 0.1*tfidf 並做一對一配對；新題型：不加。"""
import os, sys, numpy as np
from scipy.optimize import linear_sum_assignment
from common import CACHE, load_queries
from tfidf2 import csls
from submit_baseline import write_sub
a = sys.argv[1:]; out = a[0]
new = a[a.index("--new") + 1:a.index("--old")]; old = a[a.index("--old") + 1:]
wb = 0.5
sc = 0.0  # 新題型：加上「同色指紋」相似度的權重（sims_color.py 產生）
if "--sc" in old: i = old.index("--sc"); sc = float(old[i + 1]); old = old[:i] + old[i + 2:]
pol = 0.0  # 新題型：加上競賽二落子模型指紋相似度（pol_feats.py 產生）
if "--pol" in old: i = old.index("--pol"); pol = float(old[i + 1]); old = old[:i] + old[i + 2:]
mx, mxn = 0.0, 1  # 新題型：查詢盤數 <= mxn 的題目再加「逐盤最像」相似度（sims_max.py 產生），權重 mx
if "--mx" in old: i = old.index("--mx"); mx = float(old[i + 1]); old = old[:i] + old[i + 2:]
if "--mxn" in old: i = old.index("--mxn"); mxn = int(old[i + 1]); old = old[:i] + old[i + 2:]
fewx = []  # 新題型：只參與「盤數 <= mxn」題目的額外模型（例：x1,x2）
if "--fewx" in old: i = old.index("--fewx"); fewx = old[i + 1].split(","); old = old[:i] + old[i + 2:]
if "--wb" in old: i = old.index("--wb"); wb = float(old[i + 1]); old = old[:i] + old[i + 2:]
OUT = os.path.join(CACHE, "sims"); K = {"1": 10, "2": 5}
z = lambda M: (M - M.mean()) / M.std()
rows = []
for t in ["pub", "pub2", "priv", "priv2"]:
    w = "2" if t.endswith("2") else "1"
    def L(n, wm=0.0):
        B = np.load(os.path.join(OUT, f"{n}_{t}.npy"))
        if w == "2" and sc > 0 and n != "tfidf":
            B = z(B); C = np.load(os.path.join(OUT, f"{n}_sc_{t}.npy")); C = (C - np.nanmean(C)) / np.nanstd(C)
            B = B + sc * np.where(np.isnan(C), B, C)
        if wm > 0:
            B = B + wm * z(np.load(os.path.join(OUT, f"{n}_mx_{t}.npy")))
        return z(csls(B, K[w]))
    S = wb * sum(L(n) for n in new) / len(new) + (1 - wb) * sum(L(n) for n in old) / len(old)
    if w == "2" and mx > 0:
        _, _, qx = load_queries(t); few = np.array([len(x) for x in qx]) <= mxn
        Sm = wb * sum(L(n, mx) for n in new + fewx) / len(new + fewx) + (1 - wb) * sum(L(n) for n in old) / len(old)
        S = np.where(few[:, None], Sm, S)
        print(t, "mx rows", int(few.sum()))
    if w == "2" and pol > 0:
        S = z(S) + pol * z(csls(np.load(os.path.join(OUT, f"pol_{t}.npy")), K[w]))
    if w == "1":
        S = S + 0.1 * L("tfidf"); r, c = linear_sum_assignment(-S); S[r, c] += 100
    pid = np.load(os.path.join(OUT, f"pid_{t}.npy"), allow_pickle=True); _, qid, _ = load_queries(t)
    rows += [[q] + list(pid[b]) for q, b in zip(qid, np.argsort(-S, 1)[:, :5])]
write_sub(rows, out)
