"""訓練序列 Transformer 風格嵌入。python train2.py --name s1 --steps 40000"""
import os, time, argparse, threading, queue
import numpy as np
import torch
from common import Games, CACHE, ROOT, score_ranks
from nn import CosFace
from nn2 import SeqStyle, to_dev, embed2
from seqfeat import SeqSampler

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="s1")
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--T", type=int, default=256)
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--margin", type=float, default=0.2)
ap.add_argument("--eval_every", type=int, default=2000)
ap.add_argument("--all_players", action="store_true")
ap.add_argument("--resume", default="")
ap.add_argument("--loss", default="supcon", choices=["supcon", "cosface", "both"])
ap.add_argument("--kper", type=int, default=4, help="supcon：每位玩家每批幾盤")
ap.add_argument("--temp", type=float, default=0.07)
ap.add_argument("--drop", type=float, default=0.1)
ap.add_argument("--crop", type=float, default=0.0, help="隨機截短棋局的機率")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--half", type=int, default=-1, help="只用一半的非 holdout 玩家（0 或 1），另一半留給比對層")
ap.add_argument("--setloss", type=float, default=0.0, help="集合層級損失權重：每位玩家 kper 盤拆成查詢(1~3盤)與候選(其餘)，比對平均指紋")
ap.add_argument("--adapt", action="store_true", help="把驗證候選棋局（有候選編號）加進訓練，模擬對測試候選做適應")
ap.add_argument("--data", default="train", help="訓練資料檔（cache/{data}.npz），例如 train_fox")
ap.add_argument("--fox_share", type=float, default=-1, help="Fox 玩家在抽樣中所佔比例（0~1），-1 = 依盤數自然比例")
ap.add_argument("--setm", type=int, default=3, help="集合損失查詢盤數上限（1 = 只練單盤查詢）")
ap.add_argument("--boost", type=float, default=1.0, help="適應玩家的抽樣倍率")
args = ap.parse_args()
print(vars(args), flush=True)

MD = os.path.join(ROOT, "models"); os.makedirs(MD, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True

tr = Games(args.data)
S = SeqSampler(tr, args.T)
hold = np.load(os.path.join(CACHE, "holdout_players.npy"), allow_pickle=True)
mask = np.ones(len(tr), bool) if args.all_players else ~np.isin(tr.player, hold)
V = np.load(os.path.join(CACHE, "val.npz"), allow_pickle=True)
if args.half >= 0:
    up = np.unique(tr.player[mask]); mask &= np.isin(tr.player, up[args.half::2])
if args.adapt:
    mask[V["cand1"]] = True; mask[V["cand2"]] = True
gids = np.where(mask)[0]
pid, y_all = np.unique(tr.player[gids], return_inverse=True)
n_cls = len(pid)
order = np.argsort(y_all, kind="stable")
by_p = np.split(gids[order], np.cumsum(np.bincount(y_all))[:-1])
cnt = np.array([len(x) for x in by_p])
pw = np.sqrt(cnt)
if args.adapt:
    pw[np.isin(pid, hold)] *= args.boost
if args.fox_share >= 0:
    isf = np.char.startswith(pid.astype(str), "fox_")
    pw[isf] *= args.fox_share / pw[isf].sum(); pw[~isf] *= (1 - args.fox_share) / pw[~isf].sum()
pw /= pw.sum()
print(f"train games {len(gids)} players {n_cls}", flush=True)


def run_val(model, which=("2",)):
    res = {}
    for w in which:
        cand, cp, qs, qp = V["cand" + w], V["cand" + w + "_p"], list(V["q" + w]), V["q" + w + "_p"]
        n_c = cp.max() + 1
        ec = embed2(model, S, cand)
        Pc = np.zeros((n_c, ec.shape[1])); np.add.at(Pc, cp, ec)
        Pc /= np.linalg.norm(Pc, axis=1, keepdims=True)
        eq = embed2(model, S, np.concatenate(qs))
        own = np.repeat(np.arange(len(qs)), [len(q) for q in qs])
        Pq = np.zeros((len(qs), ec.shape[1])); np.add.at(Pq, own, eq)
        Pq /= np.linalg.norm(Pq, axis=1, keepdims=True)
        r = np.argsort(-(Pq @ Pc.T), 1)[:, :5]
        res["val" + w] = score_ranks(r, qp)[0]
    return res


def producer(q, seed):
    rng = np.random.default_rng(seed)
    while True:
        if args.loss == "cosface":
            ps = rng.choice(n_cls, args.bs, p=pw)
            g = np.array([by_p[p][rng.integers(len(by_p[p]))] for p in ps])
        else:
            P = args.bs // args.kper
            pl = rng.choice(n_cls, P, replace=False, p=pw)
            ps = np.repeat(pl, args.kper)
            g = np.concatenate([rng.choice(by_p[p], args.kper, replace=len(by_p[p]) < args.kper) for p in pl])
        b = S.batch(g)
        if args.crop > 0:
            pos = b[0]
            for i in np.where(rng.random(len(g)) < args.crop)[0]:
                pos[i, rng.integers(60, args.T + 1):] = -1
        q.put((b, ps))


def set_loss(e, temp, kper):
    """e: [P*kper, D]，同一玩家的棋局相鄰。查詢取前 m 盤（m 隨機 1..3），候選取其餘。"""
    z = torch.nn.functional.normalize(e.float()).view(-1, kper, e.shape[1])
    m = int(torch.randint(1, min(args.setm, kper - 1) + 1, (1,)))
    qv = torch.nn.functional.normalize(z[:, :m].mean(1)); cv = torch.nn.functional.normalize(z[:, m:].mean(1))
    lg = qv @ cv.T / temp
    t = torch.arange(len(lg), device=lg.device)
    return 0.5 * (torch.nn.functional.cross_entropy(lg, t) + torch.nn.functional.cross_entropy(lg.T, t))


def supcon(e, y, temp):
    z = torch.nn.functional.normalize(e.float())
    sim = z @ z.T / temp
    eye = torch.eye(len(y), device=y.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    loss = -(logp * pos).sum(1) / pos.sum(1).clamp(min=1)
    acc = (sim.argmax(1)[:, None] == torch.arange(len(y), device=y.device)[None]).squeeze(1)
    nn_acc = pos[torch.arange(len(y)), sim.argmax(1)].float().mean()
    return loss.mean(), nn_acc


q = queue.Queue(maxsize=8)
for s in range(2):
    threading.Thread(target=producer, args=(q, args.seed * 100 + s), daemon=True).start()

dev = "cuda"
torch.manual_seed(args.seed)
model = SeqStyle(args.d, args.layers, T=args.T, drop=args.drop).to(dev)
head = CosFace(256, n_cls, m=args.margin).to(dev)
if args.resume:
    ck = torch.load(args.resume, map_location=dev)
    model.load_state_dict(ck["model"])
opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.03)
print("params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)

t0 = time.time(); best = -1; la, aa = 0.0, 0.0
for step in range(1, args.steps + 1):
    b, y = q.get()
    b = to_dev(b, dev); y = torch.from_numpy(y).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        e = model(*b)
    if args.loss == "cosface":
        loss, logits = head(e, y); acc = (logits.argmax(1) == y).float().mean()
    elif args.loss == "supcon":
        loss, acc = supcon(e, y, args.temp)
        if args.setloss > 0:
            loss = loss + args.setloss * set_loss(e, args.temp, args.kper)
    else:
        l1, logits = head(e, y); loss, acc = supcon(e, y, args.temp); loss = loss + 0.5 * l1
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    la += loss.item(); aa += acc.item()
    if step % 200 == 0:
        print(f"step {step} loss {la/200:.3f} acc {aa/200:.3f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
        la, aa = 0.0, 0.0
    if step % args.eval_every == 0 or step == args.steps:
        which = ("1", "2") if (step == args.steps or step % (args.eval_every * 5) == 0) else ("2",)
        r = run_val(model, which)
        print("VAL", step, {k: round(v, 4) for k, v in r.items()}, flush=True)
        ck = {"model": model.state_dict(), "args": vars(args), "step": step}
        torch.save(ck, os.path.join(MD, f"{args.name}_last.pt"))
        if r["val2"] > best:
            best = r["val2"]; torch.save(ck, os.path.join(MD, f"{args.name}_best.pt"))
print("done best val2", best, flush=True)
