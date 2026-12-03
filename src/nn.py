"""風格嵌入模型：每一手 (盤面+落點) -> CNN -> 手向量 -> 注意力彙整 -> 整盤嵌入。"""
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F
from board import batch_planes, NB, C


class Res(tnn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = tnn.Conv2d(c, c, 3, padding=1, bias=False); self.b1 = tnn.BatchNorm2d(c)
        self.c2 = tnn.Conv2d(c, c, 3, padding=1, bias=False); self.b2 = tnn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


class StyleNet(tnn.Module):
    def __init__(self, ch=96, blocks=6, dim=256):
        super().__init__()
        self.stem = tnn.Sequential(tnn.Conv2d(C, ch, 3, padding=1, bias=False), tnn.BatchNorm2d(ch), tnn.ReLU())
        self.body = tnn.Sequential(*[Res(ch) for _ in range(blocks)])
        self.move_mlp = tnn.Sequential(tnn.Linear(ch * 3, 384), tnn.GELU(), tnn.Linear(384, 384), tnn.GELU())
        self.att = tnn.Sequential(tnn.Linear(384, 128), tnn.Tanh(), tnn.Linear(128, 1))
        self.out = tnn.Sequential(tnn.Linear(384 * 2, dim))

    def forward(self, x, B, K):
        """x: [B*K, C, 19, 19] uint8 -> [B, dim]（未正規化）"""
        x = x.float()
        x[:, 16] = x[:, 16] / 255.0
        h = self.body(self.stem(x))                      # [BK, ch, 19, 19]
        hf = h.flatten(2)                                # [BK, ch, 361]
        mv = x[:, 18].flatten(1)                         # 落點 one-hot（pass 時全 0）
        at = torch.einsum("bcn,bn->bc", hf, mv)
        v = torch.cat([hf.mean(2), hf.amax(2), at], 1)
        v = self.move_mlp(v).view(B, K, -1)
        w = torch.softmax(self.att(v).squeeze(-1).float(), 1).to(v.dtype)
        g = torch.cat([(w.unsqueeze(-1) * v).sum(1), v.mean(1)], 1)
        return self.out(g)


class CosFace(tnn.Module):
    def __init__(self, dim, n, s=30.0, m=0.2):
        super().__init__()
        self.W = tnn.Parameter(torch.randn(n, dim) * 0.01); self.s, self.m = s, m

    def forward(self, e, y):
        logits = F.normalize(e.float()) @ F.normalize(self.W.float()).T
        logits = logits - self.m * F.one_hot(y, logits.shape[1])
        return F.cross_entropy(self.s * logits, y), logits


class Sampler:
    """把 Games 物件轉成可批次產生平面的形式。"""

    def __init__(self, g):
        self.g = g
        self.first = g.first.astype(np.int64); self.color = g.color.astype(np.int64)
        self.hd = g.hd.astype(np.int64); self.par = (g.color != g.first).astype(np.int64)
        self.len = (g.offsets[1:] - g.offsets[:-1]).astype(np.int64)

    def planes(self, gidx, K, rng=None, mode="random"):
        ts = []
        for i in gidx:
            own = np.arange(self.par[i], self.len[i], 2)
            if mode == "random":
                sel = np.sort(rng.choice(own, K, replace=len(own) < K))
            else:  # 前段密集 + 均勻：前 K/2 手 + 其餘均勻取
                h = K // 2
                rest = own[h:]
                sel = np.concatenate([own[:h], rest[np.linspace(0, len(rest) - 1, K - h).astype(int)]]) if len(rest) else np.resize(own, K)
            ts.append(sel)
        ts_flat = np.concatenate(ts).astype(np.int64)
        ts_off = np.arange(0, K * (len(gidx) + 1), K).astype(np.int64)
        out = np.zeros((len(ts_flat), C, 361), np.uint8)
        batch_planes(self.g.moves, self.g.offsets, np.asarray(gidx, np.int64), self.first, self.par,
                     self.color, self.hd, ts_flat, ts_off, out, NB)
        return out.reshape(-1, C, 19, 19)


@torch.no_grad()
def embed(model, sampler, gidx, K=48, bs=256, mode="fixed", device="cuda"):
    model.eval()
    rng = np.random.default_rng(123)
    outs = []
    for a in range(0, len(gidx), bs):
        b = gidx[a:a + bs]
        x = torch.from_numpy(sampler.planes(b, K, rng, mode)).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model(x, len(b), K)
        outs.append(F.normalize(e.float()).cpu().numpy())
    model.train()
    return np.concatenate(outs)
