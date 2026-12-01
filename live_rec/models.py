"""Sequence, graph and attention recommenders sharing one scoring interface.

forward(batch) -> [T, Q, C] scores over the step's live streamers.
Sequence encoders share the same input: item embedding + position embedding +
time-gap bucket (how long before the query each record happened).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os

from .seqdata import L

GAP_EMB = os.environ.get("NO_GAP") != "1"      # ablation: time-gap embedding of the inputs
CAND_TI = os.environ.get("NO_CAND_TI") != "1"  # ablation: LiveRec time-since-last-visit embedding


class Base(nn.Module):
    def __init__(self, n_items, d=128, drop=0.2):
        super().__init__()
        self.n_items, self.d = n_items, d
        self.emb = nn.Embedding(n_items + 1, d, padding_idx=n_items)
        self.bias = nn.Parameter(torch.zeros(n_items + 1))
        self.pos = nn.Parameter(torch.zeros(L, d))
        self.gap = nn.Embedding(40, d)
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.gap.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[n_items].zero_()

    def inputs(self, b):
        T, Q, _ = b["hist"].shape
        hist = b["hist"].view(T * Q, L)
        mask = hist != self.n_items
        x = self.emb(hist) + self.pos
        if GAP_EMB:
            x = x + self.gap(b["gap"].view(T * Q, L))
        return self.drop(x) * mask.unsqueeze(-1), mask

    def dot(self, h, b):
        T, Q = b["hist"].shape[:2]
        s = torch.bmm(h.view(T, Q, -1), self.emb(b["cand"]).transpose(1, 2))
        return s + self.bias[b["cand"]].unsqueeze(1)

    def encode(self, b):
        raise NotImplementedError

    def forward(self, b):
        return self.dot(self.encode(b), b)

    def loss(self, b):
        s = self.forward(b).masked_fill(~b["cmask"].unsqueeze(1), -1e9)
        m = b["qmask"]
        return F.cross_entropy(s[m], b["tgt"][m])


class GRU4Rec(Base):
    def __init__(self, n_items, **k):
        super().__init__(n_items, **k)
        self.gru = nn.GRU(self.d, self.d, batch_first=True)
        self.out = nn.Linear(self.d, self.d)

    def encode(self, b):
        x, _ = self.inputs(b)
        return self.out(self.gru(x)[0][:, -1])


class NARM(Base):
    """GRU + attention: global (last state) and local (attentive) representation."""
    def __init__(self, n_items, **k):
        super().__init__(n_items, **k)
        self.gru = nn.GRU(self.d, self.d, batch_first=True)
        self.a1, self.a2 = nn.Linear(self.d, self.d, False), nn.Linear(self.d, self.d, False)
        self.v, self.out = nn.Linear(self.d, 1, False), nn.Linear(2 * self.d, self.d)

    def encode(self, b):
        x, mask = self.inputs(b)
        o = self.gru(x)[0]
        last = o[:, -1]
        a = self.v(torch.sigmoid(self.a1(last).unsqueeze(1) + self.a2(o))).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(a, 1) * mask.any(1, keepdim=True)
        return self.out(self.drop(torch.cat([last, (w.unsqueeze(-1) * o).sum(1)], 1)))


class Block(nn.Module):
    """Pre-norm causal transformer block; attention via scaled_dot_product."""
    def __init__(self, d, heads=2, drop=0.2):
        super().__init__()
        self.h, self.d = heads, d
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, attn_mask):
        B, n, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        f = lambda z: z.view(B, n, self.h, self.d // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=attn_mask)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, n, self.d)))
        return x + self.drop(self.ff(self.n2(x)))


class SASRec(Base):
    def __init__(self, n_items, layers=2, **k):
        super().__init__(n_items, **k)
        self.blocks = nn.ModuleList(Block(self.d) for _ in range(layers))
        self.norm = nn.LayerNorm(self.d)
        self.register_buffer("causal", torch.tril(torch.ones(L, L, dtype=torch.bool)))

    def encode(self, b):
        x, mask = self.inputs(b)
        m = mask.clone()
        m[:, -1] = True                                  # avoid all-masked rows
        am = self.causal[None] & m[:, None, :]
        am = (am | torch.eye(L, dtype=torch.bool, device=x.device)[None]).unsqueeze(1)
        for bl in self.blocks:
            x = bl(x, am)
        return self.norm(x)[:, -1]


class FMLP(Base):
    """FMLP-Rec: learnable frequency-domain filters instead of attention."""
    def __init__(self, n_items, layers=2, **k):
        super().__init__(n_items, **k)
        self.w = nn.ParameterList(nn.Parameter(torch.randn(L // 2 + 1, self.d, 2) * 0.02) for _ in range(layers))
        self.ln = nn.ModuleList(nn.LayerNorm(self.d) for _ in range(2 * layers))
        self.ff = nn.ModuleList(nn.Sequential(nn.Linear(self.d, 4 * self.d), nn.GELU(), nn.Linear(4 * self.d, self.d)) for _ in range(layers))

    def encode(self, b):
        x, _ = self.inputs(b)
        for k, w in enumerate(self.w):
            # real/imag parts by hand: FFT is not available on every backend
            X = torch.fft.rfft(self.ln[2 * k](x), dim=1, norm="ortho")
            re = X.real * w[..., 0] - X.imag * w[..., 1]
            im = X.real * w[..., 1] + X.imag * w[..., 0]
            y = torch.fft.irfft(torch.complex(re, im), n=L, dim=1, norm="ortho")
            x = x + self.drop(y)
            x = x + self.drop(self.ff[k](self.ln[2 * k + 1](x)))
        return x[:, -1]


class RepeatNet(Base):
    """GRU encoder; mixes a repeat distribution over live history items with an
    explore distribution over all live streamers, using a learned gate."""
    def __init__(self, n_items, **k):
        super().__init__(n_items, **k)
        self.gru = nn.GRU(self.d, self.d, batch_first=True)
        self.out, self.gate = nn.Linear(self.d, self.d), nn.Linear(self.d, 1)
        self.a1, self.a2, self.v = nn.Linear(self.d, self.d), nn.Linear(self.d, self.d), nn.Linear(self.d, 1)

    def logp(self, b):
        T, Q = b["hist"].shape[:2]
        x, mask = self.inputs(b)
        o = self.gru(x)[0]
        h = o[:, -1]
        hp = b["hpos"].view(T * Q, L)
        live = (hp >= 0) & mask
        e = self.v(torch.tanh(self.a1(h).unsqueeze(1) + self.a2(o))).squeeze(-1)
        att = torch.softmax(e.masked_fill(~live, -1e9), 1) * live          # [N, L]
        has = live.any(1)
        C = b["cand"].shape[1]
        mass = torch.zeros(T * Q, C, device=x.device).scatter_add(1, hp.clamp(min=0), att)
        s = self.dot(self.out(self.drop(h)), b).view(T * Q, C)
        cm = b["cmask"].unsqueeze(1).expand(T, Q, C).reshape(T * Q, C)
        exp = torch.softmax(s.masked_fill(~cm, -1e9), 1)
        pr = torch.sigmoid(self.gate(h)).squeeze(-1) * has
        p = pr[:, None] * mass + (1 - pr)[:, None] * exp
        return torch.log(p.clamp(min=1e-12)).view(T, Q, C)

    def forward(self, b):
        return self.logp(b)

    def loss(self, b):
        lp = self.logp(b)
        m = b["qmask"]
        return -lp[m].gather(1, b["tgt"][m].unsqueeze(1)).mean()


class LiveRec(SASRec):
    """SASRec encoder, pre-ranks live streamers, then self-attention over the top
    K live candidates with a time-since-last-visit embedding per candidate."""
    K = 64

    def __init__(self, n_items, **k):
        super().__init__(n_items, **k)
        self.tint = nn.Embedding(42, self.d)
        nn.init.normal_(self.tint.weight, std=0.02)
        self.cand_block = Block(self.d)
        self.cproj = nn.Linear(self.d, self.d)

    def scores(self, b):
        T, Q = b["hist"].shape[:2]
        h = self.encode(b)
        s0 = self.dot(h, b)
        s0 = s0.masked_fill(~b["cmask"].unsqueeze(1), -1e9).view(T * Q, -1)
        C = s0.shape[1]
        # last-visit bucket per (query, candidate); 41 = never visited
        hp, gap = b["hpos"].view(T * Q, L), b["gap"].view(T * Q, L)
        ti = torch.full((T * Q, C), 41, device=s0.device, dtype=torch.long)
        idx, val = hp.clamp(min=0), torch.where(hp >= 0, gap, torch.full_like(gap, 41))
        ti = ti.scatter_reduce(1, idx, val, reduce="amin", include_self=True)
        k = min(self.K, C)
        top = s0.topk(k, 1).indices
        if self.training:                                  # keep the true streamer in the list
            tg = b["tgt"].view(T * Q, 1)
            miss = ~(top == tg).any(1, keepdim=True)
            top = torch.where(miss & (torch.arange(k, device=top.device) == k - 1), tg, top)
        cand = b["cand"].unsqueeze(1).expand(T, Q, C).reshape(T * Q, C).gather(1, top)
        e = self.emb(cand)
        if CAND_TI:
            e = e + self.tint(ti.gather(1, top))
        am = (s0.gather(1, top) > -1e8)[:, None, None, :]
        am = am | torch.eye(k, dtype=torch.bool, device=s0.device)[None, None]
        out = self.cand_block(self.drop(e), am)
        s1 = s0.gather(1, top) + (self.cproj(out) * h.unsqueeze(1)).sum(-1)
        return s0, s1, top

    def forward(self, b):
        T, Q = b["hist"].shape[:2]
        s0, s1, top = self.scores(b)
        # candidates outside the top K keep their pre-rank score, shifted below
        base = s0 - 1e4
        return base.scatter(1, top, s1).view(T, Q, -1)

    def loss(self, b):
        T, Q = b["hist"].shape[:2]
        s0, s1, top = self.scores(b)
        m = b["qmask"].view(-1)
        tg = b["tgt"].view(-1)
        pos = (top == tg[:, None]).float().argmax(1)
        return F.cross_entropy(s0[m], tg[m]) + F.cross_entropy(s1[m], pos[m])


class DIN(Base):
    """Target attention: each candidate attends over the history records."""
    NEG = 64

    def __init__(self, n_items, p=32, **k):
        super().__init__(n_items, **k)
        self.hp, self.cp = nn.Linear(self.d, p), nn.Linear(self.d, p)
        self.att = nn.Sequential(nn.Linear(4 * p, 32), nn.GELU(), nn.Linear(32, 1))
        self.fin = nn.Sequential(nn.Linear(4 * self.d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def pair(self, b, cand):
        """Score [N, K] candidate ids for N = T*Q queries."""
        x, mask = self.inputs(b)                                        # [N, L, d]
        ce = self.emb(cand)                                             # [N, K, d]
        hq, cq = self.hp(x).unsqueeze(1), self.cp(ce).unsqueeze(2)      # [N,1,L,p] [N,K,1,p]
        hq, cq = hq.expand(-1, cand.shape[1], -1, -1), cq.expand(-1, -1, L, -1)
        a = self.att(torch.cat([hq, cq, hq * cq, hq - cq], -1)).squeeze(-1)
        a = torch.sigmoid(a) * mask.unsqueeze(1)
        v = torch.bmm(a, x)                                             # [N, K, d]
        s = self.fin(torch.cat([ce, v, v * ce, (x.sum(1, keepdim=True) / L).expand(-1, cand.shape[1], -1)], -1)).squeeze(-1)
        return s + self.bias[cand]

    def forward(self, b, chunk=96):
        T, Q = b["hist"].shape[:2]
        C = b["cand"].shape[1]
        out = []
        for k in range(0, T * Q, chunk):
            sub = {"hist": b["hist"].view(T * Q, 1, L)[k:k + chunk], "gap": b["gap"].view(T * Q, 1, L)[k:k + chunk]}
            cand = b["cand"].unsqueeze(1).expand(T, Q, C).reshape(T * Q, C)[k:k + chunk]
            out.append(self.pair(sub, cand))
        return torch.cat(out).view(T, Q, C)

    def loss(self, b):
        T, Q = b["hist"].shape[:2]
        N = T * Q
        live = b["cmask"].sum(1).long()                                 # live count per block
        live = live.unsqueeze(1).expand(T, Q).reshape(N)
        r = (torch.rand(N, self.NEG, device=live.device) * live[:, None]).long()
        allc = b["cand"].unsqueeze(1).expand(T, Q, b["cand"].shape[1]).reshape(N, -1)
        tg = b["tgt"].view(N, 1)
        col = torch.cat([tg, r], 1)
        s = self.pair(b, allc.gather(1, col))
        s[:, 1:] = s[:, 1:].masked_fill(r == tg, -1e9)                  # drop accidental positives
        m = b["qmask"].view(-1)
        return F.cross_entropy(s[m], torch.zeros_like(tg[:, 0])[m])


class LightGCN(nn.Module):
    """User-item graph convolution on train_main; static user embedding."""
    def __init__(self, n_items, n_users, edges, d=64, layers=2):
        super().__init__()
        self.n_items, self.n_users, self.layers = n_items, n_users, layers
        self.u, self.i = nn.Embedding(n_users, d), nn.Embedding(n_items + 1, d)
        nn.init.normal_(self.u.weight, std=0.1)
        nn.init.normal_(self.i.weight, std=0.1)
        self.bias = nn.Parameter(torch.zeros(n_items + 1))
        eu, ei = edges
        deg_u = np.bincount(eu, minlength=n_users)
        deg_i = np.bincount(ei, minlength=n_items)
        w = 1 / np.sqrt(deg_u[eu] * deg_i[ei])
        self.register_buffer("eu", torch.as_tensor(eu))
        self.register_buffer("ei", torch.as_tensor(ei))
        self.register_buffer("w", torch.as_tensor(w, dtype=torch.float32))
        self.cache = None

    def propagate(self):
        u, i = self.u.weight, self.i.weight
        su, si = u, i
        for _ in range(self.layers):
            nu = torch.zeros_like(u).index_add(0, self.eu, i[self.ei] * self.w[:, None])
            ni = torch.zeros_like(i).index_add(0, self.ei, u[self.eu] * self.w[:, None])
            u, i = nu, ni
            su, si = su + u, si + i
        return su / (self.layers + 1), si / (self.layers + 1)

    def forward(self, b):
        u, i = self.propagate() if self.training or self.cache is None else self.cache
        T, Q = b["hist"].shape[:2]
        hu = u[b["user"].view(-1)].view(T, Q, -1)
        s = torch.bmm(hu, i[b["cand"]].transpose(1, 2))
        return s + self.bias[b["cand"]].unsqueeze(1)

    def loss(self, b):
        s = self.forward(b).masked_fill(~b["cmask"].unsqueeze(1), -1e9)
        m = b["qmask"]
        return F.cross_entropy(s[m], b["tgt"][m])
