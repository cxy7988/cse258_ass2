"""Rebuild trained base models and score every (query, live streamer) pair."""
import os
import numpy as np
import scipy.sparse as sp
import torch

from . import data as D, models as M
from .baselines import BPR

CKPT = D.ROOT / "results/ckpt"
TORCH = ["SASRec", "GRU4Rec", "NARM", "FMLP-Rec", "RepeatNet", "LiveRec", "DIN", "LightGCN"]
BASE = TORCH + ["MF-BPR"]


def edges(d):
    tr = d.rows("train_main")
    X = sp.csr_matrix((np.ones(len(tr), np.float32), (d.user[tr], d.item[tr])), shape=(d.n_users, d.n_items))
    X = X.tocoo()   # keeps repeated (user, item) edges, as in training
    return X.row.astype(np.int64), X.col.astype(np.int64)


def build(name, d, **kw):
    n = d.n_items
    if name == "LightGCN":
        return M.LightGCN(n, d.n_users, edges(d), **kw)
    cls = {"GRU4Rec": M.GRU4Rec, "NARM": M.NARM, "SASRec": M.SASRec, "FMLP-Rec": M.FMLP,
           "RepeatNet": M.RepeatNet, "LiveRec": M.LiveRec, "DIN": M.DIN}[name]
    return cls(n, **kw)


def torch_scorer(m, sd, dev):
    @torch.no_grad()
    def f(t, rows, cands):
        m.eval()
        out = []
        for k in range(0, len(rows), 128):
            b = sd.batch([rows[k:k + 128]], dev)
            s = m(b)[0, :len(rows[k:k + 128]), :len(cands)]
            if isinstance(m, M.LiveRec):
                s = fix_liverec(s)
            out.append(s.float().cpu().numpy())
        return np.concatenate(out)
    return f


def fix_liverec(s):
    """Candidates outside the top K carry s0 - 1e4; bring them just below."""
    out = s < -5e3
    s0 = s + 1e4                                          # pre-rank score of the outsiders
    top_min = torch.where(out, torch.full_like(s, float("inf")), s).amin(1, keepdim=True)
    s0max = torch.where(out, s0, torch.full_like(s, -float("inf"))).amax(1, keepdim=True)
    return torch.where(out, top_min - 1 + 0.05 * (s0 - s0max), s)


def load_scorer(name, d, sd, dev):
    """Scorer f(t, rows, cands) for a trained base model."""
    if name == "MF-BPR":
        m = BPR(d, 128, 0.05, 0.001, live_neg=True)
        if os.path.exists(CKPT / "MF-BPR.npz"):
            z = np.load(CKPT / "MF-BPR.npz")
            m.P, m.Q, m.B = (z[k] for k in "PQB")
        else:
            for _ in range(150):
                m.epoch()
            np.savez_compressed(CKPT / "MF-BPR.npz", P=m.P, Q=m.Q, B=m.B)
        return m.scorer()
    state = torch.load(CKPT / f"{name}.pt", map_location="cpu")
    if name == "LightGCN":                       # use the graph stored with the model
        n = d.n_items
        m = M.LightGCN(n, d.n_users, (state["eu"].numpy(), state["ei"].numpy()))
    else:
        m = build(name, d)
    m.load_state_dict(state)
    m = m.to(dev)
    if name == "LightGCN":
        m.eval()
        with torch.no_grad():
            m.cache = m.propagate()
    return torch_scorer(m, sd, dev)
