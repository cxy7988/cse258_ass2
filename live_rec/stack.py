"""Work with the exported flat scores: ranks, metrics, per-query normalisation."""
import numpy as np
from numba import njit, prange

from . import data as D

METRICS = ["Hit@1", "Hit@10", "Hit@10-new", "Hit@10-rep", "NDCG@10"]
SC = D.ROOT / "results/scores"


def load(split, names):
    z = np.load(SC / split / "index.npz")
    ix = {k: z[k] for k in z.files}
    F = {n: np.load(SC / split / f"{n}.npy", mmap_mode="r") for n in names}
    return ix, F


@njit(parallel=True, cache=True)
def _ranks(s, off, gt):
    n = len(gt)
    r = np.empty(n, np.int64)
    for q in prange(n):
        a, b = off[q], off[q + 1]
        g = s[a + gt[q]]
        c, t = 0, 0
        for k in range(a, b):
            if s[k] > g:
                c += 1
            elif s[k] == g:
                t += 1
        r[q] = 1 + c + (t - 1)          # ties count against the true streamer
    return r


def ranks(flat, ix):
    return _ranks(np.ascontiguousarray(flat), ix["off"], ix["gt"])


def metric(rank, ix, mask=None):
    rep = ix["rep"]
    if mask is not None:
        rank, rep = rank[mask], rep[mask]
    h = rank <= 10
    return {"Hit@1": (rank == 1).mean(), "Hit@10": h.mean(), "Hit@10-new": h[~rep].mean(),
            "Hit@10-rep": h[rep].mean(), "NDCG@10": np.where(h, 1 / np.log2(rank + 1), 0).mean()}


@njit(parallel=True, cache=True)
def _znorm(s, off, out):
    for q in prange(len(off) - 1):
        a, b = off[q], off[q + 1]
        lo = 1e30                                     # replace the "not scored" marker
        for k in range(a, b):
            if s[k] > -500 and s[k] < lo:
                lo = s[k]
        if lo == 1e30:
            lo = 0.0
        m = 0.0
        for k in range(a, b):
            m += s[k] if s[k] > -500 else lo
        m /= b - a
        v = 0.0
        for k in range(a, b):
            x = (s[k] if s[k] > -500 else lo) - m
            v += x * x
        sd = np.sqrt(v / (b - a)) + 1e-6
        for k in range(a, b):
            out[k] = ((s[k] if s[k] > -500 else lo) - m) / sd


def znorm(flat, off):
    out = np.empty(len(flat), np.float32)
    _znorm(np.ascontiguousarray(flat), off, out)
    return out


@njit(parallel=True, cache=True)
def _logrank(s, off, out):
    for q in prange(len(off) - 1):
        a, b = off[q], off[q + 1]
        o = np.argsort(-s[a:b], kind="mergesort")
        for r in range(b - a):
            out[a + o[r]] = np.log2(r + 2)


def logrank(flat, off):
    out = np.empty(len(flat), np.float32)
    _logrank(np.ascontiguousarray(flat).astype(np.float32), off, out)
    return out
