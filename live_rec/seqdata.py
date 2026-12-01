"""Fixed-length histories for every interaction, and time-grouped batches.

A batch holds T blocks; each block has up to Q queries that share one start
step, so they share one candidate set (all streamers live at that step) and the
softmax loss runs over the whole live set.
"""
import numpy as np
import torch
from numba import njit, prange

import os
L = int(os.environ.get("HIST_LEN", "32"))  # history length (32 = window chosen with REP); ablations override it


@njit(parallel=True)
def _fill(user_start, user, item, start, hist_end, ptr, live, H, S, P, pad):
    for r in prange(len(item)):
        a, e = user_start[user[r]], hist_end[r]
        n = min(L, e - a)
        t = start[r]
        for k in range(n):
            j = e - n + k
            H[r, L - n + k] = item[j]
            S[r, L - n + k] = start[j]
            lo, hi = ptr[t], ptr[t + 1]
            base = lo
            while lo < hi:
                m = (lo + hi) // 2
                if live[m] < item[j]:
                    lo = m + 1
                else:
                    hi = m
            P[r, L - n + k] = lo - base if lo < ptr[t + 1] and live[lo] == item[j] else -1


class SeqData:
    def __init__(self, data):
        self.data, n = data, len(data.item)
        self.pad = data.n_items
        self.H = np.full((n, L), self.pad, np.int32)
        self.S = np.zeros((n, L), np.int32)
        self.P = np.full((n, L), -1, np.int32)   # position in the live list, -1 = not live
        _fill(data.user_start, data.user, data.item, data.start, data.hist_end,
              data.live_ptr, data.live_items, self.H, self.S, self.P, self.pad)
        # position of the true streamer in its step's live list
        lo = data.live_ptr[data.start]
        key = data.start * (data.n_items + 1) + data.item
        live_key = np.repeat(np.arange(len(data.live_ptr) - 1), np.diff(data.live_ptr)) * (data.n_items + 1) + data.live_items
        pos = np.searchsorted(live_key, key)
        assert np.array_equal(live_key[pos], key)
        self.tgt = (pos - lo).astype(np.int64)

    def blocks(self, rows, rng, q=128):
        rows = rows[np.argsort(self.data.start[rows] + 1e-7 * rng.random(len(rows)), kind="stable")]
        ts, first = np.unique(self.data.start[rows], return_index=True)
        out = []
        for part in np.split(rows, first[1:]):
            part = rng.permutation(part)
            out += [part[k:k + q] for k in range(0, len(part), q)]
        rng.shuffle(out)
        return out

    def batch(self, blocks, device):
        """Pad T blocks to [T, Q] queries and [T, C] candidates."""
        d = self.data
        T, Q = len(blocks), 128                  # fixed shapes: MPS caches one graph per shape
        steps = np.array([d.start[b[0]] for b in blocks])
        C = int((d.live_ptr[steps + 1] - d.live_ptr[steps]).max())
        C = -(-C // 256) * 256
        rows, qm = np.zeros((T, Q), np.int64), np.zeros((T, Q), bool)
        cand, cm = np.full((T, C), self.pad, np.int64), np.zeros((T, C), bool)
        for k, b in enumerate(blocks):
            rows[k, :len(b)], qm[k, :len(b)] = b, True
            live = d.live(steps[k])
            cand[k, :len(live)], cm[k, :len(live)] = live, True
        f = rows.ravel()
        hs = self.S[f].reshape(T, Q, L)
        H = self.H[f].reshape(T, Q, L)
        g = np.maximum(steps[:, None, None] - hs, 1)
        bucket = np.minimum((np.log(g) / np.log(1.25)).astype(np.int64), 39)
        t = lambda a: torch.as_tensor(a, device=device)
        return dict(user=t(d.user[f].reshape(T, Q)), hist=t(H.astype(np.int64)), gap=t(bucket), hpos=t(self.P[f].reshape(T, Q, L).astype(np.int64)),
                    cand=t(cand), cmask=t(cm), qmask=t(qm), tgt=t(self.tgt[f].reshape(T, Q)), rows=rows)
