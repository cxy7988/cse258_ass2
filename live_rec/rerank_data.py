"""Candidate pools and features for the reranker.

Pool of a query = top-N live streamers by the fused base score, plus the live
streamers in the user's last 32 history records. Features deliberately avoid
anything that depends on who is watching at t (live viewers, streaks, recent
starts): in this dataset a streamer may be "live" only through the query user's
own record, so such features would leak the answer. They are added back only in
an ablation.
"""
import json
import numpy as np
from numba import njit, prange

from . import data as D, stack as S

N = 60
HOUR = 6  # steps per hour bin of the day, 144 steps per day


@njit(parallel=True, cache=True)
def _pool(fused, off, hpos, n, cap):
    """positions (relative to the live list) kept per query; returns counts too"""
    Q = len(off) - 1
    out = np.full((Q, cap), -1, np.int32)
    cnt = np.zeros(Q, np.int32)
    for q in prange(Q):
        a, b = off[q], off[q + 1]
        c = b - a
        keep = np.zeros(c, np.bool_)
        o = np.argsort(-fused[a:b], kind="mergesort")
        for k in range(min(n, c)):
            keep[o[k]] = True
        for j in range(hpos.shape[1]):
            if hpos[q, j] >= 0:
                keep[hpos[q, j]] = True
        m = 0
        for k in range(c):
            if keep[k] and m < cap:
                out[q, m] = k
                m += 1
        cnt[q] = m
    return out, cnt


@njit(parallel=True, cache=True)
def _hist(rows, item, start, stop, user_start, user, hist_end, pool_off, pool_item, t, L, out):
    """per pool pair: cnt_L, cnt_all, gap since last (steps), last position, count in
    the last 144 steps, summed watch time, last watch time."""
    for q in prange(len(rows)):
        r = rows[q]
        a, e = user_start[user[r]], hist_end[r]
        p0, p1 = pool_off[q], pool_off[q + 1]
        ids = pool_item[p0:p1]
        for k in range(p0, p1):
            for j in range(7):
                out[k, j] = 0
            out[k, 2] = 99999
            out[k, 3] = 999
        n = e - a
        for j in range(a, e):
            lo, hi = 0, len(ids)
            x = item[j]
            while lo < hi:
                m = (lo + hi) // 2
                if ids[m] < x:
                    lo = m + 1
                else:
                    hi = m
            if lo < len(ids) and ids[lo] == x:
                k = p0 + lo
                out[k, 1] += 1
                if j >= e - L:
                    out[k, 0] += 1
                if t[q] - start[j] <= 144:
                    out[k, 4] += 1
                d = stop[j] - start[j]
                if stop[j] > t[q]:                # still running at t: only count what is known
                    d = t[q] - start[j]
                out[k, 5] += d
                out[k, 2] = t[q] - start[j]       # later records overwrite
                out[k, 6] = d
                out[k, 3] = e - 1 - j             # 0 = most recent history record
    return out


def hour_affinity(d):
    tr = d.rows("train_main")
    h = (d.start[tr] % 144) // HOUR
    C = np.zeros((d.n_items, 144 // HOUR), np.float32)
    np.add.at(C, (d.item[tr], h), 1)
    tot = C.sum(1, keepdims=True)
    p = np.log((C + 0.5) / (tot + 12.0))
    base = np.log((np.bincount(h, minlength=144 // HOUR) + 1) / (len(tr) + 1))
    return p - base[None], tot[:, 0]


def recent_and_live(d, lo=5400):
    """Leaky extras for the ablation: live viewers before t, streak up to t-1 and
    number of starts in the last 6 / 144 steps. Keyed by (step, item)."""
    from .data import N_STEPS
    n_items = d.n_items
    m = (d.start < N_STEPS) & (d.stop > lo)
    dur = np.maximum(d.stop[m] - d.start[m] - 1, 0)
    st = np.repeat(d.start[m] + 1, dur) + (np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur))
    it = np.repeat(d.item[m], dur)
    k = st * n_items + it
    uk, c = np.unique(k, return_counts=True)
    return {"viewers_keys": uk, "viewers": c.astype(np.float32)}


class Builder:
    def __init__(self, d, sd, names, fusion_json=None):
        self.d, self.sd, self.names = d, sd, names
        self.aff, self.tot = hour_affinity(d)
        self.train_pop = np.log1p(np.bincount(d.item[d.rows("train_main")], minlength=d.n_items)).astype(np.float32)
        self.fus = json.load(open(D.ROOT / "results/fusion.json")) if fusion_json is None else fusion_json
        self.leaky = recent_and_live(d)

    def fused(self, F, off):
        z = {n: S.znorm(np.asarray(F[n]), off) for n in self.names}
        lr = {n: S.logrank(np.asarray(F[n]), off) for n in self.names}
        fw, g = self.fus["weights"], self.fus["greedy"]
        fz = [x for n in g for x in (z[n], lr[n])]
        flat = sum(float(w) * f for w, f in zip(fw, fz)).astype(np.float32)
        return flat, z, lr

    def build(self, split, leaky=False):
        d, sd = self.d, self.sd
        ix, F = S.load(split, self.names)
        rows, off, gt = ix["rows"], ix["off"], ix["gt"]
        Q = len(rows)
        t = d.start[rows]
        fused, z, lr = self.fused(F, off)
        pool, cnt = _pool(fused, off, sd.P[rows].astype(np.int64), N, 200)
        poff = np.r_[0, np.cumsum(cnt)].astype(np.int64)
        qq = np.repeat(np.arange(Q), cnt)
        rel = pool[pool >= 0]
        abs_ = off[qq] + rel
        base = d.live_ptr[t]
        items = d.live_items[base[qq] + rel]
        gt_hit = (rel == gt[qq])
        # position of the truth inside the pool, or -1
        tgt = np.full(Q, -1, np.int64)
        hit = np.flatnonzero(gt_hit)
        tgt[qq[hit]] = hit - poff[qq[hit]]
        feats, names = [], []
        for n in self.names:
            feats += [z[n][abs_], lr[n][abs_]]
            names += [f"{n}_z", f"{n}_logrank"]
        frank = S.logrank(fused, off)
        feats += [fused[abs_], frank[abs_]]
        names += ["fused", "fused_logrank"]
        H = np.empty((len(rel), 7), np.float32)
        _hist(rows, d.item, d.start, d.stop, d.user_start, d.user, d.hist_end, poff, items, t, 32, H)
        g = H[:, 2]
        feats += [H[:, 0], H[:, 1], np.log1p(np.where(g > 9e4, 1e4, g)), np.where(g > 9e4, 40, np.minimum(H[:, 3], 40)), H[:, 4], np.log1p(H[:, 5]), np.log1p(H[:, 6]),
                  (H[:, 3] == 0).astype(np.float32), (H[:, 1] > 0).astype(np.float32)]
        names += ["hist_cnt32", "hist_cnt_all", "hist_gap", "hist_lastpos", "hist_cnt_day", "hist_dur", "hist_lastdur", "is_last_item", "is_repeat"]
        feats.append(self.train_pop[items]); names.append("train_pop")
        hb = (t // HOUR) % (144 // HOUR)
        feats.append(self.aff[items, hb[qq]]); names.append("hour_affinity")
        nh = d.hist_end[rows] - d.user_start[d.user[rows]]
        feats.append(np.log1p(nh)[qq].astype(np.float32)); names.append("user_hist_len")
        prev_gap = np.where(nh > 0, t - d.start[np.maximum(d.hist_end[rows] - 1, 0)], 9999)
        feats.append(np.log1p(prev_gap)[qq].astype(np.float32)); names.append("user_gap")
        hour = 2 * np.pi * (t % 144) / 144
        feats += [np.sin(hour)[qq].astype(np.float32), np.cos(hour)[qq].astype(np.float32)]
        names += ["hour_sin", "hour_cos"]
        if leaky:
            lk = self.leaky
            key = t[qq] * d.n_items + items
            p = np.searchsorted(lk["viewers_keys"], key)
            ok = p < len(lk["viewers_keys"])
            ok[ok] = lk["viewers_keys"][p[ok]] == key[ok]
            v = np.zeros(len(rel), np.float32)
            v[ok] = lk["viewers"][p[ok]]
            feats += [np.log1p(v), (v == 0).astype(np.float32)]
            names += ["viewers_before", "viewers_before_zero"]
        X = np.stack([np.asarray(f, np.float32) for f in feats], 1)
        return {"X": X, "poff": poff, "tgt": tgt, "names": names, "rows": rows, "ix": ix, "rel": rel, "items": items}
