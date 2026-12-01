"""REP, POP and MF-BPR. Everything learned uses train_main rows only."""
import numpy as np
from numba import njit

from .data import SPLITS


# ---------------------------------------------------------------- REP and POP
def rep_scorer(data, window=None, fallback=None):
    """Personal history: count in the last `window` records, most recent first.

    Streamers outside the history are not recommended unless `fallback` (a
    score per item in [0, 1)) is given to fill the list.
    """
    def scorer(t, rows, cands):
        out = np.full((len(rows), len(cands)), -np.inf)
        if fallback is not None:
            out[:] = fallback(t, cands) - 2.0
        for k, r in enumerate(rows):
            end, a = data.hist_end[r], data.user_start[data.user[r]]
            if window is not None:
                a = max(a, end - window)
            h = data.item[a:end]
            if not len(h):
                continue
            c = np.searchsorted(cands, h)
            ok = c < len(cands)
            ok[ok] = cands[c[ok]] == h[ok]
            c, pos = c[ok], np.flatnonzero(ok)
            cnt = np.bincount(c, minlength=len(cands))
            last = np.zeros(len(cands))
            last[c] = pos + 1                       # later position overwrites
            seen = cnt > 0
            out[k, seen] = cnt[seen] + last[seen] / (len(h) + 2)
        return out
    return scorer


def pop_counts(data):
    return np.bincount(data.item[data.rows("train_main")], minlength=data.n_items)


def pop_scorer(data):
    """Number of train_main interactions (the paper's POP)."""
    cnt = pop_counts(data)
    return lambda t, rows, cands: np.broadcast_to(cnt[cands], (len(rows), len(cands)))


def live_viewers_before(data):
    """Viewers at t who were already watching, so the query row is not counted."""
    cache = {}

    def get(t, cands):
        if t not in cache:
            m = (data.start < t) & (data.stop > t)
            cache[t] = np.bincount(data.item[m], minlength=data.n_items)
        return cache[t][cands]
    return get


def pop_live_scorer(data):
    view = live_viewers_before(data)
    return lambda t, rows, cands: np.broadcast_to(view(t, cands), (len(rows), len(cands)))


# ------------------------------------------------------------ MF-BPR
@njit(fastmath=True)
def _epoch(order, U, I, T, P, Q, B, ptr, live, n_items, lr, reg, live_neg, seed):
    """One SGD epoch of BPR. score = <P_u,Q_i> + B_i."""
    np.random.seed(seed)
    d = P.shape[1]
    for k in order:
        u, i, t = U[k], I[k], T[k]
        if live_neg:
            a, b = ptr[t], ptr[t + 1]
            if b - a < 2:
                continue
            j = live[np.random.randint(a, b)]
        else:
            j = np.random.randint(0, n_items)
        while j == i:
            j = live[np.random.randint(ptr[t], ptr[t + 1])] if live_neg else np.random.randint(0, n_items)
        x = B[i] - B[j]
        for f in range(d):
            x += P[u, f] * (Q[i, f] - Q[j, f])
        g = 1.0 / (1.0 + np.exp(x))
        B[i] += lr * (g - reg * B[i])
        B[j] += lr * (-g - reg * B[j])
        for f in range(d):
            pu, qi, qj = P[u, f], Q[i, f], Q[j, f]
            P[u, f] += lr * (g * (qi - qj) - reg * pu)
            Q[i, f] += lr * (g * pu - reg * qi)
            Q[j, f] += lr * (-g * pu - reg * qj)


class BPR:
    """MF-BPR with negatives drawn from the live streamers (or uniformly)."""

    def __init__(self, data, dim=64, lr=0.05, reg=0.01, live_neg=True, seed=0):
        self.data, self.lr, self.reg, self.live_neg = data, lr, reg, live_neg
        rng = np.random.default_rng(seed)
        mk = lambda n: rng.normal(0, 0.05, (n, dim)).astype(np.float32)
        self.P, self.Q = mk(data.n_users), mk(data.n_items)
        self.B = np.zeros(data.n_items, np.float32)
        rng.normal(size=(2 * data.n_items, dim))   # keeps the random stream of the reported run
        self.rng, self.n_epochs = rng, 0
        self.tr = data.rows("train_main")
        self.known_user = np.zeros(data.n_users, bool)
        self.known_user[data.user[self.tr]] = True
        self.known_item = np.zeros(data.n_items, bool)
        self.known_item[data.item[self.tr]] = True

    def epoch(self):
        d, tr = self.data, self.tr
        _epoch(self.rng.permutation(len(tr)), d.user[tr], d.item[tr], d.start[tr], self.P, self.Q, self.B,
               d.live_ptr, d.live_items, d.n_items, self.lr, self.reg, self.live_neg, self.n_epochs)
        self.n_epochs += 1

    def scorer(self):
        d = self.data
        bmin = self.B[self.known_item].min()
        def f(t, rows, cands):
            u = d.user[rows]
            ok = self.known_item[cands]
            base = np.where(ok, self.B[cands], bmin)      # unseen item: least popular
            s = np.zeros((len(rows), len(cands)), np.float32) + base
            pu = np.where(self.known_user[u][:, None], self.P[u], 0)
            s[:, ok] += pu @ self.Q[cands[ok]].T
            return s
        return f
