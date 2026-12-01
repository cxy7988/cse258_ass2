"""FPMC, Jaccard and TF-IDF. Learned from train_main rows only, like baselines.py.

Jaccard and TF-IDF are item-item similarities applied to the query's last
`window` history records. FPMC is matrix factorisation plus a factorised
transition from the previous record, trained exactly like MF-BPR.
"""
import numpy as np
import scipy.sparse as sp
from numba import njit, prange


# ---------------------------------------------------------------- similarities
def _self_one(S, n):
    """Set the diagonal to 1, also for streamers without train_main rows."""
    S = S - sp.diags(S.diagonal()) + sp.identity(n, format="csr")
    return S.tocsr().astype(np.float32)


def _matrix(data):
    tr = data.rows("train_main")
    X = sp.coo_matrix((np.ones(len(tr)), (data.user[tr], data.item[tr])), shape=(data.n_users, data.n_items))
    return X.tocsr()                                     # sums repeats: X[u, i] = view count


def jaccard_sim(data):
    """|U_i & U_j| / |U_i | U_j| over the sets of train_main viewers."""
    X = _matrix(data)
    X.data[:] = 1
    n = np.asarray(X.sum(0)).ravel()
    C = (X.T @ X).tocoo()
    S = sp.csr_matrix((C.data / (n[C.row] + n[C.col] - C.data), (C.row, C.col)), shape=C.shape)
    return _self_one(S, data.n_items)


def tfidf_sim(data):
    """Cosine of TF-IDF vectors: a streamer is a document, its viewers are terms.

    tf = sqrt(view count), idf(user) = log(n_streamers / streamers the user watched),
    so a viewer who watches everything says little about a pair of streamers.
    """
    X = _matrix(data)
    df = np.diff(X.indptr)
    idf = np.where(df > 0, np.log(data.n_items / np.maximum(df, 1)), 0)
    W = X.copy()
    W.data = np.sqrt(W.data) * np.repeat(idf, df)
    norm = np.sqrt(np.asarray(W.multiply(W).sum(0)).ravel())
    W = W @ sp.diags(1 / np.where(norm > 0, norm, 1))
    return _self_one((W.T @ W).tocsr(), data.n_items)


def item_idf(data):
    """idf of a streamer over users (documents), for TF-IDF weighted profiles."""
    X = _matrix(data)
    df = np.bincount(X.indices, minlength=data.n_items)
    return np.log(data.n_users / (1 + df)).astype(np.float32)


def top_k(S, k):
    """Keep the k most similar neighbours per streamer (the streamer itself is kept)."""
    if k is None:
        return S
    S = S.tocsr()
    keep = np.zeros(S.nnz, bool)
    for i in range(S.shape[0]):
        a, b = S.indptr[i], S.indptr[i + 1]
        keep[a:b] = True
        if b - a > k + 1:
            o = np.argsort(-S.data[a:b], kind="stable")[k + 1:]
            keep[a + o] = False
    cnt = np.add.reduceat(np.r_[keep, False].astype(np.int64), S.indptr[:-1])
    cnt[np.diff(S.indptr) == 0] = 0
    return sp.csr_matrix((S.data[keep], S.indices[keep], np.r_[0, np.cumsum(cnt)]), shape=S.shape)


@njit(parallel=True, cache=True)
def _sim_scores(rows, cands, item, user, user_start, hist_end, ptr, idx, val, w, window, mode, n_items):
    out = np.zeros((len(rows), len(cands)), np.float32)
    for q in prange(len(rows)):
        r = rows[q]
        e = hist_end[r]
        a = max(user_start[user[r]], e - window)
        acc = np.zeros(n_items, np.float32)
        for k in range(a, e):
            i = item[k]
            if mode != 1:                               # distinct: each streamer once
                dup = False
                for m in range(a, k):
                    if item[m] == i:
                        dup = True
                        break
                if dup:
                    continue
            for p in range(ptr[i], ptr[i + 1]):
                s = val[p] * w[i]
                if mode == 2:
                    acc[idx[p]] = max(acc[idx[p]], s)
                else:
                    acc[idx[p]] += s
        for c in range(len(cands)):
            out[q, c] = acc[cands[c]]
    return out


MODES = {"distinct": 0, "count": 1, "max": 2}


def sim_scorer(data, S, mode="count", window=32, weight=None):
    """Sum (or max) of similarities between a candidate and the last `window` records.

    mode: 'distinct' counts each history streamer once, 'count' once per record.
    """
    w = np.ones(data.n_items, np.float32) if weight is None else weight
    ptr, idx = S.indptr.astype(np.int64), S.indices.astype(np.int64)

    def f(t, rows, cands):
        return _sim_scores(np.asarray(rows), cands, data.item, data.user, data.user_start, data.hist_end,
                           ptr, idx, S.data, w, window, MODES[mode], data.n_items)
    return f


# ---------------------------------------------------------------- FPMC
@njit(fastmath=True)
def _epoch(order, U, I, R, T, P, Q, M, N, B, ptr, live, n_items, lr, reg, live_neg, seed):
    """One SGD epoch of BPR. score = <P_u,Q_i> + <M_prev,N_i> + B_i."""
    np.random.seed(seed)
    d = P.shape[1]
    for k in order:
        u, i, l, t = U[k], I[k], R[k], T[k]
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
        if l >= 0:
            for f in range(d):
                x += M[l, f] * (N[i, f] - N[j, f])
        g = 1.0 / (1.0 + np.exp(x))
        B[i] += lr * (g - reg * B[i])
        B[j] += lr * (-g - reg * B[j])
        for f in range(d):
            pu, qi, qj = P[u, f], Q[i, f], Q[j, f]
            P[u, f] += lr * (g * (qi - qj) - reg * pu)
            Q[i, f] += lr * (g * pu - reg * qi)
            Q[j, f] += lr * (-g * pu - reg * qj)
        if l >= 0:
            for f in range(d):
                ml, ni, nj = M[l, f], N[i, f], N[j, f]
                M[l, f] += lr * (g * (ni - nj) - reg * ml)
                N[i, f] += lr * (g * ml - reg * ni)
                N[j, f] += lr * (-g * ml - reg * nj)


class FPMC:
    """Factorised personalised Markov chain; the basket is the previous record."""

    def __init__(self, data, dim=64, lr=0.05, reg=0.01, live_neg=True, seed=0):
        self.data, self.lr, self.reg, self.live_neg = data, lr, reg, live_neg
        rng = np.random.default_rng(seed)
        mk = lambda n: rng.normal(0, 0.05, (n, dim)).astype(np.float32)
        self.P, self.Q = mk(data.n_users), mk(data.n_items)
        self.B = np.zeros(data.n_items, np.float32)
        self.M, self.N = mk(data.n_items), mk(data.n_items)
        self.rng, self.n_epochs = rng, 0
        self.tr = data.rows("train_main")
        self.known_user = np.zeros(data.n_users, bool)
        self.known_user[data.user[self.tr]] = True
        self.known_item = np.zeros(data.n_items, bool)
        self.known_item[data.item[self.tr]] = True

    def prev(self, rows):
        """Last record that started strictly earlier; -1 when there is none."""
        d = self.data
        e = d.hist_end[rows]
        return np.where(e > d.user_start[d.user[rows]], d.item[np.maximum(e - 1, 0)], -1)

    def epoch(self):
        d, tr = self.data, self.tr
        _epoch(self.rng.permutation(len(tr)), d.user[tr], d.item[tr], self.prev(tr), d.start[tr], self.P, self.Q,
               self.M, self.N, self.B, d.live_ptr, d.live_items, d.n_items, self.lr, self.reg, self.live_neg, self.n_epochs)
        self.n_epochs += 1

    def scorer(self):
        d = self.data
        bmin = self.B[self.known_item].min()

        def f(t, rows, cands):
            u, l = d.user[rows], self.prev(rows)
            ok = self.known_item[cands]
            base = np.where(ok, self.B[cands], bmin)      # unseen item: least popular
            s = np.zeros((len(rows), len(cands)), np.float32) + base
            pu = np.where(self.known_user[u][:, None], self.P[u], 0)
            has = (l >= 0) & self.known_item[np.maximum(l, 0)]
            ml = np.where(has[:, None], self.M[np.maximum(l, 0)], 0)
            c = cands[ok]
            s[:, ok] += pu @ self.Q[c].T + ml @ self.N[c].T
            return s
        return f
