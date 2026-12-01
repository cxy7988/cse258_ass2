"""Rank the streamers live at the query's step and score the next streamer.

Every interaction starting in the split is one query. A scorer is
    scorer(t, rows, cands) -> array [len(rows), len(cands)]
where rows are query row numbers sharing start step t, and cands are the live
streamers. A score of -inf means "not recommended" and always counts as a miss.
"""
import numpy as np
import pandas as pd

METRICS = ["Hit@1", "Hit@10", "Hit@10-new", "Hit@10-rep", "NDCG@10"]


def rank_queries(data, rows, scorer, seed=0):
    """Rank (1 = best) of the true streamer. Ties are broken at random."""
    rows = np.asarray(rows)
    rank = np.empty(len(rows), dtype=np.int64)
    order = np.argsort(data.start[rows], kind="stable")
    ts, first = np.unique(data.start[rows][order], return_index=True)
    rng = np.random.default_rng(seed)
    for t, pos in zip(ts, np.split(order, first[1:])):
        cands = data.live(t)
        q = rows[pos]
        sc = np.asarray(scorer(t, q, cands), dtype=np.float64)
        gt = np.searchsorted(cands, data.item[q])
        assert np.array_equal(cands[gt], data.item[q]), "true streamer is not live"
        g = sc[np.arange(len(q)), gt][:, None]
        tie = sc == g
        tie[np.arange(len(q)), gt] = False
        n_tie = tie.sum(1)
        r = 1 + (sc > g).sum(1) + rng.integers(0, n_tie + 1)
        rank[pos] = np.where(np.isneginf(g[:, 0]), 10**6, r)
    return rank


def is_repeat(data, rows, window):
    """True when the streamer occurs in the last `window` history records."""
    rows = np.asarray(rows)
    end = data.hist_end[rows]
    lo = np.maximum(data.user_start[data.user[rows]], end - window)
    return np.array([data.item[r] in data.item[a:b] for r, a, b in zip(rows, lo, end)])


def only_self_evidence(data, rows):
    """True when the query user is the only viewer proving the streamer is live."""
    out = np.empty(len(rows), dtype=bool)
    for k, r in enumerate(rows):
        t = data.start[r]
        a, b = data.live_ptr[t], data.live_ptr[t + 1]
        out[k] = data.live_viewers[a + np.searchsorted(data.live_items[a:b], data.item[r])] == 1
    return out


def last_per_user(data, rows):
    """Mask of each user's final query in the split (the paper's protocol)."""
    u = data.user[rows]
    return np.r_[u[1:] != u[:-1], True]


def metrics(rank, rep, mask=None):
    if mask is not None:
        rank, rep = rank[mask], rep[mask]
    hit10 = rank <= 10
    return {
        "Hit@1": (rank == 1).mean(),
        "Hit@10": hit10.mean(),
        "Hit@10-new": hit10[~rep].mean(),
        "Hit@10-rep": hit10[rep].mean(),
        "NDCG@10": np.where(hit10, 1 / np.log2(rank + 1), 0).mean(),
        "n": len(rank),
        "rep_share": rep.mean(),
    }


class Evaluator:
    """Fixes the queries and the new/rep split so every model is comparable."""

    def __init__(self, data, split, window):
        self.data, self.rows = data, data.rows(split)
        self.rep = is_repeat(data, self.rows, window)
        self.slices = {
            "all": np.ones(len(self.rows), bool),
            "last_per_user": last_per_user(data, self.rows),
            "seen_by_others": ~only_self_evidence(data, self.rows),
        }

    def __call__(self, scorer, name):
        rank = rank_queries(self.data, self.rows, scorer)
        return pd.DataFrame([{"model": name, "slice": s, **metrics(rank, self.rep, m)}
                             for s, m in self.slices.items()])
