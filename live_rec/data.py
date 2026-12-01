"""Load the interactions and build the per-step set of live streamers.

Time is in steps of 10 minutes. A streamer counts as live at step t when at
least one user in the data watches them at t, i.e. start <= t < stop. That is
the only availability signal the dataset offers (same choice as the paper).
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["user", "stream", "streamer", "start", "stop"]
SPLITS = {  # inclusive step ranges from the project brief
    "train_main": (0, 5715),
    "train_rerank": (5716, 5859),
    "val": (5860, 6003),
    "test": (6004, 6147),
}
N_STEPS = 6148


@dataclass
class Data:
    """Interactions sorted by (user, start); ties keep the file order.

    hist_end[r] is the first row of r's user whose start equals r's start, so
    r's history rows[user_start[u]:hist_end[r]] all started strictly earlier.
    """
    user: np.ndarray
    item: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    n_users: int
    n_items: int
    item_names: np.ndarray
    user_start: np.ndarray   # row offset of each user, length n_users + 1
    hist_end: np.ndarray
    live_ptr: np.ndarray     # CSR: live streamers of step t are
    live_items: np.ndarray   # live_items[live_ptr[t]:live_ptr[t + 1]] (sorted)
    live_viewers: np.ndarray  # distinct users watching that streamer at t

    def rows(self, split):
        lo, hi = SPLITS[split]
        return np.flatnonzero((self.start >= lo) & (self.start <= hi))

    def live(self, t):
        return self.live_items[self.live_ptr[t]:self.live_ptr[t + 1]]


def build_live(user, item, start, stop, n_items):
    """Unique (step, streamer) pairs, with the number of distinct viewers."""
    dur = stop - start
    step = np.repeat(start, dur) + (np.arange(dur.sum()) - np.repeat(np.cumsum(dur) - dur, dur))
    key = step.astype(np.int64) * n_items + np.repeat(item, dur)
    uniq = np.repeat(user, dur).astype(np.int64)
    order = np.lexsort((uniq, key))
    key, uniq = key[order], uniq[order]
    first_pair = np.r_[True, (key[1:] != key[:-1]) | (uniq[1:] != uniq[:-1])]
    key = key[first_pair]                       # one row per (step, streamer, user)
    pairs, viewers = np.unique(key, return_counts=True)
    steps, items = pairs // n_items, pairs % n_items
    keep = steps < N_STEPS
    steps, items, viewers = steps[keep], items[keep], viewers[keep]
    ptr = np.searchsorted(steps, np.arange(N_STEPS + 1))
    return ptr, items.astype(np.int64), viewers.astype(np.int64)


def load(path=None):
    path = path or os.environ.get("DATA_FILE") or ROOT / "data" / "100k_a_filtered.csv"
    df = pd.read_csv(path, names=COLS)
    df["user"] = pd.factorize(df.user, sort=True)[0]
    df["item"], names = pd.factorize(df.streamer, sort=True)
    df = df.sort_values(["user", "start"], kind="stable")
    u, i = df.user.to_numpy(np.int64), df.item.to_numpy(np.int64)
    s, e = df.start.to_numpy(np.int64), df.stop.to_numpy(np.int64)
    n_users, n_items = int(u.max()) + 1, len(names)

    new_group = np.r_[True, (u[1:] != u[:-1]) | (s[1:] != s[:-1])]
    hist_end = np.maximum.accumulate(np.where(new_group, np.arange(len(u)), 0))
    ptr, li, lv = build_live(u, i, s, e, n_items)
    return Data(u, i, s, e, n_users, n_items, np.asarray(names),
                np.searchsorted(u, np.arange(n_users + 1)), hist_end, ptr, li, lv)
