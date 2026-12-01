"""Independent checks of the evaluation code (slow, brute force)."""
import numpy as np
import pandas as pd
from live_rec import data as D, evaluation as E, baselines as B

d = D.load()
for n, (lo, hi) in D.SPLITS.items():
    f = pd.read_csv(D.ROOT / f"data/100k_a_filtered_split/{n}.csv", names=D.COLS)
    assert len(f) == len(d.rows(n)), n
    assert f.start.between(lo, hi).all()
print("split sizes match the files")

# history is strictly earlier and belongs to the same user
r = d.rows("val")
end, a = d.hist_end[r], d.user_start[d.user[r]]
assert (end >= a).all()
for x, e, u0 in zip(r[::500], end[::500], a[::500]):
    assert (d.start[u0:e] < d.start[x]).all() and (d.user[u0:e] == d.user[x]).all()
print("history is strictly earlier")

# live sets by brute force
for t in (0, 2500, 5900, 6100, 6147):
    m = (d.start <= t) & (d.stop > t)
    assert np.array_equal(np.unique(d.item[m]), d.live(t)), t
    cnt = pd.Series(d.user[m]).groupby(d.item[m]).nunique()
    p = slice(d.live_ptr[t], d.live_ptr[t + 1])
    assert np.array_equal(cnt.to_numpy(), d.live_viewers[p])
print("live sets and viewer counts match brute force")

# ranks against a naive sort for a sample of queries
rng = np.random.default_rng(1)
rows = np.sort(rng.choice(r, 300, replace=False))
sc = lambda t, q, c: np.random.default_rng(t).random((len(q), len(c)))
got = E.rank_queries(d, rows, sc)
for t in np.unique(d.start[rows]):
    k = np.flatnonzero(d.start[rows] == t)
    m = sc(t, rows[k], d.live(t))
    for j, kk in enumerate(k):
        o = d.live(t)[np.argsort(-m[j])]
        assert got[kk] == np.flatnonzero(o == d.item[rows[kk]])[0] + 1
print("ranks match naive sort")

# a perfect and an empty scorer
perfect = lambda t, q, c: (c[None, :] == d.item[q][:, None]).astype(float)
assert (E.rank_queries(d, rows, perfect) == 1).all()
none = lambda t, q, c: np.full((len(q), len(c)), -np.inf)
assert (E.rank_queries(d, rows, none) > 10).all()
print("perfect / empty scorers OK")
print("all checks passed")
