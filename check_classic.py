"""Brute-force checks of Jaccard, TF-IDF and the FPMC scorer (slow, naive Python)."""
import math
from collections import Counter, defaultdict
import numpy as np
from live_rec import classic as C, data as D

d = D.load()
tr = d.rows("train_main")
assert d.start[tr].max() <= 5715
viewers = defaultdict(Counter)                           # streamer -> {user: views}, train_main only
watched = defaultdict(set)
for u, i in zip(d.user[tr].tolist(), d.item[tr].tolist()):
    viewers[i][u] += 1
    watched[u].add(i)


def jac(i, j):
    if i == j:
        return 1.0
    a, b = set(viewers.get(i, ())), set(viewers.get(j, ()))
    return len(a & b) / len(a | b) if a | b else 0.0


def tfidf(i, j):
    if i == j:
        return 1.0
    def vec(x):
        return {u: math.sqrt(c) * math.log(d.n_items / len(watched[u])) for u, c in viewers.get(x, {}).items()}
    a, b = vec(i), vec(j)
    na, nb = (math.sqrt(sum(v * v for v in x.values())) for x in (a, b))
    return sum(v * b[u] for u, v in a.items() if u in b) / (na * nb) if na and nb else 0.0


SJ, ST = C.jaccard_sim(d), C.tfidf_sim(d)
idf = C.item_idf(d)
for i in (0, 100, 60000):
    assert abs(idf[i] - math.log(d.n_users / (1 + len(viewers.get(i, ()))))) < 1e-4

rng = np.random.default_rng(0)
val = d.rows("val")
for r in rng.choice(val, 25, replace=False):
    t = d.start[r]
    a, e = max(d.user_start[d.user[r]], d.hist_end[r] - 32), d.hist_end[r]
    h = d.item[a:e].tolist()
    assert all(d.start[a:e] < t) and len(h) <= 32
    cands = d.live(t)
    pick = np.unique(np.r_[rng.integers(0, len(cands), 8), np.searchsorted(cands, d.item[r])])
    for S, f, w in ((SJ, jac, None), (ST, tfidf, idf)):
        got = C.sim_scorer(d, S, "count", 32, w)(t, np.array([r]), cands)[0, pick]
        want = [sum(f(i, j) * (1 if w is None else w[i]) for i in h) for j in cands[pick].tolist()]
        assert np.allclose(got, want, rtol=1e-3, atol=1e-4), (r, got, want)
        uniq = C.sim_scorer(d, S, "distinct", 32, w)(t, np.array([r]), cands)[0, pick]
        assert np.allclose(uniq, [sum(f(i, j) * (1 if w is None else w[i]) for i in set(h)) for j in cands[pick].tolist()], rtol=1e-3, atol=1e-4)
print("Jaccard / TF-IDF scores match brute force")

m = C.FPMC(d, 16)
m.epoch()
f = m.scorer()
for r in rng.choice(val, 50, replace=False):
    t, u = d.start[r], d.user[r]
    cands = d.live(t)
    got = f(t, np.array([r]), cands)[0]
    e = d.hist_end[r]
    for c in rng.integers(0, len(cands), 5):
        j = cands[c]
        if not m.known_item[j]:
            continue
        s = float(m.B[j]) + (float(m.P[u] @ m.Q[j]) if m.known_user[u] else 0)
        if e > d.user_start[u] and m.known_item[d.item[e - 1]]:
            assert d.start[e - 1] < t and d.user[e - 1] == u
            s += float(m.M[d.item[e - 1]] @ m.N[j])
        assert abs(got[c] - s) < 1e-4
print("FPMC scores match brute force\nall checks passed")
