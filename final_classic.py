"""Evaluate FPMC, TF-IDF and Jaccard with the settings fixed on val
(results/chosen_classic.json). Ranking follows final_eval.py: FPMC like the other
base models, TF-IDF and Jaccard like the POP / REP baselines (random ties).

usage: python final_classic.py val    # must reproduce the tuning numbers
       python final_classic.py test   # run once
"""
import json, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np, pandas as pd
from live_rec import classic as C, data as D, evaluation as E, stack as S

split = sys.argv[1]
assert split in ("val", "test")
RES = D.ROOT / "results"
out = RES / f"final_{split}_classic.csv"
if split == "test" and out.exists():
    sys.exit(f"{out.name} already exists; the test split is meant to be used once")

d = D.load()
cfg = json.load(open(RES / "chosen_classic.json"))
old = np.load(RES / f"final_{split}_ranks.npz")          # same queries and order as the published results
rows, rep = old["rows"], old["rep"]
ix = {k: v for k, v in np.load(RES / f"scores/{split}/index.npz").items()}
assert np.array_equal(ix["rows"], rows) and np.array_equal(ix["rep"], rep)
order = d.rows(split)
last = dict(zip(order, E.last_per_user(d, order)))
slices = {"all": np.ones(len(rows), bool), "last_per_user": np.array([last[r] for r in rows]),
          "seen_by_others": ~ix["self_only"]}

# ---- models
f = cfg["FPMC"]
m = C.FPMC(d, int(f["dim"]), f["lr"], f["reg"], f["live_neg"])
ck = RES / "ckpt/FPMC.npz"
if ck.exists():
    z = np.load(ck)
    m.P, m.Q, m.B, m.M, m.N = (z[k] for k in "PQBMN")
else:
    for _ in range(int(f["epoch"])):
        m.epoch()
    np.savez_compressed(ck, P=m.P, Q=m.Q, B=m.B, M=m.M, N=m.N)
scorers = {"FPMC": m.scorer()}
for name, sim in (("TF-IDF", C.tfidf_sim), ("Jaccard", C.jaccard_sim)):
    c = cfg[name]
    scorers[name] = C.sim_scorer(d, C.top_k(sim(d), c["k"] or None), c["mode"], 32, C.item_idf(d) if c["weight"] == "idf" else None)

ranks = {}
t = d.start[rows]
ts, first = np.unique(t, return_index=True)
for name, sc in scorers.items():
    if name == "FPMC":                                    # base-model convention: ties count against the truth
        flat = np.empty(ix["off"][-1], np.float32)
        for tt, a, b in zip(ts, first, np.r_[first[1:], len(rows)]):
            flat[ix["off"][a]:ix["off"][b]] = sc(tt, rows[a:b], d.live(tt)).ravel()
        ranks[name] = S.ranks(flat, ix)
    else:
        ranks[name] = E.rank_queries(d, rows, sc)

res = pd.DataFrame([{"model": n, "slice": s, **E.metrics(r, rep, k)} for n, r in ranks.items() for s, k in slices.items()])
res.to_csv(out, index=False)
np.savez_compressed(RES / f"final_{split}_classic_ranks.npz", rows=rows, rep=rep, **{f"rank__{n}": r for n, r in ranks.items()})

# ---- paired bootstrap over users, as in final_eval.py
ref = {n: old[f"rank__{n}"] for n in ("REP (last 32)", "REP (full history)", "MF-BPR", "LiveRec")}
rng = np.random.default_rng(0)
u, inv = np.unique(d.user[rows], return_inverse=True)
cnt = np.bincount(inv).astype(float)
W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=1000).astype(float)


def per_user(r, k):
    return np.bincount(inv, np.where(r <= 10, 1 / np.log2(r + 1), 0) if k == "NDCG@10" else (r <= 10).astype(float))


bo = []
for a in ranks:
    for b in ref:
        for k in ("NDCG@10", "Hit@10"):
            diff = per_user(ranks[a], k) - per_user(ref[b], k)
            g = (W @ diff) / (W @ cnt)
            bo.append({"a": a, "b": b, "metric": k, "diff": diff.sum() / cnt.sum(), "lo95": np.percentile(g, 2.5), "hi95": np.percentile(g, 97.5)})
pd.DataFrame(bo).to_csv(RES / f"final_{split}_classic_bootstrap.csv", index=False)
pd.set_option("display.width", 200)
for s in slices:
    print(f"\n== {split} / {s}\n" + res[res.slice == s][["model"] + E.METRICS + ["n", "rep_share"]].round(4).to_string(index=False))
print(pd.DataFrame(bo).round(4).to_string(index=False))
if split == "val":                                        # must agree with the tuning runs
    for n in scorers:
        g, h = res[(res.model == n) & (res.slice == "all")]["NDCG@10"].iloc[0], cfg[n]["NDCG@10"]
        print(n, f"tuning {h:.5f} vs now {g:.5f}")
        assert abs(g - h) < 5e-4, n
    for n in ("MF-BPR", "LiveRec"):                       # published ranks must come out of the same code path
        flat = np.load(RES / f"scores/val/{n}.npy", mmap_mode="r")
        assert np.array_equal(S.ranks(np.asarray(flat), ix), old[f"rank__{n}"]), n
    print("published MF-BPR / LiveRec val ranks reproduced")
print("FINAL_DONE", flush=True)
