"""Final evaluation. Everything (base list, fusion weights, reranker settings) was
fixed beforehand on val; this script only fits the chosen rerankers on train_rerank
(early stop on val) and scores one split.

usage: python final_eval.py val    # dry run, must reproduce the known val numbers
       python final_eval.py test   # run once
"""
import json, os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np, pandas as pd
from live_rec import baselines as B, data as D, evaluation as E, stack as S
import rerank_models as R

split = sys.argv[1]
assert split in ("val", "test")
out = D.ROOT / "results" / f"final_{split}.csv"
if split == "test" and out.exists():
    sys.exit("results/final_test.csv already exists; the test split is meant to be used once")

d = D.load()
base = json.load(open(D.ROOT / "results/rerank_base.json"))
fus = json.load(open(D.ROOT / "results/fusion.json"))
ix, F = S.load(split, base)
rows = ix["rows"]
order = d.rows(split)                                   # user order, for the slices
last = dict(zip(order, E.last_per_user(d, order)))
slices = {"all": np.ones(len(rows), bool),
          "last_per_user": np.array([last[r] for r in rows]),
          "seen_by_others": ~ix["self_only"]}
ranks = {}

# ---- baselines, scored by the evaluator's own ranking (ties broken at random)
for name, sc in {
    "POP": B.pop_scorer(d),
    "POP-live (viewers before t)": B.pop_live_scorer(d),
    "REP (last 32)": B.rep_scorer(d, 32),
    "REP (full history)": B.rep_scorer(d, None),
}.items():
    ranks[name] = E.rank_queries(d, rows, sc)
# ---- base models
for n in base:
    ranks[n] = S.ranks(np.asarray(F[n]), ix)
# ---- fusion with the weights stored earlier
feats = [f(np.asarray(F[n]), ix["off"]) for n in fus["greedy"] for f in (S.znorm, S.logrank)]
ranks["Fusion (5 models)"] = S.ranks(sum(float(w) * x for w, x in zip(fus["weights"], feats)).astype(np.float32), ix)
del feats

# ---- rerankers
sets = R.load_sets(base, splits=("rerank", "val", split) if split != "val" else ("rerank", "val"))
tr, va, te = sets["rerank"], sets["val"], sets[split]
assert np.array_equal(te["rows"], rows)
print("pool recall", (te["tgt"] >= 0).mean(), flush=True)
poff = te["poff"]
q = np.repeat(np.arange(len(poff) - 1), np.diff(poff))


def zq(p):
    p = p.astype(np.float64)
    n = np.diff(poff)
    mu = np.add.reduceat(p, poff[:-1]) / n
    s = np.sqrt(np.maximum(np.add.reduceat(p * p, poff[:-1]) / n - mu ** 2, 0)) + 1e-6
    return (p - mu[q]) / s[q]


preds = {}
for name, m in {
    "Rerank LambdaRank": R.Lgb("lambdarank", num_leaves=63, learning_rate=0.04, lambdarank_truncation_level=30),
    "Rerank PRM": R.Nn("prm"),
    "Rerank PRM (lr5e-4)": R.Nn("prm", epochs=20, lr=5e-4),
}.items():
    preds[name] = m.fit(tr, va).predict(te)
    ranks[name] = R.pool_metric(preds[name], te)[1]
    print("fitted", name, flush=True)
ranks["Rerank ensemble (3)"] = R.pool_metric(sum(zq(p) for p in preds.values()), te)[1]

res = pd.DataFrame([{"model": n, "slice": s, **E.metrics(r, ix["rep"], m)}
                    for n, r in ranks.items() for s, m in slices.items()])
res.to_csv(out, index=False)
np.savez_compressed(D.ROOT / "results" / f"final_{split}_ranks.npz", rows=rows, rep=ix["rep"],
                    **{f"rank__{n}": r for n, r in ranks.items()})

# ---- paired bootstrap over users: NDCG@10 and Hit@10 gaps between neighbours
rng = np.random.default_rng(0)
u, inv = np.unique(d.user[rows], return_inverse=True)
cnt = np.bincount(inv).astype(float)
def per_user(r, k):
    v = np.where(r <= 10, 1 / np.log2(r + 1), 0) if k == "NDCG@10" else (r <= 10).astype(float)
    return np.bincount(inv, v)
pairs = [("Rerank ensemble (3)", "REP (last 32)"), ("Rerank ensemble (3)", "LiveRec"),
         ("Rerank ensemble (3)", "Fusion (5 models)"), ("Fusion (5 models)", "LiveRec"),
         ("Rerank ensemble (3)", "Rerank PRM"), ("Rerank PRM", "Rerank LambdaRank"), ("LiveRec", "REP (last 32)")]
W = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=1000).astype(float)
bo = []
for a, b in pairs:
    for k in ("NDCG@10", "Hit@10"):
        diff = per_user(ranks[a], k) - per_user(ranks[b], k)
        g = (W @ diff) / (W @ cnt)
        bo.append({"a": a, "b": b, "metric": k, "diff": diff.sum() / cnt.sum(),
                   "lo95": np.percentile(g, 2.5), "hi95": np.percentile(g, 97.5)})
pd.DataFrame(bo).to_csv(D.ROOT / "results" / f"final_{split}_bootstrap.csv", index=False)
pd.set_option("display.width", 200)
for s in slices:
    print(f"\n== {split} / {s}")
    print(res[res.slice == s][["model"] + E.METRICS + ["n", "rep_share"]].round(4).to_string(index=False))
print(pd.DataFrame(bo).round(4).to_string(index=False))
print("FINAL_DONE", flush=True)
