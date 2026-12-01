"""Tune LambdaRank and PRM on val, build a small ensemble, save val predictions."""
import os, sys, time, json
import numpy as np, pandas as pd
import rerank_models as R

base = json.load(open(R.OUT.parent / "rerank_base.json"))
sets = R.load_sets(base)
tr, va = sets["rerank"], sets["val"]
rows, preds = [], {}


def add(name, m):
    t0 = time.time()
    m = m.fit(tr, va)
    p = m.predict(va)
    mt, r = R.pool_metric(p, va)
    rows.append({"model": name, **mt, "sec": time.time() - t0})
    preds[name] = p
    print(name, {k: round(float(v), 4) for k, v in mt.items()}, f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(R.OUT / "val_tuned.csv", index=False)
    np.save(R.OUT / f"val_pred_{name.replace(' ', '_').replace('/', '_')}.npy", p)


for leaves, lr, mind in [(31, 0.05, 200), (63, 0.03, 200), (127, 0.05, 200), (63, 0.05, 50), (63, 0.03, 500)]:
    add(f"LambdaRank L{leaves} lr{lr} md{mind}", R.Lgb("lambdarank", num_leaves=leaves, learning_rate=lr, min_data_in_leaf=mind))
add("LambdaRank truncation30", R.Lgb("lambdarank", num_leaves=63, learning_rate=0.04, lambdarank_truncation_level=30))
add("PRM e20 lr5e-4", R.Nn("prm", epochs=20, lr=5e-4))
add("PRM e20 lr2e-3 bs1024", R.Nn("prm", epochs=20, lr=2e-3, bs=1024))
add("MLP listwise e20", R.Nn("mlp", epochs=20, lr=5e-4))
add("DeepFM e20", R.Nn("deepfm", epochs=20, lr=5e-4))
add("LightGBM binary L127", R.Lgb("binary", num_leaves=127, learning_rate=0.04))
add("PRM e12 default", R.Nn("prm"))

# ensemble: average per-query z-scores of the strongest models by val NDCG
tab = pd.DataFrame(rows).sort_values("NDCG@10", ascending=False)
poff = va["poff"]
q = np.repeat(np.arange(len(poff) - 1), np.diff(poff))


def zq(p):
    n = np.diff(poff)
    mu = np.add.reduceat(p, poff[:-1]) / n
    s = np.sqrt(np.maximum(np.add.reduceat(p * p, poff[:-1]) / n - mu ** 2, 0)) + 1e-6
    return (p - mu[q]) / s[q]


ens = []
for k in (2, 3, 4, 6):
    top = list(tab.model[:k])
    e = sum(zq(preds[n].astype(np.float64)) for n in top)
    mt, _ = R.pool_metric(e, va)
    ens.append({"model": f"mean of top {k}", **mt, "members": " | ".join(top)})
    print(f"ENSEMBLE top{k}", {a: round(float(b), 4) for a, b in mt.items()}, flush=True)
pd.DataFrame(ens).to_csv(R.OUT / "val_ensemble.csv", index=False)
print("DONE", flush=True)
