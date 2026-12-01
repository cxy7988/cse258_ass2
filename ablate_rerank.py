"""Rerank ablations with LambdaRank on val (feature groups, leaky features, pool size)."""
import json, os, sys, time
import numpy as np, pandas as pd
import rerank_models as R
from live_rec import rerank_data as RD, stack as S

base = json.load(open(R.OUT.parent / "rerank_base.json"))
t0 = time.time()
sets = R.load_sets(base, leaky=True)
tr, va = sets["rerank"], sets["val"]
names = tr["names"]
print("built", tr["X"].shape, f"{time.time()-t0:.0f}s", flush=True)

GROUPS = {
    "base scores": [n for n in names if (n.endswith("_z") or n.endswith("_logrank")) and not n.startswith("fused")],
    "fused score": ["fused", "fused_logrank"],
    "user-item history": [n for n in names if n.startswith("hist_") or n in ("is_last_item", "is_repeat")],
    "item static": ["train_pop", "hour_affinity"],
    "user/context": ["user_hist_len", "user_gap", "hour_sin", "hour_cos"],
}
LEAKY = ["viewers_before", "viewers_before_zero"]


def sub(B, cols):
    ix = [B["names"].index(c) for c in cols]
    return {**B, "X": B["X"][:, ix], "names": cols}


def evaluate(cols, label):
    A, V = sub(tr, cols), sub(va, cols)
    t0 = time.time()
    m = R.Lgb("lambdarank").fit(A, V)
    p = m.predict(V)
    mt, r = R.pool_metric(p, V)
    so = V["ix"]["self_only"]
    mt2 = S.metric(r, V["ix"], ~so)
    rows.append({"ablation": label, "n_features": len(cols), **mt, **{f"seen_by_others_{k}": v for k, v in mt2.items()}, "sec": time.time() - t0})
    print(label, {k: round(float(v), 4) for k, v in mt.items()}, "| seen:", round(float(mt2["NDCG@10"]), 4), flush=True)
    pd.DataFrame(rows).to_csv(R.OUT / "ablation.csv", index=False)


rows = []
default = [n for n in names if n not in LEAKY]
evaluate(default, "full (no leaky features)")
for g, cols in GROUPS.items():
    evaluate([c for c in default if c not in cols], f"- {g}")
for g in ("fused score", "base scores"):
    evaluate(GROUPS[g], f"only {g}")
evaluate([c for c in default if c not in GROUPS["base scores"] and c not in GROUPS["fused score"]], "no base model information at all")
evaluate([c for c in names], "+ leaky live-viewer features")
print("pool size", flush=True)
for n in (20, 100):
    RD.N = n
    s = R.load_sets(base)
    tr, va = s["rerank"], s["val"]
    pool_recall = (va["tgt"] >= 0).mean()
    evaluate([c for c in va["names"] if c not in LEAKY], f"pool size N={n} (val recall {pool_recall:.4f})")
print("DONE", flush=True)
