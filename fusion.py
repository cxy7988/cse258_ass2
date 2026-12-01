"""Fuse base models. Weights are fitted on the train_rerank split, where the
base models are out of sample, and the model subset is chosen on val.
usage: python fusion.py model1 model2 ...
"""
import itertools, json, sys
import numpy as np, pandas as pd
from live_rec import data as D, stack as S

names = sys.argv[1:]
rng = np.random.default_rng(0)
Z = {}
for split in ("rerank", "val"):
    ix, F = S.load(split, names)
    Z[split] = (ix, {n: S.znorm(np.asarray(F[n]), ix["off"]) for n in names}, {n: S.logrank(np.asarray(F[n]), ix["off"]) for n in names})
    print(split, len(ix["gt"]), flush=True)


def fit_linear(feats, ix, iters=300, n_q=20000, seed=0, l2=1e-3):
    """Listwise softmax regression over the full live set (full-batch per step)."""
    import torch
    rng = np.random.default_rng(seed)
    q = rng.choice(len(ix["gt"]), min(n_q, len(ix["gt"])), replace=False)
    X = np.stack(feats, 1)
    blocks = []
    for k in range(0, len(q), 256):
        qq = q[k:k + 256]
        m = max(ix["off"][i + 1] - ix["off"][i] for i in qq)
        a = np.zeros((len(qq), m, X.shape[1]), np.float32)
        mask = np.zeros((len(qq), m), bool)
        for j, i in enumerate(qq):
            s, e = ix["off"][i], ix["off"][i + 1]
            a[j, :e - s] = X[s:e]
            mask[j, :e - s] = True
        blocks.append((torch.from_numpy(a), torch.from_numpy(mask), torch.from_numpy(ix["gt"][qq].astype(np.int64))))
    w = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    for it in range(iters):
        a, m, g = blocks[it % len(blocks)]
        s = (a @ w).masked_fill(~m, -1e9)
        l = torch.nn.functional.cross_entropy(s, g) + l2 * (w ** 2).sum()
        opt.zero_grad(); l.backward(); opt.step()
    return w.detach().numpy()


def apply(split, feats, w):
    return sum(float(wi) * f for wi, f in zip(w, feats)).astype(np.float32)


# single models and simple combinations on val
out = []
ixv, zv, lv = Z["val"]
for n in names:
    out.append({"model": n, **S.metric(S.ranks(zv[n], ixv), ixv)})
eq = sum(zv[n] for n in names)
out.append({"model": "mean z (all)", **S.metric(S.ranks(eq, ixv), ixv)})
rrf = sum(1 / (60 + np.exp2(lv[n]) - 1) for n in names).astype(np.float32)
out.append({"model": "RRF (all)", **S.metric(S.ranks(rrf, ixv), ixv)})

# learned linear weights on z + log-rank features
def run(sub, n_q=20000, iters=300):
    ixr, zr, lr = Z["rerank"]
    f_r = [x[n] for n in sub for x in (zr, lr)]
    w = fit_linear(f_r, ixr, iters=iters, n_q=n_q)
    f_v = [x[n] for n in sub for x in (zv, lv)]
    fused = apply("val", f_v, w)
    return w, fused, S.metric(S.ranks(fused, ixv), ixv)

w, fused, m = run(names)
out.append({"model": "learned (all)", **m})
print("weights:", dict(zip([f"{n}:{k}" for n in names for k in ("z", "lr")], np.round(w, 3))), flush=True)

# greedy subset by val NDCG (the subset is chosen on val, weights on rerank)
cur, best = [], -1
while len(cur) < len(names):
    cand = []
    for n in names:
        if n in cur:
            continue
        _, _, m = run(cur + [n], n_q=6000, iters=120)
        cand.append((m["NDCG@10"], n))
    cand.sort(reverse=True)
    if cand[0][0] <= best + 2e-4:
        break
    best, cur = cand[0][0], cur + [cand[0][1]]
    print("greedy", cur, f"{best:.4f}", flush=True)
w, fused, m = run(cur)
out.append({"model": "learned greedy: " + "+".join(cur), **m})
res = pd.DataFrame(out)
res.to_csv(D.ROOT / "results/fusion_val.csv", index=False)
json.dump({"greedy": cur, "weights": [float(x) for x in w]}, open(D.ROOT / "results/fusion.json", "w"), indent=1)
print(res.round(4).to_string(index=False))
