"""Score (query, live streamer) pairs of the rerank / val / test splits.

Pairs are stored flat: queries sorted by (start, user, row); candidates in live
order. Only scores and indices are written; nothing is tuned here.
usage: python export_scores.py split [models...]
"""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "6")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np
import torch
from live_rec import data as D, evaluation as E, zoo
from live_rec.seqdata import SeqData

d = D.load()
sd = SeqData(d)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
split, names = sys.argv[1], sys.argv[2:]
out = D.ROOT / "results/scores" / split
out.mkdir(parents=True, exist_ok=True)

rows = d.rows({"rerank": "train_rerank"}.get(split, split))
rows = rows[np.lexsort((rows, d.start[rows]))]
t = d.start[rows]
nc = (d.live_ptr[t + 1] - d.live_ptr[t]).astype(np.int64)
off = np.r_[0, np.cumsum(nc)]
if not (out / "index.npz").exists():
    rep = E.is_repeat(d, rows, 32)
    np.savez(out / "index.npz", rows=rows, off=off, gt=sd.tgt[rows], rep=rep,
             self_only=E.only_self_evidence(d, rows))
ts, first = np.unique(t, return_index=True)
for name in names:
    t0 = time.time()
    f = zoo.load_scorer(name, d, sd, dev)
    flat = np.empty(off[-1], np.float32)
    for tt, a, b in zip(ts, first, np.r_[first[1:], len(rows)]):
        sc = np.asarray(f(tt, rows[a:b], d.live(tt)), np.float32)
        flat[off[a]:off[b]] = sc.ravel()
    np.save(out / f"{name}.npy", flat)
    # immediate sanity: same metric as the evaluator, on this split
    print(f"{split} {name} {time.time()-t0:.0f}s", flush=True)
