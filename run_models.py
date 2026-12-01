"""Train candidate models on train_main, early-stop on val NDCG@10, save results.

usage: python run_models.py [names...]   (default: all eight)
The test split is never touched here.
"""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "8")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from live_rec import data as D, evaluation as E, models as M
from live_rec.seqdata import SeqData

SMOKE = os.environ.get("SMOKE") == "1"
TAG = os.environ.get("TAG", "")          # suffix for ablation runs, so base results are never overwritten
EPOCHS, PATIENCE, T_BLOCKS = 12, 2, 16
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
OUT = D.ROOT / "results"
(OUT / "ckpt").mkdir(parents=True, exist_ok=True)

d = D.load()
sd = SeqData(d)
ev = E.Evaluator(d, "val", 32)
if SMOKE:
    ev.rows, ev.rep = ev.rows[:1500], ev.rep[:1500]
    ev.slices = {k: v[:1500] for k, v in ev.slices.items()}


def torch_scorer(m):
    @torch.no_grad()
    def f(t, rows, cands):
        m.eval()
        out = []
        for k in range(0, len(rows), 128):
            b = sd.batch([rows[k:k + 128]], dev)
            out.append(m(b)[0, :len(rows[k:k + 128]), :len(cands)].float().cpu().numpy())
        return np.concatenate(out)
    return f


def train_torch(name, build, lr=1e-3, wd=0.0):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = build().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    tr = d.rows("train_main")
    tr = tr[d.start[tr] > 0]
    if SMOKE:
        tr = tr[-20000:]
    best, log = None, []
    t0 = time.time()
    for ep in range(1, (1 if SMOKE else EPOCHS) + 1):
        m.train()
        blocks = sd.blocks(tr, rng)
        tot = n = 0
        tb = 64 if name == "LightGCN" else T_BLOCKS
        for k in range(0, len(blocks), tb):
            b = sd.batch(blocks[k:k + tb], dev)
            opt.zero_grad()
            l = m.loss(b)
            l.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            tot, n = tot + float(l.detach()), n + 1
            if dev == "mps" and n % 100 == 0:
                torch.mps.empty_cache()
        if name == "LightGCN":
            m.eval()
            with torch.no_grad():
                m.cache = m.propagate()
        res = ev(torch_scorer(m), name)
        m.cache = None if name == "LightGCN" else getattr(m, "cache", None)
        r = res[res.slice == "all"].iloc[0]
        log.append(dict(model=name, epoch=ep, loss=tot / n, **{k: r[k] for k in E.METRICS}, sec=time.time() - t0))
        print(f"{name} ep{ep} loss={tot/n:.4f} " + " ".join(f"{k}={r[k]:.4f}" for k in E.METRICS) + f" {time.time()-t0:.0f}s" + (f" mps={torch.mps.driver_allocated_memory()/2**30:.1f}GB" if dev == "mps" else ""), flush=True)
        if best is None or r["NDCG@10"] > best[0] + 1e-4:
            best = (r["NDCG@10"], ep, res, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    torch.save(best[3], OUT / f"ckpt/{name}{TAG}.pt")
    return best[2], log


def train_matrix():
    tr = d.rows("train_main")
    return sp.csr_matrix((np.ones(len(tr), np.float32), (d.user[tr], d.item[tr])), shape=(d.n_users, d.n_items))


def edges():
    X = train_matrix().tocoo()
    return X.row.astype(np.int64), X.col.astype(np.int64)


def build(name):
    n = d.n_items
    return {
        "GRU4Rec": lambda: M.GRU4Rec(n), "NARM": lambda: M.NARM(n), "SASRec": lambda: M.SASRec(n),
        "FMLP-Rec": lambda: M.FMLP(n), "RepeatNet": lambda: M.RepeatNet(n), "LiveRec": lambda: M.LiveRec(n),
        "DIN": lambda: M.DIN(n), "LightGCN": lambda: M.LightGCN(n, d.n_users, edges()),
    }[name]


ORDER = ["SASRec", "GRU4Rec", "NARM", "FMLP-Rec", "RepeatNet", "LiveRec", "DIN", "LightGCN"]


def main():
    names = sys.argv[1:] or ORDER
    results, hist = [], []
    for nm in names:
        t0 = time.time()
        try:
            res, log = train_torch(nm, build(nm))
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print("FAILED", nm, flush=True)
            continue
        res["fit_seconds"] = time.time() - t0
        results.append(res)
        hist += log
        if not SMOKE:
            tag = OUT / f"models{'_abl' if TAG else ''}/{nm}{TAG}.csv"
            tag.parent.mkdir(exist_ok=True)
            res.to_csv(tag, index=False)
            pd.DataFrame(log).to_csv(OUT / f"models{'_abl' if TAG else ''}/{nm}{TAG}_epochs.csv", index=False)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
