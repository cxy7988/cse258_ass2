"""Validation only: tune FPMC, TF-IDF and Jaccard on val NDCG@10 (window 32).

FPMC uses the same grid, epoch limit and early stopping as MF-BPR.
usage: python tune_classic.py [sim|fpmc]   (default: both)
"""
import itertools, json, os, sys, time
from multiprocessing import Pool
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np, pandas as pd
from live_rec import classic as C, data as D, evaluation as E

MAX_EPOCHS, EVERY, PATIENCE, WINDOW = 150, 5, 3, 32      # as in tune_baselines.py
OUT = D.ROOT / "results"
d = D.load()


def tune_sim():
    ev, log = E.Evaluator(d, "val", WINDOW), []
    for name, S in (("Jaccard", C.jaccard_sim(d)), ("TF-IDF", C.tfidf_sim(d))):
        weights = {"none": None, **({"idf": C.item_idf(d)} if name == "TF-IDF" else {})}
        for k, mode, w in itertools.product((20, 100, None), ("distinct", "count", "max"), weights):
            r = ev(C.sim_scorer(d, C.top_k(S, k), mode, WINDOW, weights[w]), name).query("slice == 'all'").iloc[0]
            log.append(dict(model=name, k=k or 0, mode=mode, weight=w, **{m: r[m] for m in E.METRICS}))
            print(name, f"k={k} mode={mode} weight={w} " + " ".join(f"{m}={r[m]:.4f}" for m in E.METRICS), flush=True)
    pd.DataFrame(log).to_csv(OUT / "val_tuning_sim.csv", index=False)


def fit(cfg):
    dim, reg, neg = cfg
    ev, m, log, bad, top, t0 = E.Evaluator(d, "val", WINDOW), C.FPMC(d, dim, 0.05, reg, neg), [], 0, None, time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        m.epoch()
        if ep % EVERY:
            continue
        r = ev(m.scorer(), "FPMC").query("slice == 'all'").iloc[0]
        log.append(dict(model="FPMC", dim=dim, reg=reg, lr=0.05, live_neg=neg, epoch=ep, **{k: r[k] for k in E.METRICS}))
        if top is None or r["NDCG@10"] > top["NDCG@10"] + 1e-4:
            top, bad = log[-1], 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    print("FPMC", f"dim={dim} reg={reg} live_neg={neg} best_epoch={top['epoch']} " +
          " ".join(f"{k}={top[k]:.4f}" for k in E.METRICS) + f" {time.time()-t0:.0f}s", flush=True)
    return log


def tune_fpmc():
    logs = []
    with Pool(6) as p:
        for log in p.imap_unordered(fit, list(itertools.product((32, 64, 128), (1e-4, 1e-3, 1e-2), (False, True)))):
            logs += log
    pd.DataFrame(logs).to_csv(OUT / "val_tuning_fpmc.csv", index=False)


if __name__ == "__main__":
    what = sys.argv[1:] or ["sim", "fpmc"]
    if "sim" in what:
        tune_sim()
    if "fpmc" in what:
        tune_fpmc()
    best = {}
    for f in ("sim", "fpmc"):
        p = OUT / f"val_tuning_{f}.csv"
        if p.exists():
            t = pd.read_csv(p)
            for n, g in t.groupby("model"):
                best[n] = json.loads(g.loc[g["NDCG@10"].idxmax()].to_json())
    json.dump(best, open(OUT / "chosen_classic.json", "w"), indent=1)
    print(json.dumps(best, indent=1), "\nTUNE_DONE", flush=True)
