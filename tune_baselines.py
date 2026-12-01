"""Validation only: choose the window with REP, then tune MF-BPR."""
import itertools, json, os, time
from multiprocessing import Pool
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import pandas as pd
from live_rec import data as D, evaluation as E, baselines as B

pd.set_option("display.width", 200)
MAX_EPOCHS, EVERY, PATIENCE = 150, 5, 3
d = D.load()


def fit(cfg):
    """Train one configuration with early stopping on val NDCG@10."""
    name, dim, reg, neg, window = cfg
    ev, m, log, bad, top, t0 = E.Evaluator(d, "val", window), B.BPR(d, dim, 0.05, reg, neg), [], 0, None, time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        m.epoch()
        if ep % EVERY:
            continue
        r = ev(m.scorer(), name).query("slice == 'all'").iloc[0]
        log.append(dict(model=name, dim=dim, reg=reg, lr=0.05, live_neg=neg, epoch=ep, **{k: r[k] for k in E.METRICS}))
        if top is None or r["NDCG@10"] > top["NDCG@10"] + 1e-4:
            top, bad = log[-1], 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    print(name, f"dim={dim} reg={reg} live_neg={neg} best_epoch={top['epoch']} NDCG={top['NDCG@10']:.4f} H1={top['Hit@1']:.4f} "
          f"H10={top['Hit@10']:.4f} new={top['Hit@10-new']:.4f} rep={top['Hit@10-rep']:.4f} {time.time()-t0:.0f}s", flush=True)
    return log, top


def main():
    rows = []
    for w in (8, 16, 24, 32):
        rows.append(E.Evaluator(d, "val", w)(B.rep_scorer(d, w), f"REP window={w}").assign(window=w))
    win = pd.concat(rows, ignore_index=True)
    win.to_csv(D.ROOT / "results/val_window.csv", index=False)
    print(win[win.slice != "seen_by_others"].round(4).to_string(index=False))
    alls = win[win.slice == "all"]
    best_w = int(alls.loc[alls["NDCG@10"].idxmax(), "window"])
    print("chosen window:", best_w, flush=True)

    grid = [("MF-BPR", dim, reg, neg, best_w)
            for dim, reg, neg in itertools.product((32, 64, 128), (1e-4, 1e-3, 1e-2), (False, True))]
    logs, best = [], {}
    with Pool(6) as p:
        for log, top in p.imap_unordered(fit, grid):
            logs += log
            key = f"{top['model']} ({'live' if top['live_neg'] else 'uniform'} negatives)"
            if key not in best or top["NDCG@10"] > best[key]["NDCG@10"]:
                best[key] = top
    pd.DataFrame(logs).to_csv(D.ROOT / "results/val_tuning.csv", index=False)
    json.dump({"window": best_w, "best": best}, open(D.ROOT / "results/chosen.json", "w"), indent=1, default=float)
    print(json.dumps(best, indent=1, default=float))


if __name__ == "__main__":
    main()
