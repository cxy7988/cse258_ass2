"""Try a few configurations of the strongest sequence models on val.

usage: python run_tune.py TAG1 TAG2 ...   (tags listed in CONFIGS)
Results: results/tune/<tag>.csv, checkpoint: results/ckpt/<tag>.pt
"""
import sys, time
import pandas as pd
import run_models as R
from live_rec import models as M

n = R.d.n_items
CONFIGS = {
    "LiveRec-d256": ("LiveRec", dict(d=256, drop=0.2), 1e-3, {}),
    "LiveRec-drop35-lr5e4": ("LiveRec", dict(d=128, drop=0.35), 5e-4, {}),
    "LiveRec-K128": ("LiveRec", dict(d=128, drop=0.2), 1e-3, {"K": 128}),
    "LiveRec-d256-drop35-lr5e4": ("LiveRec", dict(d=256, drop=0.35), 5e-4, {}),
    "DIN-drop35-lr5e4": ("DIN", dict(d=128, drop=0.35), 5e-4, {}),
    "DIN-neg128": ("DIN", dict(d=128, drop=0.2), 1e-3, {"NEG": 128}),
    "DIN-d256": ("DIN", dict(d=256, drop=0.2), 5e-4, {}),
    "FMLP-d256": ("FMLP-Rec", dict(d=256, drop=0.2), 1e-3, {}),
    "FMLP-drop35-lr5e4": ("FMLP-Rec", dict(d=128, drop=0.35), 5e-4, {}),
    "SASRec-d256-drop35-lr5e4": ("SASRec", dict(d=256, drop=0.35), 5e-4, {}),
}
CLS = {"LiveRec": M.LiveRec, "DIN": M.DIN, "FMLP-Rec": M.FMLP, "SASRec": M.SASRec}
(R.OUT / "tune").mkdir(exist_ok=True)

for tag in sys.argv[1:]:
    name, kw, lr, attrs = CONFIGS[tag]
    cls = type(tag.replace("-", "_"), (CLS[name],), dict(attrs))
    t0 = time.time()
    try:
        res, log = R.train_torch(tag, lambda: cls(n, **kw), lr=lr)
    except Exception:
        import traceback
        traceback.print_exc()
        print("FAILED", tag, flush=True)
        continue
    res["fit_seconds"] = time.time() - t0
    if not R.SMOKE:
        res.to_csv(R.OUT / f"tune/{tag}.csv", index=False)
        pd.DataFrame(log).to_csv(R.OUT / f"tune/{tag}_epochs.csv", index=False)
print("ALL DONE", flush=True)
