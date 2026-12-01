"""Train candidate rerankers on the train_rerank split and compare them on val.

usage: python rerank_models.py [names...]   writes results/rerank/*
Val is used for early stopping and for choosing models; test is not touched.
"""
import json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np, pandas as pd, torch, torch.nn as nn
import lightgbm as lgb
from live_rec import data as D, stack as S, rerank_data as R, zoo
from live_rec.seqdata import SeqData

OUT = D.ROOT / "results/rerank"
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SEED = int(os.environ.get("SEED", "0"))


def pool_metric(pred, B):
    """Rank of the truth inside the pool; truth outside the pool is a miss."""
    ix, poff, tgt = B["ix"], B["poff"], B["tgt"]
    r = np.full(len(tgt), 10**6, np.int64)
    ok = tgt >= 0
    q = np.flatnonzero(ok)
    r[q] = S._ranks(np.ascontiguousarray(pred.astype(np.float32)), poff, np.maximum(tgt, 0))[q]
    return S.metric(r, ix), r


def load_sets(names_base, leaky=False, splits=("rerank", "val")):
    d = D.load()
    sd = SeqData(d)
    bld = R.Builder(d, sd, names_base)
    return {s: bld.build(s, leaky=leaky) for s in splits}


class Lgb:
    def __init__(self, objective, **over):
        self.p = dict(objective=objective, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbosity=-1, num_threads=8, seed=SEED)
        if objective in ("lambdarank", "rank_xendcg"):
            self.p.update(ndcg_eval_at=[10], metric="ndcg")
        else:
            self.p.update(metric="auc")
        self.p.update(over)

    @staticmethod
    def group(B):
        return np.diff(B["poff"])

    def fit(self, tr, va):
        self.names = tr["names"]
        y = np.zeros(len(tr["X"]), np.float32)
        q = np.flatnonzero(tr["tgt"] >= 0)
        y[tr["poff"][q] + tr["tgt"][q]] = 1
        yv = np.zeros(len(va["X"]), np.float32)
        qv = np.flatnonzero(va["tgt"] >= 0)
        yv[va["poff"][qv] + va["tgt"][qv]] = 1
        rank = self.p["objective"] != "binary"
        dt = lgb.Dataset(tr["X"], y, group=self.group(tr) if rank else None, feature_name=tr["names"], free_raw_data=False)
        dv = lgb.Dataset(va["X"], yv, group=self.group(va) if rank else None, reference=dt, feature_name=tr["names"])
        self.m = lgb.train(self.p, dt, 800, valid_sets=[dv], callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])
        return self

    def predict(self, B):
        return self.m.predict(B["X"], num_iteration=self.m.best_iteration)

    def save(self, path):
        self.m.save_model(str(path) + ".txt")


class Hgb:
    def fit(self, tr, va):
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(SEED)
        y = np.zeros(len(tr["X"]), np.int8)
        q = np.flatnonzero(tr["tgt"] >= 0)
        y[tr["poff"][q] + tr["tgt"][q]] = 1
        idx = np.flatnonzero((y == 1) | (rng.random(len(y)) < 0.25))
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0,
                                                early_stopping=False, random_state=SEED)
        self.m.fit(tr["X"][idx], y[idx])
        return self

    def predict(self, B):
        return self.m.decision_function(B["X"])


# ------------------------------------------------------------------ neural
class Net(nn.Module):
    def __init__(self, kind, F, h=128):
        super().__init__()
        self.kind = kind
        self.lin = nn.Linear(F, 1)
        if kind in ("mlp", "ranknet", "bce"):
            self.body = nn.Sequential(nn.Linear(F, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))
        if kind == "dcn":
            self.cross = nn.ModuleList(nn.Linear(F, F) for _ in range(3))
            self.body = nn.Sequential(nn.Linear(F, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))
        if kind == "deepfm":
            self.v = nn.Parameter(torch.randn(F, 16) * 0.05)
            self.body = nn.Sequential(nn.Linear(F, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))
        if kind == "prm":
            self.inp = nn.Linear(F, h // 2)
            enc = nn.TransformerEncoderLayer(h // 2, 4, h, 0.1, batch_first=True, activation="gelu", norm_first=True)
            self.enc = nn.TransformerEncoder(enc, 2, enable_nested_tensor=False)
            self.out = nn.Linear(h // 2, 1)

    def forward(self, x, mask):                     # x [B, C, F]
        s = self.lin(x).squeeze(-1)
        if self.kind == "linear":
            return s
        if self.kind in ("mlp", "ranknet", "bce"):
            return s + self.body(x).squeeze(-1)
        if self.kind == "dcn":
            c = x
            for l in self.cross:
                c = x * l(c) + c
            return s + self.body(c).squeeze(-1)
        if self.kind == "deepfm":
            vx = x.unsqueeze(-1) * self.v
            fm = 0.5 * ((vx.sum(-2) ** 2) - (vx ** 2).sum(-2)).sum(-1)
            return s + fm + self.body(x).squeeze(-1)
        h = self.enc(self.inp(x), src_key_padding_mask=~mask)
        return s + self.out(h).squeeze(-1)


class Nn:
    LOSS = {"linear": "softmax", "mlp": "softmax", "dcn": "softmax", "deepfm": "softmax", "prm": "softmax", "bce": "bce", "ranknet": "pair"}

    def __init__(self, kind, epochs=12, lr=1e-3, wd=1e-4, bs=512):
        self.kind, self.epochs, self.lr, self.wd, self.bs = kind, epochs, lr, wd, bs

    def prep(self, B, fit=False):
        X = B["X"]
        if fit:
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = np.clip((X - self.mu) / self.sd, -6, 6).astype(np.float32)
        n = np.diff(B["poff"])
        C = int(n.max())
        Q = len(n)
        P = np.zeros((Q, C, X.shape[1]), np.float32)
        M = np.zeros((Q, C), bool)
        col = np.arange(len(X)) - np.repeat(B["poff"][:-1], n)
        row = np.repeat(np.arange(Q), n)
        P[row, col] = X
        M[row, col] = True
        return P, M

    def fit(self, tr, va):
        torch.manual_seed(SEED)
        P, M = self.prep(tr, True)
        Pv, Mv = self.prep(va)
        ok = np.flatnonzero(tr["tgt"] >= 0)
        g = tr["tgt"]
        net = Net(self.kind, P.shape[2]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        rng = np.random.default_rng(SEED)
        kind = self.LOSS[self.kind]
        best, bad = None, 0
        for ep in range(self.epochs):
            net.train()
            rng.shuffle(ok)
            for k in range(0, len(ok), self.bs):
                i = ok[k:k + self.bs]
                x = torch.as_tensor(P[i], device=dev); m = torch.as_tensor(M[i], device=dev)
                y = torch.as_tensor(g[i], device=dev)
                s = net(x, m)
                if kind == "softmax":
                    l = nn.functional.cross_entropy(s.masked_fill(~m, -1e9), y)
                elif kind == "bce":
                    t = torch.zeros_like(s); t[torch.arange(len(i), device=dev), y] = 1.0
                    l = (nn.functional.binary_cross_entropy_with_logits(s, t, reduction="none") * m).sum() / m.sum() * 20
                else:
                    sp_ = s.gather(1, y[:, None]); d_ = s - sp_
                    mm = m.clone(); mm[torch.arange(len(i), device=dev), y] = False
                    l = (nn.functional.softplus(d_) * mm).sum() / mm.sum()
                opt.zero_grad(); l.backward(); opt.step()
            sched.step()
            pv = self.predict_arr(net, Pv, Mv, va)
            m_, _ = pool_metric(pv, va)
            if best is None or m_["NDCG@10"] > best[0]:
                best, bad = (m_["NDCG@10"], {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= 3:
                    break
        net.load_state_dict(best[1])
        self.net = net.eval()
        return self

    def predict_arr(self, net, P, M, B):
        net.eval()
        out = np.empty(int(M.sum()), np.float32)
        n = np.diff(B["poff"])
        row = np.repeat(np.arange(len(n)), n)
        col = np.arange(len(out)) - np.repeat(B["poff"][:-1], n)
        tmp = np.empty(M.shape, np.float32)
        with torch.no_grad():
            for k in range(0, len(P), 1024):
                tmp[k:k + 1024] = net(torch.as_tensor(P[k:k + 1024], device=dev), torch.as_tensor(M[k:k + 1024], device=dev)).float().cpu().numpy()
        return tmp[row, col]

    def predict(self, B):
        P, M = self.prep(B)
        return self.predict_arr(self.net, P, M, B)


MODELS = {
    "Linear (listwise)": lambda: Nn("linear"),
    "LightGBM binary": lambda: Lgb("binary"),
    "LightGBM LambdaRank": lambda: Lgb("lambdarank"),
    "LightGBM XE-NDCG": lambda: Lgb("rank_xendcg"),
    "HistGradientBoosting": lambda: Hgb(),
    "MLP pointwise": lambda: Nn("bce"),
    "MLP listwise": lambda: Nn("mlp"),
    "RankNet": lambda: Nn("ranknet"),
    "DCN-v2": lambda: Nn("dcn"),
    "DeepFM": lambda: Nn("deepfm"),
    "PRM (transformer)": lambda: Nn("prm"),
}

if __name__ == "__main__":
    base = json.load(open(OUT.parent / "rerank_base.json"))
    names = sys.argv[1:] or list(MODELS)
    t0 = time.time()
    sets = load_sets(base)
    tr, va = sets["rerank"], sets["val"]
    print(f"features {tr['X'].shape} {time.time()-t0:.0f}s; pool recall rerank {(tr['tgt']>=0).mean():.4f} val {(va['tgt']>=0).mean():.4f}", flush=True)
    fused_val = va["X"][:, va["names"].index("fused")]
    m0, _ = pool_metric(fused_val, va)
    rows = [{"model": "stage-1 fusion (no rerank)", **m0}]
    print("stage1", {k: round(v, 4) for k, v in m0.items()}, flush=True)
    for nm in names:
        t0 = time.time()
        try:
            m = MODELS[nm]().fit(tr, va)
            pv = m.predict(va)
            mt, _ = pool_metric(pv, va)
        except Exception:
            import traceback
            traceback.print_exc()
            print("FAILED", nm, flush=True)
            continue
        rows.append({"model": nm, **mt, "sec": time.time() - t0})
        print(nm, {k: round(v, 4) for k, v in mt.items()}, f"{time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "val_models.csv", index=False)
