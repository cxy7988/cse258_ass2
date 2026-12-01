"""Task 1: next-streamer prediction, single temporal split.
usage: task1_split.py tune | test
Protocol: sort by start time; train = first 80% of records, val = next 10%, test = last 10%.
Hyperparameters chosen by val NDCG@10 (trained on 80%); final models retrained on train+val (90%).
Test case = each user's FIRST record in the test window, so nobody's history goes stale.
Full ranking over all training streamers; already-seen streamers are NOT filtered (repeats are valid
targets). Only start times are used."""
import sys, json, os, time
import numpy as np, pandas as pd, scipy.sparse as sp, numba as nb
K = 10; SEED = 0

def load():
    if os.path.exists('100k_a.csv'):
        d = pd.read_csv('100k_a.csv', header=None, names=['u','sid','s','a','b'])
    else:   # fresh clone: rebuild the original file order from the exported split
        d = pd.concat([pd.read_csv(f'data_split/{n}.csv.gz') for n in ('train','val','test')])
        d = d.sort_values('row').reset_index(drop=True).drop(columns='row')
        d.columns = ['u','sid','s','a','b']
    d['o'] = np.arange(len(d))
    d['u'] = pd.factorize(d.u)[0]; d['i'] = pd.factorize(d.s)[0]
    return d.sort_values(['a','o'], kind='stable').reset_index(drop=True)[['u','i','a']]

def cuts(d):
    return [int(d.a.iloc[int(len(d)*x)]) for x in (.80,.90)] + [int(d.a.max())+1]

def split(d, lo, hi):
    tr = d[d.a < lo]; te = d[(d.a >= lo)&(d.a < hi)].drop_duplicates('u')
    n_all = len(te)
    items, inv = np.unique(tr.i.values, return_inverse=True)
    m = np.full(d.i.max()+1, -1); m[items] = np.arange(len(items))
    seq = tr.assign(i=inv).sort_values('u', kind='stable')       # per user, time order kept
    last = seq.drop_duplicates('u', keep='last').set_index('u').i
    tu = te.u.values; ti = m[te.i.values]                         # -1: streamer unseen in training
    seen = set((seq.u.values.astype(np.int64)*len(items)+seq.i.values).tolist())
    rep = np.array([t >= 0 and (int(u)*len(items)+int(t)) in seen for u,t in zip(tu,ti)])
    S = dict(u=seq.u.values.astype(np.int64), i=seq.i.values.astype(np.int64), nu=int(d.u.max()+1),
             ni=len(items), tu=tu, ti=ti, rep=rep,
             warm=np.isin(tu, last.index.values), last=last.reindex(tu).fillna(-1).astype(int).values)
    S['pop'] = np.bincount(S['i'], minlength=S['ni'])
    p = np.r_[-1, S['i'][:-1]]; p[np.r_[True, S['u'][1:] != S['u'][:-1]]] = -1
    S['prev'] = p
    S['poptop'] = np.argsort(-S['pop'], kind='stable')[:K]
    return S

def fill(S, lists):
    """short lists (and cold users) are completed with global popularity; same rule for every model"""
    out = np.empty((len(S['tu']), K), int)
    for r, l in enumerate(lists):
        l = list(l)[:K]
        for x in S['poptop']:
            if len(l) >= K: break
            if x not in l: l.append(x)
        out[r] = l
    return out

def metrics(S, rec, mask=None):
    h = (rec == S['ti'][:,None]) & (S['ti'][:,None] >= 0)
    if mask is not None: h = h[mask]
    rk = np.where(h.any(1), h.argmax(1), 10**9)
    ok = rk < K
    return dict(hit1=float((rk==0).mean()), hit10=float(ok.mean()),
                ndcg10=float(np.where(ok, 1/np.log2(rk+2.), 0).mean()), mrr10=float(np.where(ok, 1/(rk+1.), 0).mean()))

def full(S, rec):
    m = metrics(S, rec); m['hit10_repeat'] = metrics(S, rec, S['rep'])['hit10']
    m['hit10_new'] = metrics(S, rec, ~S['rep'])['hit10']; return m

# ---------- models ----------
def popularity(S): return fill(S, [[]]*len(S['tu']))

def personal(S):
    f = pd.DataFrame({'u':S['u'],'i':S['i'],'pos':np.arange(len(S['u']))})
    f = f.groupby(['u','i']).agg(n=('pos','size'), r=('pos','max')).reset_index()
    f = f.sort_values(['u','n','r'], ascending=[True,False,False])
    g = f.groupby('u').head(K).groupby('u').i.apply(list).to_dict()
    return fill(S, [g.get(u, []) for u in S['tu']])

def recent(S):
    f = pd.DataFrame({'u':S['u'],'i':S['i']}).iloc[::-1].drop_duplicates(['u','i'])
    g = f.groupby('u').head(K).groupby('u').i.apply(list).to_dict()
    return fill(S, [g.get(u, []) for u in S['tu']])

def markov(S):
    ok = S['prev'] >= 0
    T = sp.csr_matrix((np.ones(ok.sum()), (S['prev'][ok], S['i'][ok])), shape=(S['ni'],)*2); T.sum_duplicates()
    out = []
    for l in S['last']:
        if l < 0: out.append([]); continue
        a,b = T.indptr[l], T.indptr[l+1]; o = np.argsort(-T.data[a:b], kind='stable')[:K]; out.append(T.indices[a:b][o])
    return fill(S, out)

def matrix(S, w):
    X = sp.csr_matrix((np.ones(len(S['u'])), (S['u'], S['i'])), shape=(S['nu'], S['ni'])); X.sum_duplicates()
    if w == 'bin': X.data[:] = 1
    if w == 'log': X.data = np.log1p(X.data)
    return X

def itemcf(S, k=100, w='log'):
    """item-item cosine, k nearest neighbours; the self-similarity (1.0) is kept so repeats are scorable"""
    X = matrix(S, w); B = X.tocsc(); n = np.sqrt(np.asarray(B.multiply(B).sum(0)).ravel()); n[n==0]=1
    Y = (B @ sp.diags(1/n)).tocsc(); YT = Y.T.tocsr(); Yr = Y.tocsr()
    parts=[]
    for s in range(0, S['ni'], 2000):
        C = (YT[s:s+2000] @ Yr).tocsr(); rows=[];cols=[];vals=[]
        for r in range(C.shape[0]):
            a,b = C.indptr[r],C.indptr[r+1]; v=C.data[a:b]; c=C.indices[a:b]
            if len(v)>k: o=np.argpartition(-v,k)[:k]; v=v[o]; c=c[o]
            rows.append(np.full(len(v),r));cols.append(c);vals.append(v)
        parts.append(sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=C.shape))
    W = sp.vstack(parts).tocsr(); R = matrix(S, w)[S['tu']]; out=[]
    for s in range(0, R.shape[0], 5000):
        Q = (R[s:s+5000] @ W).tocsr()
        for r in range(Q.shape[0]):
            a,b=Q.indptr[r],Q.indptr[r+1]; o=np.argsort(-Q.data[a:b],kind='stable')[:K]; out.append(Q.indices[a:b][o])
    return fill(S, out)

def dense_top(S, U, V, b=None):
    import torch
    V=torch.from_numpy(np.ascontiguousarray(V,dtype=np.float32)); U=torch.from_numpy(np.ascontiguousarray(U,dtype=np.float32))
    b = None if b is None else torch.from_numpy(b.astype(np.float32)); out=[]
    for s in range(0,len(U),512):
        q=U[s:s+512]@V.T
        if b is not None: q=q+b
        out.append(q.topk(K,1).indices.numpy())
    out=np.concatenate(out); return fill(S,[o if w else [] for o,w in zip(out,S['warm'])])

def als(S, f=64, reg=.05, alpha=10., it=15, w='log'):
    from implicit.als import AlternatingLeastSquares as A
    m = A(factors=f, regularization=reg, alpha=alpha, iterations=it, random_state=SEED, use_gpu=False)
    m.fit(matrix(S,w).astype(np.float32).tocsr(), show_progress=False)
    return dense_top(S, m.user_factors[S['tu']], m.item_factors)

@nb.njit(fastmath=True)
def sgd(u,i,prev,U,V,P,Q,b,neg,ep,lr,reg,fpmc,rej,ip,ix,seed):
    np.random.seed(seed); n=len(u); d=U.shape[1]; ni=len(b)
    for e in range(ep):
        for _ in range(n):
            t=np.random.randint(n); uu=u[t]; a=i[t]; p=prev[t] if fpmc else -1
            if fpmc and p<0: continue
            j=-1
            for _try in range(20):
                c=neg[np.random.randint(len(neg))]
                if c==a: continue
                if rej:                                        # negative must be unseen by the user
                    r=ix[ip[uu]:ip[uu+1]]; k=np.searchsorted(r,c)
                    if k<len(r) and r[k]==c: continue
                j=c; break
            if j<0: continue
            x=b[a]-b[j]
            for k in range(d): x+=U[uu,k]*(V[a,k]-V[j,k])
            if fpmc:
                for k in range(d): x+=P[p,k]*(Q[a,k]-Q[j,k])
            g=lr/(1+np.exp(x))
            b[a]+=g-lr*reg*b[a]; b[j]+=-g-lr*reg*b[j]
            for k in range(d):
                uf=U[uu,k]; va=V[a,k]; vj=V[j,k]
                U[uu,k]+=g*(va-vj)-lr*reg*uf; V[a,k]+=g*uf-lr*reg*va; V[j,k]+=-g*uf-lr*reg*vj
                if fpmc:
                    pf=P[p,k]; qa=Q[a,k]; qj=Q[j,k]
                    P[p,k]+=g*(qa-qj)-lr*reg*pf; Q[a,k]+=g*pf-lr*reg*qa; Q[j,k]+=-g*pf-lr*reg*qj

def bpr(S, fpmc=False, f=64, ep=20, lr=.05, reg=.01, neg='uni', rej=True):
    rng=np.random.default_rng(SEED); mk=lambda n: rng.normal(0,.05,(n,f)).astype(np.float32)
    U,V=mk(S['nu']),mk(S['ni']); P,Q=(mk(S['ni']),mk(S['ni'])) if fpmc else (mk(1),mk(1)); b=np.zeros(S['ni'],np.float32)
    N=np.arange(S['ni']) if neg=='uni' else S['i'].copy()      # 'pop': sample from interaction frequency
    X=matrix(S,'bin'); X.sort_indices()
    sgd(S['u'],S['i'],S['prev'].astype(np.int64),U,V,P,Q,b,N.astype(np.int64),ep,np.float32(lr),np.float32(reg),fpmc,rej,X.indptr.astype(np.int64),X.indices.astype(np.int64),SEED)
    if not fpmc: return dense_top(S,U[S['tu']],V,b)
    l=np.maximum(S['last'],0); return dense_top(S,np.hstack([U[S['tu']],P[l]]),np.hstack([V,Q]),b)
fpmc=lambda S,**k: bpr(S,fpmc=True,**k)

MODELS={'Popularity':popularity,'Personal history':personal,'Recency':recent,'Markov chain':markov,
        'ItemCF':itemcf,'ALS':als,'BPR':bpr,'FPMC':fpmc}
GRID={'ItemCF':[dict(k=k,w=w) for k in (50,200,500) for w in ('bin','log','cnt')],
      'ALS':[dict(f=f,alpha=a,w='log',reg=r) for f in (128,256) for a in (10.,40.,100.) for r in (.05,1.)],
      'BPR':[dict(f=f,reg=r,neg=n,ep=e) for f in (64,128) for r in (.0005,.002) for n,e in (('uni',100),('pop',20),('pop',60),('pop',100))],
      'FPMC':[dict(f=f,reg=.002,neg=n,ep=e,rej=j) for f in (64,128) for j in (False,True) for n,e in (('uni',60),('pop',20),('pop',60))]}

if __name__=='__main__':
    OUT=os.environ.get('OUT','task1_split_results'); os.makedirs(OUT,exist_ok=True)
    cmd=sys.argv[1]
    d=load(); c=cuts(d); print('time cuts',c,'train/val/test rows',[int((d.a<c[0]).sum()),int(((d.a>=c[0])&(d.a<c[1])).sum()),int((d.a>=c[1]).sum())],flush=True)
    if cmd=='tune':
        S=split(d,c[0],c[1]); best={}; log=[]
        print('val cases',len(S['tu']),'items',S['ni'],'repeat',round(S['rep'].mean(),4),flush=True)
        print('Personal history',{a:round(b,4) for a,b in full(S,personal(S)).items()},flush=True)
        for n,g in GRID.items():
            for kw in g:
                t=time.time(); m=full(S,MODELS[n](S,**kw)); log.append(dict(model=n,params=kw,**m))
                print(n,kw,{a:round(b,4) for a,b in m.items()},round(time.time()-t),'s',flush=True)
            best[n]=max((x for x in log if x['model']==n),key=lambda x:x['ndcg10'])['params']
        json.dump(best,open(f'{OUT}/best_params.json','w'),indent=1); json.dump(log,open(f'{OUT}/tuning_log.json','w'),indent=1); print(best)
    else:
        S=split(d,c[1],c[2]); best=json.load(open(f'{OUT}/best_params.json')); res=[]; per={}
        print('test cases',len(S['tu']),'items',S['ni'],'repeat',round(S['rep'].mean(),4),'cold users',round((~S['warm']).mean(),4),'unseen streamer',round((S['ti']<0).mean(),4),flush=True)
        for n,f in MODELS.items():
            t=time.time(); R=f(S,**best.get(n,{})); m=full(S,R); res.append(dict(model=n,**m,sec=round(time.time()-t,1))); per[n]=R
            print(n,best.get(n,{}),{a:round(b,4) for a,b in m.items()},flush=True)
        pd.DataFrame(res).to_csv(f'{OUT}/test.csv',index=False)
        def nd(R):
            h=(R==S['ti'][:,None])&(S['ti'][:,None]>=0); rk=np.where(h.any(1),h.argmax(1),-1); return np.where(rk>=0,1/np.log2(rk+2.),0)
        b0=nd(per['Personal history']); rng=np.random.default_rng(SEED); N=len(b0)
        idx=[rng.integers(0,N,N) for _ in range(1000)]; rows=[]
        for n in MODELS:
            if n=='Personal history': continue
            dd=nd(per[n])-b0; bs=np.array([dd[i].mean() for i in idx]); lo,hi=np.percentile(bs,[2.5,97.5]); rows.append(dict(model=n,ndcg_diff=dd.mean(),ci_lo=lo,ci_hi=hi))
        print('NDCG@10 minus Personal history, 95% paired bootstrap CI over users'); q=pd.DataFrame(rows); q.to_csv(f'{OUT}/vs_baseline.csv',index=False); print(q.round(4).to_string(index=False))
