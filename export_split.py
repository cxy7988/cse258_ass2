"""Export the exact split used by task1_split.py to data_split/ (gzip csv, with header)."""
import os, json, pandas as pd
from task1_split import cuts
COL=['user_id','stream_id','streamer','start','stop']; O='data_split'; os.makedirs(O,exist_ok=True)
d=pd.read_csv('100k_a.csv',header=None,names=COL); d['row']=range(len(d))      # row = 0-based line in 100k_a.csv
d=d.sort_values(['start','row'],kind='stable')
c=cuts(d.rename(columns={'start':'a'}).reset_index(drop=True))
P={'train':d[d.start<c[0]],'val':d[(d.start>=c[0])&(d.start<c[1])],'test':d[d.start>=c[1]]}
for n,x in P.items(): x.to_csv(f'{O}/{n}.csv.gz',index=False)
for n in ('val','test'): P[n].drop_duplicates('user_id').to_csv(f'{O}/{n}_cases.csv.gz',index=False)
json.dump(dict(val_start=c[0],test_start=c[1],end=c[2],rows={n:len(x) for n,x in P.items()},
  cases={n:int(P[n].user_id.nunique()) for n in ('val','test')}),open(f'{O}/split_info.json','w'),indent=1)
