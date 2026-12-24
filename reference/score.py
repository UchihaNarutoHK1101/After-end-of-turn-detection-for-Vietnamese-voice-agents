import sys,json,numpy as np
from sklearn.metrics import roc_auc_score
d=json.load(open(sys.argv[1])); y=np.array(d['y']); rng=np.random.default_rng(0); n=len(y); I=rng.integers(0,n,(2000,n))
print('n',n,'pos',y.sum())
def rep(k,p,th=.5):
    p=np.array(p); h=(p>th).astype(int); c=h==y; b=c[I].mean(1)
    fp=((h==1)&(y==0)); fn=((h==0)&(y==1))
    print(f"{k}: acc {c.mean():.4f} CI [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] FP/N {fp.mean():.4f} FN/N {fn.mean():.4f} | true FPR {fp.sum()/(y==0).sum():.3f} FNR {fn.sum()/(y==1).sum():.3f} AUC {roc_auc_score(y,p):.3f}")
    return c
C={k:rep(k,d[k]) for k in d if k.startswith('smart')}
for k in ('dur','trail'):
    a=roc_auc_score(y,d[k]); print('nuisance',k,'AUC',round(a,3),'median pos/neg',np.median(np.array(d[k])[y==1]),np.median(np.array(d[k])[y==0]))
e=np.array(d['end']);m=np.array(d['mid'])
for k,c in C.items():
    print(k,'neg+endfiller',c[(y==0)&e].mean().round(3),((y==0)&e).sum(),'neg no endfiller',c[(y==0)&~e].mean().round(3),((y==0)&~e).sum(),'pos midf',c[(y==1)&m].mean().round(3),'pos plain',c[(y==1)&~m].mean().round(3))
