import json,numpy as np
from sklearn.metrics import roc_auc_score
I=json.load(open(__import__('sys').argv[1]));y=np.array([i['lab'] for i in I]);g=np.array([i['gap'] for i in I]);c=np.array([i['c'] for i in I])
print('n',len(y),'shift',y.sum(),'hold',(y==0).sum());print('hold gap pct 25/50/75/90/95',np.percentile(g[y==0],[25,50,75,90,95]).round(2),'shift gap',np.percentile(g[y==1],[25,50,75]).round(2))
rng=np.random.default_rng(0);gr=[np.where(c==k)[0] for k in sorted(set(c))]
def boot(f):
    v=[f(np.concatenate([gr[j] for j in rng.integers(0,len(gr),len(gr))])) for _ in range(500)];return np.percentile(v,[2.5,97.5]).round(3)
for m in ('smart-turn-v3.2-gpu',):
    p=np.array([i[m] for i in I]);h=p>.5
    f=lambda ix:roc_auc_score(y[ix],p[ix]);a=lambda ix:((h==y)[ix][y[ix]==1].mean()+(h==y)[ix][y[ix]==0].mean())/2
    al=np.arange(len(y));print(m,'AUC',round(f(al),3),boot(f),'balanced acc',round(a(al),3),boot(a),'acc',(h==y).mean().round(3),'recall shift',h[y==1].mean().round(3),'false-complete on hold',h[y==0].mean().round(3))
    print(' by conv AUC',[round(round(float(roc_auc_score(y[q],p[q])),3),2) for q in gr],[len(q) for q in gr])
    L=np.arange(.2,4.01,.05)
    hold=y==0;res={}
    for name,ths in (('timeout',[2]),('smart',np.r_[np.linspace(.01,.99,50),2])):
        for b in (.05,.1,.2):
            best=(9,)
            for th in ths:
                for t1 in ([.2] if name=='timeout' else np.arange(.2,1.6,.1)):
                    for T in L:
                        if T<t1: continue
                        w=np.where(p>th,t1,T);fc=(g[hold]>w[hold]).mean()
                        if fc<=b:
                            d=w[~hold].mean()
                            if d<best[0]:best=(round(float(d),3),round(float(fc),3),round(float(th),2),round(float(t1),2),round(float(T),2))
            res[name,b]=best
    for k,v in res.items():print('  ',k,'mean wait',v[0],'cut',v[1:])
for T in (.3,.5,.7,1,1.5):print('fixed',T,'cut rate',(g[y==0]>T).mean().round(3))

p=np.array([i['smart-turn-v3.2-gpu'] for i in I])
for lo in (.2,.5,1.0):
    q=(y==1)|(g>=lo);print('hold pause >=',lo,'AUC',round(float(roc_auc_score(y[q],p[q])),3),"n hold",((y==0)&q).sum())
