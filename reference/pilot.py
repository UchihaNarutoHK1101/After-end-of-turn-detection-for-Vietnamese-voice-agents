import sys,numpy as np,onnxruntime as ort,json,time
from transformers import WhisperFeatureExtractor
from concurrent.futures import ThreadPoolExecutor
import glob
FL=sorted(glob.glob(sys.argv[1]+'/*.mp3.npz'));N=len(FL)
F=0.032
def segs(p,on=.5,off=.35,minsp=.1,mingap=.2):
    r=[];s=None
    for i,x in enumerate(p):
        if s is None and x>on:s=i
        elif s is not None and x<off: r.append([s*F,i*F]);s=None
    if s is not None:r.append([s*F,len(p)*F])
    m=[]
    for a,b in r:
        if m and a-m[-1][1]<mingap:m[-1][1]=b
        else:m.append([a,b])
    return [x for x in m if x[1]-x[0]>=minsp]
items=[];cnt={}
for c in range(1,N+1):
    z=np.load(FL[c-1]);pcm=z['pcm'];S=[segs(z['P'][:,k]) for k in (0,1)];T=len(pcm)/16000
    for k in (0,1):
        A=S[k];B=S[1-k]
        for i,(a,b) in enumerate(A):
            nxt=A[i+1][0] if i+1<len(A) else T
            if any(x<b+.0 and y>b for x,y in B): cnt['overlap']=cnt.get('overlap',0)+1;continue
            bn=[(x,y) for x,y in B if x>=b]
            bs,be=bn[0] if bn else (T,T)
            # turn start: walk back over A segs while the other side made no >=1s segment in the gap
            j=i
            while j>0 and not any(y-x>=1 and x<A[j][0] and y>A[j-1][1] for x,y in B): j-=1
            sp=sum(y-x for x,y in A[j:i+1])
            if sp<1: cnt['short_turn']=cnt.get('short_turn',0)+1;continue
            if nxt<bs: lab,gap=0,nxt-b
            else:
                # merge B segs with <.5 s pause to tell a real turn from a backchannel
                e=be
                for x,y in bn[1:]:
                    if x-e<.5:e=y
                    else:break
                if e-bs<1 or nxt<bs+1: cnt['backchannel/contested']=cnt.get('backchannel/contested',0)+1;continue
                lab,gap=1,bs-b
            if gap>10: cnt['gap>10s']=cnt.get('gap>10s',0)+1;continue
            items.append(dict(c=c,k=k,t=b,start=max(A[j][0]-.2,b+.2-8),lab=lab,gap=gap))
fe=WhisperFeatureExtractor(chunk_length=8);W={c:np.load(FL[c-1])['pcm'] for c in range(1,N+1)}
def feat(it):
    a=W[it['c']][int(it['start']*16000):int((it['t']+.2)*16000),it['k']].astype(np.float32)/32767;a=a[-128000:];a=np.pad(a,(128000-len(a),0))
    return fe(a,sampling_rate=16000,return_tensors='np',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features[0].astype(np.float32)
print(cnt,len(items),sum(i['lab'] for i in items))
with ThreadPoolExecutor(4) as ex:X=list(ex.map(feat,items))
for m in ('smart-turn-v3.2-gpu',):
    so=ort.SessionOptions();so.intra_op_num_threads=1;s=ort.InferenceSession(f'models/{m}.onnx',so);n=s.get_inputs()[0].name
    with ThreadPoolExecutor(4) as ex:
        for it,p in zip(items,ex.map(lambda x:float(np.ravel(s.run(None,{n:x[None]})[0])[0]),X)):it[m]=p
json.dump(items,open(''+sys.argv[2]+'','w'))
