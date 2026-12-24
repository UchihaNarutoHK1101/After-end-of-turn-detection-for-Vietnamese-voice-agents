import sys,io,time,json,numpy as np,pyarrow.parquet as pq,soundfile as sf,onnxruntime as ort
from transformers import WhisperFeatureExtractor
from concurrent.futures import ThreadPoolExecutor
rows=pq.read_table(sys.argv[1]).to_pylist(); fe=WhisperFeatureExtractor(chunk_length=8)
def feat(r):
    a,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32'); assert sr==16000,sr
    if a.ndim>1:a=a.mean(1)
    n=len(a); e=np.sqrt(np.convolve(a**2,np.ones(320)/320,'same'))[::160]; th=max(e.max()*0.03,1e-4)
    act=np.where(e>th)[0]; trail=(len(e)-act[-1])*0.01 if len(act) else 0
    m=128000; a=a[-m:] if len(a)>m else np.pad(a,(m-len(a),0))
    x=fe(a,sampling_rate=16000,return_tensors='np',padding='max_length',max_length=m,truncation=True,do_normalize=True).input_features[0].astype(np.float32)
    return x,n/16000,trail
with ThreadPoolExecutor(4) as ex: F=list(ex.map(feat,rows))
X=np.stack([f[0] for f in F]); out={'y':[int(r['endpoint_bool']) for r in rows],'id':[r['id'] for r in rows],'ds':[r['dataset'] for r in rows],'mid':[r['midfiller'] for r in rows],'end':[r['endfiller'] for r in rows],'dur':[f[1] for f in F],'trail':[f[2] for f in F]}
for m in sys.argv[3:]:
    so=ort.SessionOptions(); so.intra_op_num_threads=1
    s=ort.InferenceSession(m,so); nm=s.get_inputs()[0].name; p=[];t=[]
    for x in X:
        t0=time.perf_counter(); p.append(float(np.ravel(s.run(None,{nm:x[None]})[0])[0])); t.append(time.perf_counter()-t0)
    k=m.split('/')[-1][:-5]; out[k]=p; print(k,'p50 ms 1 thread',round(1000*np.median(t),1),'p95',round(1000*np.percentile(t,95),1),flush=True)
json.dump(out,open(sys.argv[2],'w'))
