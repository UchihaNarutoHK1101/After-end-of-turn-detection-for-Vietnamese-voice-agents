import json,sys,glob,numpy as np,onnx,onnxruntime as ort
from onnx import helper
from transformers import WhisperFeatureExtractor
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
m=onnx.load('models/smart-turn-v3.2-gpu.onnx');I0={i.name for i in m.graph.initializer}
first=[n for n in m.graph.node if n.op_type in('Gemm','MatMul')][-6:]
g=[n for n in m.graph.node if n.op_type=='Gemm'];print('Gemm',len(g),[list(n.input)[:2] for n in g][:5])
t=g[0].input[0] ; m.graph.output.append(helper.make_tensor_value_info(t,onnx.TensorProto.FLOAT,None))
so=ort.SessionOptions();so.intra_op_num_threads=1;s=ort.InferenceSession(m.SerializeToString(),so)
fe=WhisperFeatureExtractor(chunk_length=8)
def run(js,pat):
    I=json.load(open(js));W=[np.load(f)['pcm'] for f in sorted(glob.glob(pat))]
    def f(it):
        a=W[it['c']-1][int(it['start']*16000):int((it['t']+.2)*16000),it['k']].astype(np.float32)/32767;a=a[-128000:];a=np.pad(a,(128000-len(a),0))
        x=fe(a,sampling_rate=16000,return_tensors='np',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features.astype(np.float32)
        o=s.run(None,{'input_features':x});return float(np.ravel(o[0])[0]),np.ravel(o[1])
    with ThreadPoolExecutor(4) as ex:R=list(ex.map(f,I))
    return np.array([i['lab'] for i in I]),np.array([i['c'] for i in I]),np.array([r[0] for r in R]),np.stack([r[1] for r in R])
y,c,p,E=run(sys.argv[1],sys.argv[2]);print(E.shape)
o=np.zeros(len(y))
for k in sorted(set(c)):
    q=c==k;h=make_pipeline(StandardScaler(),LogisticRegression(C=.003,max_iter=2000,class_weight='balanced')).fit(E[~q],y[~q]);o[q]=h.decision_function(E[q])
a=[(round(float(roc_auc_score(y[c==k],p[c==k])),3),round(float(roc_auc_score(y[c==k],o[c==k])),3)) for k in sorted(set(c))]
print('zero-shot AUC',roc_auc_score(y,p),'retrained head LOCO',roc_auc_score(y,o));print(a)
d=np.array([b-x for x,b in a]);print('mean per-conv gain',d.mean().round(3),'improved',(d>0).sum(),len(d))
