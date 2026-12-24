import json,re,csv,base64,subprocess,numpy as np,onnxruntime as ort,time
from transformers import WhisperFeatureExtractor
from sklearn.metrics import roc_auc_score as auc
H=open('/mnt/project-files/eot-vi/phep-thu/gan_nhan.html',encoding='utf-8').read()
D=json.JSONDecoder().raw_decode(H,H.index('const D=')+8)[0]
K=list(csv.DictReader(open('/mnt/project-files/eot-vi/phep-thu/dap_an_KHONG_MO_TRUOC.csv')))
assert [d['id'] for d in D]==[int(k['id']) for k in K]
fe=WhisperFeatureExtractor(chunk_length=8);X=[]
for d in D:
    r=subprocess.run(['ffmpeg','-v','error','-i','-','-f','s16le','-ar','16000','-ac','1','-'],input=base64.b64decode(d['a']),capture_output=True,check=True).stdout
    a=np.frombuffer(r,np.int16).astype(np.float32)/32767;a=a[-128000:];a=np.pad(a,(128000-len(a),0))
    X.append(fe(a,sampling_rate=16000,return_tensors='np',padding='max_length',max_length=128000,truncation=True,do_normalize=True).input_features.astype(np.float32))
c=lambda n:np.array([float(k[n]) for k in K]);y=c('auto_label').astype(int);g=c('gap_s');rng=np.random.default_rng(0)
S={}
for m in('gpu','cpu'):
    so=ort.SessionOptions();so.intra_op_num_threads=4;s=ort.InferenceSession(f'models/smart-turn-v3.2-{m}.onnx',so)
    S[m]=np.array([float(np.ravel(s.run(None,{'input_features':x})[0])[0]) for x in X])
    k=c('smart_turn_v32_'+m);print(m,'fresh AUC',round(auc(y,S[m]),3),'key AUC',round(auc(y,k),3),'corr',round(np.corrcoef(S[m],k)[0,1],3),'same decision',((S[m]>.5)==(k>.5)).mean())
def ci(f):
    b=[f(j) for j in (rng.integers(0,200,200) for _ in range(2000)) if len(set(y[j]))==2];return np.percentile(b,[2.5,97.5]).round(3)
p=c('smart_turn_v32_gpu');h=c('head_loco')
for n,v in(('st fresh',S['gpu']),('st key',p),('head',h)):print(n,round(auc(y,v),3),ci(lambda j:auc(y[j],v[j])))
print('gain',round(auc(y,h)-auc(y,p),3),ci(lambda j:auc(y[j],h[j])-auc(y[j],p[j])))
q=p>.5;print('at .5: cut',q[y==0].mean(),'recognised end',q[y==1].mean())
G=g[y==0]
for T in(.3,.6,1,1.5,2,3):print('timeout',T,'cut',(G>T).mean())
# model says done -> reply at 0.2s, otherwise fall back to timeout T; mean wait over true ends
for tgt in(.1,.2,.3):
    r={'timeout':min(T for T in np.arange(.2,9,.05) if (G>T).mean()<=tgt)}
    for n,v in(('smart turn',p),('head',h)):
        r[n]=min(np.where(v[y==1]>t,.2,T).mean() for t in np.append(np.unique(v),9e9) for T in np.arange(.2,9,.1) if ((v[y==0]>t)|(G>T)).mean()<=tgt)
    print('cut<=',tgt,{a:round(float(b),2) for a,b in r.items()})
