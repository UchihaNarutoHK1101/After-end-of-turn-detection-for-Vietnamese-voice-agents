# per-channel silero VAD -> prob arrays at 32ms
import sys,subprocess,numpy as np,onnxruntime as ort
f,o=sys.argv[1:3]
pcm=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ar','16000','-ac','2','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32).reshape(-1,2)
so=ort.SessionOptions();so.intra_op_num_threads=1
s=ort.InferenceSession('models/silero.onnx',so)
n=len(pcm)//512; st=np.zeros((2,2,128),np.float32);ctx=np.zeros((2,64),np.float32);P=np.zeros((n,2),np.float32);sr=np.array(16000,np.int64)
for i in range(n):
    x=pcm[i*512:(i+1)*512].T; inp=np.concatenate([ctx,x],1).astype(np.float32)
    out,st=s.run(None,{'input':inp,'state':st,'sr':sr}); P[i]=out[:,0]; ctx=x[:,-64:]
np.savez(o,pcm=(np.clip(pcm,-1,1)*32767).astype(np.int16),P=P); print(f,len(pcm)/16000,(P>.5).mean(0),((P>.5).all(1)).mean())
