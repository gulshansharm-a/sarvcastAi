
import sys, wave, traceback
sys.path.insert(0,"/root/llmExp")
import numpy as np
from sravaani_torch import SraVaaniTorchLive
r=SraVaaniTorchLive(device="cuda",lookahead_ms=0)
cfg=r.model.config
print("CFG",{k:getattr(cfg,k) for k in ["chunk_size","shift_size","pre_encode_cache_size","min_sampling_frames"]},flush=True)
orig=r._run_chunk
def wrapped(length):
    idx=r.feat_idx-r.feat_base
    T=len(r.frames)
    print("RUN",idx,T,r.feat_idx,r.feat_base,r.feat_count,flush=True)
    if idx<0 or idx>=T:
        print("BAD_INDEX_SKIP",flush=True)
        return ""
    return orig(length)
r._run_chunk=wrapped
with wave.open("/root/llmExp/test_hi.wav","rb") as wf:
    rate=wf.getframerate(); pcm=np.frombuffer(wf.readframes(wf.getnframes()),dtype="<i2").astype(np.float32)/32768.0
step=int(rate*0.08); block=int(1.5/0.08)
try:
    for n,i in enumerate(range(0,len(pcm),step)):
        r.feed(pcm[i:i+step])
        if (n+1)%block==0: r.feed(np.zeros(int(rate*0.45),dtype=np.float32))
    print("FINAL",repr(r.finalize()),flush=True)
except Exception:
    traceback.print_exc()
