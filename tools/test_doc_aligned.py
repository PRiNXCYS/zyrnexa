import sys, numpy as np
sys.argv=["x"]; sys.path.insert(0,"training/v5")
import train_v5 as T
from pathlib import Path
names=["cpython_lib","owasp","postgres","python_docs","rfc","simplewiki","v3_corpus"]
src={n:T.TokenSource("train",n,Path("data/v4")) for n in names}
ep={n:1.0 for n in names}
def run(aligned,N=1500):
    T.DOC_ALIGNED=aligned
    s=T.Sampler(src,ep,1024,4,0)
    fast=0; cnt=np.zeros(len(names))
    orig=T.TokenSource.window; seen=[]
    def spy(self,start,ctx):
        seen.append((self.name,start)); return orig(self,start,ctx)
    T.TokenSource.window=spy
    for _ in range(N):
        seen.clear(); x,y,d=s.next(); fast+= d is None
        for n,_ in seen: cnt[names.index(n)]+=1
        if aligned and d is None:
            for n,st in seen:
                o=src[n].offsets; a=np.searchsorted(o,st,"right"); b=np.searchsorted(o,st+1024,"right"); assert a==b,(n,st)
    T.TokenSource.window=orig
    return fast/N, cnt/cnt.sum()
f0,m0=run(False); f1,m1=run(True)
print("fast-path batches: old %.3f  new %.3f"%(f0,f1))
for n,a,b in zip(names,m0,m1): print(f"  {n:12s} mix old {a:.3f} new {b:.3f}")
