import numpy as np, pandas as pd, scipy.sparse as sp, sys
sys.path.insert(0,'.'); import vnc as V
D="ext/vnc/data/manc t1 connectome data/"
W=pd.read_csv(D+"W_20250813_DNtoMN_unsorted.csv").drop(columns="bodyId_pre").to_numpy(float)
t=pd.read_csv(D+"wTable_20250813_DNtoMN_unsorted_withModules.csv"); n=len(t)
mn=np.flatnonzero((t["class"]=="motor neuron").to_numpy())
WT=sp.csr_matrix(0.03*W).T.tocsr()
s=t["size"].to_numpy(float); med=np.nanmedian(s); s=np.where(np.isnan(s)|(s==0),med,s)/med
def rhythmic(x, dt=0.0005):
    x=x[int(0.3/dt):]; amp=x.max()-x.min()
    if amp<5: return 0, 0
    y=x-x.mean(); P=np.abs(np.fft.rfft(y))**2; f=np.fft.rfftfreq(len(y),dt)
    band=(f>=3)&(f<=30); pk=np.argmax(P*band); return P[pk]/P[1:].sum(), f[pk]
def run(seed, stim):
    rng=np.random.default_rng(seed); p=V.PARAMS
    tau=V._trunc_normal(rng,*p["tau"],n); a=V._trunc_normal(rng,*p["a"],n)/s; th=V._trunc_normal(rng,*p["theta"],n)*s; fr=V._trunc_normal(rng,*p["rmax"],n)
    R=np.zeros(n); I=np.zeros(n); 
    for i,c in stim: I[i]=c
    dt=0.0005; rec=[]
    for k in range(int(1.2/dt)):
        R=R+dt*(np.maximum(fr*np.tanh(a/fr*(I+WT@R-th)),0)-R)/tau; rec.append(R[mn].copy())
    rec=np.array(rec).T
    act=[j for j in range(len(mn)) if rec[j].max()>1]
    rh=[(j,)+rhythmic(rec[j]) for j in act]; good=[r for r in rh if r[1]>0.3]
    fq=np.median([r[2] for r in good]) if good else 0
    return len(act), len(good), fq
for stim_name, stim in [("L DNg100 250",[(31,250)]),("L DNg100 400",[(31,400)]),("L DNg100 600",[(31,600)]),("both DNg100 400",[(31,400),(132,400)])]:
    res=[run(sd, stim) for sd in range(8)]
    print(f"{stim_name:18s}: active MNs {[r[0] for r in res]}  rhythmic {[r[1] for r in res]}  freq {[round(r[2],1) for r in res]}")
