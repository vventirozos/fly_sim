import sys, numpy as np, pandas as pd; sys.path.insert(0,'.')
import vision as V
eyes=V.FlyvisEyes()
def replay(tag):
    raw=np.load(f"scratch/vis_{tag}/raw.npy"); eyes.reset(raw[0]); rows=[]
    for o in raw:
        out=eyes.step(o); rows.append([out["exp_L"],out["exp_R"],out["flow_L"],out["flow_R"]])
    a=np.array(rows); t=np.arange(1,len(a)+1)*5.0; return t,a
D={k:replay(k) for k in ["static","jump","noGF","intact"]}
for k,(t,a) in D.items(): np.save(f"scratch/vis_{k}/feat.npy", np.c_[t,a])
def score(k_inh):
    f=lambda a: np.maximum(a[:,:2]-k_inh*a[:,2:].mean(1,keepdims=True),0).max(1)
    t,a=D["static"]; neg1=f(a)[t>50].max()
    t,a=D["jump"];   neg2=f(a)[t>450].max()            # after the forced jump's 150 ms airborne window
    t,a=D["noGF"];   pos=f(a)[(t>=450)&(t<=600)].max()
    t,a=D["noGF"];   onset=t[(t>300)&(f(a)>1.05*max(neg1,neg2))]
    return neg1,neg2,pos,(onset[0] if len(onset) else None)
print(" k    static_max jump_max approach_max  margin  first>neg (noGF)")
for k in [0,0.5,1,1.5,2,3,4,6]:
    n1,n2,p,o=score(k); print(f"{k:4.1f}  {n1:.3f}      {n2:.3f}    {p:.3f}       {p/max(n1,n2,1e-9):.2f}   {o}")
t,a=D["jump"]; print("jump flow mean L/R at landing vs walking:", a[(t>300)&(t<500),2:].mean().round(3), a[t<250,2:].mean().round(3))
