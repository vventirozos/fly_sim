import sys, numpy as np; sys.path.insert(0,'.')
from multiprocessing import Pool
TESTS=[("none",[]),("DNa02 L",[("DNa02","LHS")]),("DNa02 R",[("DNa02","RHS")]),("MDN both",[("MDN",None)]),("DNp09 both",[("DNp09",None)]),("DNb08 L",[("DNb08","LHS")])]
def job(seed):
    from vnc import VNC
    v=VNC(seed=seed); w=v.idx("DNg100"); pools=v.motor_pools()
    S={s:np.concatenate([ix for (leg,m),ix in pools.items() if leg[0]==s]) for s in "LR"}
    v.clamp_rates(w,[100]*2); v.step_ms(800); R0=v.R.copy()
    v.step_ms(100); base={s:v.R[S[s]].sum() for s in "LR"}; R0=v.R.copy()
    out=[]
    for name,spec in TESTS:
        v.R=R0.copy(); ix=np.concatenate([w]+[v.idx(t,sd) for t,sd in spec]) 
        v.clamp_rates(ix,[100]*len(ix)); v.step_ms(100)
        out.append((name, v.R[S["L"]].sum()/base["L"], v.R[S["R"]].sum()/base["R"], len(ix)-2))
    return seed,out
if __name__=="__main__":
    with Pool(6) as p:
        for seed,out in p.map(job, range(4)):
            print("seed",seed, "  ".join(f"{n}(n={k}): L{l:.2f} R{r:.2f}" for n,l,r,k in out))
