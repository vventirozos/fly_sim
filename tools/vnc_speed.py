import sys, time, numpy as np, scipy.sparse as sp; sys.path.insert(0,'.')
from vnc import VNC
from scipy.sparse.csgraph import breadth_first_order
v=VNC(seed=0); print("WT dtype", v.WT.dtype, "nnz", v.WT.nnz, "R dtype", v.R.dtype)
dn=np.flatnonzero((v.table["class"].astype(str).str.contains("descending")).to_numpy()); print("DNs", len(dn))
# reachability from DNs (pre->post graph = WT.T)
G=v.WT.T.tocsr(); seen=np.zeros(v.n,bool)
for d in dn: 
    if not seen[d]: seen[breadth_first_order(G, d, directed=True, return_predecessors=False)]=True
print("reachable from DNs:", seen.sum(), "of", v.n)
def trace(dt_ms, f32=False):
    v=VNC(seed=0, dt_ms=dt_ms)
    if f32: v.R=v.R.astype(np.float32)
    w=v.idx("DNg100"); gf=v.idx("DNp01"); pools=v.motor_pools(); mn=np.concatenate(list(pools.values()))
    v.clamp_rates(w,[100,100]); t=time.time(); v.step_ms(900); a=v.R[mn].copy()
    v.clamp_rates(np.r_[w,gf],[100,100,150,150]); v.step_ms(100); b=v.R[mn].copy()
    return time.time()-t, a, b
t0,a0,b0=trace(0.5); print(f"dt 0.5: {t0:.1f}s for 1.0 s")
for dt,f in [(1.0,False),(0.5,True),(1.0,True)]:
    t,a,b=trace(dt,f); print(f"dt {dt} f32={f}: {t:.1f}s  corr settled {np.corrcoef(a,a0)[0,1]:.3f} after-GF {np.corrcoef(b,b0)[0,1]:.3f}  max|diff| {np.abs(b-b0).max():.1f} Hz")
