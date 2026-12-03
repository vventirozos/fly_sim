import sys, numpy as np; sys.path.insert(0,'.')
from multiprocessing import Pool
def job(a):
    seed, walk = a
    from vnc import VNC
    v=VNC(seed=seed); w=v.idx("DNg100"); ttm=v.idx("TTMn"); gf=v.idx("DNp01")
    v.clamp_rates(w,[walk]*2); v.step_ms(800); b=v.step_ms(100, record=ttm).max(0)
    v.clamp_rates(np.r_[w,gf],[walk,walk,100,100]); r=v.step_ms(40, record=ttm).max(0)
    x=v.I+v.WT@v.R-v.theta
    return seed, walk, b.round(1).tolist(), r.round(1).tolist(), x[ttm].round(0).tolist(), v.theta[ttm].round(0).tolist()
if __name__=='__main__':
  with Pool(12) as p:
    for r in p.map(job, [(s,w) for w in (0,50,100) for s in range(6)]):
        print(f"seed {r[0]} walk {r[1]:3d}: TTMn base {r[2]} -> GF100 {r[3]}   net input-theta {r[4]} theta {r[5]}")
