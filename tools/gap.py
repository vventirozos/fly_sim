import sys, numpy as np; sys.path.insert(0,'.')
from multiprocessing import Pool
def job(a):
    seed, g = a
    from vnc import VNC
    v=VNC(seed=seed); w=v.idx("DNg100"); t=v.table
    side=lambda i: str(t.loc[i,"rootSide"] if isinstance(t.loc[i,"rootSide"],str) else t.loc[i,"somaSide"])
    gf=v.idx("DNp01"); tt=v.idx("TTMn")
    pair=[(gi,[ti for ti in tt if side(ti)==side(gi)][0]) for gi in gf]
    v.clamp_rates(w,[100,100]); v.step_ms(900); base=v.R[tt].max()
    peak=0; gfr=25.0
    for c in range(10):           # 50 ms after one brain GF spike: EMA 25 Hz decaying (tau 20 ms)
        v.clamp_rates(np.r_[w,gf],[100,100,gfr,gfr])
        for gi,ti in pair: v.I[ti]=g*gfr
        rec=v.step_ms(5, record=tt); peak=max(peak, rec.max()); gfr*=0.75
    return seed,g,round(float(base),1),round(float(peak),1), [(side(a),side(b)) for a,b in pair]
if __name__=="__main__":
    with Pool(6) as p:
        res=p.map(job,[(s,g) for g in (150,200) for s in range(6)])
    for g in (150,200):
        r=[x for x in res if x[1]==g]; print(f"g={g:3d}: TTMn base {[x[2] for x in r]} peak after GF spike {[x[3] for x in r]}")
    print("pairs", res[0][4])
