"""Open-loop: looming on the left eye at 6 azimuths (each LPLC2/LC4 neuron driven by where it looks,
retino.py), 300 ms, 3 seeds. Reads DNp02, DNp11 and their balance.  .venv/bin/python tools/fb_probe.py"""
import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
def test(a):
    az, seed = a
    from brain import Brain; import fly_world as fw; from retino import loom_map
    lm=loom_map(); g=lm[lm.side=="left"]
    b=Brain(seed=seed); ix=np.array([b.id2i[f] for f in g.index]); d=az-g.az_deg.to_numpy()
    b.rates[ix]=120*np.exp(-d*d/(2*30**2)); c=b.step_ms(300)
    r=lambda k: float(c[b.idx(fw.MOTOR[k])].sum()/len(fw.MOTOR[k])/0.3)
    return az, r("DNp02"), r("DNp11"), r("GF_L"), r("ESC_L"), r("ESC_R")
if __name__=="__main__":
    with ProcessPoolExecutor(10) as ex: res=list(ex.map(test,[(az,s) for az in (0,30,60,90,120,150) for s in range(3)]))
    df=pd.DataFrame(res,columns=["predator_az","DNp02","DNp11","GF_L","ESC_L","ESC_R"]).groupby("predator_az").mean().round(1)
    df["fb"]=((df.DNp11-df.DNp02)/(df.DNp11+df.DNp02)).round(2); print(df.to_string())
