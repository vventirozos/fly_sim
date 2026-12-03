import sys, json, contextlib, io; sys.path.insert(0,'.')
from multiprocessing import Pool
def job(a):
    scen, seed, sil, k, thr, eff = a
    import torch; torch.set_num_threads(1)
    import fly_world as fw
    fw.VISION_CFG.update(k_inh=k, threshold=thr, efference_ms=eff)
    out=f"scratch/vs_{scen}_{seed}_{'_'.join(sil) or 'intact'}_{k}_{thr}_{eff}"
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(scen, duration=1.2, video=False, seed=seed, vision="flyvis", silence=sil, outdir=out)
    m=json.load(open(out+"/meta.json")); return (k, thr, eff), scen, seed, m["takeoffs_ms"], m["caught_ms"]
if __name__=="__main__":
    import collections
    combos=[(0.0,0.15,250),(0.0,0.15,350),(2.0,0.12,250),(3.0,0.12,300),(4.0,0.14,200)]
    jobs=[(sc,s,(),k,t,e) for k,t,e in combos for sc in ("loom","loom_front","loom_static","jump_control") for s in range(3)]
    with Pool(12) as p: res=p.map(job, jobs)
    agg=collections.defaultdict(lambda: dict(caught=0,attacks=0,false=0,first=[]))
    for kt,sc,seed,tk,cg in res:
        a=agg[kt]
        if sc in ("loom","loom_front"):
            a["attacks"]+=1; a["caught"]+= cg is not None; a["first"]+= tk[:1]
        else:
            a["false"]+= len([t for t in tk if t!=300.0])
    for kt,a in agg.items():
        print(f"k={kt[0]} thr={kt[1]} eff={kt[2]}: caught {a['caught']}/{a['attacks']}  false takeoffs in controls {a['false']}  first escape {sorted(a['first'])}")
