import sys, json, contextlib, io; sys.path.insert(0,'.')
from multiprocessing import Pool
def job(a):
    sc, seed, sil = a
    import fly_world as fw
    out=f"scratch/vc_{sc}_{seed}_{'_'.join(sil) or 'intact'}"
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(sc, duration=1.2, video=False, seed=seed, vnc=True, silence=sil, outdir=out)
    m=json.load(open(out+"/meta.json")); return sc, sil, seed, m["takeoffs_ms"], m["caught_ms"]
if __name__=="__main__":
    jobs=[(sc,s,()) for sc in ("loom","loom_static") for s in range(3)]+[("loom",s,("DNp01",)) for s in range(3)]
    with Pool(9) as p:
        for r in sorted(p.map(job, jobs)): print(r)
