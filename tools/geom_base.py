import sys, json, contextlib, io; sys.path.insert(0,'.')
from multiprocessing import Pool
def job(a):
    sc, seed = a
    import fly_world as fw
    out=f"scratch/gb_{sc}_{seed}"
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(sc, duration=1.2, video=False, seed=seed, outdir=out)
    m=json.load(open(out+"/meta.json")); return sc, seed, m["takeoffs_ms"], m["caught_ms"]
if __name__=="__main__":
    with Pool(12) as p:
        for r in sorted(p.map(job, [(sc,s) for sc in ("loom","loom_front","loom_static","jump_control") for s in range(3)])): print(r)
