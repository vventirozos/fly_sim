"""Re-run the simulations behind the README's learning, flyvis self-motion and nerve-cord claims.
    .venv/bin/python tools/verify_sims.py   (about an hour, 4 processes)"""
import sys, json, contextlib, io, warnings, collections; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np, pandas as pd


def job(a):
    kind, sc, seed, opt = a
    warnings.filterwarnings("ignore")
    import torch; torch.set_num_threads(1)
    import fly_world as fw
    out = f"scratch/vsim/{kind}_{sc}_{seed}_{abs(hash(str(opt))) % 10**6}"
    kw = dict(video=False, seed=seed, outdir=out)
    if kind == "odor":
        kw["train"] = opt
    elif kind == "vis":
        if opt == "geom":
            kw.update(vision="geom", duration=1.2)
        else:
            fw.VISION_CFG.update(k_inh=opt[0], threshold=opt[1], efference_ms=0.0)
            kw.update(vision="flyvis", duration=1.2)
    elif kind == "vnc":
        kw.update(vnc=True, silence=tuple(opt))
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(sc, **kw)
    m = json.load(open(out + "/meta.json"))
    tl = pd.read_csv(out + "/timeline.csv")
    r = dict(kind=kind, scenario=sc, seed=seed, opt=str(opt), takeoffs=m["takeoffs_ms"], caught=m["caught_ms"])
    if kind == "odor":
        inod = tl[tl.odor_conc > 0.3]
        r.update(active=float(inod.n_active.mean()), turn_ms=int((inod["mode"] == "turn").sum() * 5))
    return r


if __name__ == "__main__":
    jobs = [("odor", sc, s, tr) for sc in ("odor_A", "odor_B") for tr in ([], ["A:PPL1"]) for s in range(3)]
    jobs += [("vnc", "loom", s, []) for s in range(3)] + [("vnc", "loom_static", s, []) for s in range(3)] + \
            [("vnc", "loom", s, ["DNp01"]) for s in range(3)]
    for opt in [(0.0, 0.15), (3.0, 0.12), (4.0, 0.14), (6.0, 0.08), "geom"]:
        jobs += [("vis", sc, s, opt) for sc in ("loom", "loom_front", "loom_static", "jump_control") for s in range(3)]
    with Pool(4) as p:      # flyvis renders on the GPU: more than ~4 at once lose frames
        res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame(res)
    df.to_json("scratch/vsim_results.json", orient="records")
    od = df[df.kind == "odor"]
    print("== odor (mean over 3 seeds)\n", od.groupby(["scenario", "opt"])[["active", "turn_ms"]].mean().round(1).to_string())
    print("== vnc")
    for _, r in df[df.kind == "vnc"].iterrows():
        print(f"  {r.scenario} silence={r.opt} seed {r.seed}: takeoffs {r.takeoffs[:2]} caught {r.caught}")
    print("== flyvis self-motion table (duration 1.2 s)")
    for opt, g in df[df.kind == "vis"].groupby("opt"):
        att = g[g.scenario.isin(["loom", "loom_front"])]
        ctl = g[g.scenario.isin(["loom_static", "jump_control"])]
        false = sum(len([t for t in tk if t != 300.0]) for tk in ctl.takeoffs)
        first = sorted(tk[0] for tk in att.takeoffs if tk)
        print(f"  {opt}: false takeoffs {false}  caught {int(att.caught.notna().sum())}/{len(att)}  first escape {first}")
