"""Re-run the key rows of the flyvis lesion screen with 4 processes and compare with the stored CSV."""
import sys, json, contextlib, io, warnings; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np, pandas as pd
KEY = ["DNp01", "LPLC2", "LC4", "AVLP396", "AVLP498", "DNp70", "PVLP069", "PVLP011", "DNp04", "PVLP017"]

def job(a):
    lesion, seed = a
    warnings.filterwarnings("ignore")
    import torch; torch.set_num_threads(1)
    import fly_world as fw
    out = f"scratch/vfs/{lesion or 'intact'}_s{seed}"
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run("loom", duration=1.0, video=False, silence=(lesion,) if lesion else (), seed=seed, outdir=out, vision="flyvis")
    m = json.load(open(out + "/meta.json")); t = m["takeoffs_ms"] or []
    return dict(lesion=lesion or "intact", seed=seed, first=t[0] if t else np.nan, caught=m["caught_ms"] is not None)

if __name__ == "__main__":
    jobs = [(l, s) for l in [None] + KEY for s in range(3)]
    with Pool(4) as p:
        new = pd.DataFrame(p.map(job, jobs, chunksize=1))
    old = pd.read_csv("results/lesion_runs_flyvis.csv")
    m = new.merge(old[["lesion", "seed", "first_takeoff_ms", "caught"]], on=["lesion", "seed"], suffixes=("", "_old"))
    m["same"] = ((m["first"] == m.first_takeoff_ms) | (m["first"].isna() & m.first_takeoff_ms.isna())) & (m.caught == m.caught_old)
    print(m.to_string(index=False)); print("identical:", int(m.same.sum()), "/", len(m))
