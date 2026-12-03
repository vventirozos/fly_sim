"""
Step 1 — lesion screen of the looming-escape circuit.

For every named cell type that fired during the intact 'loom' run, silence it and
re-run the closed-loop predator attack (no video) with several seeds. Records
whether the fly still escapes, how much later, and whether it gets caught.

    python lesion_screen.py            -> results/lesion_screen.csv
    python lesion_screen.py flyvis     -> results/lesion_screen_flyvis.csv (predator seen via flyvis eyes)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SEEDS = [0, 1, 2]
DURATION = 1.0
VISION = "flyvis" if "--vision=flyvis" in sys.argv or "flyvis" in sys.argv[1:] else "geom"
SUFFIX = "_flyvis" if VISION == "flyvis" else ""
OUT = ROOT / "results" / ("lesions" + SUFFIX)


def candidates():
    from brain import load_annotations
    ann = load_annotations()
    sp = pd.read_parquet(ROOT / "results" / "loom" / "spikes.parquet")
    sp = sp.join(ann[["cell_type"]], on="flywire_id").dropna(subset=["cell_type"])
    tot = sp.groupby("cell_type")["count"].sum()
    return sorted(tot[tot >= 3].index.tolist())


def job(args):
    lesion, seed = args
    import json
    import contextlib
    import io
    if VISION == "flyvis":
        import torch
        torch.set_num_threads(1)
    import fly_world as fw
    tag = lesion or "intact"
    out = OUT / f"{tag}_s{seed}"
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run("loom", duration=DURATION, video=False, silence=(lesion,) if lesion else (), seed=seed, outdir=out,
               vision=VISION)
    m = json.loads((out / "meta.json").read_text())
    t = m.get("takeoffs_ms") or []
    return dict(lesion=tag, seed=seed, first_takeoff_ms=t[0] if t else np.nan, n_escapes=len(t),
                caught=m.get("caught_ms") is not None, caught_ms=m.get("caught_ms"))


def main():
    types = candidates()
    print(f"{len(types)} cell types to lesion x {len(SEEDS)} seeds (+ intact)")
    jobs = [(None, s) for s in SEEDS] + [(t, s) for t in types for s in SEEDS]
    rows = []
    # flyvis renders the compound eyes on the GPU: with 12 renderers the GPU runs out of memory and frames
    # are silently lost (seen as changed results), so use 4 processes there
    with Pool(4 if VISION == "flyvis" else 12) as p:
        for i, r in enumerate(p.imap_unordered(job, jobs), 1):
            rows.append(r)
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}")
    df = pd.DataFrame(rows)
    base = df[df.lesion == "intact"].first_takeoff_ms.mean()
    s = (df.groupby("lesion")
         .agg(first_takeoff_ms=("first_takeoff_ms", "mean"), escapes=("n_escapes", "mean"),
              caught_frac=("caught", "mean"), seeds=("seed", "size"))
         .reset_index())
    s["delay_ms"] = s.first_takeoff_ms - base
    s.loc[s.first_takeoff_ms.isna(), "delay_ms"] = np.inf
    s = s.sort_values(["caught_frac", "delay_ms"], ascending=False)
    df.to_csv(ROOT / "results" / f"lesion_runs{SUFFIX}.csv", index=False)
    s.to_csv(ROOT / "results" / f"lesion_screen{SUFFIX}.csv", index=False)
    print(f"\nintact first takeoff: {base:.0f} ms")
    print(s.head(25).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
