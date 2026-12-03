"""Open-loop probe: stimulate each 'danger' sensory population and list which
descending / motor neurons respond. This is how the brain->body readout was chosen.
    .venv/bin/python tools/probe_dangers.py   (from the project root; writes scratch/results_probe.csv)"""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, ".")
from brain import Brain, load_annotations

ann = load_annotations()
def ids(mask): return ann[mask].index.to_numpy()
ct = ann.cell_type.astype(str); sub = ann.cell_sub_class.astype(str)
DANGERS = {
    "loom_left":  (ids((ct.isin(["LPLC2","LC4"])) & (ann.side=="left")), 120),
    "loom_both":  (ids(ct.isin(["LPLC2","LC4"])), 120),
    "bitter":     (ids(sub=="bitter"), 150),
    "heat":       (ids(sub=="heating"), 150),
    "wind":       (ids(sub=="wind_gravity"), 100),
    "sugar(ctrl)":(ids(sub=="sugar"), 150),
}
MN9 = ann.index[ct == "CB0701"].tolist()          # MN9 = CB0701 in FlyWire v783
out_mask = ann.super_class.isin(["descending","motor"])
T = 500
rows = []
for name, (fids, hz) in DANGERS.items():
    b = Brain(seed=0); ix = b.idx(fids); b.set_rate(ix, hz)
    t = time.time(); c = b.step_ms(T); el = time.time() - t
    rate = c / (T / 1000)
    df = pd.DataFrame({"fid": b.ids, "hz": rate})
    df = df[df.hz > 0].join(ann[["super_class", "cell_type", "side"]], on="fid")
    out = df[df.fid.isin(ann[out_mask].index) | df.fid.isin(MN9)].copy()
    out["cell_type"] = out.cell_type.fillna("?").where(~out.fid.isin(MN9), "MN9")
    agg = out.groupby(["cell_type", "side"]).hz.max().sort_values(ascending=False).head(12)
    print(f"\n== {name}: {len(ix)} neurons @ {hz}Hz, active total={len(df)}  ({el:.1f}s)")
    print("   " + ", ".join(f"{t}/{s[0] if isinstance(s,str) else '?'}={h:.0f}" for (t, s), h in agg.items()) or "   (no DN/MN output)")
    for (t, s), h in agg.items(): rows.append((name, t, s, h))
pd.DataFrame(rows, columns=["danger", "cell_type", "side", "max_hz"]).to_csv("scratch/results_probe.csv", index=False)
