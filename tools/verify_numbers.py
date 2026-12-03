"""Recompute the numbers quoted in README.md / the report from the result files."""
import json, sys; sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, pandas as pd
R = Path("results")
def meta(d): return json.loads((R / d / "meta.json").read_text())
def tl(d): return pd.read_csv(R / d / "timeline.csv")

print("== brain size");
from brain import load_connectome; ids, wt = load_connectome(); print(" neurons", len(ids), "synapse pairs", wt.nnz)

print("== loom (seed 0)")
m = meta("loom"); launch = m["config"]["predator"]["launch_s"] * 1000
print(" launch", launch, "takeoffs", m["takeoffs_ms"], "-> first after launch", m["takeoffs_ms"][0] - launch,
      "predator speed", m["config"]["predator"].get("speed"))
for d in ["loom_no_DNp01", "loom_no_LPLC2"]:
    mm = meta(d); print(f" {d}: caught_ms {mm['caught_ms']} takeoffs {mm['takeoffs_ms']}")

print("== bitter / wind / heat: max active neurons per 5 ms, motor modes")
for d in ["bitter", "wind", "heat"]:
    t = tl(d); print(f" {d}: max n_active {t.n_active.max()}  mean {t.n_active.mean():.0f}  modes {t['mode'].value_counts().to_dict()}")

print("== validation"); v = pd.read_csv(R / "validation.csv"); print(v[["test", "rate_hz", "passed"]].to_string(index=False))

print("== lesion screen (geom)")
ls = pd.read_csv(R / "lesion_screen.csv"); runs = pd.read_csv(R / "lesion_runs.csv")
print(" types", len(ls), " caught>0:", ls[ls.caught_frac > 0][["lesion", "caught_frac"]].values.tolist())
print(ls.sort_values("delay_ms")[["lesion", "delay_ms"]].round(0).to_string(index=False))
intact = runs[runs.lesion == "intact"]; print(" intact per seed", intact.first_takeoff_ms.tolist(), "sd", intact.first_takeoff_ms.std().round(1))

print("== lesion screen (flyvis)")
lf = pd.read_csv(R / "lesion_screen_flyvis.csv"); rf = pd.read_csv(R / "lesion_runs_flyvis.csv")
print(" types", len(lf)); i2 = rf[rf.lesion == "intact"]; print(" intact", i2.first_takeoff_ms.tolist(), "caught", i2.caught.sum(), "/", len(i2))
print(lf.sort_values("caught_frac", ascending=False).head(12)[["lesion", "first_takeoff_ms", "caught_frac", "delay_ms"]].round(1).to_string(index=False))

print("== sugar feeding")
t = tl("sugar"); on = t[t.in_sugar > 0]; fed = t[t["mode"] == "feeding"]
print(" first on sugar", on.t_ms.min() if len(on) else None, "first feeding", fed.t_ms.min() if len(fed) else None)

print("== flight"); print(" ", json.loads((R / "loom_flight" / "flight.json").read_text()) | {"path": "..."}, "takeoffs", meta("loom_flight")["takeoffs_ms"])
import h5py
with h5py.File("ext/flybody-data/flight/flight-dataset_saccade-evasion_augmented.hdf5") as f:
    print("  evasion original/reflected", len(f["trajectory_type_indices/evasion_original"]), len(f["trajectory_type_indices/evasion_reflected"]))

print("== scientist runs")
for d in sorted((R / "scientist").glob("2*")):
    s = (d / "summary.md").read_text().strip().splitlines()[-1]
    print(" ", d.name, s)
