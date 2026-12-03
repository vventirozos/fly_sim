"""
Where each looming detector neuron looks: a front-to-back position in the visual field for every
FlyWire LPLC2 and LC4 neuron, derived from the connectome.

FlyWire's optic-lobe column table (Codex, column_assignment.csv.gz; both eyes) gives ~780 columns per
eye a position (x, y) for 31 columnar cell types (T4, T5, T2, Tm ...). An LPLC2 or LC4 neuron's place
is the synapse-weighted mean x of the columnar cells that connect to it (LPLC2: mainly T4/T5; LC4: T2,
Tm2/3/4). Check that the map is real: with it, LC4 -> DNp11 synapses fall and LC4 -> DNp02 synapses
rise along x (r = -0.77 and +0.37..+0.60, both eyes), the opposing gradients reported by Dombrovski
et al. 2023, where DNp11 gets the LC4 that look backward. That fixes the direction: larger x = further
forward. Elevation is not used (the table's y direction has no such anchor).

Download once (README, Setup):  ext/columns/column_assignment.csv.gz
"""
from pathlib import Path

import numpy as np
import pandas as pd

from brain import load_annotations, load_connectome

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "ext" / "columns" / "column_assignment.csv.gz"
CACHE = ROOT / "cache" / "loom_rf.csv"
# One eye sees from a little across the midline in front to almost straight behind (azimuth measured
# from straight ahead towards that eye's side). Assumed linear in the column position.
AZ_FRONT, AZ_BACK = -10.0, 160.0


def loom_map():
    """DataFrame indexed by FlyWire id: cell_type, side, u (0 = rearmost column .. 1 = frontmost),
    az_deg (azimuth of the receptive-field centre in that eye), column_synapses."""
    if CACHE.exists():
        return pd.read_csv(CACHE, index_col=0)
    if not TABLE.exists():
        raise FileNotFoundError(f"{TABLE} is missing: see README, Setup (optic-lobe column table)")
    col = pd.read_csv(TABLE)
    ann = load_annotations()
    ct = ann.cell_type.astype(str)
    ids, wt = load_connectome()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    rows = []
    for side in ("left", "right"):
        c = col[col.hemisphere == side]
        ci = pos.reindex(c.root_id).dropna().astype(int)
        cx = c.set_index("root_id").x.reindex(ci.index).to_numpy(float)
        lo, hi = cx.min(), cx.max()
        A = abs(wt[ci.to_numpy()])                                  # columnar cells (rows) -> everything
        for typ in ("LPLC2", "LC4"):
            fid = ann.index[(ct == typ) & (ann.side == side)]
            tg = pos.reindex(fid).dropna().astype(int)
            M = A[:, tg.to_numpy()].toarray()
            tot = M.sum(0)
            x = (M * cx[:, None]).sum(0) / np.maximum(tot, 1e-9)
            u = np.clip((x - lo) / (hi - lo), 0, 1)
            for f, ui, t in zip(tg.index, u, tot):
                rows.append(dict(root_id=f, cell_type=typ, side=side, u=round(float(ui), 4),
                                 az_deg=round(float(AZ_BACK + (AZ_FRONT - AZ_BACK) * ui), 1),
                                 column_synapses=int(t)))
    df = pd.DataFrame(rows).set_index("root_id")
    CACHE.parent.mkdir(exist_ok=True)
    df.to_csv(CACHE)
    return df
