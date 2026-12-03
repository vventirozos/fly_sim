"""
Event-driven wrapper around the fly-brain PyTorch LIF model (Shiu et al. 2024).

Same neuron/synapse equations and parameters as fly-brain/code/run_pytorch.py,
but the recurrent input is computed only from neurons that spiked this step
(rows of W^T gathered with scipy), instead of a full sparse mat-vec. On CPU this
is ~100x faster because only a handful of the 138k neurons fire per 0.1 ms step.

The brain can be advanced in chunks (step_ms) with time-varying input rates, so
it can be driven from a body/world simulation in closed loop.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
BRAIN_DIR = ROOT / "fly-brain"
sys.path.insert(0, str(BRAIN_DIR / "code"))

from run_pytorch import MODEL_PARAMS, DT  # noqa: E402  (same params as the repo)

PATH_COMP = BRAIN_DIR / "data" / "2025_Completeness_783.csv"
PATH_CONN = BRAIN_DIR / "data" / "2025_Connectivity_783.parquet"
PATH_WT_CACHE = ROOT / "cache" / "wt_pre_post.npz"


def load_connectome():
    """Return (flywire_ids array, scipy CSR W^T with rows=presynaptic, cols=postsynaptic)."""
    ids = pd.read_csv(PATH_COMP, index_col=0).index.to_numpy()
    if PATH_WT_CACHE.exists():
        return ids, sp.load_npz(PATH_WT_CACHE).tocsr()
    df = pd.read_parquet(PATH_CONN, columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    n = len(ids)
    wt = sp.coo_matrix(
        (df["Excitatory x Connectivity"].to_numpy(np.float32),
         (df["Presynaptic_Index"].to_numpy(), df["Postsynaptic_Index"].to_numpy())),
        shape=(n, n)).tocsr()          # duplicates are summed, like torch coalesce
    wt.sum_duplicates()
    PATH_WT_CACHE.parent.mkdir(exist_ok=True)
    sp.save_npz(PATH_WT_CACHE, wt)
    return ids, wt


class Brain:
    def __init__(self, params=MODEL_PARAMS, dt=DT, seed=0):
        self.p = params
        self.dt = dt
        self.ids, self.wt = load_connectome()
        self.n = len(self.ids)
        self.id2i = {fid: i for i, fid in enumerate(self.ids)}
        self.rng = np.random.default_rng(seed)
        self.t_ms = 0.0

        self.syn_factor = dt / params["tauSyn"]
        self.mem_factor = dt / params["tauMem"]
        self.delay_steps = int(params["tDelay"] / dt)
        self.refrac_steps_default = int(round(params["tRefrac"] / dt))
        self.refrac_steps = np.full(self.n, self.refrac_steps_default, dtype=np.float32)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        n = self.n
        self.v = np.full(n, self.p["v0"], dtype=np.float32)
        self.g = np.zeros(n, dtype=np.float32)
        self.delay = np.zeros((self.delay_steps + 1, n), dtype=np.float32)
        self.spikes = np.zeros(n, dtype=bool)
        self.refrac = self.refrac_steps.copy()
        self.rates = np.zeros(n, dtype=np.float32)
        self.t_ms = 0.0

    def idx(self, flywire_ids):
        return np.array([self.id2i[f] for f in flywire_ids if f in self.id2i], dtype=np.int64)

    def set_rate(self, indices, hz):
        """Poisson drive (Hz) into a set of neurons; mimics optogenetic/sensory input."""
        self.rates[indices] = hz

    def silence(self, indices):
        """Silence neurons: remove all their synapses (as in the repo's silencing)."""
        keep = np.ones(self.n, dtype=np.float32)
        keep[indices] = 0
        mask = sp.diags(keep)
        self.wt = (mask @ self.wt @ mask).tocsr()   # zero rows (outputs) and columns (inputs)
        self.wt.eliminate_zeros()

    # ------------------------------------------------------------------ sim
    def step_ms(self, ms):
        """Advance `ms` milliseconds. Returns spike counts per neuron (int32 array)."""
        p, n = self.p, self.n
        steps = int(round(ms / self.dt))
        counts = np.zeros(n, dtype=np.int32)
        stim_p = self.rates * (self.dt / 1000.0)
        stim_idx = np.flatnonzero(stim_p)
        for _ in range(steps):
            # --- recurrent input from last step's spikes (event-driven)
            fired = np.flatnonzero(self.spikes)
            if fired.size:
                rec = np.asarray(self.wt[fired].sum(axis=0)).ravel().astype(np.float32)
                rec *= p["wScale"]
            else:
                rec = None

            # --- refractory counter (same as AlphaLIF.forward)
            self.refrac = np.where(self.spikes, 0.0, self.refrac + 1.0).astype(np.float32)
            not_refrac = self.refrac >= self.refrac_steps

            # --- synapse: conductance update uses OLD g for the voltage (as in the repo)
            g_old = self.g
            g_new = g_old * (1 - self.syn_factor) + self.delay[0] * not_refrac
            self.delay = np.roll(self.delay, -1, axis=0)
            self.delay[-1] = 0.0 if rec is None else rec

            # --- Poisson stimulus straight into V
            v = self.v
            if stim_idx.size:
                hit = stim_idx[self.rng.random(stim_idx.size) < stim_p[stim_idx]]
                v[hit] += p["wScale"] * p["scalePoisson"]

            # --- LIF
            v += self.mem_factor * (g_old - (v - p["vRest"]))
            spk = v > p["vThreshold"]
            v[spk] = p["vReset"]
            g_new[spk] = 0.0

            self.v, self.g, self.spikes = v, g_new, spk
            counts += spk
        self.t_ms += steps * self.dt
        return counts


def load_annotations():
    """FlyWire v783 neuron annotations (Schlegel et al. 2024), indexed by root_id."""
    ann = pd.read_csv(ROOT / "annotations" / "neuron_annotations.tsv", sep="\t",
                      low_memory=False)
    return ann.set_index("root_id")
