"""
Ventral nerve cord (VNC) rate model, closed-loop capable.

Re-implementation (numpy, fixed-step Euler) of the firing-rate model of
Pugliese et al. 2025 (github.com/smpuglie/Pugliese_cpg_2025) on the full MANC
connectome (23,628 neurons):

    tau_i dR_i/dt = -R_i + max(0, rmax_i * tanh(a_i/rmax_i * (I_i + sum_j W'_ji R_j - theta_i)))
    W' = 0.03 * W   (exc and inh multipliers 0.03),   a_i /= size_i,  theta_i *= size_i
    tau ~ N(20 ms, 2 ms), a ~ N(1, 0.1), theta ~ N(7.5, 0.6), rmax ~ N(200, 10)  (truncated at 0)

Descending neurons (DNs) can be driven either with an input current (as in the paper)
or clamped to a firing rate copied from the brain model, which is how brain -> VNC is coupled.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ext" / "vnc" / "data" / "manc full vnc data"
CACHE = ROOT / "cache" / "manc_W_sparse.npz"
PARAMS = dict(tau=(0.020, 0.002), a=(1.0, 0.1), theta=(7.5, 0.6), rmax=(200.0, 10.0), w_mult=0.03)

LEG_OF = {("T1", "LHS"): "LF", ("T2", "LHS"): "LM", ("T3", "LHS"): "LH",
          ("T1", "RHS"): "RF", ("T2", "RHS"): "RM", ("T3", "RHS"): "RH"}


def load_manc():
    table = pd.read_feather(DATA / "wTable_20260522_allSynapses.feather")
    if CACHE.exists():
        W = sp.load_npz(CACHE).tocsr()
    else:
        dense = np.load(DATA / "W_20260522_allSynapses.npz")["arr_0"]   # [pre, post], signed synapse counts
        W = sp.csr_matrix(dense.astype(np.float32))
        del dense
        CACHE.parent.mkdir(exist_ok=True)
        sp.save_npz(CACHE, W)
    return table, W


def _trunc_normal(rng, mean, sd, n):
    x = rng.normal(mean, sd, n)
    return np.maximum(x, 1e-6)


class VNC:
    def __init__(self, seed=0, dt_ms=0.5):
        self.table, W = load_manc()
        self.n = len(self.table)
        rng = np.random.default_rng(seed)
        p = PARAMS
        self.tau = _trunc_normal(rng, *p["tau"], self.n)
        a = _trunc_normal(rng, *p["a"], self.n)
        theta = _trunc_normal(rng, *p["theta"], self.n)
        self.rmax = _trunc_normal(rng, *p["rmax"], self.n)
        size = self.table["size"].to_numpy(float)
        med = np.nanmedian(size)
        size = np.where(np.isnan(size) | (size == 0), med, size) / med
        f32 = np.float32   # float32 throughout: ~1.35x faster, identical results at this precision
        self.tau, self.rmax = self.tau.astype(f32), self.rmax.astype(f32)
        self.a, self.theta = (a / size).astype(f32), (theta * size).astype(f32)
        # post-synaptic input = W'^T R  -> store W'^T (rows = post) for fast mat-vec
        self.WT = (p["w_mult"] * W).T.tocsr().astype(np.float32)
        self.dt = np.float32(dt_ms / 1000.0)
        self.R = np.zeros(self.n, np.float32)
        self.I = np.zeros(self.n, np.float32)
        self.clamp_idx = np.array([], int)
        self.clamp_val = np.array([])

    # ------------------------------------------------------------- lookup
    def idx(self, type_name=None, side=None, cls=None):
        t = self.table
        m = np.ones(self.n, bool)
        if type_name is not None:
            m &= t["type"].astype(str).isin([type_name] if isinstance(type_name, str) else type_name).to_numpy()
        if side is not None:   # DNs: rootSide; others: somaSide
            s = t["rootSide"].fillna(t["somaSide"]).astype(str).to_numpy()
            m &= s == side
        if cls is not None:
            m &= (t["class"] == cls).to_numpy()
        return np.flatnonzero(m)

    def motor_pools(self):
        """{(leg, module): indices} for leg motor neurons with a motor-module label."""
        t = self.table
        mn = t[(t["class"] == "motor neuron") & (t["motor module"].astype(str) != "")]
        pools = {}
        for i, r in mn.iterrows():
            leg = LEG_OF.get((r.somaNeuromere, r.somaSide))
            if leg:
                pools.setdefault((leg, r["motor module"]), []).append(i)
        return {k: np.array(v) for k, v in pools.items()}

    # ------------------------------------------------------------- dynamics
    def set_current(self, indices, value):
        self.I[indices] = value

    def clamp_rates(self, indices, rates):
        """Force these neurons (e.g. DNs) to given firing rates (Hz), e.g. copied from the brain."""
        self.clamp_idx = np.asarray(indices, int)
        self.clamp_val = np.asarray(rates, np.float32)

    def silence(self, indices):
        keep = np.ones(self.n)
        keep[indices] = 0
        D = sp.diags(keep.astype(np.float32))
        self.WT = (D @ self.WT @ D).tocsr().astype(np.float32)

    def step_ms(self, ms, record=None):
        steps = int(round(ms / 1000 / float(self.dt)))
        rec = []
        for _ in range(steps):
            if self.clamp_idx.size:
                self.R[self.clamp_idx] = self.clamp_val
            x = self.I + self.WT @ self.R - self.theta
            act = np.maximum(self.rmax * np.tanh(self.a / self.rmax * x), 0.0)
            self.R += self.dt * (act - self.R) / self.tau
            if record is not None:
                rec.append(self.R[record].copy())
        if self.clamp_idx.size:
            self.R[self.clamp_idx] = self.clamp_val
        return np.array(rec) if record is not None else None
