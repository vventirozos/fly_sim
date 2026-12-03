"""
Mushroom body with dopamine-gated plasticity: a hybrid of rate model and connectome.

Why hybrid: in the spiking whole-brain model the antennal lobe ignites all-or-none. Driving the
projection neurons (PNs) of 3 glomeruli activates ~515 PNs and ~64% of Kenyon cells (KCs) for any
odor (overlap 0.98), so it cannot make odor-specific memories. Here the olfactory part is computed
from the same FlyWire wiring, but with the sparse KC coding the real fly has:

  odor (glomerulus -> concentration) -> uniglomerular PNs (rate)
    -> KCs: input = FlyWire PN->KC synapses; APL-like inhibition keeps the top 5% active
    -> MBONs: drive = FlyWire KC->MBON synapses x plastic factor
    -> MBON firing rates injected into the spiking brain (Poisson), which carries them to the motor DNs.

Learning (dopamine-gated, as in the fly): when a dopamine neuron (DAN) type fires, synapses from the
currently active KCs onto the MBONs in that DAN's compartment are depressed. Compartment membership
comes from FlyWire DAN->MBON synapses, normalised per MBON:
    P[kc, mbon] *= 1 - eta * C[dan, mbon]          for active kc
PPL1 DANs signal punishment (aversive memory), PAM DANs signal reward.
"""
import numpy as np
import pandas as pd

from brain import load_annotations, load_connectome

ODORS = {   # glomerulus -> relative PN drive. Glomeruli chosen with many uniglomerular PNs.
    "A": {"DM1": 1.0, "DM4": 1.0, "VA2": 1.0},
    "B": {"DL3": 1.0, "VA1d": 1.0, "DA2": 1.0},
}


class MushroomBody:
    def __init__(self, sparseness=0.05, pn_max_hz=100.0, mbon_max_hz=40.0):
        a = load_annotations()
        ct = a.cell_type.fillna("nan").astype(str)
        cc = a.cell_class.fillna("nan").astype(str)
        ids, wt = load_connectome()
        pos = pd.Series(np.arange(len(ids)), index=ids)

        def idx(mask):
            return pos.reindex(a.index[mask]).dropna().astype(int).to_numpy()

        self.ids = ids
        types = sorted(set(ct))
        self.glom_pn = {}
        for t in types:
            if "PN" in t and "_" in t:
                g = t.split("_")[0]
                ix = idx(ct == t)
                if len(ix):
                    self.glom_pn.setdefault(g, []).extend(ix.tolist())
        self.pn = np.array(sorted({i for v in self.glom_pn.values() for i in v}))
        self.pn_pos = {i: k for k, i in enumerate(self.pn)}
        self.kc = idx(cc == "Kenyon_Cell")
        self.mbon = idx(cc == "MBON")
        self.dan = idx(cc == "DAN")
        side = a.side.reindex(ids).astype(str).to_numpy()
        self.kc_side = side[self.kc]
        self.mbon_type = ct.reindex(ids[self.mbon]).to_numpy()
        W = wt.tocsr()
        self.W_pk = np.maximum(W[self.pn][:, self.kc].toarray(), 0).astype(np.float32)     # PN -> KC
        self.W_km = np.maximum(W[self.kc][:, self.mbon].toarray(), 0).astype(np.float32)   # KC -> MBON
        dm = np.abs(W[self.dan][:, self.mbon].toarray())
        dtype = ct.reindex(ids[self.dan]).to_numpy()
        C = pd.DataFrame(dm, index=dtype).groupby(level=0).sum()          # DAN type x MBON neuron
        self.C = (C / np.maximum(C.sum(0), 1e-9)).astype(np.float32)        # share of each MBON's DAN input
        self.P = np.ones_like(self.W_km)
        self.sparseness, self.pn_max_hz, self.mbon_max_hz = sparseness, pn_max_hz, mbon_max_hz
        self.norm = None
        self.norm = np.percentile(self.mbon_drive(self.kc_code(self.pn_rates(ODORS["A"]))), 95)

    # ------------------------------------------------------------------ coding
    def pn_rates(self, odor, conc=1.0):
        r = np.zeros(len(self.pn), np.float32)
        for g, w in odor.items():
            for i in self.glom_pn.get(g, []):
                r[self.pn_pos[i]] = self.pn_max_hz * w * conc
        return r

    def kc_code(self, pn_rates):
        """Binary KC activity: top `sparseness` fraction per hemisphere (APL-like inhibition)."""
        x = pn_rates @ self.W_pk
        act = np.zeros(len(self.kc), np.float32)
        for s in ("left", "right"):
            m = (self.kc_side == s) & (x > 0)
            if m.sum() == 0:
                continue
            k = max(1, int(self.sparseness * (self.kc_side == s).sum()))
            thr = np.sort(x[m])[-min(k, m.sum())]
            act[m & (x >= thr)] = 1.0
        return act

    def mbon_drive(self, kc):
        return kc @ (self.W_km * self.P)

    def mbon_rates(self, kc):
        d = self.mbon_drive(kc)
        return np.clip(self.mbon_max_hz * d / (self.norm or 1.0), 0, self.mbon_max_hz)

    # ------------------------------------------------------------------ learning
    def learn(self, kc, dan_types, eta=0.6):
        """Dopamine from these DAN types depresses active KC -> MBON synapses in their compartments."""
        for d in dan_types:
            if d not in self.C.index:
                raise ValueError(f"unknown DAN type {d}")
            c = self.C.loc[d].to_numpy()
            self.P[kc > 0] *= np.clip(1 - eta * c, 0, 1)[None, :]

    def by_type(self, rates):
        return pd.Series(rates, index=self.mbon_type).groupby(level=0).mean()

    def state(self):
        return self.P.copy()

    def load_state(self, P):
        self.P = P.copy()
