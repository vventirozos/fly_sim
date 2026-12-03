"""
Connectome-constrained vision: flyvis (Lappalainen et al. 2024, Nature) + looming detectors.

  rendered compound-eye images (flygym, 721 ommatidia per eye)
    -> flyvis optic-lobe network (65 cell types x 721 columns per eye: photoreceptors ... T4/T5, T2, T3)
    -> LPLC2 / LC4 looming detectors (NOT in flyvis): radial integration of T5 (OFF) motion signals,
       as proposed for LPLC2 by Klapoetke et al. 2017 (each subtype contributes in the part of the
       receptive field where its preferred direction points outward from the RF centre; motion-opponent,
       and all four directions must be present at once).
    -> firing rates for the FlyWire LPLC2 / LC4 neurons in the brain model

Preferred directions of the 8 T4/T5 subtypes are not assumed: they are measured on the flyvis
network itself with moving ON/OFF edges (calibrate(), cached in cache/flyvis_dirs.json).
"""
import json
from pathlib import Path

import numpy as np
import torch
import flyvis
from flyvis.utils import hex_utils as hu

from flygym.examples.vision import RealTimeVisionNetworkView, RetinaMapper

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache" / "flyvis_dirs.json"
MOTION_TYPES = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"]
DT = 1 / 200                                     # flyvis step (s); flygym vision refresh = 200 Hz


def load_network(model="flow/0000/000"):
    view = RealTimeVisionNetworkView(flyvis.results_dir / model)
    return view.init_network(chkpt="best_chkpt")


def column_xy(net):
    """Pixel coordinates (x, y) of the 721 columns, in the order flyvis uses per cell type."""
    nodes = net.connectome.nodes
    t = np.asarray(nodes.type[:]).astype(str)
    m = t == "T4a"
    x, y = hu.hex_to_pixel(np.asarray(nodes.u[:])[m], np.asarray(nodes.v[:])[m])
    assert np.all(np.flatnonzero(m) == type_index(net)["T4a"])
    return np.stack([x, y], 1).astype(float)


def _start(net, frame, n):
    x = torch.tensor(frame, dtype=torch.float32)
    init = net.fade_in_state(t_fade_in=1.0, dt=DT, initial_frames=x.unsqueeze(1))
    net.setup_step_by_step_simulation(dt=DT, initial_state=init, as_states=False, num_samples=n)


_TYPE_IDX = {}


def type_index(net):
    """{cell type: node indices (721 columns, flyvis order)} -- avoids building LayerActivity per step."""
    key = id(net)
    if key not in _TYPE_IDX:
        t = np.asarray(net.connectome.nodes.type[:]).astype(str)
        _TYPE_IDX[key] = {k: np.flatnonzero(t == k) for k in np.unique(t)}
    return _TYPE_IDX[key]


class _Act:
    def __init__(self, arr, idx):
        self.arr, self.idx = arr, idx

    def __getattr__(self, k):
        return self.arr[:, self.idx[k]]


def _step(net, frame):
    with torch.no_grad():
        arr = net.forward_one_step(torch.tensor(frame, dtype=torch.float32)).cpu().numpy()
    return _Act(arr, type_index(net))


# ---------------------------------------------------------------------------- calibration
def calibrate(net=None, speed=10.0, n_dirs=12):
    """Measure each T4/T5 subtype's preferred direction (unit vector in column pixel space)
    with moving edges: ON edges for T4, OFF edges for T5 (peak response of central columns)."""
    net = net or load_network()
    xy = column_xy(net)
    central = np.linalg.norm(xy, axis=1) <= 0.35 * np.abs(xy).max()
    span = np.abs(xy).max()
    dirs = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
    resp = {s: [] for s in MOTION_TYPES}
    for th in dirs:
        u = np.array([np.cos(th), np.sin(th)])
        proj = xy @ u
        for polarity, types in (("on", MOTION_TYPES[:4]), ("off", MOTION_TYPES[4:])):
            lo, hi = (0.0, 1.0) if polarity == "on" else (1.0, 0.0)
            frame = lambda t: np.where(proj < -span + speed * t, hi, lo)[None]
            _start(net, frame(0.0), 1)
            peak = {s: -np.inf for s in types}
            base = {s: None for s in types}
            for k in range(int(2 * span / speed / DT)):
                la = _step(net, frame(k * DT))
                for s in types:
                    v = getattr(la, s)[0][central].mean()
                    base[s] = v if base[s] is None else base[s]
                    peak[s] = max(peak[s], v - base[s])
            for s in types:
                resp[s].append(peak[s])
            net.cleanup_step_by_step_simulation()
    out = {}
    for s in MOTION_TYPES:
        r = np.array(resp[s]); r = r - r.min()
        v = (r[:, None] * np.stack([np.cos(dirs), np.sin(dirs)], 1)).sum(0)
        out[s] = dict(dir=(v / (np.linalg.norm(v) + 1e-12)).tolist(), dsi=float(np.linalg.norm(v) / (r.sum() + 1e-12)),
                      resp=r.round(4).tolist())
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------- detectors
class LoomDetectors:
    """LPLC2-like detectors on one eye's hex lattice (Klapoetke et al. 2017; Mauss et al. 2015).

    For each receptive-field centre and each of the 4 cardinal directions k, the quadrant signal is
    the motion-opponent drive  [subtype preferring k  -  subtype preferring -k]  averaged over the RF
    region where k points outward, rectified. The response is the geometric mean of the 4 quadrant
    signals, i.e. it requires outward motion in all directions at once (expansion). Pure
    translation drives only one quadrant and is suppressed.
    """
    PAIRS = {"T4": [("T4a", "T4b"), ("T4b", "T4a"), ("T4c", "T4d"), ("T4d", "T4c")],
             "T5": [("T5a", "T5b"), ("T5b", "T5a"), ("T5c", "T5d"), ("T5d", "T5c")]}

    def __init__(self, xy, dirs, rf_radius=7.0, center_spacing=3.0):
        self.xy = xy
        lim = np.abs(xy).max() - rf_radius * 0.6
        g = np.arange(-lim, lim + 1e-9, center_spacing)
        cand = np.array([(x, y) for x in g for y in g])
        self.centers = cand[np.linalg.norm(cand, axis=1) <= lim]
        self.Q = {}     # subtype -> (n_centres, 721) weights of its outward quadrant
        for s in MOTION_TYPES:
            d = np.array(dirs[s]["dir"])
            W = np.zeros((len(self.centers), len(xy)))
            for i, c in enumerate(self.centers):
                rel = xy - c
                dist = np.linalg.norm(rel, axis=1)
                inside = (dist > 0.5) & (dist <= rf_radius)
                cos = (rel[inside] @ d) / dist[inside]
                W[i, inside] = (cos > np.cos(np.radians(50))).astype(float)
            W /= np.maximum(W.sum(1, keepdims=True), 1)
            self.Q[s] = W

    def __call__(self, act, families=("T4", "T5")):
        """act: {subtype: (721,) activity above baseline (not rectified)}. Returns per-centre responses."""
        total = np.zeros(len(self.centers))
        for fam in families:
            q = [np.maximum(self.Q[pref] @ (act[pref] - act[anti]), 0) for pref, anti in self.PAIRS[fam]]
            total += np.prod(np.stack(q), axis=0) ** 0.25
        return total / len(families)


class FlyvisEyes:
    """Runs flyvis on both compound eyes and returns LPLC2/LC4-like drive per eye."""

    def __init__(self, k_inh=None):
        self.net = load_network()
        self.mapper = RetinaMapper()
        self.xy = column_xy(self.net)
        if not CACHE.exists():
            calibrate(self.net)
        self.dirs = json.loads(CACHE.read_text())
        self.det = LoomDetectors(self.xy, self.dirs, rf_radius=5.0)
        self.base = None
        self.last = None
        if k_inh is not None:
            self.K_INH = k_inh

    def _frames(self, vision_obs):
        return self.mapper.flygym_to_flyvis(vision_obs.max(-1))    # (2, 721): eyes (left, right)

    def reset(self, vision_obs):
        _start(self.net, self._frames(vision_obs), 2)
        la = _step(self.net, self._frames(vision_obs))
        self.base = {s: np.asarray(getattr(la, s)).copy() for s in MOTION_TYPES}

    # Wide-field inhibition (lobula interneurons onto LPLC2/LC4): detector output minus K_INH x the
    # mean motion energy of both eyes. Set per run from fly_world.VISION_CFG["k_inh"] (see there).
    K_INH = 4.0

    def step(self, vision_obs, hp_tau=0.1):
        """Advance one vision frame. Returns the looming-detector output per eye (arbitrary units).

        Uses the OFF-motion pathway (T5a-d): a dark object approaching against the sky produces
        OFF edges moving outward in all directions. Activity is high-passed (minus a 100 ms running
        mean) so slow changes in the scene do not leak in. On frames rendered in the closed loop this
        gives ~5x more output for the approaching predator than for the fly's own walking
        (tools/vis_replay.py); the T4 (ON) pathway does not separate the two."""
        la = _step(self.net, self._frames(vision_obs))
        out = {}
        self.last_resp = {}
        for e, eye in enumerate(("L", "R")):
            act = {s: np.asarray(getattr(la, s))[e] - self.base[s][e] for s in MOTION_TYPES}
            r = self.det(act, ("T5",))
            self.last_resp[eye] = r
            out[f"exp_{eye}"] = float(r.max())
            # wide-field motion energy of this eye (all T4/T5 subtypes, all columns)
            out[f"flow_{eye}"] = float(np.mean([np.abs(act[s]).mean() for s in MOTION_TYPES]))
        flow = (out["flow_L"] + out["flow_R"]) / 2
        for eye in ("L", "R"):
            out[f"raw_{eye}"] = out[f"exp_{eye}"]
            out[f"exp_{eye}"] = max(out[f"exp_{eye}"] - self.K_INH * flow, 0.0)
        for s in MOTION_TYPES:
            self.base[s] += (np.asarray(getattr(la, s)) - self.base[s]) * (DT / hp_tau)
        self.last = la
        return out
