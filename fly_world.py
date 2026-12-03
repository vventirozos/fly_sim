"""
Closed-loop fly: FlyWire whole-brain LIF model  <->  NeuroMechFly body in MuJoCo.

    world --(senses)--> sensory neurons --(brain)--> descending neurons --(readout)--> body

Every CHUNK_MS the loop:
  1. measures what the fly senses in the world (looming predator, bitter patch,
     heat source, wind gust) and converts it into Poisson rates on the matching
     FlyWire sensory neurons,
  2. advances the brain CHUNK_MS,
  3. reads descending neuron (DN) spike rates and turns them into locomotor
     commands for the body (HybridTurningController descending drive [L, R]),
  4. advances the body CHUNK_MS of physics.
All spikes are recorded for later analysis (results/<scenario>/spikes.parquet).

Usage:
    python fly_world.py loom            # predator swoops in from the left
    python fly_world.py bitter          # fly walks onto a bitter patch
    python fly_world.py sugar           # fly finds sugar: MN9 -> proboscis extension, stops to feed
    python fly_world.py sugar_meal      # eats until sated, then walks off (also: --hunger 0.3, --meal-ms 700)
    python fly_world.py food_choice     # sugar+bitter patch first, clean sugar further on
    python fly_world.py heat            # hot spot ahead-right
    python fly_world.py wind            # wind gust mid-walk
    python fly_world.py loom --silence DNp01   # lesion experiment
    python fly_world.py loom --duration 1.5 --no-video
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from brain import Brain, load_annotations  # noqa: E402

from dm_control.rl.control import PhysicsError  # noqa: E402
from flygym import Camera, Fly  # noqa: E402
from flygym.arena import FlatTerrain  # noqa: E402
from flygym.examples.locomotion import HybridTurningController  # noqa: E402

PHYS_DT = 1e-4          # s, physics timestep (flygym default)
CHUNK_MS = 5.0          # brain<->body exchange interval
LEGS = ["LF", "LM", "LH", "RF", "RM", "RH"]

# --------------------------------------------------------------------------
# Neuron groups (FlyWire v783 annotations)
# --------------------------------------------------------------------------
ANN = load_annotations()
_ct = ANN.cell_type.astype(str)
_sub = ANN.cell_sub_class.astype(str)


# sensory groups have no cell_type in FlyWire (they are cell_sub_class); these names can be used in
# silence/activate like cell types, e.g. --silence sugar_GRNs
GROUPS = {"sugar_GRNs": "sugar", "bitter_GRNs": "bitter", "water_GRNs": "water",
          "heat_sensors": "heating", "wind_JO": "wind_gravity"}


def group_ids(name):
    """FlyWire ids for a cell type or one of the GROUPS names. Unknown names raise (a typo must not
    run as a lesion of zero neurons)."""
    if name in GROUPS:
        return ANN.index[ANN.cell_sub_class.astype(str) == GROUPS[name]]
    ids = ANN.index[_ct == name]
    if not len(ids):
        import difflib
        close = difflib.get_close_matches(str(name), [t for t in set(_ct) | set(GROUPS) if isinstance(t, str)], n=4)
        raise ValueError(f"unknown cell type '{name}'" + (f"; did you mean {close}?" if close else ""))
    return ids


def _ids(mask):
    return ANN[mask].index.to_numpy()


SENSORY = {
    # looming detectors in the optic lobe -> Giant Fiber pathway
    "loom_L": _ids(_ct.isin(["LPLC2", "LC4"]) & (ANN.side == "left")),
    "loom_R": _ids(_ct.isin(["LPLC2", "LC4"]) & (ANN.side == "right")),
    "bitter": _ids(_sub == "bitter"),
    "sugar": _ids(_sub == "sugar"),
    "heat_L": _ids((_sub == "heating") & (ANN.side == "left")),
    "heat_R": _ids((_sub == "heating") & (ANN.side == "right")),
    "wind": _ids(_sub == "wind_gravity"),
}

# Descending neurons whose behavioural role is well established experimentally.
# These are the ONLY channels through which the brain moves the body.
# ESC_L / ESC_R: descending neurons that fire only for looming on their own side in this model
# (open-loop probe, 3 seeds: same-side LPLC2+LC4 at 120 Hz -> DNp02 124, DNp04 198, DNp05 104, DNp11 112 Hz;
# other-side -> 0 Hz for all four). DNp02 and DNp11 steer the takeoff direction in the fly (Dombrovski et al.
# 2023). Their left/right balance sets the direction of the escape flight (ESCAPE below).
ESC_TYPES = ["DNp02", "DNp04", "DNp05", "DNp11"]
MOTOR = {
    "ESC_L": _ids(_ct.isin(ESC_TYPES) & (ANN.side == "left")),
    "ESC_R": _ids(_ct.isin(ESC_TYPES) & (ANN.side == "right")),
    "DNp02": _ids(_ct == "DNp02"), "DNp11": _ids(_ct == "DNp11"),   # front / back of the threat (--retinotopy)
    "GF_L": _ids((_ct == "DNp01") & (ANN.side == "left")),    # Giant Fiber -> escape takeoff
    "GF_R": _ids((_ct == "DNp01") & (ANN.side == "right")),
    "MDN_L": _ids((_ct == "MDN") & (ANN.side == "left")),     # moonwalker -> backward walking
    "MDN_R": _ids((_ct == "MDN") & (ANN.side == "right")),
    "DNa02_L": _ids((_ct == "DNa02") & (ANN.side == "left")),  # ipsilateral steering
    "DNa02_R": _ids((_ct == "DNa02") & (ANN.side == "right")),
    "P9_L": _ids((_ct == "DNp09") & (ANN.side == "left")),    # DNp09/P9 -> forward walking
    "P9_R": _ids((_ct == "DNp09") & (ANN.side == "right")),
    "MN9": _ids(_ct == "CB0701"),                               # MN9 (proboscis motor neuron)
}

READOUT = dict(
    base_drive=1.0,        # spontaneous exploratory walking (the model brain is silent at rest)
    gf_spikes_takeoff=1,   # GF spikes within one chunk that trigger the escape
    mdn_gain=0.02,         # drive reduction per Hz of MDN (both sides) -> walks backward
    dna02_gain=0.01,       # drive asymmetry per Hz of DNa02 L-R difference
    p9_gain=0.005,         # extra forward drive per Hz of P9
    drive_range=(-1.0, 1.4),
)
# GF -> jump. The real GF drives the TTM 'jump' muscle via the nerve cord (not in this brain
# model): the mid legs kick and the fly launches upright, up and away from the threat.
# We emulate the result as a brief uniform acceleration of every body segment (so no
# torque -> no tumbling), with leg adhesion released while airborne. flygym 1.x has no
# flight, so the fly hops and lands, then resumes walking.
JUMP = dict(speed_mm_s=300.0, duration_ms=5.0, away=0.6, up=0.8, recover_ms=150.0)
# Direction of the escape. The brain decides the side: asym = (ESC_L - ESC_R) / (ESC_L + ESC_R), smoothed
# over tau_ms. The fly heads away from the side that fires more; when both sides fire alike the threat is
# taken to be in front (both eyes see it) and the fly heads backward:
#     lateral = -asym (positive = left),   longitudinal = -(1 - |asym|)
# Front versus back is NOT known to the brain model (LPLC2/LC4 are driven as one population per eye), so a
# threat from behind is misjudged; meta["escape_direction"]["error_deg"] records how far off the choice was.
# flight: "brain" (default) or "geometry" (away from the predator's true position, the old rule).
# hop: the hop-and-land jump without --flight keeps "geometry", so the earlier control results still hold.
ESCAPE = dict(tau_ms=50.0, min_hz=1.0, flight="brain", hop="geometry")
# --retinotopy: each LPLC2 / LC4 neuron is driven according to where it looks (retino.py), instead of
# one rate per eye: rate = looming drive x exp(-(angle between the predator and the neuron's place)^2 /
# (2 sigma^2)), azimuth only. The brain can then tell front from back: the LC4 that look backward connect
# more to DNp11, those that look forward to DNp02 (Dombrovski et al. 2023; the gradient is in the
# connectome). Escape direction in this mode:
#     fb = (DNp11 - DNp02) / (DNp11 + DNp02 + fb_half_hz)      +1 = threat behind, -1 = threat in front
#          (the Giant Fiber fires after only 0-2 spikes of these neurons, so the evidence is graded:
#           fb_half_hz is the smoothed rate at which the brain is half sure; tuned on the 25 test runs)
#     threat = cos(phi) x forward + sin(phi) x asym x left,   phi = side_deg x (1 + fb);   escape = -threat
#          (side_deg = 75: in the open-loop probe fb crosses 0 for a threat at about 75 deg, tools/fb_probe.py)
RETINO = dict(sigma_deg=30.0, fb_half_hz=10.0, side_deg=75.0)
# MN9 -> feeding. MN9 is the proboscis motor neuron (it is in the brain model). Its smoothed
# rate sets proboscis extension. Stopping to feed above stop_hz is an ASSUMPTION of this
# readout (real flies stop when tarsi touch sugar, via circuits not modelled here).
FEED = dict(ema_tau_ms=40.0, stop_hz=15.0, full_hz=60.0, rostrum=-1.1, haustellum=1.35, kp=1.0)
# --vnc: brain DN rates are copied onto the same DN types in the MANC nerve-cord model (vnc.py).
#   Takeoff is decided by TTMn (jump muscle motor neuron) in the nerve cord. GF->TTMn is mainly an
#   electrical synapse (shakB gap junction) that the chemical-synapse connectome MANC lacks, so it is
#   added as a current I_TTMn = gap_gf_ttmn x GF rate (same side). g=150 (~25x the chemical weight) makes
#   one brain GF spike drive TTMn to 44-105 Hz in 6/6 seeds; during walking TTMn stays below 15 Hz.
#   Leg drive stays on the CPG unless drive_body=True (summed MN pools carry little steering signal).
VNC_CFG = dict(walk_cmd_hz=100.0,   # tonic DNg100 (walking command) = exploration drive (assumption)
               dn_tau_ms=20.0, warmup_ms=900.0, drive_body=False, drive_ratio_max=1.4,
               gap_gf_ttmn=150.0, ttmn_jump_hz=30.0, takeoff_from="ttmn")
# --vision flyvis: expansion-detector output -> LPLC2/LC4 firing rate
# Detector output -> LPLC2/LC4 Hz, after wide-field inhibition (k_inh x motion energy of both eyes).
# k_inh=4/threshold 0.14: no false takeoffs in loom_static / jump_control (3 seeds), first escape
# 485-530 ms; weaker inhibition re-triggers escapes on landing flow, stronger misses re-approaches.
# efference_ms (mute detectors after own takeoff) was tested and made things worse; kept at 0.
VISION_CFG = dict(gain=600.0, threshold=0.14, max_hz=200.0, k_inh=4.0, efference_ms=0.0)
# Hunger (0 = sated, 1 = starved; default 1 = the behaviour of all earlier runs). Starvation raises the
# sugar sensitivity of sweet taste neurons and lowers bitter sensitivity (Inagaki et al. 2012, 2014):
#   sugar rate x hunger,   bitter rate x (1 + bitter_fed x (1 - hunger)).
# With meal_ms set, feeding lowers hunger (by 1 per meal_ms of feeding), so a meal ends by itself when
# the sugar drive no longer holds MN9 above FEED["stop_hz"]. Both are ASSUMPTIONS of this model.
HUNGER = dict(bitter_fed=0.5)
TASTE_COLORS = {("sugar",): (0.15, 0.75, 0.3, 0.6), ("bitter",): (0.8, 0.1, 0.6, 0.6),
                ("bitter", "sugar"): (0.75, 0.55, 0.1, 0.6)}


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------
class DangerArena(FlatTerrain):
    """Flat arena with an optional predator sphere, bitter patch and heat source."""

    def __init__(self, scenario):
        super().__init__(size=(60, 60))
        self.sc = scenario
        wb = self.root_element.worldbody
        if "predator" in scenario:
            p = scenario["predator"]
            body = wb.add("body", name="predator", mocap=True, pos=p["start"])
            body.add("geom", type="sphere", size=(p["radius"],), rgba=(0.85, 0.1, 0.1, 1),
                     contype=0, conaffinity=0)
            self.predator_body = body
            self.predator_pos = np.array(p["start"], float)
            self.fly_pos = np.zeros(3)      # updated by the main loop every chunk
            self.fly_now = None             # updated every physics step (catch test)
            self.committed_target = None    # predator stops steering in the final strike
            self.caught_t = None
        for f in scenario.get("food", []):
            wb.add("geom", type="cylinder", size=(f["radius"], 0.001), pos=(*f["center"], 0.001),
                   rgba=TASTE_COLORS[tuple(sorted(f["tastes"]))], contype=0, conaffinity=0)
        if "heat" in scenario:
            h = scenario["heat"]
            wb.add("geom", type="cylinder", size=(h["sigma"], 0.001),
                   pos=(*h["center"], 0.001), rgba=(1, 0.4, 0, 0.5), contype=0, conaffinity=0)
            wb.add("geom", type="sphere", size=(0.4,), pos=(*h["center"], 0.4),
                   rgba=(1, 0.2, 0, 1), contype=0, conaffinity=0)
        self.t = 0.0

    def step(self, dt, physics, *args, **kwargs):
        self.t += dt
        if "predator" in self.sc:
            p = self.sc["predator"]
            if self.t >= p["launch_s"] and self.caught_t is None:
                aim = self.fly_pos + np.array([0, 0, 0.8])
                if self.committed_target is None and np.linalg.norm(aim - self.predator_pos) < p["commit_mm"]:
                    self.committed_target = aim.copy()      # final strike: no more course corrections
                target = aim if self.committed_target is None else self.committed_target
                d = target - self.predator_pos
                dist = np.linalg.norm(d)
                if dist > 1e-6:
                    self.predator_pos += d / dist * min(p["speed"] * dt, dist)
                elif self.committed_target is not None:
                    self.committed_target = None           # missed: turn around and pursue again
                # the catch is judged on where the fly is now (fly_now: every physics step); the pursuit
                # aims at fly_pos, which the predator sees once per brain chunk
                now = (self.fly_now if self.fly_now is not None else self.fly_pos) + np.array([0, 0, 0.8])
                if self.caught_t is None and np.linalg.norm(self.predator_pos - now) < p["radius"] + 0.5:
                    self.caught_t = self.t
            physics.bind(self.predator_body).mocap_pos = self.predator_pos


def senses(scenario, arena, obs, state):
    """World -> firing rates (Hz) of sensory groups. Also returns a dict of raw signals."""
    pos = obs["fly"][0]
    fwd = obs["fly_orientation"][:2] / (np.linalg.norm(obs["fly_orientation"][:2]) + 1e-9)
    left_vec = np.array([-fwd[1], fwd[0]])
    rates = {k: 0.0 for k in SENSORY}
    sig = {}

    if "predator" in scenario:
        p = scenario["predator"]
        head = pos + np.r_[fwd * 1.0, 0.3]          # approx head position
        rel = arena.predator_pos - head
        d = max(np.linalg.norm(rel), p["radius"] * 1.01)
        theta = 2 * np.degrees(np.arctan(p["radius"] / d))          # angular size (deg)
        dtheta = (theta - state.get("theta", theta)) / (CHUNK_MS / 1000)  # deg/s
        state["theta"] = theta
        az = np.degrees(np.arctan2(rel[:2] @ left_vec, rel[:2] @ fwd))  # +ve = left
        # LPLC2/LC4 ~ respond to expansion; saturate at ~200 Hz
        if "vis" in state:      # flyvis: rendered eyes -> optic lobe -> expansion detector
            vc = VISION_CFG
            # efference copy: looming detectors are suppressed for a while after the fly's own takeoff
            last = (state.get("takeoffs_ms") or [-1e9])[-1]
            muted = state["t"] * 1000 - last < vc["efference_ms"]
            for eye in ("L", "R"):
                rates[f"loom_{eye}"] = 0.0 if muted else \
                    float(np.clip(vc["gain"] * (state["vis"][f"exp_{eye}"] - vc["threshold"]), 0, vc["max_hz"]))
                sig[f"vis_exp_{eye}"] = state["vis"][f"exp_{eye}"]
        else:                   # geometric rule from the predator's angular expansion rate
            drive = float(np.clip(dtheta / 1000.0 * 200.0, 0, 200)) if theta > 10 else 0.0
            sig["loom_drive"] = drive
            wl = np.clip(0.5 + az / 60.0, 0, 1)        # frontal objects seen by both eyes
            rates["loom_L"], rates["loom_R"] = drive * wl, drive * (1 - wl)
        sig.update(theta_deg=theta, dtheta_deg_s=dtheta, azimuth_deg=az)

    if "food" in scenario:
        sig["on_food"] = ""
        for i, f in enumerate(scenario["food"]):
            if np.linalg.norm(pos[:2] - np.array(f["center"])) < f["radius"]:   # legs on the patch
                for taste, hz in f["tastes"].items():
                    rates[taste] = max(rates[taste], hz)
                sig["on_food"] = "+".join(sorted(f["tastes"]))

    if "heat" in scenario:
        h = scenario["heat"]
        for side, sgn in (("L", 1), ("R", -1)):
            ant = pos[:2] + fwd * 1.2 + sgn * left_vec * 0.3     # antenna position
            dist2 = np.sum((ant - np.array(h["center"])) ** 2)
            rates[f"heat_{side}"] = h["rate"] * np.exp(-dist2 / (2 * h["sigma"] ** 2))
        sig["heat_L_hz"], sig["heat_R_hz"] = rates["heat_L"], rates["heat_R"]

    if "odor" in scenario:     # odor cloud: Gaussian concentration at the head (drives the mushroom body)
        o = scenario["odor"]
        d2 = float(np.sum((pos[:2] + fwd * 1.0 - np.array(o["center"])) ** 2))
        sig["odor_conc"] = float(np.exp(-d2 / (2 * o["sigma"] ** 2)))
    if "wind" in scenario:
        w = scenario["wind"]
        on = w["start_s"] <= state["t"] < w["end_s"]
        rates["wind"] = w["rate"] if on else 0.0
        sig["wind_on"] = bool(on)
    return rates, sig


def readout(hz, state):
    """Descending neuron rates (Hz) -> descending drive [L, R] for the walking controller."""
    r = READOUT
    if state.get("takeoff_t") is not None:
        if state["t"] - state["takeoff_t"] < JUMP["recover_ms"] / 1000:
            return np.zeros(2), "escaped"      # airborne / landing: legs passive
        state["takeoff_t"] = None              # recovered: resume walking
    vn = state.get("vnc_out")
    if vn and VNC_CFG["takeoff_from"] == "ttmn":
        trigger = vn["ttmn_peak_hz"] >= VNC_CFG["ttmn_jump_hz"]
    else:
        trigger = state["gf_spikes_chunk"] >= r["gf_spikes_takeoff"]
    if state.pop("forced_takeoff", False):
        trigger = True
    if trigger:
        state["takeoff_t"] = state["t"]
        state.setdefault("takeoffs_ms", []).append(round(state["t"] * 1000, 1))
        return np.zeros(2), "TAKEOFF"
    if state.get("mn9_ema", 0.0) > FEED["stop_hz"]:
        return np.zeros(2), "feeding"
    mdn = hz["MDN_L"] + hz["MDN_R"]
    p9 = hz["P9_L"] + hz["P9_R"]
    if vn and VNC_CFG["drive_body"]:   # nerve cord decides how strongly each side's legs are driven; CPG coordinates the legs
        dl = r["base_drive"] * vn["ratio_L"] - r["mdn_gain"] * mdn
        dr = r["base_drive"] * vn["ratio_R"] - r["mdn_gain"] * mdn
        drive = np.clip([dl, dr], *r["drive_range"])
        base, turn = (dl + dr) / 2, (dr - dl) / 2
    else:
        turn = r["dna02_gain"] * (hz["DNa02_L"] - hz["DNa02_R"])   # +ve -> turn left
        base = r["base_drive"] - r["mdn_gain"] * mdn + r["p9_gain"] * p9
        drive = np.clip([base - turn, base + turn], *r["drive_range"])
    mode = "backward" if base < 0 else ("turn" if abs(turn) > 0.1 else "walk")
    return drive, mode


def brain_away(state, fwd):
    """Escape direction chosen by the brain (unit vector in the world, xy), or None when the direction
    neurons are silent. See ESCAPE."""
    l, r = state.get("esc", (0.0, 0.0))
    if l + r < ESCAPE["min_hz"]:
        return None, 0.0
    asym = (l - r) / (l + r)
    left = np.array([-fwd[1], fwd[0]])
    if state.get("retino"):
        ant, post = state.get("fb", (0.0, 0.0))
        fb = (post - ant) / (post + ant + RETINO["fb_half_hz"])     # few spikes = weak evidence = "at the side"
        state["fb_index"] = float(fb)
        phi = np.radians(RETINO["side_deg"] * (1 + fb))
        v = -(np.cos(phi) * np.asarray(fwd) + np.sin(phi) * asym * left)
        if np.linalg.norm(v) < 0.2:                 # threat on the midline with no side: straight back / ahead
            v = np.asarray(fwd) * (1.0 if fb > 0 else -1.0)
    else:
        v = -(1.0 - abs(asym)) * np.asarray(fwd) - asym * left
    return v / (np.linalg.norm(v) + 1e-9), float(asym)


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))


# --------------------------------------------------------------------------
SCENARIOS = {
    # predator: dark sphere that launches at launch_s, pursues the fly, commits to a
    # final strike within commit_mm, and 'catches' the fly if it gets within reach.
    "loom": dict(duration=1.2, predator=dict(start=(6.0, 18.0, 5.0), radius=1.5, speed=45.0,
                                             launch_s=0.3, commit_mm=6.0)),
    # control: same predator, never launches -> any takeoff is a false alarm (self-motion etc.)
    "loom_static": dict(duration=1.2, predator=dict(start=(6.0, 18.0, 5.0), radius=1.5, speed=45.0,
                                                    launch_s=99.0, commit_mm=6.0)),
    # control: static predator, a takeoff is forced at 300 ms -> later takeoffs are landing-flow false alarms
    "jump_control": dict(duration=1.2, force_takeoff_ms=300, predator=dict(start=(6.0, 18.0, 5.0), radius=1.5,
                                                                           speed=45.0, launch_s=99.0, commit_mm=6.0)),
    # conflict: fly walks onto sugar and starts feeding; the predator attacks while it feeds
    "feed_threat": dict(duration=1.6, camera="camera_right_front",
                        food=[dict(center=(5.0, 0.0), radius=3.0, tastes={"sugar": 100.0})],
                        predator=dict(start=(6.0, 18.0, 5.0), radius=1.5, speed=45.0, launch_s=0.7, commit_mm=6.0)),
    # odor clouds on the walking path (mushroom body; use --train A to pair odor A with punishment first)
    "odor_A": dict(duration=1.5, odor=dict(name="A", center=(8.0, 0.0), sigma=3.0)),
    "odor_B": dict(duration=1.5, odor=dict(name="B", center=(8.0, 0.0), sigma=3.0)),
    "loom_front": dict(duration=1.2, predator=dict(start=(25.0, 0.0, 4.0), radius=1.5, speed=45.0,
                                                   launch_s=0.3, commit_mm=6.0)),
    # the same attack from the right, and from behind (tests the brain's choice of escape direction)
    "loom_right": dict(duration=1.2, predator=dict(start=(6.0, -18.0, 5.0), radius=1.5, speed=45.0,
                                                   launch_s=0.3, commit_mm=6.0)),
    # (from the rear left: straight behind is a blind spot, no looming neuron looks there)
    "loom_behind": dict(duration=1.2, predator=dict(start=(-14.0, 12.0, 5.0), radius=1.5, speed=45.0,
                                                    launch_s=0.3, commit_mm=6.0)),
    # food patches: legs on a patch drive the listed taste neurons (Hz)
    "bitter": dict(duration=1.5, camera="camera_right_front", food=[dict(center=(5.0, 0.0), radius=3.0, tastes={"bitter": 150.0})]),
    "sugar": dict(duration=1.5, camera="camera_right_front", food=[dict(center=(5.0, 0.0), radius=3.0, tastes={"sugar": 100.0})]),
    # a whole meal: feeding lowers hunger, the fly stops eating and walks off the patch by itself
    "sugar_meal": dict(duration=2.5, camera="camera_right_front", meal_ms=700.0,
                       food=[dict(center=(5.0, 0.0), radius=3.0, tastes={"sugar": 100.0})]),
    "food_choice": dict(duration=2.0, camera="camera_right_front", food=[
        dict(center=(4.5, 0.0), radius=2.0, tastes={"sugar": 100.0, "bitter": 100.0}),   # contaminated food
        dict(center=(11.5, 0.0), radius=2.5, tastes={"sugar": 100.0})]),                # clean food
    "heat": dict(duration=1.5, heat=dict(center=(8.0, -3.0), sigma=3.0, rate=40.0)),
    "wind": dict(duration=1.0, wind=dict(start_s=0.3, end_s=0.6, rate=100.0)),
}


def run_tag(name, silence=(), seed=0, vnc=False, vision="geom", activate=None, train=None, flight=False,
            hunger=1.0, meal_ms=None, retinotopy=False):
    """Folder name of a run: everything that changes the result is in it, so runs never overwrite
    each other (seed 0 and the defaults are left out)."""
    return name + ("_no_" + "_".join(silence) if silence else "") + \
        ("_act_" + "_".join(f"{k}@{v:g}" for k, v in sorted(activate.items())) if activate else "") + \
        ("_trained_" + "_".join(t.replace(":", "-") for t in train) if train else "") + \
        (f"_hunger{hunger:g}" if hunger != 1.0 else "") + (f"_meal{meal_ms:g}" if meal_ms else "") + \
        ("_retino" if retinotopy else "") + \
        ("_flight" if flight else "") + ("_vnc" if vnc else "") + ("_flyvis" if vision == "flyvis" else "") + \
        (f"_s{seed}" if seed else "")


def run(name, duration=None, video=True, silence=(), seed=0, outdir=None, vnc=False, vision="geom",
        activate=None, train=None, flight=False, hunger=None, meal_ms=None, retinotopy=False):
    """activate: {cell_type: Hz} -- tonic Poisson drive on top of the senses (optogenetic-style).
    hunger: 0 (sated) .. 1 (starved, default); meal_ms: ms of feeding that takes hunger from 1 to 0."""
    sc = dict(SCENARIOS[name])
    duration = duration or sc["duration"]
    hunger = float(sc.get("hunger", 1.0) if hunger is None else hunger)
    meal_ms = sc.get("meal_ms") if meal_ms is None else meal_ms
    if not 0.0 <= hunger <= 1.0:
        raise ValueError("hunger must be between 0 and 1")
    for typ in list(silence) + list(activate or {}):
        group_ids(typ)                       # raises on an unknown name, before anything is written
    tag = run_tag(name, silence, seed, vnc, vision, activate, train, flight,          # scenario defaults are not in the name
                  hunger if hunger != sc.get("hunger", 1.0) else 1.0, meal_ms if meal_ms != sc.get("meal_ms") else None,
                  retinotopy)
    if retinotopy and vision != "geom":
        raise ValueError("--retinotopy works with the geometric eyes only (not yet with flyvis)")
    out = Path(outdir or ROOT / "results" / tag)
    out.mkdir(parents=True, exist_ok=True)

    brain = Brain(seed=seed)
    sens_idx = {k: brain.idx(v) for k, v in SENSORY.items()}
    mot_idx = {k: brain.idx(v) for k, v in MOTOR.items()}
    if silence:
        sil = brain.idx(np.concatenate([group_ids(t) for t in silence]))
        print(f"Silencing {len(sil)} neurons of types {silence}")
        brain.silence(sil)
    mbody = None
    if "odor" in sc:
        from mb import MushroomBody, ODORS
        mbody = MushroomBody()
        for spec in (train or []):          # e.g. "A:PPL1" -> 5 pairings of odor A with PPL1 dopamine
            odor, dans = spec.split(":")
            dts = [d for d in mbody.C.index if d.startswith(dans)]
            kc = mbody.kc_code(mbody.pn_rates(ODORS[odor]))
            for _ in range(5):
                mbody.learn(kc, dts, eta=0.6)
        odor_kc = mbody.kc_code(mbody.pn_rates(ODORS[sc["odor"]["name"]]))
        odor_mbon = mbody.mbon_rates(odor_kc)
    act_idx = {}
    for typ, hz in (activate or {}).items():
        ix = brain.idx(group_ids(typ))
        if not len(ix):
            raise ValueError(f"unknown cell type to activate: {typ}")
        act_idx[typ] = (ix, float(hz))

    arena = DangerArena(sc)
    contacts = [f"{l}{s}" for l in LEGS for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
    fly = Fly(enable_adhesion=True, draw_adhesion=False, contact_sensor_placements=contacts,
              enable_vision=(vision == "flyvis"), render_raw_vision=False, vision_refresh_rate=200)
    # proboscis: the model has Rostrum/Haustellum segments but no joints -> add hinges + position actuators
    prob_act = []
    for seg in ("Rostrum", "Haustellum"):
        j = fly.model.find("body", seg).add("joint", name=f"joint_{seg}", type="hinge", axis=(0, 1, 0),
                                            damping=0.01, range=(-2, 2))
        prob_act.append(fly.model.actuator.add("position", name=f"act_{seg}", joint=j, kp=FEED["kp"],
                                               ctrlrange=(-2, 2)))
    # far clipping plane is relative to model size; raise it so the high overview camera sees the floor
    fly.model.visual.map.zfar = 50.0
    arena.root_element.visual.map.zfar = 50.0
    cams = []
    if video:
        # Top-down camera that tracks the fly from 60 mm up with a wide lens, so the
        # predator is in frame from launch (~18 mm away) until it strikes.
        overview = dict(**{"class": "nmf"}, mode="track", ipd=0.068, pos=[0, 0, 60], euler=[0, 0, 0], fovy=50)
        if sc.get("camera"):                 # a flygym camera name, e.g. a front view for the proboscis
            cams = [Camera(attachment_point=fly.model.worldbody, camera_name=sc["camera"],
                           targeted_fly_names=fly.name, play_speed=0.1, window_size=(720, 480),
                           timestamp_text=True)]
        else:
            cams = [Camera(attachment_point=fly.model.worldbody, camera_name="camera_overview",
                           camera_parameters=overview, targeted_fly_names=fly.name, play_speed=0.1,
                           window_size=(720, 720), timestamp_text=True)]
    sim = HybridTurningController(fly=fly, cameras=cams, arena=arena, timestep=PHYS_DT, seed=seed)
    obs, _ = sim.reset(seed=seed)
    m = sim.physics.model
    fly_bodies = np.array([b for b in range(m.nbody) if m.id2name(b, "body").startswith(f"{fly.name}/")])
    body_mass = m.body_mass[fly_bodies][:, None]
    jump_steps_left = 0
    state = {"t": 0.0, "hunger": hunger, "retino": bool(retinotopy)}
    rf = None
    if retinotopy:                       # per-neuron place in the visual field (azimuth in its own eye)
        from retino import loom_map
        lm = loom_map()
        rf = {}
        for eye, side in (("L", "left"), ("R", "right")):
            g = lm[lm.side == side]
            ix = np.array([brain.id2i[f] for f in g.index if f in brain.id2i])
            rf[eye] = (ix, g.az_deg.reindex([f for f in g.index if f in brain.id2i]).to_numpy(float))
    eyes = None
    if vision == "flyvis":
        from vision import FlyvisEyes
        eyes = FlyvisEyes(k_inh=VISION_CFG["k_inh"])
        eyes.reset(obs["vision"])
        state["vis"] = {"exp_L": 0.0, "exp_R": 0.0}
    cord = None
    if vnc:
        from vnc import VNC
        cord = VNC(seed=seed)
        if silence:   # lesions apply to the nerve cord too where the cell type exists there
            cord.silence(np.flatnonzero(cord.table["type"].astype(str).isin(silence).to_numpy()))
        dn_brain = ANN[ANN.super_class == "descending"]
        pairs = []    # (brain indices, VNC indices) for each DN type x side present in both connectomes
        for (typ, side), g in dn_brain.groupby(["cell_type", "side"]):
            vi = cord.idx(typ, {"left": "LHS", "right": "RHS"}.get(side))
            bi = brain.idx(g.index)
            if len(vi) and len(bi):
                pairs.append((typ, bi, vi))
        walk_vi = cord.idx("DNg100")
        pools = cord.motor_pools()
        side_mn = {s: np.concatenate([ix for (leg, mod), ix in pools.items() if leg[0] == s]) for s in "LR"}
        ttmn = cord.idx("TTMn"); gf_vi = cord.idx("DNp01")
        _side = cord.table["rootSide"].fillna(cord.table["somaSide"]).astype(str).to_numpy()
        gap = [(g, t) for g in gf_vi for t in ttmn if _side[g] == _side[t]]   # GF -> same-side TTMn
        dn_rate = np.zeros(sum(len(p[2]) for p in pairs))
        clamp_idx = np.concatenate([p[2] for p in pairs])
        def _clamp(rates_vec):
            cr = rates_vec.copy()
            w = np.isin(clamp_idx, walk_vi)
            cr[w] = np.maximum(cr[w], VNC_CFG["walk_cmd_hz"])
            extra = np.setdiff1d(walk_vi, clamp_idx)
            cord.clamp_rates(np.r_[clamp_idx, extra], np.r_[cr, [VNC_CFG["walk_cmd_hz"]] * len(extra)])
        _clamp(dn_rate)
        # warm-up (cord settles under the walking command) is deterministic per seed/config -> cache it
        key = f"s{seed}_w{VNC_CFG['walk_cmd_hz']:g}_u{VNC_CFG['warmup_ms']:g}_" + ("-".join(sorted(silence)) or "intact")
        warm = ROOT / "cache" / "vnc_warm" / f"{key}.npy"
        if warm.exists():
            cord.R[:] = np.load(warm)
        else:
            cord.step_ms(VNC_CFG["warmup_ms"])
            warm.parent.mkdir(parents=True, exist_ok=True)
            np.save(warm, cord.R)
        mn_base = {s: max(cord.R[side_mn[s]].sum(), 1e-6) for s in "LR"}
        pool_keys = sorted(pools)
        vnc_log = []
        print(f"VNC: {len(pairs)} DN types x side mapped brain->nerve cord; baseline leg MN L={mn_base['L']:.0f} R={mn_base['R']:.0f}")
    # release leg adhesion while airborne (otherwise the glued feet act as a pivot)
    _adhesion = sim.preprogrammed_steps.get_adhesion_onoff
    sim.preprogrammed_steps.get_adhesion_onoff = (
        lambda leg, phase: False if state.get("takeoff_t") is not None else _adhesion(leg, phase))

    phys_per_chunk = int(round(CHUNK_MS / 1000 / PHYS_DT))
    n_chunks = int(round(duration * 1000 / CHUNK_MS))
    end_reason = None
    log, spk_chunk, spk_idx, spk_cnt = [], [], [], []
    t0 = time.time()
    for c in range(n_chunks):
        if "predator" in sc:
            arena.fly_pos = obs["fly"][0].copy()
        rates, sig = senses(sc, arena, obs, state)
        rates["sugar"] *= state["hunger"]
        rates["bitter"] *= 1.0 + HUNGER["bitter_fed"] * (1.0 - state["hunger"])
        for k, hz in rates.items():
            brain.set_rate(sens_idx[k], hz)
        if rf is not None and "loom_drive" in sig:     # each looming neuron by where it looks
            for eye, sgn in (("L", 1.0), ("R", -1.0)):
                ix, az_n = rf[eye]
                d = sgn * sig["azimuth_deg"] - az_n          # predator azimuth in this eye minus the neuron's
                brain.rates[ix] = sig["loom_drive"] * np.exp(-d * d / (2 * RETINO["sigma_deg"] ** 2))
        if mbody is not None:                  # MBON rates scale with odor concentration at the head
            brain.rates[mbody.mbon] = odor_mbon * min(sig.get("odor_conc", 0.0), 1.0)
        for ix, hz in act_idx.values():        # applied after the senses so it wins on overlap
            brain.set_rate(ix, hz)
        counts = brain.step_ms(CHUNK_MS)

        nz = np.flatnonzero(counts)
        spk_chunk.append(np.full(nz.size, c, np.int32)); spk_idx.append(nz); spk_cnt.append(counts[nz])

        hz = {k: counts[ix].sum() / max(len(ix), 1) / (CHUNK_MS / 1000) for k, ix in mot_idx.items()}
        state["gf_spikes_chunk"] = int(counts[mot_idx["GF_L"]].sum() + counts[mot_idx["GF_R"]].sum())
        if cord is not None:
            k = CHUNK_MS / VNC_CFG["dn_tau_ms"]
            inst = np.concatenate([np.full(len(vi), counts[bi].sum() / len(bi) / (CHUNK_MS / 1000))
                                   for _, bi, vi in pairs])
            dn_rate = (1 - k) * dn_rate + k * inst
            _clamp(dn_rate)
            for g, t in gap:
                cord.I[t] = VNC_CFG["gap_gf_ttmn"] * cord.clamp_val[np.flatnonzero(cord.clamp_idx == g)[0]]
            ttmn_rec = cord.step_ms(CHUNK_MS, record=ttmn)
            state["vnc_out"] = dict(ttmn_hz=float(cord.R[ttmn].max()), ttmn_peak_hz=float(ttmn_rec.max()),
                                    ratio_L=float(np.clip(cord.R[side_mn["L"]].sum() / mn_base["L"], 0, VNC_CFG["drive_ratio_max"])),
                                    ratio_R=float(np.clip(cord.R[side_mn["R"]].sum() / mn_base["R"], 0, VNC_CFG["drive_ratio_max"])),
                                    n_active=int((cord.R > 1).sum()),
                                    gf_in_hz=float(cord.R[gf_vi].mean()))
            vnc_log.append(np.array([cord.R[pools[k]].mean() for k in pool_keys]))
        ke = CHUNK_MS / ESCAPE["tau_ms"]
        el, er = state.get("esc", (0.0, 0.0))
        state["esc"] = ((1 - ke) * el + ke * hz["ESC_L"], (1 - ke) * er + ke * hz["ESC_R"])
        fa, fp = state.get("fb", (0.0, 0.0))
        state["fb"] = ((1 - ke) * fa + ke * hz["DNp02"], (1 - ke) * fp + ke * hz["DNp11"])
        a = CHUNK_MS / FEED["ema_tau_ms"]
        state["mn9_ema"] = (1 - a) * state.get("mn9_ema", 0.0) + a * hz["MN9"]
        if sc.get("force_takeoff_ms") is not None and abs(state["t"] * 1000 - sc["force_takeoff_ms"]) < CHUNK_MS / 2:
            state["forced_takeoff"] = True        # experimenter-triggered jump (control)
        drive, mode = readout(hz, state)
        if mode == "feeding" and meal_ms:          # eating lowers hunger; the meal ends by itself
            state["hunger"] = max(state["hunger"] - CHUNK_MS / meal_ms, 0.0)
        ext = float(np.clip(state["mn9_ema"] / FEED["full_hz"], 0, 1))      # proboscis extension 0..1
        sim.physics.bind(prob_act[0]).ctrl = FEED["rostrum"] * ext
        sim.physics.bind(prob_act[1]).ctrl = FEED["haustellum"] * ext

        if mode == "TAKEOFF":
            p0 = obs["fly"][0]
            fwd = obs["fly_orientation"][:2] / (np.linalg.norm(obs["fly_orientation"][:2]) + 1e-9)
            heading = float(np.arctan2(fwd[1], fwd[0]))
            true_away = None
            if "predator" in sc:
                true_away = p0[:2] - arena.predator_pos[:2]
                true_away = true_away / (np.linalg.norm(true_away) + 1e-9)
            chosen, asym = brain_away(state, fwd)
            source = ESCAPE["flight" if flight else "hop"]
            if source == "brain" and chosen is not None:
                away = chosen
            elif true_away is not None and source == "geometry":
                away = true_away
            else:                                   # no direction signal at all: straight ahead
                away, source = fwd, "none (straight ahead)"
            esc_dir = dict(source=source, asym=round(asym, 3), front_back=round(state.get("fb_index", 0.0), 3) if retinotopy else None, esc_L_hz=round(state["esc"][0], 1),
                           esc_R_hz=round(state["esc"][1], 1),
                           brain_error_deg=None if chosen is None or true_away is None else round(_angle_deg(chosen, true_away), 1),
                           error_deg=None if true_away is None else round(_angle_deg(away, true_away), 1))
            state.setdefault("escape_dirs", []).append(esc_dir)
        if mode == "TAKEOFF" and flight:
            # hand over to flybody: record the takeoff state and stop the walking simulation here
            tk = dict(t_ms=round(state["t"] * 1000, 1), pos_mm=p0.tolist(), heading_rad=heading,
                      seed=seed, predator_pos_mm=None, direction=esc_dir,
                      away_rel_rad=float((np.arctan2(away[1], away[0]) - heading + np.pi) % (2 * np.pi) - np.pi))
            if "predator" in sc:
                tk.update(predator_pos_mm=arena.predator_pos.tolist(), predator_radius_mm=sc["predator"]["radius"],
                          predator_speed_mm_s=sc["predator"]["speed"])
            (out / "takeoff.json").write_text(json.dumps(tk))
            end_reason = "TAKEOFF -> flight"
        if mode == "TAKEOFF":
            jump_steps_left = int(JUMP["duration_ms"] / 1000 / PHYS_DT)
            direction = np.r_[JUMP["away"] * away, JUMP["up"]]
            accel = direction / np.linalg.norm(direction) * JUMP["speed_mm_s"] / (JUMP["duration_ms"] / 1000)
            jump_force = body_mass * accel          # same acceleration for every segment
        try:
            for _ in range(phys_per_chunk if end_reason is None else 0):
                sim.physics.data.xfrc_applied[fly_bodies, :3] = jump_force if jump_steps_left > 0 else 0.0
                jump_steps_left = max(jump_steps_left - 1, 0)
                obs, _, term, trunc, info = sim.step(drive)
                arena.fly_now = obs["fly"][0]
                if eyes is not None and info.get("vision_updated"):
                    state["vis"] = eyes.step(obs["vision"])
                if video:
                    sim.render()
                if getattr(arena, "caught_t", None) is not None:
                    end_reason = "CAUGHT"
                    break
        except PhysicsError as e:
            end_reason = f"physics error: {e}"
        state["t"] += CHUNK_MS / 1000

        p = obs["fly"][0]
        log.append(dict(t_ms=(c + 1) * CHUNK_MS, x=p[0], y=p[1], z=p[2],
                        heading=float(np.degrees(np.arctan2(obs["fly_orientation"][1], obs["fly_orientation"][0]))),
                        drive_L=drive[0], drive_R=drive[1], mode=mode, n_active=int(nz.size),
                        mn9_ema_hz=state["mn9_ema"], proboscis=ext, hunger=state["hunger"],
                        **({f"vnc_{k}": v for k, v in state["vnc_out"].items()} if cord is not None else {}),
                        **{f"in_{k}": v for k, v in rates.items()},
                        **{f"out_{k}_hz": v for k, v in hz.items()}, **sig,
                        **({"predator_dist": float(np.linalg.norm(arena.predator_pos - p)),
                            "caught": arena.caught_t is not None} if "predator" in sc else {})))
        if mode == "TAKEOFF":
            print(f"  t={state['t']*1000:.0f} ms  {'TTMn (nerve cord)' if cord is not None and VNC_CFG['takeoff_from'] == 'ttmn' else 'Giant Fiber'} fired -> TAKEOFF")
        if end_reason:
            print(f"  t={state['t']*1000:.0f} ms  {end_reason} -> walking simulation ends")
            log[-1]["mode"] = {"CAUGHT": "CAUGHT", "TAKEOFF -> flight": "TAKEOFF"}.get(end_reason, "error")
            break
        if c % 40 == 0:
            el = time.time() - t0
            print(f"  t={state['t']*1000:5.0f} ms  mode={mode:9s} active={nz.size:5d}  "
                  f"drive=({drive[0]:+.2f},{drive[1]:+.2f})  [{el:.0f}s elapsed]")

    df = pd.DataFrame(log)
    df.to_csv(out / "timeline.csv", index=False)
    spikes = pd.DataFrame({"chunk": np.concatenate(spk_chunk), "neuron_index": np.concatenate(spk_idx),
                           "count": np.concatenate(spk_cnt)})
    spikes["flywire_id"] = brain.ids[spikes.neuron_index]
    spikes.to_parquet(out / "spikes.parquet")
    meta = dict(scenario=name, config=sc, duration=duration, chunk_ms=CHUNK_MS, silenced=list(silence),
                activated=activate or {}, trained=list(train or []), seed=seed,
                hunger=hunger, meal_ms=meal_ms, retinotopy=bool(retinotopy), retino=RETINO if retinotopy else None, readout=READOUT, jump=JUMP, feed=FEED, end_reason=end_reason, vnc=vnc, vision=vision,
                vnc_cfg=VNC_CFG if vnc else None, vision_cfg=VISION_CFG if vision == "flyvis" else None,
                caught_ms=(arena.caught_t * 1000 if getattr(arena, "caught_t", None) is not None else None),
                takeoffs_ms=state.get("takeoffs_ms", []), escape_direction=(state.get("escape_dirs") or [None])[0],
                escape=ESCAPE,
                wall_s=time.time() - t0)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if cord is not None:
        cols = [f"{leg}|{mod}" for leg, mod in pool_keys]
        vdf = pd.DataFrame(np.array(vnc_log), columns=cols)
        vdf.insert(0, "t_ms", df.t_ms.to_numpy()[:len(vdf)])
        vdf.to_csv(out / "vnc_mn.csv", index=False)
    if flight and (out / "takeoff.json").exists():
        meta["flight"] = _fly(out, sim, fly, arena, video)
        meta["caught_ms"] = arena.caught_t * 1000 if getattr(arena, "caught_t", None) is not None else None
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    if video:
        cams[0].save_video(out / "video.mp4")
    print(f"Done in {meta['wall_s']:.0f}s -> {out}")
    return out


def _fly(out, sim, fly, arena, video):
    """Escape flight after the Giant Fiber takeoff, in the same arena, camera and predator chase.

    flybody (own venv, flight.py) flies a recorded escape whose direction points away from the predator,
    with its trained wing controller and aerodynamics. Its kinematics are then replayed here on the
    NeuroMechFly body: path (cm -> mm) and body rotations relative to the takeoff pose, turned to the
    fly's heading at takeoff; wing stroke angles drive the NeuroMechFly wings. The flygym physics is not
    stepped during the replay (the body is placed kinematically); the predator keeps pursuing."""
    import subprocess
    from scipy.spatial.transform import Rotation as Rot
    py = ROOT / "ext" / "flybody-venv" / "bin" / "python"
    r = subprocess.run([str(py), str(ROOT / "flight.py"), str(out / "takeoff.json")], capture_output=True, text=True)
    if r.returncode != 0 or not (out / "flight.json").exists():
        print("  flight failed:", r.stderr[-500:])
        return {"error": r.stderr[-500:]}
    res = json.loads((out / "flight.json").read_text())
    tk = json.loads((out / "takeoff.json").read_text())
    kin = res.pop("kin")
    com, quat, wings = np.array(kin["com_cm"]), np.array(kin["quat"]), np.array(kin["wings_rad"])
    dt = res["dt_s"]

    def as_rot(q):            # MuJoCo (w, x, y, z) -> scipy
        return Rot.from_quat([q[1], q[2], q[3], q[0]])

    def as_wxyz(r_):
        x, y, z, w = r_.as_quat()
        return np.array([w, x, y, z])

    m, d = sim.physics.model, sim.physics.data
    root = [j for j in range(m.njnt) if m.jnt_type[j] == 0 and m.id2name(j, "joint").startswith(fly.name)][0]
    qa, va = m.jnt_qposadr[root], m.jnt_dofadr[root]
    p_root0, q_nmf0 = d.qpos[qa:qa + 3].copy(), as_rot(d.qpos[qa + 3:qa + 7])
    w0, x0, y0, z0 = quat[0]
    rot = Rot.from_euler("z", tk["heading_rad"] - np.arctan2(2 * (w0 * z0 + x0 * y0), 1 - 2 * (y0 * y0 + z0 * z0)))
    fb0_inv = as_rot(quat[0]).inv()
    wing_id = {s: m.name2id(f"{fly.name}/{s}Wing", "body") for s in "LR"}
    wing_rest = {s: as_rot(m.body_quat[i].copy()) for s, i in wing_id.items()}
    yaw_col = {"L": kin["wing_joints"].index("walker/wing_yaw_left"), "R": kin["wing_joints"].index("walker/wing_yaw_right")}
    # legs: fold from the takeoff posture to a tucked flight posture over the first 25 ms
    tuck = {}
    for j in range(m.njnt):
        n = m.id2name(j, "joint")
        if n.startswith(f"{fly.name}/joint_") and n.endswith(("Femur", "Tibia")):
            a = m.jnt_qposadr[j]
            tuck[a] = (d.qpos[a], -2.6 if n.endswith("Femur") else -2.0)
    path, dist = [], []
    for k in range(len(com)):
        f = min(k * dt / 0.025, 1.0)
        for a, (q0, q1) in tuck.items():
            d.qpos[a] = q0 + (q1 - q0) * f
        pos = p_root0 + rot.apply((com[k] - com[0]) * 10.0)
        pos[2] = max(pos[2], p_root0[2])
        d.qpos[qa:qa + 3] = pos
        d.qpos[qa + 3:qa + 7] = as_wxyz(rot * as_rot(quat[k]) * fb0_inv * rot.inv() * q_nmf0)
        d.qvel[va:va + 6] = 0.0
        for s, sign in (("L", 1.0), ("R", -1.0)):
            # flybody wing yaw: 0 = out sideways, +90 deg = folded back; NeuroMechFly wing rest = folded back
            stroke = np.clip(90.0 - np.degrees(wings[k, yaw_col[s]]), 0.0, 170.0)
            m.body_quat[wing_id[s]] = as_wxyz(Rot.from_euler("z", sign * stroke, degrees=True) * wing_rest[s])
        arena.fly_pos = arena.fly_now = pos.copy()
        if hasattr(arena, "predator_pos"):
            arena.step(dt, sim.physics)
            dist.append(float(np.linalg.norm(arena.predator_pos - pos)))
        else:
            arena.t += dt
        sim.physics.forward()
        sim.curr_time += dt
        if video:
            sim.render()
        if k % 25 == 0:
            path.append([round(k * dt, 4), *np.round(pos, 3).tolist()])
        if getattr(arena, "caught_t", None) is not None:
            break
    caught = getattr(arena, "caught_t", None)
    res.update(path=path, final_predator_distance_mm=round(dist[-1], 1) if dist else None,
               caught_in_flight_s=None if caught is None else round(caught - tk["t_ms"] / 1000, 3),
               away_rel_deg=round(float(np.degrees(tk["away_rel_rad"])), 1))
    (out / "flight.json").write_text(json.dumps(res))
    print(f"  flybody escape flight: {res['distance_flown_mm']} mm in {res['duration_s']} s, "
          f"predator {res['final_predator_distance_mm']} mm away, caught: {caught is not None}")
    return {k: v for k, v in res.items() if k != "path"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", choices=list(SCENARIOS))
    ap.add_argument("--duration", type=float)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--silence", nargs="*", default=[], help="cell types to silence, e.g. DNp01 LPLC2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vnc", action="store_true", help="route brain DNs through the MANC nerve-cord model")
    ap.add_argument("--flight", action="store_true", help="real escape flight with flybody after the GF fires")
    ap.add_argument("--train", nargs="*", default=[], help="ODOR:DAN, e.g. A:PPL1 (punish) or A:PAM (reward)")
    ap.add_argument("--activate", nargs="*", default=[], help="TYPE=HZ, e.g. DNp01=100 (optogenetic-style drive)")
    ap.add_argument("--retinotopy", action="store_true",
                    help="drive each LPLC2/LC4 neuron by where it looks; the brain then also tells front from back")
    ap.add_argument("--hunger", type=float, help="0 = sated .. 1 = starved (default 1)")
    ap.add_argument("--meal-ms", type=float, help="ms of feeding that satisfies a starved fly (default: never)")
    ap.add_argument("--vision", choices=["geom", "flyvis"], default="geom",
                    help="looming input: geometric rule or flyvis on rendered compound-eye images")
    a = ap.parse_args()
    act = {k: float(v) for k, v in (x.split("=") for x in a.activate)}
    run(a.scenario, a.duration, not a.no_video, tuple(a.silence), a.seed, vnc=a.vnc, vision=a.vision, activate=act,
        train=a.train, flight=a.flight, hunger=a.hunger, meal_ms=a.meal_ms, retinotopy=a.retinotopy)
