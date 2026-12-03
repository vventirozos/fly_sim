"""
Escape flight with flybody (Vaxenburg et al., Nature 2025), run after the brain triggers a takeoff.

Runs in its own venv (ext/flybody-venv: flybody + MuJoCo 4 + TensorFlow), because flygym uses another
MuJoCo version. fly_world.py --flight calls it automatically:

    ext/flybody-venv/bin/python flight.py results/<run>/takeoff.json

What it does:
  - picks one of the 184 recorded evasion flights (92 real + 92 mirror images) whose direction of travel,
    relative to the fly's heading, points away from the predator (within 35 degrees); which one of
    those is drawn from the seed and takeoff time
  - flies it with flybody's trained flight controller (wingbeat pattern generator + policy network,
    imitation-trained on those recordings); the body really flies (aerodynamic fluid model)
  - writes the flown kinematics (CoM, body orientation, wing angles) to flight.json; fly_world.py replays
    them on the NeuroMechFly body in the same arena and camera, with the predator still pursuing
  - with --video, also writes a close-up flight.mp4 of the flybody model itself
"""
import json
import sys
from pathlib import Path

import h5py
import mediapy
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from dm_control.mujoco import MovableCamera
from tensorflow.python.framework import type_spec_registry as _reg

from flybody.fly_envs import flight_imitation

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ext" / "flybody-data"
REF = DATA / "flight" / "flight-dataset_saccade-evasion_augmented.hdf5"
WPG = DATA / "flight" / "wing_pattern_fmech.npy"
POLICY = DATA / "policies" / "flight"

# reproducible flights: TF otherwise sums in a thread-dependent order (~1% run-to-run spread)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()

# The saved policy names its TFP distribution types the way TFP 0.16 did; register those names too.
for _pkg in ("distributions", "bijectors"):
    _m = getattr(tfp, _pkg)
    for _n in dir(_m):
        _c = getattr(_m, _n)
        _new = f"tfp.{_pkg}.{_n}_ACTTypeSpec"
        if isinstance(_c, type) and _new in _reg._NAME_TO_TYPE_SPEC:
            _reg._NAME_TO_TYPE_SPEC.setdefault(f"{_c.__module__}.{_n}_ACTTypeSpec", _reg._NAME_TO_TYPE_SPEC[_new])


def yaw(q):            # MuJoCo quaternion (w, x, y, z) -> heading angle
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pick_trajectory(f, away_rel, rng, tol_deg=35.0):
    """Recorded evasion flights whose net direction of travel, relative to the fly's heading at takeoff,
    is within tol_deg of away_rel (the direction away from the predator, relative to the heading).
    One of them is drawn at random, so different runs fly different recorded escapes."""
    idx = np.r_[np.array(f["trajectory_type_indices/evasion_original"]),
                np.array(f["trajectory_type_indices/evasion_reflected"])]
    rel = {}
    for i in idx:
        q = np.array(f[f"trajectories/{i:03d}/com_qpos"])
        d = q[-1, :2] - q[0, :2]
        if len(q) < 800 or np.linalg.norm(d) < 0.5:
            continue
        rel[int(i)] = wrap(np.arctan2(d[1], d[0]) - yaw(q[0, 3:7]))
    err = {i: abs(wrap(r - away_rel)) for i, r in rel.items()}
    good = [i for i, e in err.items() if e < np.radians(tol_deg)] or sorted(err, key=err.get)[:5]
    return int(rng.choice(good)), len(good)


def hide_reference(physics):
    """The imitation task draws the recorded fly as a translucent ghost plus dotted reference path and
    crosshair sites. They are for training, not for showing; hide them so only the flying model is seen."""
    m = physics.model
    for g in range(m.ngeom):
        if m.id2name(int(m.geom_bodyid[g]), "body").startswith("ghost"):
            m.geom_rgba[g, 3] = 0.0
    m.site_rgba[:, 3] = 0.0


def main(takeoff_file, video=False):
    """Fly one recorded escape with flybody's trained controller. Writes flight.json with the flown
    kinematics (CoM, body quaternion, wing angles every 0.2 ms, flybody units: cm). fly_world.py replays
    them on the NeuroMechFly body in the walking arena; with --video also a close-up flight.mp4."""
    tk = json.loads(Path(takeoff_file).read_text())
    out = Path(takeoff_file).parent
    rng = np.random.default_rng([tk.get("seed", 0), int(round(tk["t_ms"]))])
    with h5py.File(REF, "r") as f:
        traj, n_ok = pick_trajectory(f, tk["away_rel_rad"], rng)
        ref = np.array(f[f"trajectories/{traj:03d}/com_qpos"])

    env = flight_imitation(str(REF), str(WPG), terminal_com_dist=float("inf"),
                           traj_indices=[traj], randomize_start_step=False,
                           random_state=np.random.RandomState(tk.get("seed", 0)))
    policy = tf.saved_model.load(str(POLICY))
    spec = env.action_spec()
    lo, hi = spec.minimum, spec.maximum

    def act(obs):
        d = policy({k: tf.convert_to_tensor(np.asarray(v, np.float32)[None]) for k, v in obs.items()})
        a = np.clip(np.asarray(d.mean())[0], -1, 1)             # canonical [-1, 1] -> actuator range
        return lo + (a + 1) / 2 * (hi - lo)

    ts = env.reset()
    hide_reference(env.physics)
    ph = env.physics
    dt = env.control_timestep()
    wing_j = [f"walker/wing_{a}_{s}" for s in ("left", "right") for a in ("yaw", "roll", "pitch")]
    root = [ph.model.id2name(j, "joint") for j in range(ph.model.njnt) if ph.model.jnt_type[j] == 0
            and ph.model.id2name(j, "joint").startswith("walker")][0]

    def sample():
        return (ph.named.data.subtree_com["walker/"].copy(), ph.named.data.qpos[root][3:7].copy(),
                np.array([ph.named.data.qpos[j][0] for j in wing_j]))

    com, quat, wings, frames = [], [], [], []
    c, q, w = sample(); com.append(c); quat.append(q); wings.append(w)
    close = MovableCamera(ph, height=480, width=480) if video else None
    while not ts.last():
        ts = env.step(act(ts.observation))
        c, q, w = sample(); com.append(c); quat.append(q); wings.append(w)
        if video and len(com) % 8 == 0:
            close.set_pose(lookat=c, distance=0.9, azimuth=np.degrees(yaw(q)) - 150, elevation=-12)
            frames.append(close.render())
    if video:
        mediapy.write_video(out / "flight.mp4", frames, fps=31)
    com, quat, wings = np.array(com), np.array(quat), np.array(wings)
    seg = np.linalg.norm(np.diff(com, axis=0), axis=1).sum() * 10.0
    t_end = (len(com) - 1) * dt
    res = dict(trajectory=traj, candidates=n_ok, dt_s=dt, duration_s=round(float(t_end), 3),
               distance_flown_mm=round(float(seg), 1), mean_speed_mm_s=round(float(seg / t_end), 1),
               climb_mm=round(float((com[-1, 2] - com[0, 2]) * 10.0), 1),
               kin=dict(com_cm=com.round(5).tolist(), quat=quat.round(5).tolist(), wings_rad=wings.round(4).tolist(),
                        wing_joints=wing_j))
    (out / "flight.json").write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k != "kin"}))


if __name__ == "__main__":
    main(sys.argv[1], video="--video" in sys.argv)
