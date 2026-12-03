"""
AI scientist: a local LLM (the llama-server Ghost uses, on Eva) investigates the fly brain by
running experiments on this simulator.

    .venv/bin/python scientist.py "Does feeding delay the escape from a predator, and through which neurons?"
    .venv/bin/python scientist.py --max-runs 12 "..."      # smaller budget

The model gets a small set of tools and no shell. These are:
  list_cell_types   search FlyWire cell types (+ whether they fired in the baseline run)
  connectome        strongest synaptic partners of a cell type (inputs or outputs)
  probe             open-loop: drive some cell types, read firing rates (fast, no body)
  run_experiment    closed loop with body: scenario x silence/activate x seeds, compared with intact
  record_finding    write a claim with its evidence into the notebook
  finish            final summary

Sharing the model with Ghost: Ghost owns one llama slot (llama-server -np 1). Every model call is
bracketed with Ghost's own protocol, POST /api/slot/outside-call start/end. Ghost refuses "start"
(409) while it is serving its owner, and then this script waits. The key is read from
~/Data/AI/.ghost_api_key and only sent to localhost.

Output: results/scientist/<timestamp>/  notebook.md, transcript.jsonl, experiments.jsonl, summary.md,
run.json and review_auto.md (number check + a reviewer pass). They are written even if the run stops early.
"""
import argparse
import difflib
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# All three can be changed with environment variables, so the scientist also runs without Ghost
# (no key file -> no slot protocol) and against any OpenAI-compatible server with tool calling.
LLM_URL = os.environ.get("FLY_LLM_URL", "http://127.0.0.1:8088/v1/chat/completions")
GHOST_URL = os.environ.get("FLY_GHOST_URL", "http://127.0.0.1:8000/api/slot/outside-call")
KEY_FILE = Path(os.environ.get("FLY_GHOST_KEY_FILE", "~/Data/AI/.ghost_api_key")).expanduser()
CACHE = ROOT / "results" / "scientist" / "cache"
SCENARIOS = ["loom", "loom_front", "loom_right", "loom_behind", "feed_threat", "sugar", "sugar_meal", "bitter", "food_choice", "heat", "wind",
             "odor_A", "odor_B", "loom_static", "jump_control"]
CONTROLS = ("loom_static", "jump_control")     # here repeated (false) takeoffs are the measure: no flight
SIM_FILES = ["brain.py", "fly_world.py", "mb.py", "vnc.py", "vision.py", "flight.py", "retino.py"]
METRICS_VERSION = 2                             # raise when _run_one reports something new
CHUNK_MS = 5.0

# ----------------------------------------------------------------------------- shared data
_ANN = _WT = _IDS = _SIM_HASH = None


def ann():
    global _ANN
    if _ANN is None:
        from brain import load_annotations
        _ANN = load_annotations()
        _ANN["cell_type"] = _ANN.cell_type.fillna("nan").astype(str)
    return _ANN


def wiring():
    global _WT, _IDS
    if _WT is None:
        from brain import load_connectome
        _IDS, _WT = load_connectome()        # rows = presynaptic, cols = postsynaptic, signed
    return _IDS, _WT


def sim_hash():
    """Hash of the simulator's source files: any change to the model invalidates cached experiments."""
    global _SIM_HASH
    if _SIM_HASH is None:
        h = hashlib.sha1(str(METRICS_VERSION).encode())
        for f in SIM_FILES:
            h.update((ROOT / f).read_bytes())
        _SIM_HASH = h.hexdigest()[:10]
    return _SIM_HASH


GROUPS = {"sugar_GRNs": "sugar", "bitter_GRNs": "bitter", "water_GRNs": "water",
          "heat_sensors": "heating", "wind_JO": "wind_gravity"}       # same as fly_world.GROUPS


def known_types():
    a = ann()
    return set(a.cell_type[a.cell_type != "nan"]) | set(GROUPS)


def members(name):
    a = ann()
    if name in GROUPS:
        return a.index[a.cell_sub_class.astype(str) == GROUPS[name]]
    return a.index[a.cell_type == name]


def check_types(types):
    bad = [t for t in types if t not in known_types()]
    if bad:
        hints = {t: difflib.get_close_matches(t, known_types(), n=4) for t in bad}
        raise ValueError(f"unknown cell type(s) {bad}; close matches: {hints}. Use list_cell_types.")


# ----------------------------------------------------------------------------- tools
def tool_list_cell_types(query, scenario=None, limit=25):
    a = ann()
    q = str(query).lower()
    groups = [{"cell_type": g, "neurons": str(int((a.cell_sub_class.astype(str) == s).sum())),
               "super_class": "sensory group", "cell_class": s}
              for g, s in GROUPS.items() if q in g.lower() or q in s]
    m = a[a.cell_type.str.lower().str.contains(q, regex=False) |
          a.super_class.astype(str).str.lower().str.contains(q, regex=False) |
          a.cell_class.astype(str).str.lower().str.contains(q, regex=False)]
    m = m[m.cell_type != "nan"]
    g = m.groupby("cell_type").agg(neurons=("side", "size"), super_class=("super_class", "first"),
                                   cell_class=("cell_class", "first"))
    sp_file = baseline_spikes(scenario) if scenario else None
    note = None
    if scenario and sp_file is None:
        note = f"no intact run of {scenario} yet in this version of the simulator: run_experiment it first"
    if sp_file is not None:
        sp = pd.read_parquet(sp_file).join(a[["cell_type"]], on="flywire_id")
        active = sp.groupby("cell_type")["count"].sum().to_dict()
        g["spikes_in_" + scenario] = [int(active.get(t, 0)) for t in g.index]
        g = g.sort_values("spikes_in_" + scenario, ascending=False)
    g = g.head(int(limit)).reset_index()
    out = {"matches": int(len(m.cell_type.unique())) + len(groups),
           "shown": groups + g.astype(str).to_dict("records")}
    if note:
        out["note"] = note
    return out


def baseline_spikes(scenario):
    """Spikes of the intact fly (seed 0) in this scenario, from an experiment run with the current code."""
    for f in sorted(CACHE.glob(f"{scenario}_intact_*_{sim_hash()}.json")):
        d = Path(json.loads(f.read_text()).get("runs", [""])[0]) / "spikes.parquet"
        if d.exists():
            return d
    return None


def tool_connectome(cell_type, direction="inputs", top=12):
    check_types([cell_type])
    a = ann()
    ids, wt = wiring()
    id2i = pd.Series(np.arange(len(ids)), index=ids)
    me = id2i.reindex(members(cell_type)).dropna().astype(int).to_numpy()
    if direction == "inputs":
        col = np.asarray(wt[:, me].sum(axis=1)).ravel()
    else:
        col = np.asarray(wt[me, :].sum(axis=0)).ravel()
    nz = np.flatnonzero(col)
    df = pd.DataFrame({"fid": ids[nz], "w": col[nz]}).join(a[["cell_type", "super_class"]], on="fid")
    df["cell_type"] = df.cell_type.where(df.cell_type != "nan", "unnamed")
    g = (df.groupby("cell_type").agg(signed_synapses=("w", "sum"), neurons=("fid", "size"),
                                     super_class=("super_class", "first"))
         .reset_index())
    g = g.reindex(g.signed_synapses.abs().sort_values(ascending=False).index).head(int(top))
    g["sign"] = np.where(g.signed_synapses > 0, "excitatory", "inhibitory")
    return {"cell_type": cell_type, "direction": direction, "n_neurons": int(len(me)),
            "partners": g.round(1).astype({"signed_synapses": float}).to_dict("records")}


def _probe_one(args):
    stimulate, silence, readout, ms, seed = args
    from brain import Brain
    a = ann()
    b = Brain(seed=seed)
    if silence:
        b.silence(b.idx(np.concatenate([members(t) for t in silence])))
    for t, hz in stimulate.items():
        b.set_rate(b.idx(members(t)), float(hz))
    c = b.step_ms(ms)
    rates = pd.Series(c / (ms / 1000.0), index=b.ids)
    by_type = rates.groupby(a.cell_type.reindex(b.ids).to_numpy()).mean()
    rd = {t: float(rates.reindex(members(t)).mean()) if t in GROUPS else float(by_type.get(t, 0.0)) for t in readout}
    return rd, by_type.drop(list(stimulate), errors="ignore")


def tool_probe(stimulate, readout=None, silence=None, ms=500, seeds=2):
    readout = readout or []
    silence = silence or []
    check_types(list(stimulate) + readout + silence)
    ms = float(min(max(ms, 100), 1000))
    seeds = int(min(max(seeds, 1), 4))
    with ProcessPoolExecutor(seeds) as ex:
        res = list(ex.map(_probe_one, [(stimulate, silence, readout, ms, s) for s in range(seeds)]))
    rd = {t: round(float(np.mean([r[0][t] for r in res])), 1) for t in readout}
    top = pd.concat([r[1] for r in res], axis=1).mean(axis=1)
    top = top[top.index != "nan"].sort_values(ascending=False).head(12).round(1)
    return {"readout_hz": rd, "most_active_other_types_hz": top.to_dict(), "seeds": seeds, "ms": ms}


def _run_one(job):
    import contextlib
    import io
    if job["vision"] == "flyvis":
        import torch
        torch.set_num_threads(1)
    import fly_world as fw
    outdir = Path(job["outdir"])
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(job["scenario"], duration=job["duration"], video=False, silence=tuple(job["silence"]),
               seed=job["seed"], outdir=str(outdir), activate=job["activate"] or None, train=job["train"] or None,
               hunger=job["hunger"], vnc=job["vnc"], vision=job["vision"], flight=job["flight"],
               retinotopy=job.get("retinotopy", False))
    m = json.loads((outdir / "meta.json").read_text())
    tl = pd.read_csv(outdir / "timeline.csv")
    ms = m.get("chunk_ms", CHUNK_MS)
    t = m.get("takeoffs_ms") or []
    fed = tl[tl["mode"] == "feeding"]
    out = dict(seed=job["seed"], first_takeoff_ms=t[0] if t else None, n_takeoffs=len(t),
               caught_ms=None if m.get("caught_ms") is None else round(m["caught_ms"]),
               feeding_ms=int(len(fed) * ms), first_feeding_ms=float(fed.t_ms.min()) if len(fed) else None,
               max_GF_hz=round(float(tl[["out_GF_L_hz", "out_GF_R_hz"]].max().max()), 1),
               max_MN9_hz=round(float(tl.mn9_ema_hz.max()), 1),
               backward_ms=int((tl["mode"] == "backward").sum() * ms), turning_ms=int((tl["mode"] == "turn").sum() * ms),
               path_mm=round(float(np.hypot(np.diff(tl.x), np.diff(tl.y)).sum()), 1),
               final_xy_mm=[round(float(tl.x.iloc[-1]), 1), round(float(tl.y.iloc[-1]), 1)])
    launch = (m["config"].get("predator") or {}).get("launch_s")
    if launch is not None and launch < 50:
        if t:
            out["escape_latency_after_launch_ms"] = round(t[0] - launch * 1000)
            if t[0] < launch * 1000:
                out["note"] = "first takeoff was BEFORE the predator launched (false alarm)"
        if "predator_dist" in tl:
            out["min_predator_dist_mm"] = round(float(tl.predator_dist.min()), 1)
    ed = m.get("escape_direction") or {}
    if ed.get("error_deg") is not None:      # angle between the chosen escape direction and straight away
        out["escape_direction_error_deg"] = ed["error_deg"]
        out["escape_direction_from"] = ed["source"]
    fl = m.get("flight") or {}
    if "distance_flown_mm" in fl:
        out["flew_mm"] = fl["distance_flown_mm"]
        out["caught_in_flight"] = fl.get("caught_in_flight_s") is not None
    if "on_food" in tl:            # which patch: where the fly stood, and where it actually ate
        on = tl[tl.on_food.notna() & (tl.on_food != "")]
        out["on_food_ms"] = {k: int(len(g) * ms) for k, g in on.groupby("on_food")}
        out["fed_on_ms"] = {k: int((g["mode"] == "feeding").sum() * ms) for k, g in on.groupby("on_food")}
        out["feeding_share_of_time_on_food"] = round(float((on["mode"] == "feeding").mean()), 2) if len(on) else None
    if "odor_conc" in tl:
        inod = tl[tl.odor_conc > 0.3]
        out["odor_turning_ms"] = int((inod["mode"] == "turn").sum() * ms)
        out["heading_change_deg"] = round(float(((tl.heading.iloc[-1] - tl.heading.iloc[0] + 180) % 360) - 180), 1)
    if m.get("meal_ms") or m.get("hunger", 1.0) != 1.0:
        out["hunger_at_end"] = round(float(tl.hunger.iloc[-1]), 2)
    return out


NUMERIC = ["first_takeoff_ms", "escape_latency_after_launch_ms", "escape_direction_error_deg", "feeding_ms", "first_feeding_ms", "max_GF_hz",
           "max_MN9_hz", "min_predator_dist_mm", "flew_mm", "odor_turning_ms", "turning_ms", "backward_ms",
           "path_mm", "hunger_at_end"]


def _summarise(rows):
    df = pd.DataFrame(rows)
    n = len(df)
    s = {"per_seed": rows}
    for k in NUMERIC:
        if k in df and df[k].notna().any():
            have = int(df[k].notna().sum())
            s[f"mean_{k}"] = round(float(df[k].dropna().mean()), 1)
            s[f"sd_{k}"] = round(float(df[k].dropna().std()), 1) if have > 1 else None
            if have < n:           # a mean over only the seeds that responded is easy to over-read
                s[f"n_{k}"] = f"mean of only {have}/{n} seeds (the others have no value)"
    s["caught"] = f"{int(df.caught_ms.notna().sum())}/{n}"
    s["escaped"] = f"{int((df.n_takeoffs > 0).sum())}/{n}"
    if "fed_on_ms" in df:
        tot = {}
        for d in df.fed_on_ms.dropna():
            for k, v in d.items():
                tot[k] = tot.get(k, 0) + (v > 0)
        s["seeds_that_fed_on"] = {k: f"{v}/{n}" for k, v in tot.items()}
    return s


def compare(res, base):
    """Paired comparison with the intact fly (same seeds = same random numbers until the manipulation
    takes effect). 'clear' needs every seed to move the same way AND a mean change above twice the intact
    seed-to-seed spread (at least one 5 ms brain step); everything else is 'within noise'."""
    a = {r["seed"]: r for r in res["per_seed"]}
    b = {r["seed"]: r for r in base["per_seed"]}
    out = {}
    for k in NUMERIC:
        pairs = [(b[s].get(k), a[s].get(k)) for s in sorted(a) if s in b]
        if not any(x is not None or y is not None for x, y in pairs):
            continue
        both = [(x, y) for x, y in pairs if x is not None and y is not None]
        if len(both) < len(pairs):
            lost = sum(1 for x, y in pairs if x is not None and y is None)
            gained = sum(1 for x, y in pairs if x is None and y is not None)
            if lost or gained:
                out[k] = {"verdict": "changed in kind", "detail": f"value lost in {lost} seed(s), appeared in {gained} "
                          f"seed(s) (of {len(pairs)}) compared with intact"}
            continue
        d = np.array([y - x for x, y in both], float)
        if not np.any(d):
            continue
        noise = max(base.get(f"sd_{k}") or 0.0, CHUNK_MS if k.endswith("_ms") else 0.5)
        clear = (np.all(d > 0) or np.all(d < 0)) and abs(d.mean()) > 2 * noise
        out[k] = {"change_per_seed": [round(float(x), 1) for x in d], "mean_change": round(float(d.mean()), 1),
                  "intact_sd": base.get(f"sd_{k}"), "verdict": "clear" if clear else "within noise"}
    for k in ("caught", "escaped", "seeds_that_fed_on"):
        if res.get(k) != base.get(k):
            out[k] = {"intact": base.get(k), "now": res.get(k)}
    return out or {"verdict": "no measurable change from intact"}


def experiment_key(scenario, silence, activate, train, hunger, vnc, vision, seeds, duration, retino=False):
    """(label of the manipulation, label of the condition, cache key). The cache key holds a hash of the
    simulator source, so results from an older version of the model are never reused."""
    tag = "_".join(["no_" + x for x in sorted(silence)] + [f"{k}@{v:g}" for k, v in sorted(activate.items())] +
                   ["trained_" + t.replace(":", "-") for t in train] +
                   ([f"hunger{hunger:g}"] if hunger is not None else [])) or "intact"
    cond = scenario + ("+nerve_cord" if vnc else "") + ("+flyvis" if vision == "flyvis" else "") + \
        ("+retinotopy" if retino else "")
    dur = f"_d{duration:g}" if duration else ""
    return tag, cond, f"{cond}_{tag}_s{seeds}{dur}_{sim_hash()}"


def tool_run_experiment(scenario, silence=None, activate=None, seeds=3, duration=None, train=None, hunger=None,
                        nerve_cord=False, eyes="geom", retinotopy=False):
    silence, activate, train = list(silence or []), dict(activate or {}), list(train or [])
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if eyes not in ("geom", "flyvis"):
        raise ValueError("eyes must be 'geom' or 'flyvis'")
    check_types(silence + list(activate))
    for t in train:
        if not re.fullmatch(r"[AB]:(PPL1|PAM)\w*", t):
            raise ValueError("train entries look like 'A:PPL1' (odor A paired with punishment) or 'B:PAM' (reward)")
    if train and not scenario.startswith("odor"):
        raise ValueError("train only has an effect in the odor_A / odor_B scenarios")
    if hunger is not None and not 0 <= float(hunger) <= 1:
        raise ValueError("hunger must be between 0 (sated) and 1 (starved)")
    hunger = None if hunger is None else float(hunger)
    duration = None if duration is None else float(min(max(duration, 0.2), 5.0))
    vnc, flyvis, retino = bool(nerve_cord), eyes == "flyvis", bool(retinotopy)
    if retino and flyvis:
        raise ValueError("retinotopy works with eyes='geom' only")
    seeds = int(min(max(seeds, 1), 3 if flyvis else 6))
    import fly_world as fw
    flight = ("predator" in fw.SCENARIOS[scenario] and scenario not in CONTROLS
              and (ROOT / "ext" / "flybody-venv" / "bin" / "python").exists())

    def batch(sil, act, tr, hun):
        tag_, cond, key = experiment_key(scenario, sil, act, tr, hun, vnc, eyes, seeds, duration, retino)
        f = CACHE / f"{key}.json"
        if f.exists():
            return tag_, cond, json.loads(f.read_text()), True
        jobs = [dict(scenario=scenario, silence=sil, activate=act, train=tr, hunger=hun, vnc=vnc, vision=eyes,
                     flight=flight, retinotopy=retino, seed=s, duration=duration, outdir=str(CACHE / "runs" / f"{key}_{s}"))
                for s in range(seeds)]
        with ProcessPoolExecutor(min(seeds, 3 if flyvis else 6)) as ex:     # flyvis renders on the GPU: few at once
            rows = list(ex.map(_run_one, jobs))
        res = _summarise(rows)
        res["runs"] = [j["outdir"] for j in jobs]
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res))
        return tag_, cond, res, False

    tag, cond, res, cached = batch(silence, activate, train, hunger)
    result = {"scenario": scenario, "condition": cond, "manipulation": tag, "seeds": seeds, "result": res,
              "flight_after_takeoff": flight, "from_cache": cached}
    if tag != "intact":
        _, _, base, _ = batch([], {}, [], None)
        result["intact_baseline"] = {k: v for k, v in base.items() if k not in ("per_seed", "runs")}
        result["intact_per_seed"] = base["per_seed"]
        result["change_vs_intact"] = compare(res, base)
    return result


# ----------------------------------------------------------------------------- automatic review
_NUM = re.compile(r"(?<![A-Za-z0-9_.@])-?\d+(?:\.\d+)?(?!\d)")


def _numbers(obj, acc=None):
    acc = set() if acc is None else acc
    if isinstance(obj, bool) or obj is None:
        return acc
    if isinstance(obj, (int, float)):
        acc.add(abs(float(obj)))
    elif isinstance(obj, str):
        acc.update(abs(float(x)) for x in _NUM.findall(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numbers(k, acc), _numbers(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, acc)
    return acc


def check_numbers(text, evidence, allowed_text=""):
    """Every number in the model's text should come from a tool result (or be a simple change, ratio or
    percentage of two results). Returns the sentences with numbers that were not found: a heuristic for
    the reviewer, not a proof of error."""
    have = sorted(_numbers(evidence) | _numbers(allowed_text))
    arr = np.array(have) if have else np.zeros(1)
    means = sorted({v for v in have if v >= 5})[:400]

    def supported(x):
        if x < 10 and float(x).is_integer():          # counts, seeds, step numbers
            return True
        if np.any(np.abs(arr - x) <= np.maximum(0.51, 0.006 * arr)):
            return True
        m = np.array(means)
        if not len(m):
            return False
        diff = np.abs(m[:, None] - m[None, :])
        ratio = m[:, None] / m[None, :]
        pct = 100 * diff / m[None, :]
        return bool(np.any(np.abs(diff - x) <= 0.6) or np.any(np.abs(pct - x) <= 0.6) or
                    np.any(np.abs(ratio - x) <= 0.06))

    bad = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        miss = [x for x in _NUM.findall(sent) if not supported(abs(float(x)))]
        if miss:
            bad.append({"numbers": miss, "sentence": sent.strip()[:300]})
    return bad


REVIEWER = """You are a careful reviewer of a simulated-fly experiment report. You get the question, every
experiment the investigator ran (per-seed values and the paired comparison with the intact fly), their
findings and their final answer, and a list of numbers in their text that could not be found in any result.
Write a short review in Markdown, in plain language:
1. Is each finding supported by the experiments? Name the finding and say supported / partly / not supported,
   with the numbers that decide it. A change marked 'within noise' does not support a claim.
2. Confounds and missing controls (for example: two scenarios compared instead of one manipulation inside a
   scenario; a manipulation not tested in the control scenario; a mean over only some of the seeds; where the
   fly fed, not only how long).
3. Any number or statement in the answer that the results do not show.
4. One line: what single experiment would most strengthen or overturn the answer.
Do not praise. Do not repeat the report. At most 250 words."""


def review(question, experiments, probes, findings, summary, slot):
    text = summary + "\n" + "\n".join(f"{f.get('claim')} {f.get('evidence')}" for f in findings)
    unsupported = check_numbers(text, [experiments, probes], SYSTEM + question)
    compact = [{k: e.get(k) for k in ("condition", "manipulation", "seeds", "result", "intact_baseline",
                                      "change_vs_intact", "flight_after_takeoff")} for e in experiments]
    for e in compact:
        e["result"] = {k: v for k, v in (e["result"] or {}).items() if k != "runs"}
    user = json.dumps(dict(question=question, experiments=compact, findings=findings, final_answer=summary,
                           numbers_not_found_in_results=unsupported), default=str)
    out = f"## Automatic review\n\n_Second pass by the same model, plus a check of every number against the results._\n\n"
    try:
        msg = chat([{"role": "system", "content": REVIEWER}, {"role": "user", "content": user}], slot, "review",
                   tools=None)
        out += (msg.get("content") or "(the reviewer wrote nothing)").strip() + "\n\n"
    except Exception as e:      # noqa: BLE001 -- the number check below is still worth having
        out += f"(the model review failed: {e})\n\n"
    if unsupported:
        out += "**Numbers in the answer that match no result** (check these):\n\n" + \
               "\n".join(f"- {', '.join(u['numbers'])}: “{u['sentence']}”" for u in unsupported[:12]) + "\n"
    else:
        out += "**Number check:** every number in the answer and findings matches a result, or a change, ratio " \
               "or percentage of two results.\n"
    return out


# ----------------------------------------------------------------------------- tool schemas
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    fn("list_cell_types", "Search FlyWire cell types by name, class or super class (e.g. 'DNp', 'LPLC2', "
       "'descending', 'gustatory'). With scenario, also shows how many spikes each type fired in the intact "
       "closed-loop run of that scenario (run it once first), sorted by activity.",
       {"query": {"type": "string"}, "scenario": {"type": "string", "enum": SCENARIOS},
        "limit": {"type": "integer"}}, ["query"]),
    fn("connectome", "Strongest synaptic partners of a cell type, grouped by type. Weights are signed "
       "synapse counts (positive = excitatory).",
       {"cell_type": {"type": "string"}, "direction": {"type": "string", "enum": ["inputs", "outputs"]},
        "top": {"type": "integer"}}, ["cell_type"]),
    fn("probe", "Open-loop brain only (no body, ~10 s): drive cell types with Poisson input (Hz) and read "
       "the mean firing rate of readout cell types, plus the most active other types.",
       {"stimulate": {"type": "object", "additionalProperties": {"type": "number"},
                      "description": "{cell_type: Hz}, e.g. {\"LPLC2\": 100}"},
        "readout": {"type": "array", "items": {"type": "string"}},
        "silence": {"type": "array", "items": {"type": "string"}},
        "ms": {"type": "number"}, "seeds": {"type": "integer"}}, ["stimulate"]),
    fn("run_experiment", "Closed loop with the simulated body (~1 min): run a scenario with cell types "
       "silenced and/or activated, over several seeds. Returns per-seed results and change_vs_intact, a "
       "paired comparison with the intact fly. Each new experiment costs budget; errors and repeats do not.",
       {"scenario": {"type": "string", "enum": SCENARIOS},
        "silence": {"type": "array", "items": {"type": "string"}},
        "activate": {"type": "object", "additionalProperties": {"type": "number"},
                     "description": "{cell_type: Hz} tonic drive for the whole run"},
        "seeds": {"type": "integer", "description": "1-6, default 3"},
        "train": {"type": "array", "items": {"type": "string"},
                  "description": "odor scenarios only: pair an odor with dopamine before the run, e.g. "
                                 "[\"A:PPL1\"] (odor A + punishment) or [\"A:PAM\"] (odor A + reward)"},
        "hunger": {"type": "number", "description": "0 = sated .. 1 = starved (default 1)"},
        "nerve_cord": {"type": "boolean", "description": "route descending neurons through the nerve-cord "
                                                         "model; takeoff is then decided by the jump motor neuron"},
        "retinotopy": {"type": "boolean", "description": "drive each LPLC2/LC4 neuron by where it looks in the "
                       "visual field (from the connectome) instead of one rate per eye; the escape direction then "
                       "also uses front/back from DNp11 versus DNp02. Later takeoffs; a predator from behind is hardly seen"},
        "eyes": {"type": "string", "enum": ["geom", "flyvis"],
                 "description": "geom (default): looming from geometry. flyvis: rendered compound eyes and a "
                                "model optic lobe (slow, max 3 seeds)"}}, ["scenario"]),
    fn("record_finding", "Write a finding into the lab notebook. Only claims supported by your experiments.",
       {"claim": {"type": "string"}, "evidence": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}, ["claim", "evidence", "confidence"]),
    fn("finish", "End the investigation with a summary answering the question.",
       {"summary": {"type": "string"}}, ["summary"]),
]

SYSTEM = """You are an experimental neuroscientist working on a simulated fruit fly. The fly's whole brain
is the FlyWire connectome (138,639 neurons) running as a spiking model, connected to a physics body in a
virtual arena. You investigate a question by running experiments with your tools, the way a lab would:
form a hypothesis, test it, compare with controls, then revise.

What the simulator does:
- Senses: a looming predator drives the visual looming detectors LPLC2 and LC4; food patches drive taste
  neurons (sugar -> feeding, bitter -> avoidance); heat and wind have their own sensors; an odor cloud
  drives the mushroom body output neurons (MBONs).
- Motor readout from descending neurons: DNp01 (the Giant Fiber) -> escape takeoff; MDN -> backward walking;
  DNa02 -> turning; DNp09 -> forward walking; CB0701 (= MN9, proboscis motor neuron) -> feeding stops
  walking and extends the proboscis. After a takeoff the fly flies away (a recorded escape flight) and
  the run ends; in the control scenarios it hops and lands instead, so repeated takeoffs can be counted.
- The side of the escape is chosen by the brain: the fly flies away from the side whose direction
  neurons (DNp02, DNp04, DNp05, DNp11) fire more, and backward when both sides fire alike.
  escape_direction_error_deg is the angle between that choice and straight away from the predator.
- Scenarios: loom (predator from the left, launches at 300 ms), loom_front (head-on), loom_right,
  loom_behind, feed_threat (fly walks
  onto sugar, starts feeding, and the predator launches at 700 ms), sugar, sugar_meal (eating lowers hunger
  until the fly stops by itself), bitter, food_choice (a sugar+bitter patch first, clean sugar further on),
  heat, wind, odor_A and odor_B (an odor cloud on the path; with train the odor was paired with punishment
  or reward first), loom_static (control: the predator never launches) and jump_control (control: a forced
  jump at 300 ms, the predator never launches).
- run_experiment reports per seed: first takeoff, escape latency after launch, caught or not, smallest
  distance to the predator, feeding time, WHERE the fly stood and fed (on_food_ms, fed_on_ms per patch),
  turning, path length, peak Giant Fiber and MN9 rates. Feeding time alone is misleading: a fly that
  reaches food earlier feeds longer. Look at fed_on_ms and first_feeding_ms.
- change_vs_intact compares each seed with the same seed of the intact fly. Trust the verdict: 'clear'
  means every seed moved the same way by more than twice the normal spread; 'within noise' is NOT an
  effect; 'changed in kind' means a response appeared or disappeared in some seeds. A mean marked
  'mean of only k/n seeds' describes only the seeds that responded.
- probe is fast and has no body: use it to trace pathways before spending closed-loop runs.
- Cell-type names must be exact FlyWire names; use list_cell_types and connectome to find them. Sensory
  receptor groups have names of their own: sugar_GRNs, bitter_GRNs, water_GRNs, heat_sensors, wind_JO.

How to draw conclusions (a reviewer will check these):
- Comparing two scenarios can be confounded (e.g. a feeding fly stands still, a walking fly moves, so the
  predator approaches differently). To show that X causes an effect, manipulate X inside ONE scenario: for
  example, silence the receptors that cause feeding (sugar_GRNs) in feed_threat.
- When a manipulation changes the outcome in your condition of interest, run the same manipulation in the
  control condition too (e.g. in loom). If it has the same effect there, it is a general effect, not specific
  to your condition.
- Silencing shows a neuron is needed. To show it is sufficient, activate it where the effect is absent.

Rules: be quantitative and cite the numbers exactly as the tools returned them. Say clearly when a result is
inconclusive. Do not invent neuron functions you have not tested; you may state prior knowledge as a
hypothesis. Record each solid result with record_finding. You have a limited budget of closed-loop runs.
When you have answered the question, or the budget is used up, call finish."""


# ----------------------------------------------------------------------------- LLM plumbing
class SlotTimeout(RuntimeError):
    pass


class Slot:
    """Ghost's outside-call protocol: announce start/end so Ghost's own conversations keep priority."""

    def __init__(self, label="fly-scientist", max_wait_min=120.0):
        self.key = KEY_FILE.read_text().strip() if KEY_FILE.exists() else None
        self.label = label
        self.max_wait = max_wait_min * 60

    def _post(self, state, detail=""):
        if not self.key:
            return 200
        req = urllib.request.Request(GHOST_URL, data=json.dumps({"state": state, "label": self.label,
                                                                   "detail": detail[:300]}).encode(),
                                     headers={"Content-Type": "application/json", "X-Ghost-Key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code
        except OSError:
            return 0          # Ghost not running: nothing to coordinate with

    def acquire(self, detail):
        waited = 0
        while True:
            st = self._post("start", detail)
            if st != 409:
                if waited:
                    print(f"  (Ghost released the model after {waited / 60:.0f} min)", flush=True)
                return
            if waited % 300 == 0:      # say so at once, then every 5 minutes: never wait silently
                print(f"  (Ghost is using the model; waiting for it to be free: {waited / 60:.0f} min so far)", flush=True)
            if waited >= self.max_wait:
                raise SlotTimeout(f"Ghost kept the model for {waited / 60:.0f} min; gave up waiting")
            time.sleep(20)
            waited += 20

    def release(self, detail=""):
        self._post("end", detail)

    def result(self, detail):
        self._post("result", detail)


def chat(messages, slot, step, tools=TOOLS):
    body = {"messages": messages, "max_tokens": 4000, "temperature": 0.3}
    if tools:
        body["tools"] = tools
    err = None
    for attempt in range(3):
        slot.acquire(f"step {step}")
        try:
            req = urllib.request.Request(LLM_URL, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read())["choices"][0]["message"]
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
            print(f"  LLM call failed ({err}); retrying", flush=True)
            if e.code == 400:          # e.g. the conversation no longer fits the context: retrying cannot help
                break
            time.sleep(10)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
            err = str(e)
            print(f"  LLM call failed ({e}); retrying", flush=True)
            time.sleep(10)
        finally:
            slot.release(f"step {step}")
    raise RuntimeError(f"LLM unavailable ({err})")


# ----------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--max-runs", type=int, default=20, help="closed-loop run_experiment calls")
    ap.add_argument("--max-steps", type=int, default=60, help="model turns")
    ap.add_argument("--max-wait-min", type=float, default=120, help="give up when Ghost keeps the model this long")
    ap.add_argument("--no-review", action="store_true", help="skip the automatic review")
    a = ap.parse_args()

    wd = ROOT / "results" / "scientist" / time.strftime("%Y%m%d-%H%M%S")
    wd.mkdir(parents=True)
    notebook = wd / "notebook.md"
    notebook.write_text(f"# Lab notebook\n\n**Question:** {a.question}\n\n")
    slot = Slot(max_wait_min=a.max_wait_min)

    def note(text):
        with notebook.open("a") as f:
            f.write(text + "\n\n")

    def log(path, obj):
        with (wd / path).open("a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question: {a.question}\n\nBudget: {a.max_runs} closed-loop "
                                            f"experiments (probes are cheap). Start by planning, then use the tools."}]
    runs_used, findings, summary, step, stopped = 0, [], None, 0, None
    done, experiments, probes, told = {}, [], [], False
    t0 = time.time()

    def run_experiment(args):
        nonlocal runs_used
        probe_key = json.dumps(args, sort_keys=True)
        if probe_key in done:                       # the same experiment again: free, and said so
            return {**done[probe_key], "note": "you already ran exactly this experiment; no budget used"}
        if runs_used >= a.max_runs:
            return {"error": "closed-loop budget used up: record findings and call finish"}
        out = tool_run_experiment(**args)            # raises on a bad argument: costs no budget
        runs_used += 1
        if out["manipulation"] != "intact" and not any(e["condition"] == out["condition"] and
                                                       e["manipulation"] == "intact" for e in experiments):
            base = dict(scenario=out["scenario"], condition=out["condition"], manipulation="intact",
                        seeds=out["seeds"], result={**out["intact_baseline"], "per_seed": out["intact_per_seed"]},
                        flight_after_takeoff=out["flight_after_takeoff"], implicit=True, args={"scenario": out["scenario"]})
            experiments.append(base)
            log("experiments.jsonl", base)          # the baseline it was compared with, for the report
        rec = {**out, "args": args}
        experiments.append(rec)
        log("experiments.jsonl", rec)
        out = {k: v for k, v in out.items() if k != "intact_per_seed"}
        out["result"] = {k: v for k, v in out["result"].items() if k != "runs"}
        out["budget_left"] = a.max_runs - runs_used
        done[probe_key] = out
        return out

    try:
        for step in range(1, a.max_steps + 1):
            msg = chat(messages, slot, step)
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            log("transcript.jsonl", {"step": step, "message": msg})
            if msg.get("content"):
                print(f"\n[{step}] model: {msg['content'].strip()[:600]}")
                note(f"**Step {step} — thinking.** {msg['content'].strip()}")
            calls = msg.get("tool_calls") or []
            if not calls:
                messages.append({"role": "user", "content": "Continue: use a tool, or call finish if you are done."})
                continue
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"].get("arguments") or "{}")
                except json.JSONDecodeError as e:
                    args, out = {}, {"error": f"arguments are not valid JSON: {e}"}
                else:
                    print(f"[{step}] {name}({json.dumps(args)[:200]})", flush=True)
                    t = time.time()
                    try:
                        if name == "list_cell_types":
                            out = tool_list_cell_types(**args)
                        elif name == "connectome":
                            out = tool_connectome(**args)
                        elif name == "probe":
                            out = tool_probe(**args)
                            probes.append(out)
                        elif name == "run_experiment":
                            out = run_experiment(args)
                        elif name == "record_finding":
                            findings.append(args)
                            note(f"### Finding ({args.get('confidence')} confidence)\n**{args.get('claim')}**\n\n"
                                 f"Evidence: {args.get('evidence')}")
                            out = {"ok": True, "findings_so_far": len(findings)}
                        elif name == "finish":
                            summary = args.get("summary", "")
                            out = {"ok": True}
                        else:
                            out = {"error": f"unknown tool {name}"}
                    except Exception as e:     # noqa: BLE001 -- the model sees the error and adapts
                        out = {"error": f"{type(e).__name__}: {e}"}
                    out_s = json.dumps(out, default=str)
                    print(f"     -> {out_s[:300]}{'...' if len(out_s) > 300 else ''}  ({time.time() - t:.0f}s)")
                    if name in ("probe", "run_experiment", "connectome"):
                        note(f"**Step {step} — {name}** `{json.dumps(args)}`\n\n```json\n{json.dumps(out, indent=1, default=str)[:4000]}\n```")
                messages.append({"role": "tool", "tool_call_id": c.get("id", name), "content": json.dumps(out, default=str)})
            if summary is not None:
                break
            if runs_used >= a.max_runs and not told:
                told = True
                messages.append({"role": "user", "content": "Budget of closed-loop runs is used up. Record your "
                                                            "remaining findings and call finish."})
    except (Exception, KeyboardInterrupt) as e:      # noqa: BLE001 -- whatever happens, keep what was found
        stopped = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        print(f"\nStopped early: {stopped}", flush=True)

    if summary is None:
        summary = ("(the investigation stopped before the model wrote its answer: " + stopped + ")" if stopped
                   else "(the model did not call finish within the step limit)")
    note(f"## Summary\n\n{summary}")
    (wd / "summary.md").write_text(f"# {a.question}\n\n{summary}\n\n## Findings\n\n" +
                                   "\n".join(f"- **{f.get('claim')}** ({f.get('confidence')}): {f.get('evidence')}"
                                             for f in findings) +
                                   f"\n\n_{runs_used} closed-loop experiments, {step} model turns, "
                                   f"{(time.time() - t0) / 60:.0f} min._\n")
    (wd / "run.json").write_text(json.dumps(dict(question=a.question, model_turns=step, runs=runs_used,
                                                  minutes=round((time.time() - t0) / 60, 1), findings=findings,
                                                  summary=summary, stopped=stopped), indent=1))
    if not a.no_review and not stopped and (experiments or findings):
        print("\nReviewing the answer...", flush=True)
        try:
            (wd / "review_auto.md").write_text(review(a.question, experiments, probes, findings, summary, slot))
        except (Exception, KeyboardInterrupt) as e:      # noqa: BLE001
            print(f"  review skipped: {e}")
    slot.result(f"fly-scientist finished: {len(findings)} findings, {runs_used} runs")
    print(f"\nDone: {wd}\n\n{summary}")


if __name__ == "__main__":
    main()
