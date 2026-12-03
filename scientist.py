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

Output: results/scientist/<timestamp>/  notebook.md, transcript.jsonl, experiments.jsonl, summary.md
"""
import argparse
import difflib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LLM_URL = "http://127.0.0.1:8088/v1/chat/completions"
GHOST_URL = "http://127.0.0.1:8000/api/slot/outside-call"
KEY_FILE = Path("~/Data/AI/.ghost_api_key").expanduser()
CACHE = ROOT / "results" / "scientist" / "cache"
SCENARIOS = ["loom", "loom_front", "feed_threat", "sugar", "bitter", "food_choice", "heat", "wind", "loom_static"]

# ----------------------------------------------------------------------------- shared data
_ANN = _WT = _IDS = None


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


GROUPS = {"sugar_GRNs": "sugar", "bitter_GRNs": "bitter", "water_GRNs": "water",
          "heat_sensors": "heating", "wind_JO": "wind_gravity"}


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
    active = {}
    sp_file = ROOT / "results" / (scenario or "") / "spikes.parquet"
    if scenario and sp_file.exists():
        sp = pd.read_parquet(sp_file).join(a[["cell_type"]], on="flywire_id")
        active = sp.groupby("cell_type")["count"].sum().to_dict()
        g["spikes_in_" + scenario] = [int(active.get(t, 0)) for t in g.index]
        g = g.sort_values("spikes_in_" + scenario, ascending=False)
    g = g.head(int(limit)).reset_index()
    return {"matches": int(len(m.cell_type.unique())) + len(groups),
            "shown": groups + g.astype(str).to_dict("records")}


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


def _run_one(args):
    scenario, silence, activate, seed, duration, outdir = args
    import contextlib
    import io
    import fly_world as fw
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(scenario, duration=duration, video=False, silence=tuple(silence), seed=seed,
               outdir=outdir, activate=activate)
    m = json.loads((Path(outdir) / "meta.json").read_text())
    tl = pd.read_csv(Path(outdir) / "timeline.csv")
    t = m.get("takeoffs_ms") or []
    fed = tl[tl["mode"] == "feeding"]
    out = dict(seed=seed, first_takeoff_ms=t[0] if t else None, n_takeoffs=len(t),
               caught_ms=None if m.get("caught_ms") is None else round(m["caught_ms"]),
               feeding_ms=int(len(fed) * 5), first_feeding_ms=float(fed.t_ms.min()) if len(fed) else None,
               max_GF_hz=round(float(tl[["out_GF_L_hz", "out_GF_R_hz"]].max().max()), 1),
               max_MN9_hz=round(float(tl.mn9_ema_hz.max()), 1),
               backward_ms=int((tl["mode"] == "backward").sum() * 5), turning_ms=int((tl["mode"] == "turn").sum() * 5))
    launch = (m["config"].get("predator") or {}).get("launch_s")
    if launch is not None and launch < 50 and t:
        out["escape_latency_after_launch_ms"] = round(t[0] - launch * 1000)
    return out


def _summarise(rows):
    df = pd.DataFrame(rows)
    s = {"per_seed": rows}
    for k in ["first_takeoff_ms", "escape_latency_after_launch_ms", "feeding_ms", "max_GF_hz", "max_MN9_hz"]:
        if k in df and df[k].notna().any():
            s[f"mean_{k}"] = round(float(df[k].dropna().mean()), 1)
            s[f"sd_{k}"] = round(float(df[k].dropna().std()), 1) if df[k].notna().sum() > 1 else None
    s["caught"] = f"{int(df.caught_ms.notna().sum())}/{len(df)}"
    s["escaped"] = f"{int((df.n_takeoffs > 0).sum())}/{len(df)}"
    return s


def tool_run_experiment(scenario, silence=None, activate=None, seeds=3, duration=None, workdir=None):
    silence, activate = silence or [], activate or {}
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    check_types(silence + list(activate))
    seeds = int(min(max(seeds, 1), 6))
    tag = "_".join(["no_" + x for x in silence] + [f"{k}@{v:g}" for k, v in activate.items()]) or "intact"

    def batch(sil, act, tag_):
        key = f"{scenario}_{tag_}_s{seeds}_d{duration}"
        f = CACHE / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        jobs = [(scenario, sil, act, s, duration, str(workdir / "runs" / f"{key}_{s}")) for s in range(seeds)]
        with ProcessPoolExecutor(seeds) as ex:
            rows = list(ex.map(_run_one, jobs))
        res = _summarise(rows)
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res))
        return res

    result = {"scenario": scenario, "manipulation": tag, "seeds": seeds, "result": batch(silence, activate, tag)}
    if tag != "intact":
        base = batch([], {}, "intact")
        result["intact_baseline"] = {k: v for k, v in base.items() if k != "per_seed"}
    return result


# ----------------------------------------------------------------------------- tool schemas
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [
    fn("list_cell_types", "Search FlyWire cell types by name, class or super class (e.g. 'DNp', 'LPLC2', "
       "'descending', 'gustatory'). With scenario, also shows how many spikes each type fired in that "
       "baseline closed-loop run, sorted by activity.",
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
    fn("run_experiment", "Closed loop with the simulated body (~30-60 s): run a scenario with cell types "
       "silenced and/or activated, over several seeds, and compare with the intact fly. Costs budget.",
       {"scenario": {"type": "string", "enum": SCENARIOS},
        "silence": {"type": "array", "items": {"type": "string"}},
        "activate": {"type": "object", "additionalProperties": {"type": "number"},
                     "description": "{cell_type: Hz} tonic drive for the whole run"},
        "seeds": {"type": "integer", "description": "1-6, default 3"}}, ["scenario"]),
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
  neurons (sugar -> feeding, bitter -> avoidance); heat and wind have their own sensors.
- Motor readout from descending neurons: DNp01 (the Giant Fiber) -> escape jump; MDN -> backward walking;
  DNa02 -> turning; DNp09 -> forward walking; CB0701 (= MN9, proboscis motor neuron) -> feeding stops
  walking and extends the proboscis.
- Scenarios: loom (predator from the left, launches at 300 ms), loom_front (head-on), feed_threat (fly walks
  onto sugar, starts feeding, and the predator launches at 700 ms), sugar, bitter, food_choice
  (sugar+bitter patch, then clean sugar), heat, wind, loom_static (control: the predator never launches).
- run_experiment reports per seed: first takeoff time, escape latency after predator launch, caught or not,
  time spent feeding, peak Giant Fiber and MN9 rates. Seed-to-seed spread of escape time is about 10-45 ms,
  so differences smaller than that are noise. Use at least 3 seeds before you claim anything.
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

Rules: be quantitative and cite the numbers. Say clearly when a result is inconclusive. Do not invent
neuron functions you have not tested; you may state prior knowledge as a hypothesis. Record each solid
result with record_finding. You have a limited budget of closed-loop runs. When you have answered the
question, or the budget is used up, call finish."""


# ----------------------------------------------------------------------------- LLM plumbing
class Slot:
    """Ghost's outside-call protocol: announce start/end so Ghost's own conversations keep priority."""

    def __init__(self, label="fly-scientist"):
        self.key = KEY_FILE.read_text().strip() if KEY_FILE.exists() else None
        self.label = label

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
                return
            if waited == 0:
                print("  (Ghost is using the model; waiting for it to be free)")
            time.sleep(20)
            waited += 20

    def release(self, detail=""):
        self._post("end", detail)

    def result(self, detail):
        self._post("result", detail)


def chat(messages, slot, step):
    body = {"messages": messages, "tools": TOOLS, "max_tokens": 4000, "temperature": 0.3}
    for attempt in range(3):
        slot.acquire(f"step {step}")
        try:
            req = urllib.request.Request(LLM_URL, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                return json.loads(r.read())["choices"][0]["message"]
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  LLM call failed ({e}); retrying")
            time.sleep(10)
        finally:
            slot.release(f"step {step}")
    raise RuntimeError("LLM unavailable")


# ----------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--max-runs", type=int, default=20, help="closed-loop run_experiment calls")
    ap.add_argument("--max-steps", type=int, default=60, help="model turns")
    a = ap.parse_args()

    wd = ROOT / "results" / "scientist" / time.strftime("%Y%m%d-%H%M%S")
    wd.mkdir(parents=True)
    notebook = wd / "notebook.md"
    notebook.write_text(f"# Lab notebook\n\n**Question:** {a.question}\n\n")
    slot = Slot()

    def note(text):
        with notebook.open("a") as f:
            f.write(text + "\n\n")

    def log(path, obj):
        with (wd / path).open("a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Question: {a.question}\n\nBudget: {a.max_runs} closed-loop "
                                            f"experiments (probes are cheap). Start by planning, then use the tools."}]
    runs_used, findings, summary = 0, [], None
    t0 = time.time()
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
                    elif name == "run_experiment":
                        if runs_used >= a.max_runs:
                            out = {"error": "closed-loop budget used up: record findings and call finish"}
                        else:
                            runs_used += 1
                            out = tool_run_experiment(workdir=wd, **args)
                            out["budget_left"] = a.max_runs - runs_used
                            log("experiments.jsonl", {**out, "args": args})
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
        if runs_used >= a.max_runs and not any(m.get("content", "").startswith("Budget") for m in messages[-3:]
                                               if m["role"] == "user"):
            messages.append({"role": "user", "content": "Budget of closed-loop runs is used up. Record your "
                                                        "remaining findings and call finish."})

    summary = summary or "(the model did not call finish within the step limit)"
    note(f"## Summary\n\n{summary}")
    (wd / "summary.md").write_text(f"# {a.question}\n\n{summary}\n\n## Findings\n\n" +
                                   "\n".join(f"- **{f.get('claim')}** ({f.get('confidence')}): {f.get('evidence')}"
                                             for f in findings) +
                                   f"\n\n_{runs_used} closed-loop experiments, {step} model turns, "
                                   f"{(time.time() - t0) / 60:.0f} min._\n")
    slot.result(f"fly-scientist finished: {len(findings)} findings, {runs_used} runs")
    (wd / "run.json").write_text(json.dumps(dict(question=a.question, model_turns=step, runs=runs_used,
                                                  minutes=round((time.time() - t0) / 60, 1), findings=findings,
                                                  summary=summary), indent=1))
    print(f"\nDone: {wd}\n\n{summary}")


if __name__ == "__main__":
    main()
