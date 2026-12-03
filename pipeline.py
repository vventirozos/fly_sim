"""
Complete pipeline for one AI-scientist experiment, from question to report.

    .venv/bin/python pipeline.py                         # the built-in example question
    .venv/bin/python pipeline.py "your question" --max-runs 8
    .venv/bin/python pipeline.py --reuse results/scientist/20261202-214119   # skip the model, rebuild report
    .venv/bin/python pipeline.py --queue questions.txt   # one question per line, run one after another
                                                         # (e.g. overnight; lines starting with # are skipped)

Steps:
  1. preflight   venv, fly-sim data, llama-server (:8088) and Ghost (:8000) reachable, Ghost key present
  2. scientist   the local LLM investigates the question (scientist.py), with a budget
  3. videos      re-renders the key closed-loop runs with video: the intact fly in every scenario the model
                 used, plus the manipulation that changed each scenario's main measure the most
  4. report      results/scientist/<run>/report.html: a self-contained page with the answer, findings,
                 a chart of every experiment (mean and each seed), the videos, the experiment table and
                 the model's step-by-step investigation
  5. main report analyze.py rebuilds report.html, which lists every investigation (skip with --no-main-report)
"""
import argparse
import base64
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
EXAMPLE = ("When a predator attacks a fly that is feeding on sugar (scenario feed_threat), does feeding delay "
           "the escape compared with a walking fly (scenario loom), and which neurons are responsible?")
METRICS = [   # the main measure per scenario: the first one the intact fly actually shows
    ("escape_latency_after_launch_ms", "Escape latency after predator launch (ms)"),
    ("first_takeoff_ms", "First takeoff (ms)"),
    ("feeding_ms", "Time spent feeding (ms)"),
    ("odor_turning_ms", "Turning inside the odor (ms)"),
    ("max_GF_hz", "Peak Giant Fiber rate (Hz)"),
]


def say(step, msg):
    print(f"\n=== {step} === {msg}", flush=True)


# ----------------------------------------------------------------------------- 1. preflight
def preflight(need_llm=True):
    problems = []
    if not PY.exists():
        problems.append(f"missing venv: {PY}")
    for f in ("fly-brain/data/2025_Connectivity_783.parquet", "fly-brain/data/2025_Completeness_783.csv",
              "annotations/neuron_annotations.tsv"):
        if not (ROOT / f).exists():
            problems.append(f"missing {f} (see README, Setup)")
    model = None
    if need_llm:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8088/v1/models", timeout=5) as r:
                model = json.loads(r.read())["data"][0]["id"]
        except Exception as e:      # noqa: BLE001
            problems.append(f"llama-server on :8088 not answering ({e}); start Ghost's model first")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/", timeout=5)
        except Exception as e:      # noqa: BLE001
            problems.append(f"Ghost backend on :8000 not answering ({e})")
        if not Path("~/Data/AI/.ghost_api_key").expanduser().exists():
            problems.append("Ghost key ~/Data/AI/.ghost_api_key not found")
    if problems:
        sys.exit("Preflight failed:\n  - " + "\n  - ".join(problems))
    return model


# ----------------------------------------------------------------------------- 2. scientist
def run_scientist(question, max_runs, max_steps):
    log = ROOT / "results" / f"pipeline_{time.strftime('%Y%m%d-%H%M%S')}.log"
    cmd = [str(PY), "-u", str(ROOT / "scientist.py"), "--max-runs", str(max_runs), "--max-steps", str(max_steps), question]
    wd = None
    with log.open("w") as f, subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              text=True) as p:
        for line in p.stdout:
            f.write(line)
            if re.match(r"^\[\d+\] [a-z_]+\(", line) or line.startswith("[") and "model:" in line or \
                    line.startswith(("  (Ghost", "Stopped early", "Reviewing", "  LLM call failed")):
                print("  " + line.rstrip()[:160], flush=True)
            if line.startswith("Done: "):
                wd = Path(line[6:].strip())
    if p.returncode != 0 or wd is None:
        sys.exit(f"scientist failed (exit {p.returncode}); see {log}")
    print(f"  full log: {log}")
    return wd


# ----------------------------------------------------------------------------- 3. videos
def parse_manipulation(tag):
    """Old runs only stored the tag ("no_A_no_B_C@50"); new runs store the arguments too."""
    if tag == "intact":
        return [], {}
    silence, activate = [], {}
    for part in re.split(r"_(?=no_)|_(?=[^_]+@[\d.]+$)|_(?=[^_]+@[\d.]+_)", tag):
        if part.startswith("no_"):
            silence.append(part[3:])
        elif "@" in part:
            k, v = part.rsplit("@", 1)
            activate[k] = float(v)
    return silence, activate


def load_experiments(wd):
    seen, exps = set(), []
    f = wd / "experiments.jsonl"
    for line in (f.read_text().splitlines() if f.exists() else []):
        e = json.loads(line)
        cond = e.get("condition", e["scenario"])       # scenario + model variant (nerve cord, flyvis eyes)
        key = (cond, e["manipulation"], e["seeds"])
        if key in seen:
            continue
        seen.add(key)
        a = e.get("args") or {}
        sil, act = (a.get("silence") or [], a.get("activate") or {}) if a else parse_manipulation(e["manipulation"])
        exps.append(dict(scenario=cond, base_scenario=e["scenario"], manipulation=e["manipulation"], silence=sil,
                         activate=act, seeds=e["seeds"], result=e["result"], baseline=e.get("intact_baseline"),
                         change=e.get("change_vs_intact"), train=a.get("train") or [], hunger=a.get("hunger"),
                         vnc=bool(a.get("nerve_cord")), vision=a.get("eyes") or "geom", retino=bool(a.get("retinotopy")),
                         flight=e.get("flight_after_takeoff")))
    # every scenario needs an intact row; the tool caches it, so read it from the baseline if not run directly
    for sc in sorted({e["scenario"] for e in exps}):
        if not any(e["scenario"] == sc and e["manipulation"] == "intact" for e in exps):
            b = next((e for e in exps if e["scenario"] == sc and e["baseline"]), None)
            cache = ROOT / "results" / "scientist" / "cache" / f"{sc}_intact_s{b['seeds'] if b else 3}_dNone.json"
            if cache.exists():
                exps.insert(0, dict(scenario=sc, base_scenario=sc, manipulation="intact", silence=[], activate={},
                                    seeds=b["seeds"] if b else 3, result=json.loads(cache.read_text()), baseline=None,
                                    change=None, train=[], hunger=None, vnc=False, vision="geom", retino=False, flight=None))
    return exps


def main_metric(exps, scenario):
    intact = next((e for e in exps if e["scenario"] == scenario and e["manipulation"] == "intact"), None)
    rows = [e for e in exps if e["scenario"] == scenario]
    for key, label in METRICS:
        ref = intact or rows[0]
        if ref["result"].get(f"mean_{key}") not in (None, 0.0) or \
                any(e["result"].get(f"mean_{key}") not in (None, 0.0) for e in rows):
            return key, label
    return METRICS[-1]


def pick_videos(exps, limit):
    picks = []
    for sc in dict.fromkeys(e["scenario"] for e in exps):
        key, _ = main_metric(exps, sc)
        rows = [e for e in exps if e["scenario"] == sc]
        intact = next((e for e in rows if e["manipulation"] == "intact"), None)
        if intact:
            picks.append(intact)
        base = (intact or {}).get("result", {}).get(f"mean_{key}")
        manip = [e for e in rows if e["manipulation"] != "intact"]
        if manip and base is not None:
            best = max(manip, key=lambda e: abs((e["result"].get(f"mean_{key}") or 0) - base))
            picks.append(best)
    return picks[:limit]


def _render(job):
    import contextlib
    import io
    if job["vision"] == "flyvis":
        import torch
        torch.set_num_threads(1)
    import fly_world as fw
    # the same settings as the experiment it illustrates (seed 0); with a predator, a takeoff is followed
    # by the flybody escape flight, as in the experiments (old runs: experiments hopped, videos fly)
    flight = job["flight"]
    if flight is None:
        flight = "predator" in fw.SCENARIOS[job["scenario"]]
    with contextlib.redirect_stdout(io.StringIO()):
        fw.run(job["scenario"], video=True, silence=tuple(job["silence"]), seed=0, outdir=job["outdir"],
               activate=job["activate"] or None, train=job["train"] or None, hunger=job["hunger"],
               vnc=job["vnc"], vision=job["vision"], flight=flight, retinotopy=job["retino"])
    return job["outdir"]


def render_videos(wd, picks):
    jobs = []
    for e in picks:
        out = wd / "videos" / f"{e['scenario']}__{e['manipulation']}"
        e["video"] = out / "video.mp4"
        if not e["video"].exists():
            jobs.append(dict(scenario=e["base_scenario"], silence=e["silence"], activate=e["activate"],
                             train=e["train"], hunger=e["hunger"], vnc=e["vnc"], vision=e["vision"], retino=e["retino"],
                             flight=e["flight"], outdir=str(out)))
    if jobs:
        with ProcessPoolExecutor(min(len(jobs), 4)) as ex:
            for out in ex.map(_render, jobs):
                print(f"  rendered {Path(out).name}", flush=True)
    return [e for e in picks if e["video"].exists()]


# ----------------------------------------------------------------------------- 4. report
def investigation_steps(wd):
    steps = []
    f = wd / "transcript.jsonl"
    for line in (f.read_text().splitlines() if f.exists() else []):
        d = json.loads(line)
        m = d["message"]
        calls = [dict(name=c["function"]["name"], args=c["function"].get("arguments") or "")
                 for c in (m.get("tool_calls") or [])]
        steps.append(dict(step=d["step"], thought=(m.get("content") or "").strip()[:1500], calls=calls))
    return steps


def build_report(wd, model, exps, videos):
    run = json.loads((wd / "run.json").read_text()) if (wd / "run.json").exists() else {}
    summary_md = (wd / "summary.md").read_text() if (wd / "summary.md").exists() else ""
    question = run.get("question") or summary_md.split("\n", 1)[0].lstrip("# ").strip()
    groups = []
    for sc in dict.fromkeys(e["scenario"] for e in exps):
        key, label = main_metric(exps, sc)
        rows = []
        for e in sorted((e for e in exps if e["scenario"] == sc), key=lambda e: e["manipulation"] != "intact"):
            r = e["result"]
            ch = (e.get("change") or {}).get(key) or {}
            verdict = ch.get("verdict") or ("" if e["manipulation"] == "intact" or e.get("change") is None else "no change")
            if "mean_change" in ch:
                verdict += f" ({ch['mean_change']:+g})"
            fed = r.get("seeds_that_fed_on") or {}
            rows.append(dict(name=e["manipulation"], mean=r.get(f"mean_{key}"), sd=r.get(f"sd_{key}"),
                             seeds=[s.get(key) for s in r.get("per_seed", [])], caught=r.get("caught"),
                             escaped=r.get("escaped"), feeding=r.get("mean_feeding_ms"), verdict=verdict,
                             partial=r.get(f"n_{key}"), fed_on=", ".join(f"{k} {v}" for k, v in fed.items())))
        groups.append(dict(scenario=sc, metric=label, rows=rows))
    vids = [dict(title=f"{v['scenario']} · {v['manipulation'].replace('_', ' ')}",
                 src="data:video/mp4;base64," + base64.b64encode(v["video"].read_bytes()).decode()) for v in videos]
    model = Path(model).stem if model else "local model"
    data = dict(question=question, model=model, run=wd.name, summary_md=summary_md,
                review_md="\n\n".join((wd / f).read_text() for f in ("review.md", "review_auto.md") if (wd / f).exists()),
                stopped=run.get("stopped"),
                turns=run.get("model_turns"), minutes=run.get("minutes"), groups=groups, videos=vids,
                steps=investigation_steps(wd))
    html = TEMPLATE.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    out = wd / "report.html"
    out.write_text(html)
    return out


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI scientist experiment</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--ink2:#5b5b57;--grid:#e4e2dc;--s1:#257de0;--ref:#9a9890;--soft:#f3f2ee}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1e;--ink:#ecebe6;--ink2:#a8a7a1;--grid:#34332f;--s1:#338ced;--ref:#77766f;--soft:#262624}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,system-ui,"Segoe UI",sans-serif}
main{max-width:1060px;margin:0 auto;padding:32px 20px 60px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:18px;margin:0 0 4px}h3{font-size:15px;margin:14px 0 4px}h4{font-size:14px;margin:12px 0 4px}
.meta,.sub{color:var(--ink2);font-size:13px}.card{background:var(--card);border:1px solid var(--grid);border-radius:12px;padding:20px 24px;margin-top:18px}
.review{background:var(--soft);border-radius:8px;padding:10px 14px;margin-top:12px}
code{font:12.5px ui-monospace,Menlo,monospace;background:var(--soft);padding:1px 4px;border-radius:4px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:600}
td.n{text-align:right}.vids{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;margin-top:10px}
video{width:100%;border-radius:8px;background:#000}.vt{font-size:13px;color:var(--ink2);margin-top:4px}
svg text{fill:var(--ink2);font-size:12px}svg .lab{fill:var(--ink)}#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--grid);border-radius:6px;padding:6px 9px;font-size:12px;box-shadow:0 2px 8px #0002;display:none}
details{border-top:1px solid var(--grid);padding:6px 0}summary{cursor:pointer}.call{font:12px ui-monospace,Menlo,monospace;color:var(--ink2);margin:2px 0 2px 14px;word-break:break-all}
.thought{white-space:pre-wrap;font-size:13px;margin:4px 0 4px 14px}
.mdt{width:auto;margin:6px 0 10px}.mdt th,.mdt td{padding:4px 10px}
</style></head><body><main>
<div class="meta" id="meta"></div><h1 id="q"></h1>
<div class="card"><h2>Answer</h2><div id="ans"></div></div>
<div class="card"><h2>Experiments</h2><div class="sub">Each closed-loop experiment, per scenario: bar = mean over seeds, dots = individual seeds. Gray = intact fly, blue = manipulation.</div><div id="charts"></div></div>
<div class="card" id="vcard"><h2>Videos</h2><div class="sub">Seed 0 of the experiment, re-rendered with a camera: the intact fly in each scenario, and the manipulation that changed its main measure most. With a predator, the fly takes off at the first Giant Fiber spike and flies away: a flybody escape flight (trained wing controller and aerodynamics), chosen to point away from the predator and replayed on the same body, in the same scene and camera, at the same 0.1× speed.</div><div class="vids" id="vids"></div></div>
<div class="card"><h2>All experiments</h2><div style="overflow-x:auto"><table id="tbl"></table></div></div>
<div class="card"><h2>How the model investigated</h2><div class="sub">Every model turn: its reasoning (when it wrote any) and the tools it called.</div><div id="steps"></div></div>
</main><div id="tip"></div>
<script>
const D = __DATA__;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c]));
function md(t){return esc(t).replace(/^### (.*)$/gm,"<h4>$1</h4>").replace(/^## (.*)$/gm,"<h3>$1</h3>").replace(/^# (.*)$/gm,"")
 .replace(/\*\*(.+?)\*\*/g,"<b>$1</b>").replace(/(^|[^*])\*([^*\n]+)\*/g,"$1<i>$2</i>").replace(/`(.+?)`/g,"<code>$1</code>").replace(/^_(.+)_$/gm,"<i>$1</i>")
 .replace(/^- (.*)$/gm,"<li>$1</li>").replace(/(<li>.*<\/li>\n?)+/g,m=>`<ul>${m}</ul>`).replace(/(^\|.*\|[ \t]*(\n|$))+/gm,m=>"<table class=\"mdt\">"+m.trim().split("\n").filter(r=>!/^\|[\s:|-]+\|\s*$/.test(r)).map((r,i)=>"<tr>"+r.trim().slice(1,-1).split("|").map(c=>i?`<td>${c.trim()}</td>`:`<th>${c.trim()}</th>`).join("")+"</tr>").join("")+"</table>\n")
 .replace(/(<\/h[34]>|<\/ul>|<\/table>)\n+/g,"$1").replace(/\n+(<h[34]>|<ul>|<table)/g,"$1").replace(/^\n+/,"").replace(/\n\n+/g,"<br><br>");}
const fmt = v => v == null ? "–" : (Math.abs(v) >= 100 ? Math.round(v) : +v.toFixed(1));
document.getElementById("meta").textContent = `AI scientist · ${D.model} on Eva · run ${D.run}` + (D.turns ? ` · ${D.turns} model turns` : "") + (D.minutes ? ` · ${D.minutes} min` : "");
document.getElementById("q").textContent = D.question;
document.getElementById("ans").innerHTML = md(D.summary_md) + (D.review_md ? `<div class="review">${md(D.review_md)}</div>` : "");

const tip = document.getElementById("tip");
function showTip(ev, html){tip.innerHTML = html; tip.style.display = "block"; tip.style.left = (ev.clientX + 14) + "px"; tip.style.top = (ev.clientY + 10) + "px";}
D.groups.forEach(g => {
  const W = 1000, rowH = 34, padL = 230, padR = 90, top = 20, H = top + g.rows.length * rowH + 30;
  const vals = g.rows.flatMap(r => [r.mean, ...r.seeds]).filter(v => v != null);
  const raw = Math.max(1, ...vals), mag = 10 ** Math.floor(Math.log10(raw / 4));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(st => raw / st <= 5), ticks = Math.ceil(raw / step), max = step * ticks;
  const x = v => padL + (W - padL - padR) * v / max;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(g.metric)} in ${esc(g.scenario)}">`;
  s += `<text x="${W - 4}" y="${top - 0}" text-anchor="end" dy="-0">mean</text>`;
  for (let i = 0; i <= ticks; i++) { const v = step * i, xx = x(v);
    s += `<line x1="${xx}" x2="${xx}" y1="${top}" y2="${H - 24}" stroke="var(--grid)"/><text x="${xx}" y="${H - 8}" text-anchor="middle">${fmt(v)}</text>`; }
  g.rows.forEach((r, i) => {
    const y = top + i * rowH, c = r.name === "intact" ? "var(--ref)" : "var(--s1)";
    const tipTxt = `<b>${esc(r.name)}</b><br>${esc(g.metric)}: ${fmt(r.mean)}${r.sd != null ? " ± " + fmt(r.sd) : ""}<br>seeds: ${r.seeds.map(fmt).join(", ")}<br>caught ${esc(r.caught)} · escaped ${esc(r.escaped)}`;
    s += `<g data-tip="${esc(tipTxt)}"><rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>`;
    s += `<text class="lab" x="${padL - 10}" y="${y + rowH / 2 + 4}" text-anchor="end">${esc(r.name.replace(/_/g, " "))}</text>`;
    if (r.mean != null) {
      const w = Math.max(x(r.mean) - padL, 0);
      s += `<path d="M${padL},${y + 9}h${Math.max(w - 4, 0)}a4,4 0 0 1 4,4v${rowH - 26}a4,4 0 0 1 -4,4h${-Math.max(w - 4, 0)}z" fill="${c}"/>`;
      s += `<text class="lab" x="${W - 4}" y="${y + rowH / 2 + 4}" text-anchor="end">${fmt(r.mean)}${r.sd != null ? " ± " + fmt(r.sd) : ""}</text>`;
    } else s += `<text x="${padL + 6}" y="${y + rowH / 2 + 4}">no value (e.g. no takeoff)</text>`;
    r.seeds.forEach(v => { if (v != null) s += `<circle cx="${x(v)}" cy="${y + rowH / 2}" r="4" fill="var(--card)" stroke="var(--ink)" stroke-width="1.5"/>`; });
    s += `</g>`;
  });
  s += `<line x1="${padL}" x2="${padL}" y1="${top}" y2="${H - 24}" stroke="var(--ink2)"/></svg>`;
  document.getElementById("charts").insertAdjacentHTML("beforeend", `<h3>${esc(g.scenario)} — ${esc(g.metric)}</h3>${s}`);
});
document.querySelectorAll("[data-tip]").forEach(el => { el.addEventListener("mousemove", ev => showTip(ev, el.dataset.tip)); el.addEventListener("mouseleave", () => tip.style.display = "none"); });

if (!D.videos.length) document.getElementById("vcard").hidden = true;
D.videos.forEach(v => document.getElementById("vids").insertAdjacentHTML("beforeend", `<div><video controls muted loop playsinline src="${v.src}"></video><div class="vt">${esc(v.title)}</div></div>`));

const hasFed = D.groups.some(g => g.rows.some(r => r.fed_on)), hasV = D.groups.some(g => g.rows.some(r => r.verdict));
let t = `<tr><th>Scenario</th><th>Manipulation</th><th>Main measure</th><th class="n">Mean</th><th class="n">SD</th><th>Seeds</th>${hasV ? "<th>Change vs intact (paired)</th>" : ""}<th class="n">Caught</th><th class="n">Escaped</th><th class="n">Feeding (ms)</th>${hasFed ? "<th>Seeds that fed, by patch</th>" : ""}</tr>`;
D.groups.forEach(g => g.rows.forEach(r => t += `<tr><td>${esc(g.scenario)}</td><td>${esc(r.name)}</td><td>${esc(g.metric)}</td><td class="n">${fmt(r.mean)}${r.partial ? "*" : ""}</td><td class="n">${fmt(r.sd)}</td><td>${r.seeds.map(fmt).join(", ")}</td>${hasV ? `<td>${esc(r.verdict || "")}</td>` : ""}<td class="n">${esc(r.caught)}</td><td class="n">${esc(r.escaped)}</td><td class="n">${fmt(r.feeding)}</td>${hasFed ? `<td>${esc(r.fed_on || "")}</td>` : ""}</tr>`));
if (D.groups.some(g => g.rows.some(r => r.partial))) document.getElementById("tbl").insertAdjacentHTML("afterend", `<div class="sub">* mean of only the seeds that showed the response; the “–” seeds did not.</div>`);
if (D.stopped) document.getElementById("ans").insertAdjacentHTML("afterbegin", `<div class="review"><b>This investigation stopped early:</b> ${esc(D.stopped)}</div>`);
document.getElementById("tbl").innerHTML = t;

D.steps.forEach(st => document.getElementById("steps").insertAdjacentHTML("beforeend",
  `<details${st.calls.some(c => c.name === "run_experiment" || c.name === "record_finding") ? " open" : ""}><summary>Step ${st.step}: ${st.calls.length ? esc(st.calls.map(c => c.name).join(", ")) : "thinking"}</summary>` +
  (st.thought ? `<div class="thought">${esc(st.thought)}</div>` : "") + st.calls.map(c => `<div class="call">${esc(c.name)}(${esc(c.args)})</div>`).join("") + `</details>`));
</script></body></html>"""


# ----------------------------------------------------------------------------- main
def run_one(a, question, model):
    t0 = time.time()
    if a.reuse:
        wd = a.reuse.resolve()
        say("2/5 scientist", f"reusing {wd.name}")
    else:
        say("2/5 scientist", f"{question}\n  budget: {a.max_runs} experiments, {a.max_steps} turns (so far 9-18 min)")
        wd = run_scientist(question, a.max_runs, a.max_steps)
    exps = load_experiments(wd)
    if not exps:
        print("  the model ran no closed-loop experiments; the report will show its reasoning only")

    say("3/5 videos", f"{len(exps)} distinct experiments; rendering up to {a.videos}")
    videos = render_videos(wd, pick_videos(exps, a.videos)) if a.videos else []

    say("4/5 report", "building the experiment report")
    rep = build_report(wd, model, exps, videos)
    print(f"  {rep}")

    if not a.no_main_report:
        say("5/5 main report", "rebuilding report.html with all investigations")
        subprocess.run([str(PY), str(ROOT / "analyze.py")], cwd=ROOT, check=False, stdout=subprocess.DEVNULL)
        print(f"  {ROOT / 'report.html'}")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Experiment report: {rep}")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", default=EXAMPLE)
    ap.add_argument("--max-runs", type=int, default=10, help="closed-loop experiments the model may run")
    ap.add_argument("--max-steps", type=int, default=40, help="model turns")
    ap.add_argument("--reuse", type=Path, help="existing results/scientist/<run> folder: skip the model")
    ap.add_argument("--queue", type=Path, help="text file with one question per line: run them one after another")
    ap.add_argument("--videos", type=int, default=4, help="max videos to render (0 = none)")
    ap.add_argument("--no-main-report", action="store_true", help="don't rebuild the overall report.html")
    ap.add_argument("--open", action="store_true", help="open the report when done")
    a = ap.parse_args()

    say("1/5 preflight", "checking venv, data, llama-server and Ghost")
    model = preflight(need_llm=a.reuse is None)
    if model is None:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8088/v1/models", timeout=3) as r:
                model = json.loads(r.read())["data"][0]["id"]
        except Exception:      # noqa: BLE001 -- only for the report's byline
            pass
    print(f"  ok{f' (model: {model})' if model else ''}")

    if a.queue:
        questions = [q.strip() for q in a.queue.read_text().splitlines() if q.strip() and not q.lstrip().startswith("#")]
        done = []
        for i, q in enumerate(questions, 1):
            print(f"\n########## question {i}/{len(questions)} ##########", flush=True)
            try:
                done.append((q, run_one(a, q, model)))
            except (SystemExit, Exception) as e:      # noqa: BLE001 -- one failed question must not stop the night
                print(f"  FAILED: {e}")
                done.append((q, None))
        print("\n########## queue finished ##########")
        for q, rep in done:
            print(f"  {'ok    ' if rep else 'FAILED'}  {q[:90]}\n          {rep or ''}")
        return
    rep = run_one(a, a.question, model)
    if a.open:
        subprocess.run(["open", str(rep)], check=False)


if __name__ == "__main__":
    main()
