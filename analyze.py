"""
Analyse closed-loop runs in results/*/ and write report.html:
  - outcome of every run (escapes, caught, steering)
  - activity per brain layer over time (sensory -> visual projection -> central -> descending -> motor)
  - activation cascade: which cell types fired, in what order after the danger appeared
  - for looming: the strongest connectome inputs onto the Giant Fiber, and whether they fired

    python analyze.py            # all runs
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from brain import load_annotations, load_connectome  # noqa: E402

ANN = load_annotations()
LAYERS = ["sensory", "visual_projection", "central", "descending", "motor"]
LAYER_OF = ANN.super_class.replace({"sensory_ascending": "sensory", "ascending": "central",
                                    "optic": "visual_projection", "visual_centrifugal": "central",
                                    "endocrine": "central"})
BIN_MS = 10.0


def onset_ms(tl):
    ins = [c for c in tl.columns if c.startswith("in_")]
    on = tl[(tl[ins] > 0).any(axis=1)]
    return float(on.t_ms.iloc[0] - 5.0) if len(on) else 0.0


def analyse(run_dir, ids, wt):
    tl = pd.read_csv(run_dir / "timeline.csv")
    meta = json.loads((run_dir / "meta.json").read_text())
    sp = pd.read_parquet(run_dir / "spikes.parquet")
    chunk_ms = meta["chunk_ms"]
    t0 = onset_ms(tl)
    sp["t_ms"] = sp.chunk * chunk_ms
    sp = sp.join(ANN[["cell_type", "side"]], on="flywire_id")
    sp["layer"] = sp.flywire_id.map(LAYER_OF).fillna("central")
    sp["cell_type"] = sp.cell_type.fillna("unnamed")

    # --- activity per layer over time (distinct active neurons per bin)
    sp["bin"] = (sp.t_ms // BIN_MS).astype(int)
    nbins = int(np.ceil(tl.t_ms.max() / BIN_MS))
    layer_ts = {}
    for L in LAYERS:
        s = sp[sp.layer == L].groupby("bin").flywire_id.nunique()
        layer_ts[L] = [int(s.get(b, 0)) for b in range(nbins)]

    # --- cascade: first spike latency per cell type after onset
    after = sp[sp.t_ms >= t0]
    g = after.groupby(["cell_type", "layer"])
    casc = pd.DataFrame({
        "first_ms": g.t_ms.min() - t0 + chunk_ms,   # end of first chunk with a spike
        "neurons": g.flywire_id.nunique(),
        "spikes": g["count"].sum(),
    }).reset_index()
    casc = casc[casc.cell_type != "unnamed"].sort_values(["first_ms", "spikes"], ascending=[True, False])
    # keep the biggest contributors, then order by latency
    top = casc.sort_values("spikes", ascending=False).head(25).sort_values(["first_ms", "spikes"],
                                                                         ascending=[True, False])

    # --- inputs onto Giant Fiber (looming runs only)
    gf_inputs = None
    if "predator" in meta["config"]:
        id2i = {f: i for i, f in enumerate(ids)}
        gf = [id2i[f] for f in ANN[ANN.cell_type == "DNp01"].index if f in id2i]
        col = wt[:, gf].sum(axis=1).A.ravel()                 # synapses (signed) onto both GFs
        pre = np.flatnonzero(col)
        df = pd.DataFrame({"fid": ids[pre], "w": col[pre]}).join(ANN[["cell_type"]], on="fid")
        df["cell_type"] = df.cell_type.fillna("unnamed")
        fired = sp.groupby("flywire_id")["count"].sum()
        df["spikes"] = df.fid.map(fired).fillna(0).astype(int)
        gf_inputs = (df.groupby("cell_type")
                     .agg(neurons=("fid", "size"), weight=("w", "sum"), active=("spikes", lambda s: int((s > 0).sum())),
                          spikes=("spikes", "sum"))
                     .reset_index().sort_values("weight", key=abs, ascending=False).head(12))

    outcome = dict(
        takeoffs=meta.get("takeoffs_ms", []),
        caught=meta.get("caught_ms"),
        end=meta.get("end_reason"),
        turn_chunks=int((tl["mode"] == "turn").sum()),
        backward_chunks=int((tl["mode"] == "backward").sum()),
        max_active=int(tl.n_active.max()),
        total_active=int(sp.flywire_id.nunique()),
        path_mm=float(np.hypot(np.diff(tl.x), np.diff(tl.y)).sum()),
        heading_change=float(((tl.heading.iloc[-1] - tl.heading.iloc[0] + 180) % 360) - 180),
        food={},
    )
    fed_rows = tl[tl["mode"] == "feeding"]
    if meta.get("meal_ms") and len(fed_rows) and "hunger" in tl:
        outcome["meal"] = dict(fed_ms=float(len(fed_rows) * chunk_ms), stopped_ms=float(fed_rows.t_ms.max()),
                               hunger_end=float(tl.hunger.iloc[-1]))
    if "odor_conc" in tl:
        inod = tl[tl.odor_conc > 0.3]
        outcome["odor"] = dict(name=meta["config"]["odor"]["name"], trained=meta.get("trained", []),
                               active=float(inod.n_active.mean()) if len(inod) else 0.0,
                               turn_ms=int((inod["mode"] == "turn").sum() * chunk_ms))
    if "on_food" in tl:
        for patch, g in tl[tl.on_food.notna() & (tl.on_food != "")].groupby("on_food"):
            fed = g[g["mode"] == "feeding"]
            outcome["food"][patch] = dict(arrived_ms=float(g.t_ms.min()), max_mn9_hz=float(g.mn9_ema_hz.max()),
                                          fed_from_ms=float(fed.t_ms.min()) if len(fed) else None)
    vision = None
    if "vis_exp_L" in tl:     # flyvis eyes: looming drive into LPLC2/LC4 per eye
        v = tl[["t_ms", "in_loom_L", "in_loom_R", "predator_dist"]].fillna(0)
        vision = dict(t=v.t_ms.tolist(), L=v.in_loom_L.round(1).tolist(), R=v.in_loom_R.round(1).tolist(),
                      dist=v.predator_dist.round(1).tolist())
    vnc = None
    if (run_dir / "vnc_mn.csv").exists():   # nerve cord: mean rate per leg x motor module, 10 ms bins
        vm = pd.read_csv(run_dir / "vnc_mn.csv")
        vm["bin"] = (vm.t_ms - 1e-6) // 10
        g = vm.drop(columns="t_ms").groupby("bin").mean()
        legs = ["LF", "LM", "LH", "RF", "RM", "RH"]
        cols = sorted(g.columns, key=lambda c: (legs.index(c.split("|")[0]), c.split("|")[1]))
        vnc = dict(rows=cols, bin_ms=10, z=g[cols].T.round(1).values.tolist(),
                   active=tl.vnc_n_active.tolist() if "vnc_n_active" in tl else None)
    return dict(name=run_dir.name, meta=meta, onset=t0, vision=vision, vnc=vnc, layer_ts=layer_ts, bin_ms=BIN_MS,
                cascade=top.to_dict("records"), gf_inputs=None if gf_inputs is None else gf_inputs.to_dict("records"),
                outcome=outcome, traj=_traj(tl, run_dir),
                video=embed_video(run_dir / "video.mp4"), flight=(run_dir / "flight.json").exists())


def embed_video(path):
    """Return the video as a data: URI so report.html is a single self-contained file.
    The mp4 is re-muxed with +faststart (index first) without re-encoding."""
    if not path.exists():
        return None
    import base64
    import subprocess
    import tempfile
    import imageio_ffmpeg
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "v.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(path),
                        "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
        return "data:video/mp4;base64," + base64.b64encode(out.read_bytes()).decode()


def _traj(tl, run_dir):
    pts = tl[["t_ms", "x", "y", "mode"]].iloc[::2].round(2).to_dict("records")
    fj = run_dir / "flight.json"
    if fj.exists():          # flybody escape flight continues the path from the takeoff point
        t0 = tl.t_ms.iloc[-1]
        for t, x, y, z in json.loads(fj.read_text())["path"]:
            pts.append(dict(t_ms=round(t0 + t * 1000, 1), x=round(x, 2), y=round(y, 2), mode="flight"))
    return pts


def outcome_text(r):
    o = r["outcome"]
    parts = []
    if o["caught"] is not None:
        parts.append(f"CAUGHT at {o['caught']:.0f} ms")
    if o["takeoffs"]:
        m = r["meta"]
        who = "TTMn (nerve cord)" if m.get("vnc") and (m.get("vnc_cfg") or {}).get("takeoff_from") == "ttmn" else "Giant-Fiber"
        forced = m["config"].get("force_takeoff_ms")
        if forced is not None:
            extra = len([t for t in o["takeoffs"] if abs(t - forced) > 5])
            parts.append(f"forced jump at {forced} ms; {extra} false takeoff(s) after it")
        else:
            parts.append(f"{len(o['takeoffs'])} {who} escape(s), first at {o['takeoffs'][0]:.0f} ms")
    fl = r["meta"].get("flight")
    if fl and "distance_flown_mm" in fl:
        parts.append(f"flew away (flybody): {fl['distance_flown_mm']:.0f} mm in {fl['duration_s'] * 1000:.0f} ms, "
                     f"predator {fl['final_predator_distance_mm']:.0f} mm behind" +
                     ("" if fl["caught_in_flight_s"] is None else " but CAUGHT in flight"))
    ed = r["meta"].get("escape_direction")
    if fl and ed and ed.get("error_deg") is not None:
        parts.append(f"escape direction from {ed['source']}: {ed['error_deg']:.0f}° off straight away from the predator")
    if r["meta"].get("meal_ms") and o.get("meal"):
        parts.append(f"ate for {o['meal']['fed_ms']:.0f} ms, stopped at {o['meal']['stopped_ms']:.0f} ms with hunger "
                     f"{o['meal']['hunger_end']:.2f} and walked on")
    if o["turn_chunks"]:
        parts.append(f"steered for {o['turn_chunks'] * 5} ms (heading change {o['heading_change']:+.0f}°)")
    if o["backward_chunks"]:
        parts.append(f"walked backward for {o['backward_chunks'] * 5} ms")
    for patch, f in sorted(o.get("food", {}).items(), key=lambda kv: kv[1]["arrived_ms"]):
        if f["fed_from_ms"] is not None:
            parts.append(f"on {patch}: stopped and fed (proboscis out) at {f['fed_from_ms']:.0f} ms")
        else:
            parts.append(f"on {patch}: did not feed (MN9 max {f['max_mn9_hz']:.0f} Hz), walked on")
    od = o.get("odor")
    if od:
        parts.append(f"in odor {od['name']}{' (after training ' + ', '.join(od['trained']) + ')' if od['trained'] else ''}: "
                     f"{od['active']:.0f} neurons active per 5 ms, turned for {od['turn_ms']} ms")
    if not parts:
        parts.append("no motor response — kept walking")
    return "; ".join(parts)


def main():
    ids, wt = load_connectome()
    runs = [analyse(d, ids, wt) for d in sorted((ROOT / "results").iterdir())
            if d.is_dir() and (d / "meta.json").exists()]
    for r in runs:
        r["outcome_text"] = outcome_text(r)
        print(f"{r['name']:16s} {r['outcome_text']}")
    data = dict(runs=runs, validation=None, lesions=None)
    if (ROOT / "results" / "validation.csv").exists():
        data["validation"] = pd.read_csv(ROOT / "results" / "validation.csv").to_dict("records")
    for suffix in ("", "_flyvis"):
        if not (ROOT / "results" / f"lesion_screen{suffix}.csv").exists():
            continue
        ls = pd.read_csv(ROOT / "results" / f"lesion_screen{suffix}.csv")
        runs_df = pd.read_csv(ROOT / "results" / f"lesion_runs{suffix}.csv")
        intact = runs_df[runs_df.lesion == "intact"].first_takeoff_ms
        ls = ls.replace([np.inf, -np.inf], np.nan)
        data["lesions" + suffix] = dict(rows=ls.where(ls.notna(), None).to_dict("records"),
                               intact_ms=float(intact.mean()), intact_sd=float(intact.std()),
                               seeds=int(runs_df.seed.nunique()))
    sci = []
    for d in sorted((ROOT / "results" / "scientist").glob("2*")):
        if not (d / "summary.md").exists():
            continue
        txt = (d / "summary.md").read_text()
        n_exp = sum(1 for _ in (d / "experiments.jsonl").open()) if (d / "experiments.jsonl").exists() else 0
        sci.append(dict(id=d.name, summary_md=txt, review_md="\n\n".join((d / f).read_text() for f in ("review.md", "review_auto.md") if (d / f).exists()),
                        experiments=n_exp))
    data["scientist"] = sci
    html = (ROOT / "report_template.html").read_text().replace("__DATA__", json.dumps(data, default=float).replace("</", "<\\/"))
    (ROOT / "report.html").write_text(html)
    print(f"-> {ROOT / 'report.html'}")


if __name__ == "__main__":
    main()
