# fly-sim — FlyWire whole-brain model in a closed-loop virtual world

The fly-brain LIF model (138,639 neurons, FlyWire v783, Shiu et al. 2024) drives a
NeuroMechFly body (flygym 1.2.1 / MuJoCo). Dangers in the world activate sensory
neurons; the body moves only through descending neurons the brain activates.

```
world ─senses─► sensory neurons ─► BRAIN ─► descending neurons ─readout─► body ─► world   (every 5 ms)
```

## Files
| | |
|---|---|
| `brain.py` | Event-driven numpy engine. Same equations/params as `fly-brain/code/run_pytorch.py`, ~36x faster on CPU. Parity vs the repo engine: rate r=0.997, spike totals within 1%. The delay line is a ring buffer and the state is updated in place, which made the loop another 1.5x faster with identical spikes. Silenced neurons have no synapses and ignore direct drive. |
| `fly_world.py` | Closed loop: arena + dangers, sensory mapping (`SENSORY`), motor readout (`MOTOR`, `READOUT`, `JUMP`, `ESCAPE`), hunger (`HUNGER`), scenarios (`SCENARIOS`). Unknown cell-type names raise. Every run folder name carries what changes the result (lesion, activation, seed, hunger, …), so runs don't overwrite each other. |
| `validate.py` | Step 4: brain vs published optogenetics results (9 tests) → `results/validation.csv`. |
| `lesion_screen.py` | Step 1: silence every cell type active in the loom run, 3 seeds each → `results/lesion_screen.csv` (~5 min). `lesion_screen.py flyvis` repeats it with flyvis eyes → `results/lesion_screen_flyvis.csv` (~45 min). |
| `analyze.py` + `report_template.html` | Builds `report.html` (outcomes, activity per layer, activation cascade, GF inputs). Videos are embedded, so the file is self-contained and can be moved or shared on its own. |
| `vnc.py` | Ventral nerve cord: numpy re-implementation of the Pugliese et al. 2025 MANC rate model (23,628 neurons). Checked against the authors' JAX code on their T1 network (same 63 active neurons, final-rate r=0.92). Data in `ext/vnc/` (cloned repo). |
| `scientist.py` | AI scientist: the local LLM (Ghost's llama-server on Eva) runs experiments through tools. |
| `mb.py` | Mushroom body with dopamine-gated learning (hybrid rate model on FlyWire wiring). |
| `flight.py` | flybody escape flight (own venv `ext/flybody-venv`), started by `fly_world.py --flight`. |
| `retino.py` | Where each LPLC2 / LC4 neuron looks, from FlyWire's optic-lobe column table (`--retinotopy`). |
| `vision.py` | flyvis (Lappalainen et al. 2024) on the fly's rendered compound eyes + LPLC2/LC4-like looming detectors built from T5 motion signals. T4/T5 preferred directions are measured on the network (`cache/flyvis_dirs.json`). |
| `tools/` | The experiments behind the numbers in this README. Run them from the project root; they write their outputs to `scratch/`. They cover: flyvis detector fitting (`vis_record`, `vis_replay`, `vis_suppress`, `vis_seeds`, `geom_base`), nerve-cord checks (`vnc_ref` needs `ext/vnc-venv`, `vnc_scan`, `vnc_dn_effects`, `ttmn_seeds`, `gap`, `vnc_check`, `vnc_speed`) and brain-engine parity (`parity`). |
| `run_all.sh` | All scenarios + lesions, 4 at a time (more renderers than that run the GPU out of memory). |
| `tests/` | Fast checks (`.venv/bin/python -m pytest tests -q`, ~5 s): the brain is deterministic, silenced neurons stay silent, unknown names raise, run folders and cache keys don't collide, the paired comparison and the number check behave. |
| `annotations/neuron_annotations.tsv` | FlyWire cell types (Schlegel et al. 2024). |

## Setup

The repo holds only the code. Third-party code, data, environments and outputs are git-ignored; recreate them like this (macOS, Apple Silicon, Python 3.11, [uv](https://github.com/astral-sh/uv)):

```sh
# brain model and FlyWire v783 connectome (fly-brain/data/2025_*_783.*)
git clone https://github.com/eonsystemspbc/fly-brain.git
# FlyWire cell types (Schlegel et al. 2024): annotations/neuron_annotations.tsv,
# from https://github.com/flyconnectome/flywire_annotations (Supplemental_file1_neuron_annotations.tsv)

uv venv -p 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt

# optional: optic-lobe column table, for --retinotopy
mkdir -p ext/columns && curl -o ext/columns/column_assignment.csv.gz \
  https://storage.googleapis.com/flywire-data/codex/data/fafb/783/column_assignment.csv.gz

# optional: nerve cord (MANC rate model)
git clone https://github.com/smpuglie/Pugliese_cpg_2025.git ext/vnc

# optional: escape flight (flybody); policies and flight data from Janelia figshare
# (see the flybody README) go in ext/flybody-data/{policies,flight}
git clone https://github.com/TuragaLab/flybody.git ext/flybody
uv venv -p 3.11 ext/flybody-venv
uv pip install --python ext/flybody-venv/bin/python -r requirements-flybody.txt
uv pip install --python ext/flybody-venv/bin/python -e ext/flybody --no-deps
```

`cache/` (connectome matrices, flyvis calibration) is rebuilt on first run. `results/`, `scratch/` and `report.html` are outputs.
The AI scientist also needs a local llama-server (port 8088) and the Ghost slot service (port 8000); see below.

## Run
```bash
cd ~/temp/fly-sim
.venv/bin/python fly_world.py loom                        # one scenario (video + spikes in results/loom/)
.venv/bin/python fly_world.py loom --silence DNp01 LC4    # lesion any cell types
.venv/bin/python fly_world.py loom --vision flyvis        # predator seen through flyvis eyes (results/loom_flyvis/)
.venv/bin/python fly_world.py loom --vnc                  # brain DNs drive the MANC nerve cord (results/loom_vnc/)
.venv/bin/python fly_world.py loom --vnc --vision flyvis  # eyes -> brain -> nerve cord
./run_all.sh && .venv/bin/python analyze.py && open report.html
```
Scenarios: `loom`, `loom_front`, `loom_right`, `loom_behind`, `feed_threat`, `sugar`, `sugar_meal`, `food_choice`, `bitter`, `heat`, `wind`, `odor_A`, `odor_B`, plus two controls for the looming detector: `loom_static` (the predator never launches) and `jump_control` (a takeoff is forced at 300 ms with a static predator, so any later takeoff is a false alarm from landing flow). Add your own in `SCENARIOS`.

## Results so far (2026-12-02)
- **Loom:** LPLC2/LC4 → PVLP011/DNp04/DNp103 → **Giant Fiber (DNp01)** fires 105–190 ms after launch (mean 153 ms, 3 seeds) → escape jump, repeated on every attack.
- **GF silenced:** caught at 654 ms. **LPLC2 silenced:** LC4 alone still triggers the GF, 108 ms later on average (3 seeds; 140 ms in seed 0).
- **Bitter / wind:** activity in the brain (distinct neurons that fired: bitter 119, wind 868) but none reaches the 4 motor channels → fly keeps walking.
  Bitter mainly targets feeding circuits in real flies, so this fits.
- **Heat:** ~10 Hz on 7 heating neurons triggers runaway activity (8,364 neurons fire, Kenyon cells, whole antennal lobe).
  It steers through DNa02, but treat this as a **model artifact**: the LIF model has no balancing inhibition or neuromodulation.

### Validation (validate.py) — 8/9 pass
Sugar→MN9 ✓, bitter→MN9 silent ✓, sugar+bitter suppresses MN9 (49→0.2 Hz) ✓, LPLC2/LC4 (together and each alone)→GF ✓,
two negative controls ✓. **Water→MN9 fails** (0 Hz even at 200 Hz input; the original paper reports it fires) — a real discrepancy, not tuned away.

### Lesion screen (lesion_screen.py), 40 cell types x 3 seeds
- Only **DNp01 (Giant Fiber)** removal gets the fly caught (3/3). The circuit is otherwise robust.
- Slower escape when silenced (mean of 3 seeds vs intact): LPLC2 +108 ms, PVLP069 +90, DNp70 +78, PVLP122b +58, AVLP396 +48, AVLP500 +48, AVLP429 +47, DNp103 +42, LC4 +23.
- Faster escape when silenced: DNp04 −85, PVLP010 −58, PVLP011 −55, LHAD1g1 −33.
  - PVLP010 and LHAD1g1 are inhibitory GF inputs, so removing them takes the brake off.
  - DNp04 excites PVLP010, so removing it does the same indirectly.
  - PVLP011 inhibits LPLC2 (−9,660 synapses).
- Seed-to-seed spread: the intact fly escapes at 405/490/465 ms (SD 44 ms). Shifts smaller than ~45 ms (DNp103, LC4, LHAD1g1, …) are within noise at 3 seeds.

### Lesion screen with flyvis eyes (`lesion_screen.py flyvis`), 47 types x 3 seeds
→ `results/lesion_screen_flyvis.csv`. Only the brain is lesioned; the eye/detector model is not. Intact: first escape 498 ms (490/495/510), caught in 1/3 runs (a late re-approach).
- **Robust:** DNp01 → no escape, caught 3/3. **LPLC2 → caught 3/3** (with the geometric rule it only delayed the escape by 108 ms). LC4 → caught 2/3.
- **The escape-timing effects disappear.** With the eye model, the first escape is about 498 ms for almost every lesion. The detector output steps from zero to full rate once the expansion crosses threshold, so the brain gets the whole signal at once and the smaller pathways have nothing to delay. The geometric rule ramps up gradually, which is why PVLP069 (+90 ms), DNp70 (+78 ms), DNp04 (−85 ms) etc. had effects there. Those timing effects therefore depend on how the input ramps up.
- Six types (LC4, AVLP396, AVLP498, DNp70, PVLP069, PVLP011) go from caught 1/3 to 2/3. That is a one-run difference, within noise at 3 seeds.

### Escape direction chosen by the brain (`ESCAPE`, with `--flight`)
Four descending neuron types fire only for looming on their own side. In an open-loop probe (same-side LPLC2+LC4 at 120 Hz, 3 seeds) DNp02, DNp04, DNp05 and DNp11 fire at 124, 198, 104 and 112 Hz; for the other side all four stay at 0 Hz. DNp02 and DNp11 are the neurons that steer takeoff direction in the fly (Dombrovski et al. 2023). Their left/right balance over the last ~50 ms now sets the direction of the escape flight: away from the side that fires more, and backward when both sides fire alike.

| Attack (5 seeds) | Angle between the brain's choice and straight away from the predator |
|---|---|
| from the left (`loom`) | 1–20° |
| from the right (`loom_right`) | 3–16° |
| while feeding (`feed_threat`) | 4–22° |
| head-on (`loom_front`) | 6–92° |
| from the rear left (`loom_behind`) | 52–72° |
| from the left, the four types silenced | 92–111° (no signal: flies straight ahead) |

- **Side: decided by the brain.** Side attacks are judged well, and silencing the four types removes the choice.
- **Front versus back: not available in this default mode.** LPLC2 and LC4 are driven as one population per eye, so the brain cannot tell an attack from the rear from one at the side. Head-on is unreliable for a second reason: the balance rests on a handful of spikes. `--retinotopy` (next section) adds front and back.
- **The hop-and-land jump** (runs without `--flight`) still jumps away from the predator's true position, so the earlier control results are unchanged. All 72 cached experiment runs reproduce exactly.

### Front and back from the connectome (`--retinotopy`, `retino.py`)
Opt-in, geometric eyes only. FlyWire's optic-lobe column table gives every LPLC2 and LC4 neuron (314, both eyes) a front-to-back place in the visual field: the synapse-weighted mean position of the columnar cells that connect to it (T4/T5 for LPLC2; T2 and Tm2/3/4 for LC4). Each neuron is then driven by how close the predator is to where it looks (30° wide, azimuth only), instead of one rate per eye.
- **The map is real.** With it, LC4 → DNp11 synapses fall towards the front (r = −0.77 in both eyes) and LC4 → DNp02 synapses rise (r = +0.37 and +0.60). These are the opposing gradients of Dombrovski et al. 2023; their finding that DNp11 gets the backward-looking LC4 fixes which end is the front. The neuron positions in the FlyWire annotations do not work for this (r = 0.3–0.5).
- **The brain reads front and back, given time.** Open loop, 300 ms of looming on the left eye, 3 seeds (`tools/fb_probe.py`):

  | Threat azimuth | 0° (front) | 30° | 60° | 90° (side) | 120° | 150° (rear) |
  |---|---|---|---|---|---|---|
  | DNp02 (Hz) | 28 | 47 | 50 | 42 | 24 | 0 |
  | DNp11 (Hz) | 0 | 4 | 35 | 53 | 52 | 37 |
  | balance (DNp11 − DNp02) / sum | −1.00 | −0.85 | −0.18 | +0.12 | +0.36 | +1.00 |

- **In closed loop the Giant Fiber is too fast for it.** The takeoff fires on the first Giant Fiber spike, when DNp02 and DNp11 have fired 0–2 spikes. The escape direction uses their balance anyway, shrunk towards "at the side" when the evidence is thin. Direction error, 5 seeds, against the default mode:

  | Attack | One rate per eye (default) | `--retinotopy` |
  |---|---|---|
  | from the left | 1–20° | 1–12° |
  | from the right | 3–16° | 3–21°, and no direction signal in 2 of 5 |
  | while feeding | 4–22° | 3–27° |
  | head-on | 6–92° (2 caught in flight) | 17–62° (3 caught in flight) |
  | from the rear left | 52–72° | no takeoff: caught 5 of 5 |

  So it helps a little for side and head-on attacks, and it exposes a weak spot: a predator coming from the rear, while the fly walks away from it, drives only the few backward-looking neurons, at a low rate, and the Giant Fiber never fires. Real flies do escape such attacks. This fits what is known about the fly, where Giant Fiber takeoffs are the fast, poorly aimed ones and the aimed takeoffs take longer and do not need the Giant Fiber (von Reyn et al. 2014); the model has only the fast kind.
- **Cost:** takeoffs are 75–140 ms later for the attack from the left (480–605 against 405–505 ms), because fewer neurons are driven. Speed of the simulation is unchanged.
- **Assumptions:** one eye covers −10° to 160° of azimuth, linear in column position; elevation is ignored; the two readout numbers (`RETINO`) were set on these 25 runs.

### Hunger and meals (`--hunger`, `--meal-ms`, scenario `sugar_meal`)
Hunger (0 = sated, 1 = starved, default 1) scales the sweet neurons' rate and raises the bitter neurons' rate in fed flies (Inagaki et al. 2012, 2014). With `meal_ms`, feeding lowers hunger. Both are assumptions; what follows from them comes out of the brain model:
- **A meal ends by itself.** In `sugar_meal` (3 seeds) the fly feeds for 405–455 ms, hunger falls to 0.35–0.42, MN9 drops below the stop threshold and the fly walks off the patch.
- **Graded by hunger.** On `sugar`, a fly at hunger 0.6 starts feeding later (325 ms in both seeds, against 260 and 300 ms when starved) and feeds for less time; at 0.3 and below MN9 stays silent and it walks across the sugar.

### Does the brain steer towards an odor? No
Probe: odor receptor neurons of three food glomeruli (DM1, VA2, DM4), or the MBONs, driven at different rates on the left and right. The left steering neuron DNa02 fires (45–52 Hz for receptor input) and the right one stays near 0 Hz, whichever side gets more input, including equal input on both sides (40/40 Hz: 52 vs 0.8 Hz). So odor makes this model turn left, not towards the odor. Food seeking would need a hand-written rule, so it was not added.

### Feeding (MN9 → proboscis)
- `sugar`: MN9 fires 35 ms after the fly steps on sugar (205 ms), and it stops and feeds from 260 ms (55 ms after contact).
- `food_choice`: crosses the sugar+bitter patch with MN9 silent, walks on, feeds at the clean sugar patch.
- The proboscis joints (Rostrum/Haustellum) are added to the body model at runtime. Stopping to feed when MN9 > 15 Hz is a readout assumption.

### flyvis eyes (`--vision flyvis`)
Pipeline: flygym renders 721 ommatidia per eye at 200 Hz → flyvis (65 cell types × 721 columns per eye, pretrained `flow/0000/000`) → looming detectors → Poisson input to FlyWire LPLC2 + LC4 on that side. flyvis does not contain LPLC2/LC4, so the detectors are modelled: for each receptive field (~30° wide), motion-opponent T5 signals (T5a−T5b, etc.) are summed where each subtype's direction points outward, and the 4 directions are combined by geometric mean (so they must all be present, as in expansion; Klapoetke 2017). The model's frames were replayed through 54 detector variants (`tools/vis_replay.py`). Only the OFF pathway (T5) separates the approaching dark predator from the fly's own walking, by about 5×; T4 (ON) does not, which matches the biology. Threshold = just above the walking maximum.
**Self-motion.** Without any suppression, walking stays below threshold, but landing after a jump produces enough flow to retrigger escapes: 10 false takeoffs over the `loom_static` and `jump_control` runs (3 seeds each). Three fixes were tested in closed loop (`tools/vis_seeds.py`):
- **Subtractive wide-field inhibition** (detector − k × motion energy of both eyes; LPLC2 is inhibited by lobula interneurons in the fly): this is the one adopted.
- **Divisive inhibition:** gives no better separation (margin stays about 2.7×).
- **Efference-copy muting after the fly's own takeoff:** worse, because it also hides the pursuing predator.

| Inhibition k / threshold | False takeoffs in controls | Caught (loom + loom_front, 6 runs) | First escape |
|---|---|---|---|
| 0 / 0.15 | 10 | 0/6 | 455–495 ms |
| 3 / 0.12 | 1 | 3/6 | 470–525 ms |
| **4 / 0.14 (default)** | **0** | **2/6** | 485–530 ms |
| 6 / 0.08 | 0 | 2/6 | 475–530 ms |
| geometric rule (oracle) | 0 | 0/6 | 395–490 ms |

The default has no false alarms. The cost is that after the first escape the eyes sometimes pick up the re-approaching predator too late; the geometric rule reads the true angle, so it doesn't have this problem. With LPLC2+LC4 silenced, the fly is caught in 3/3 runs.
Limits: the detectors are modelled (flyvis has no LPLC2/LC4), the parameters were fitted on this arena, and the dark-sphere-against-bright-sky predator is an easy stimulus.

### Nerve cord (`--vnc`)
Brain DN firing rates (20 ms smoothing) are clamped onto the same DN type and side in MANC: 385 type×side pairs matched by name. DNg100 (BDN2, the walking command) is held at 100 Hz as tonic exploration drive. The cord is warmed up for 900 ms, because it takes ~700 ms to settle. All leg motor-neuron pools (leg × MANC motor module) are logged to `vnc_mn.csv` and shown as a heatmap in the report. What we found, and why the body is still moved by the CPG controller:
- **No rhythm (not attempted further).** At the paper's parameters, DNg100 produces mostly tonic, left/right-asymmetric MN activity. Rhythm appears only in a few MNs at high drive (~12 Hz), which matches the paper's report that only some replicates oscillate. The authors' own code gives the same picture. In the paper, rhythm comes from the front-leg (T1) subnetwork, with input scaled per replicate. Getting coordinated 6-leg walking out of the full VNC would be a research project, not a parameter fix.
- **Steering DNs barely move the legs.** DNa02 (one side), MDN, DNp09 and DNb08 change summed left/right MN activity by only ±5%, with inconsistent sign across seeds. A drive based on these sums is available (`VNC_CFG["drive_body"]=True`) but is off by default.
- **GF → TTMn (jump muscle).** On its own the chemical pathway fails: GF gives TTMn only ~20 Hz, and with the walking command on, VNC inhibition silences TTMn in 4/6 seeds even with GF at 100 Hz. In the real fly this pathway is mainly an electrical synapse (shakB gap junction), which MANC, a chemical-synapse connectome, lacks. It is added as a same-side current `I_TTMn = 150 × GF rate`, about 25× the chemical weight. That strength was chosen so that one brain GF spike drives TTMn to 44–105 Hz in 6/6 seeds, while walking alone keeps TTMn below 15 Hz. **In `--vnc` mode, takeoff happens when TTMn exceeds 30 Hz.** The results match the brain-only model: first escapes at 405/490/465 ms; no takeoffs in `loom_static`; with the GF silenced, no takeoff and caught in 3/3. Set `VNC_CFG["takeoff_from"]="gf"` to go back to triggering on brain GF spikes.
- Cost: the nerve cord adds ~7 s of compute per simulated second (float32, 0.5 ms Euler; 1 ms steps are 2x faster but change individual MN rates by up to ~90 Hz, so not used). The 900 ms warm-up runs once per seed/lesion and is cached in `cache/vnc_warm/` (delete that folder after changing `VNC_CFG` or `vnc.py`, though the walk rate and warm-up length are already part of the key). Total for 1 s of `loom --vnc`: ~23 s, against ~15 s without it.

## AI scientist (`scientist.py`): a local LLM investigates the fly brain
`.venv/bin/python scientist.py "question" [--max-runs 12]` → `results/scientist/<timestamp>/` (notebook.md, summary.md, transcript.jsonl, experiments.jsonl).
- **The model** is the one Ghost uses on Eva: llama-server on :8088, currently Inkling-2-Mini. It is called directly with OpenAI-style tool calls, and every call is bracketed by Ghost's own outside-call protocol (`POST :8000/api/slot/outside-call` start/end, key from `~/Data/AI/.ghost_api_key`, localhost only). While Ghost is serving its owner it answers 409, and the scientist waits, so it never takes the slot from a real conversation.
- **Tools, with no shell access:**
  - `list_cell_types`: search names and classes; `sugar_GRNs`-style sensory groups are included.
  - `connectome`: strongest typed partners of a cell type.
  - `probe`: open-loop brain, about 5 s.
  - `run_experiment`: closed loop with the body, N seeds. Options: silence, activate, `train` (odor learning), `hunger`, `nerve_cord`, `eyes` (flyvis). With a predator the fly flies away after takeoff, as in the videos.
    - **What it returns:** per-seed results (takeoff, latency, caught, where the fly stood and fed per patch, escape direction error, turning, path) and `change_vs_intact`, a paired comparison seed by seed. A change is "clear" only when every seed moves the same way by more than twice the intact spread; otherwise it is "within noise". A mean over only the seeds that responded is labelled as such.
    - **Cache:** the key includes a hash of the simulator's source files, so results from an older version of the model are never reused.
    - **Budget:** only new, valid experiments count. A misspelled cell type or an exact repeat costs nothing.
  - `record_finding` and `finish`.
- **Run 1** (question: does feeding delay escape, and through which neurons?): 19 turns, 9 experiments, 9 min. The method looked reasonable, but both conclusions were wrong:
  - "Feeding delays escape by 77 ms": silencing the sugar receptors removes feeding entirely, yet the delay stays (227 vs 230 ms). The difference comes from the standing fly's approach geometry, not from feeding.
  - "LHAD1g1 mediates the delay": silencing it speeds up escape in the walking `loom` scenario too (153 → 120 ms), so it is a general brake on escape.

  Two harness fixes followed: sensory groups became usable (the model couldn't find "sugar" because sugar receptors are a subclass, not a cell type), and the prompt gained explicit control rules (manipulate inside one scenario; repeat any effect in the control condition).
- **Run 2** (same question, fixed harness): 20 turns, 7 experiments. **Correct answer:**
  - Silencing sugar receptors, MN9 (CB0701) or its input CB0553 in `feed_threat` abolishes feeding but leaves escape unchanged (227 ms).
  - Unprompted, it also ran the converse: forcing feeding during the walking attack (MN9 at 50 Hz) gives 162 vs 153 ms.
  - Conclusion: the gap is a scenario confound, and feeding does not gate escape.

  One weak step: it used a DNp09 lesion to test whether walking matters, but walking here is a constant drive. The reviews are in `results/scientist/*/review.md` and in the report.

### Full pipeline for one experiment (`pipeline.py`)
```bash
.venv/bin/python pipeline.py                      # built-in example question
.venv/bin/python pipeline.py "your question" --max-runs 8 --open
.venv/bin/python pipeline.py --reuse results/scientist/<run>   # skip the model, redo videos + report
```
The pipeline runs these steps:
1. Preflight: checks the venv, llama-server on :8088, Ghost on :8000 and the Ghost key.
2. Investigation: the scientist investigates the question. So far that has taken 9–18 min; experiments already run come from a cache.
3. Videos: re-renders the intact fly in each scenario, plus the manipulation that changed it most (`--videos N`).
4. Experiment report: writes a self-contained `results/scientist/<run>/report.html` with the answer, findings, a chart per scenario (mean and each seed), the videos, the table of experiments and every model step.
5. Main report: rebuilds the main `report.html` (skip this with `--no-main-report`).

To add your own check, put a `review.md` in the run folder and rerun with `--reuse`.

- **Automatic review.** After the answer, the scientist writes `review_auto.md`: every number in the answer is checked against the tool results (or a change, ratio or percentage of two results), and the model reviews its own findings in a second pass with a reviewer prompt. It is a first filter, not a replacement for reading the runs.
- **Queue.** `pipeline.py --queue questions.txt` runs one question per line, one after another (for example overnight); a failed question does not stop the rest.
- **Waiting and crashes.** While Ghost keeps the model the scientist says so at once and every 5 minutes, and gives up after `--max-wait-min` (default 120). Whatever stops an investigation, the notebook, findings and a report are still written.
- **Other servers.** `FLY_LLM_URL`, `FLY_GHOST_URL` and `FLY_GHOST_KEY_FILE` override the defaults. Without a key file the slot protocol is skipped, so any OpenAI-compatible server with tool calling works.

## Learning fly (`mb.py`, scenarios `odor_A` / `odor_B`, `--train A:PPL1`)
- **Why hybrid:** in the spiking model the antennal lobe ignites all-or-none. Driving the projection neurons (PNs) of 3 glomeruli activates ~515 PNs and 64% of Kenyon cells for any odor (overlap 0.98), so odor-specific memory is impossible there. This is a property of the uniform-parameter LIF model.
- **The hybrid:** odor → glomerular PNs → Kenyon cells through FlyWire PN→KC synapses, with APL-like inhibition keeping the top 5% active. That gives 5.2% / 5.4% of Kenyon cells per odor, overlap 0.02, like real flies. Kenyon cells → MBONs use FlyWire KC→MBON synapses times a plastic factor, and the MBON rates are injected into the spiking brain.
- **Learning:** dopamine depresses active KC→MBON synapses in the compartments that DAN type innervates, with compartments taken from FlyWire DAN→MBON synapses (PPL101→MBON11, PPL103→MBON12, PAM→MBON01/02/03 …). After 5 pairings of A with PPL1 punishment, the MBONs responding to A in PPL1 compartments drop 92–99%, while their response to B changes by only −1 to −8%.
- **Behaviour (3 seeds):**

  | Condition | Neurons active per 5 ms in odor A | Neurons active per 5 ms in odor B |
  |---|---|---|
  | Naive | 24 | 24 |
  | Trained on A | **2** | 24 |

  The trained fly's odor-A-evoked turning goes from 28 ms to 0. In odor B it turns for 17 ms after training against 27 ms naive, a difference within the seed spread. **The memory removes the motor response to the punished odor only.** It is not navigational avoidance: the model has no left/right odor localisation, and the naive response is a small turn to the left caused by a model asymmetry.

## Real escape flight (`flight.py`, `--flight`)
flybody (Vaxenburg et al., Nature 2025) runs in its own venv, `ext/flybody-venv`, with MuJoCo 4 and TensorFlow 2.18; the policies and data come from Janelia figshare and are stored in `ext/flybody-data`. Flybody's official install needs dm-reverb, which has no Mac build. That isn't needed here: the policy is a TF SavedModel, and TFP's old type names are registered as aliases.
- **How the hand-over works:** with `--flight`, the brain's Giant Fiber spike starts the takeoff, and the brain's direction neurons choose the side (see "Escape direction chosen by the brain").
  - **Choosing a flight:** flybody (`flight.py`) flies one of 184 recorded evasion flights (92 real + 92 mirrored). The candidates are those whose direction of travel, relative to the fly's heading, points within 35° of the direction the brain chose; one is drawn from the seed and takeoff time, so different runs fly different escapes. flybody's trained wing controller and aerodynamics fly it.
  - **Replay in the scene:** the flown motion is replayed on the NeuroMechFly body in the same arena, camera and 0.1× speed. That covers the path (cm → mm), body rotations relative to the takeoff pose (turned to the takeoff heading), and the wing stroke angles. The legs fold into a flight posture over 25 ms. flygym's physics is not stepped during the replay; the body is placed kinematically.
  - **Predator:** it keeps pursuing with its normal rules and can still catch the fly.
  - **Walking part unchanged:** nothing changes before takeoff, so takeoff times match runs without `--flight`.
- **Result:** in `loom --flight` the Giant Fiber fires at 405 ms. The fly flies 49 mm in 0.51 s and the predator ends 21 mm away. Over the 25 direction runs above the flights are 20–71 mm long; two head-on flights were caught in the air. The flight is deterministic for a given seed and takeoff time. (The videos in the investigations of 2 and 3 December were made with the earlier rule, away from the predator's true position.)
- **Body turns:** in the recorded escapes the body heading differs from the direction of travel by up to ~70° (real flies slip sideways in evasive turns), so the replayed fly visibly turns while it flies.
- **Limits:**
  - The brain decides *when* (the GF spike) and *which side*; front and back only with `--retinotopy`, and weakly.
  - The flight itself is a recorded escape flown by a trained controller, not steered by the brain's DNs.
  - Body pitch and wing angles are mapped onto NeuroMechFly approximately: only the wing stroke is used, not wing pitch or deviation.
- `flight.py ... --video` also writes a close-up of the flybody model itself (`flight.mp4`).

## Caveats
- No neuromodulation; learning only in the hybrid mushroom body; hunger is one number. The nerve cord is optional; it decides the jump (TTMn), but walking is still produced by the CPG (see above). The model is silent at rest, so baseline walking is a constant drive.
- Senses are simplified rate codes (see `senses()`); the looming gain (`dtheta/1000*200`) sets how early the GF triggers.
- Jump = brief uniform acceleration of all body segments (~0.3 m/s, up and away from the threat) with leg adhesion released; flygym 1.x cannot fly, so the fly hops, lands and walks again after 150 ms.
- FlyGym pinned to 1.2.1 (Python 3.11); 2.x needs Python ≥3.12 and has a different API.
