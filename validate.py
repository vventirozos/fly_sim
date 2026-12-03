"""
Step 4 — validate the brain model against published optogenetics results.

Each test activates a sensory/neuron population (Poisson input, like optogenetic
activation) and measures the firing rate of a readout neuron, over several seeds.
The expectation column is what the real fly does in the cited experiment.

    python validate.py          -> results/validation.csv
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from brain import Brain, load_annotations  # noqa: E402

ANN = load_annotations()
ct = ANN.cell_type.astype(str)
sub = ANN.cell_sub_class.astype(str)
G = {
    "sugar GRNs": ANN[sub == "sugar"].index,
    "water GRNs": ANN[sub == "water"].index,
    "bitter GRNs": ANN[sub == "bitter"].index,
    "LPLC2+LC4": ANN[ct.isin(["LPLC2", "LC4"])].index,
    "LPLC2": ANN[ct == "LPLC2"].index,
    "LC4": ANN[ct == "LC4"].index,
}
READ = {
    "MN9 (proboscis motor)": ANN[ct == "CB0701"].index,      # MN9 = CB0701 in FlyWire v783
    "Giant Fiber (DNp01)": ANN[ct == "DNp01"].index,
}
# (name, {group: Hz}, readout, expectation, kind, reference)
#   kind: "on"  -> readout should fire;  "off" -> should stay silent;
#         ("less", ref_test) -> should fire less than in ref_test
TESTS = [
    ("Sugar → MN9", {"sugar GRNs": 100}, "MN9 (proboscis motor)", "on",
     "Sugar GRN activation drives proboscis extension (Shiu et al. 2024)"),
    ("Water → MN9", {"water GRNs": 100}, "MN9 (proboscis motor)", "on",
     "Water GRN activation drives proboscis extension (Shiu et al. 2024)"),
    ("Bitter → MN9", {"bitter GRNs": 100}, "MN9 (proboscis motor)", "off",
     "Bitter alone does not drive proboscis extension"),
    ("Sugar + bitter → MN9", {"sugar GRNs": 100, "bitter GRNs": 100}, "MN9 (proboscis motor)",
     ("less", "Sugar → MN9"), "Bitter suppresses sugar-evoked feeding (Shiu et al. 2024)"),
    ("Looming (LPLC2+LC4) → GF", {"LPLC2+LC4": 100}, "Giant Fiber (DNp01)", "on",
     "Looming detectors drive the Giant Fiber escape (von Reyn 2014; Ache 2019)"),
    ("LC4 alone → GF", {"LC4": 100}, "Giant Fiber (DNp01)", "on",
     "LC4 is a direct excitatory input to the GF (von Reyn 2017)"),
    ("LPLC2 alone → GF", {"LPLC2": 100}, "Giant Fiber (DNp01)", "on",
     "LPLC2 is a direct excitatory input to the GF (Ache 2019)"),
    ("Sugar → GF (control)", {"sugar GRNs": 100}, "Giant Fiber (DNp01)", "off",
     "Negative control: taste should not trigger escape"),
    ("Looming → MN9 (control)", {"LPLC2+LC4": 100}, "MN9 (proboscis motor)", "off",
     "Negative control: looming should not trigger feeding"),
]
SEEDS = [0, 1, 2]
T_MS = 1000.0


def run_one(args):
    name, stim, readout, seed = args
    b = Brain(seed=seed)
    for g, hz in stim.items():
        b.set_rate(b.idx(G[g]), hz)
    c = b.step_ms(T_MS)
    r = b.idx(READ[readout])
    return name, seed, float(c[r].mean() / (T_MS / 1000))


def main():
    jobs = [(t[0], t[1], t[2], s) for t in TESTS for s in SEEDS]
    with Pool(min(len(jobs), 12)) as p:
        res = p.map(run_one, jobs)
    df = pd.DataFrame(res, columns=["test", "seed", "hz"])
    m = df.groupby("test").hz.agg(["mean", "std"])
    rows = []
    for name, stim, readout, kind, ref in TESTS:
        mean, sd = m.loc[name, "mean"], m.loc[name, "std"]
        if kind == "on":
            ok, expect = mean >= 5, "fires"
        elif kind == "off":
            ok, expect = mean < 1, "silent"
        else:
            base = m.loc[kind[1], "mean"]
            ok, expect = mean < 0.8 * base, f"< {kind[1]} ({base:.0f} Hz)"
        rows.append(dict(test=name, stimulus=", ".join(f"{g} @ {hz} Hz" for g, hz in stim.items()),
                         readout=readout, expected=expect, rate_hz=round(mean, 1), sd_hz=round(sd, 1),
                         passed=bool(ok), reference=ref))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "validation.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 40):
        print(out[["test", "expected", "rate_hz", "sd_hz", "passed"]].to_string(index=False))
    print(f"\n{out.passed.sum()}/{len(out)} passed")


if __name__ == "__main__":
    main()
