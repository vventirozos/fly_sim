"""Fast checks of the parts that can silently give wrong results. No body simulation, ~30 s.
    .venv/bin/python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fly_world as fw            # noqa: E402
import scientist as sci           # noqa: E402
from brain import Brain           # noqa: E402


def _run(seed, silence=None, ms=40):
    b = Brain(seed=seed)
    if silence:
        b.silence(b.idx(fw.group_ids(silence)))
    b.set_rate(b.idx(fw.SENSORY["loom_L"]), 150.0)
    b.set_rate(b.idx(fw.SENSORY["sugar"]), 100.0)
    return b, np.array([b.step_ms(5) for _ in range(ms // 5)])


def test_brain_is_deterministic_and_seed_dependent():
    _, a = _run(3)
    _, b = _run(3)
    _, c = _run(4)
    assert a.sum() > 0 and np.array_equal(a, b) and not np.array_equal(a, c)


def test_chunking_does_not_change_spikes():
    b1 = Brain(seed=1); b1.set_rate(b1.idx(fw.SENSORY["loom_L"]), 150.0)
    b2 = Brain(seed=1); b2.set_rate(b2.idx(fw.SENSORY["loom_L"]), 150.0)
    assert np.array_equal(b1.step_ms(30), sum(b2.step_ms(5) for _ in range(6)))


def test_silenced_neurons_never_spike_and_do_not_disturb_the_random_stream():
    b, lesion = _run(2, "sugar_GRNs")
    _, intact = _run(2)
    ix = b.idx(fw.group_ids("sugar_GRNs"))
    assert intact[:, ix].sum() > 0 and lesion[:, ix].sum() == 0
    loom = b.idx(fw.SENSORY["loom_L"])          # driven directly: identical with and without the lesion
    assert np.array_equal(lesion[:2, loom], intact[:2, loom])


def test_unknown_cell_type_raises():
    with pytest.raises(ValueError, match="unknown cell type"):
        fw.group_ids("DNp1")
    with pytest.raises(ValueError):
        sci.check_types(["LPLC22"])
    with pytest.raises(ValueError):
        sci.tool_run_experiment("loom", silence=["NotACell"])


def test_run_tags_do_not_collide():
    tags = {fw.run_tag("loom"), fw.run_tag("loom", seed=1), fw.run_tag("loom", activate={"DNp01": 100.0}),
            fw.run_tag("loom", silence=("LPLC2",)), fw.run_tag("loom", flight=True), fw.run_tag("loom", hunger=0.3),
            fw.run_tag("loom", vnc=True), fw.run_tag("loom", vision="flyvis"), fw.run_tag("loom", retinotopy=True)}
    assert len(tags) == 9 and fw.run_tag("loom") == "loom"


def test_cache_key_follows_the_simulator_source(monkeypatch):
    k1 = sci.experiment_key("loom", [], {}, [], None, False, "geom", 3, None)[2]
    assert sci.experiment_key("loom", ["LPLC2"], {}, [], None, False, "geom", 3, None)[2] != k1
    assert sci.experiment_key("loom", [], {}, [], None, True, "geom", 3, None)[2] != k1
    monkeypatch.setattr(sci, "_SIM_HASH", "changedcode")
    assert sci.experiment_key("loom", [], {}, [], None, False, "geom", 3, None)[2] != k1


def _res(vals, key="first_takeoff_ms"):
    return sci._summarise([dict(seed=i, n_takeoffs=int(v is not None), caught_ms=None, **{key: v})
                           for i, v in enumerate(vals)])


def test_paired_comparison_verdicts():
    base = _res([480.0, 500.0, 520.0])
    assert sci.compare(_res([600.0, 610.0, 640.0]), base)["first_takeoff_ms"]["verdict"] == "clear"
    assert sci.compare(_res([490.0, 495.0, 530.0]), base)["first_takeoff_ms"]["verdict"] == "within noise"
    assert sci.compare(_res([470.0, 620.0, 640.0]), base)["first_takeoff_ms"]["verdict"] == "within noise"
    lost = sci.compare(_res([None, None, 640.0]), base)
    assert lost["first_takeoff_ms"]["verdict"] == "changed in kind" and lost["escaped"] == {"intact": "3/3", "now": "1/3"}


def test_partial_means_are_flagged():
    s = _res([None, 500.0, None])
    assert s["mean_first_takeoff_ms"] == 500.0 and "1/3" in s["n_first_takeoff_ms"]


def test_number_check_finds_invented_numbers():
    ev = [{"result": {"mean_feeding_ms": 755.0, "per_seed": [{"feeding_ms": 1130}, {"feeding_ms": 0}]}},
          {"result": {"mean_feeding_ms": 1603.3}}]
    ok = "Feeding rose from 755 ms to 1603 ms (about 848 ms more, 2.1 times); CB0219 and DNp09 were tested in 3 seeds."
    assert sci.check_numbers(ok, ev) == []
    bad = sci.check_numbers("Feeding fell to 412 ms.", ev)
    assert bad and bad[0]["numbers"] == ["412"]


def test_looming_map_reproduces_the_front_back_gradient():
    """Each LC4 gets a front-to-back place from its columnar inputs; with it, LC4 -> DNp11 synapses must
    fall towards the front and LC4 -> DNp02 rise (Dombrovski et al. 2023)."""
    retino = pytest.importorskip("retino")
    if not (retino.TABLE.exists() or retino.CACHE.exists()):
        pytest.skip("optic-lobe column table not downloaded")
    import pandas as pd
    from brain import load_connectome
    lm = retino.loom_map()
    assert len(lm) == 314 and lm.u.between(0, 1).all() and (lm.column_synapses > 20).all()
    ids, wt = load_connectome()
    pos = pd.Series(np.arange(len(ids)), index=ids)
    for side in ("left", "right"):
        g = lm[(lm.cell_type == "LC4") & (lm.side == side)]
        src = pos.reindex(g.index).to_numpy()
        w = {dn: np.asarray(wt[src][:, pos.reindex(fw.ANN.index[(fw._ct == dn) & (fw.ANN.side == side)]).dropna()
                                      .astype(int).to_numpy()].sum(1)).ravel() for dn in ("DNp02", "DNp11")}
        assert np.corrcoef(g.u, w["DNp11"])[0, 1] < -0.6 and np.corrcoef(g.u, w["DNp02"])[0, 1] > 0.3
