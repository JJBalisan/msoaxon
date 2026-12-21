"""The new API's resonance names (plan row 15b): each returns exactly what
the old function it wraps returns, in native and exact mode."""

import numpy as np
import pytest

from msoaxon import Multi, Two, _fast, multi, resonance as R

SCOTT = {"soma_na_vhalf": -77.0, "rebalance_rest": True}
# (cell, model, v0, node, the old functions' model_kw for it)
CELLS = {
    "multi": (Multi(), "multi", -68.0, 3, {}),
    "two": (Two(), "two", -68.0, 3, {}),
    "two-node5": (Two(node=5), "two", -68.0, 5, {}),
    "multi-60": (Multi(v0=-60.0), "multi", -60.0, 3, {}),  # mem ignores v0
    "multi-scott": (
        Multi(v0=-58.0, membrane=SCOTT),
        "multi",
        -58.0,
        3,
        {"mem": multi.membrane(-58.0, **SCOTT)},
    ),
}
COARSE = (20.0, 200.0, 350.0, 500.0)
FAST = {"dur": 20.0, "rel_tol": 1e-2}  # short trains, coarse thresholds


def fast(model, mode):
    """FAST; for 45 compartments and in exact mode with trains of 5 ms, for
    CI's limit of 30 s a test: a train's search takes about 35 runs since
    #305."""
    long = model == "two" and mode == "native"
    return FAST if long else {**FAST, "dur": 5.0}


EXACT = pytest.param("exact", marks=pytest.mark.exact_equivalence)


@pytest.fixture(params=["native", EXACT])
def mode(request, monkeypatch):
    """As test_api.py's: CI runs the exact half nightly (#228)."""
    if request.param == "native" and _fast.effective("native") != "native":
        pytest.skip("no native extension")
    monkeypatch.setenv("MSOAXON_MODE", request.param)
    return request.param


def same(new, old):
    """new == old field by field (nan == nan)."""
    assert new._fields == tuple(old)
    for k in new._fields:
        a, b = getattr(new, k), old[k]
        assert np.array_equal(a, b, equal_nan=True), k


@pytest.mark.parametrize("name", CELLS)
def test_one_frequency(name, mode):
    cell, model, v0, node, kw = CELLS[name]
    kw = {**kw, "mode": mode}
    z = R.impedance(model, 350.0, v0=v0, model_kw=kw, node=node)
    assert R.soma_impedance(cell, 350.0) == z
    z = R.impedance(model, 200.0, 40.0, 20.0, 5, v0, kw, node=node)
    assert R.soma_impedance(cell, 200.0, amp=40.0, settle=20.0, cycles=5) == z
    if mode == "exact" and model == "multi":
        return  # a minute per search; native covers the multi searches
    short = fast(model, mode)
    dur = short["dur"]
    old = R.sine_threshold(model, 350.0, node=node, v0=v0, model_kw=kw, **short)
    assert R.sine_threshold_current(cell, 350.0, **short) == old
    old = R.epsg_train_threshold(model, 400.0, dur, node, v0, kw, 1e-2, 30.0)
    new = R.epsg_train_threshold_conductance(cell, 400.0, guess=30.0, **short)
    assert new == old


def test_two_node_reaches_the_model():
    assert R.soma_impedance(Two(node=5), 350.0) != R.soma_impedance(Two(), 350)
    assert R.impedance("two", 350.0) == R.impedance("two", 350.0, node=R.NODE)


def test_helpers():
    for f in (20.0, 350.0, 799.0):
        assert np.array_equal(R.impedance_times(f), R.sample_times(f))
    t = R.impedance_times(350.0, settle=10.0, cycles=3)
    assert np.array_equal(t, R.sample_times(350.0, 10.0, 3))
    assert R.epsg_train_events(300.0) == R.epsg_train(300.0)
    new = R.epsg_train_events(300.0, dur=10.0, input_node=4)
    assert new == R.epsg_train(300.0, 10.0, 4)


def test_best_frequency(mode):
    kw = {"model_kw": {"mode": mode}}
    old = R.scan(R.impedance, "two", COARSE, True, kw, 1, key=abs, n_fine=3)
    new = R.best_frequency(
        R.soma_impedance,
        Two(),
        COARSE,
        maximum=True,
        workers=1,
        key=abs,
        n_fine=3,
    )
    same(new, old)
    assert not new.at_edge


@pytest.mark.parametrize(
    ("name", "kind", "kw"),
    [
        ("two", "subthreshold", {}),
        ("multi-60", "subthreshold", {"amp": 10.0}),
        ("two-node5", "subthreshold", {}),
        ("two", "spike", {}),
        ("two", "epsg", {}),
        ("multi-scott", "epsg", {}),
    ],
)
def test_resonance_scans(name, kind, kw, mode):
    cell, model, v0, node, model_kw = CELLS[name]
    if mode == "exact" and model == "multi" and kind != "subthreshold":
        pytest.skip("a minute in exact mode; native covers it")
    old_fn, new_fn = {
        "subthreshold": (R.subthreshold, R.subthreshold_resonance_scan),
        "spike": (R.spike_resonance, R.spike_resonance_scan),
        "epsg": (R.epsg_resonance, R.epsg_resonance_scan),
    }[kind]
    freqs = COARSE if kind == "subthreshold" else (100.0, 300.0, 500.0)
    if kind != "subthreshold":
        kw = fast(model, mode)
        if mode == "exact":
            # so no second pass: test_best_frequency has one
            freqs = freqs[1:]
    model_kw = {**model_kw, "mode": mode}
    old = old_fn(model, freqs, model_kw, 1, None, 3, v0=v0, node=node, **kw)
    new = new_fn(cell, freqs=freqs, workers=1, n_fine=3, **kw)
    assert type(new) is (
        R.SubthresholdResonance
        if kind == "subthreshold"
        else R.ThresholdResonance
    )
    same(new, old)


@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
def test_a_threshold_scan_with_a_second_pass(monkeypatch):
    """The short trains above have their minimum at an end of the scan."""
    freqs, kw = (300.0, 420.0, 600.0), {"dur": 50.0, "n_fine": 3}
    monkeypatch.setenv("MSOAXON_MODE", "native")
    old = R.epsg_resonance("two", freqs, None, 1, None, **kw)
    new = R.epsg_resonance_scan(Two(), freqs=freqs, workers=1, **kw)
    same(new, old)
    assert not new.at_edge and len(new.freqs) == 6
