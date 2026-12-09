"""The new API's coincidence names (plan row 15b): thresholds and windows.

Each new entry point must return exactly what the old function it wraps
returns, in native and exact mode, the mode coming from MSOAXON_MODE.
"""

import numpy as np
import pytest

from msoaxon import Multi, Two, _fast, coincidence as co, synaptic

# (cell, model, v0, the old functions' model_kw for it)
CELLS = {
    "multi": (Multi(), "multi", -68.0, {}),
    "two": (Two(), "two", -68.0, {}),
    "two-gC": (Two(v0=-65.0, params={"gC": 56.4}), "two", -65.0, {"gC": 56.4}),
}
FAST = {"rel_tol": 1e-2}


@pytest.fixture(params=["native", "exact"])
def mode(request, monkeypatch):
    """Sets MSOAXON_MODE; the old functions get the same mode= explicitly."""
    if request.param == "native" and _fast.effective("native") != "native":
        pytest.skip("no native extension")
    monkeypatch.setenv("MSOAXON_MODE", request.param)
    return request.param


def old_args(name, mode):
    cell, model, v0, kw = CELLS[name]
    return cell, model, {"v0": v0, "model_kw": {**kw, "mode": mode}}


@pytest.mark.parametrize("name", CELLS)
def test_thresholds_and_window(name, mode):
    cell, model, old = old_args(name, mode)
    th = co.threshold(model, 0.1, **old, **FAST)
    assert co.coincident_threshold(cell, 0.1, **FAST) == th
    delays = [0.0, 0.4]
    curve = co.threshold_curve(model, delays, **old, workers=1, **FAST)
    new = co.coincident_threshold_curve(cell, delays, workers=1, **FAST)
    assert np.array_equal(new, curve)
    width = co.half_width(delays, curve, 0.1)
    assert co.threshold_curve_width(delays, curve, 0.1) == width
    w = co.window(model, 0.1, **old, delay_tol=1e-2, **FAST)
    new = co.coincidence_window(cell, 0.1, delay_tol=1e-2, **FAST)
    assert isinstance(new, co.Window) and new == w
    w = co.window(model, 0.1, **old, delay_tol=1e-2, threshold0=50.0)
    assert (
        co.coincidence_window(cell, 0.1, delay_tol=1e-2, threshold0=50.0) == w
    )


@pytest.mark.parametrize("name", ["two-gC"])
def test_event_source_windows(name, mode):
    cell, model, old = old_args(name, mode)
    src = synaptic.PairSource()
    kw = {"events": src, "delay_tol": 0.05, **FAST}
    best = co.best_delay(model, **old, **kw)
    low = co.lowest_threshold(cell, **kw)
    assert isinstance(low, co.LowestThreshold) and low == best
    kw = {"events": src, "delay_tol": 1e-2, "reference": best, **FAST}
    edges = co.window_edges(model, 0.1, **old, **kw)
    assert co.coincidence_window_edges(cell, 0.1, **kw) == edges
    kw = {"dt_inh": -0.2, "max_delay": 0.5, "delay_tol": 1e-2, **FAST}
    w = co.window(model, 0.1, **old, **kw)
    new = co.coincidence_window(cell, 0.1, **kw)
    assert new == w


@pytest.mark.parametrize("name", CELLS)
def test_spike_height_and_criterion(name, mode, fresh_quiet_cache):
    cell, model, old = old_args(name, mode)
    if model == "multi" and mode == "exact":
        pytest.skip("one exact multi threshold at 1e-3 is slow")
    co._HEIGHTS.clear()
    height = co.spike_height(model, **old)
    assert co.axon_spike_height(cell) == height
    half = co.resolve_criterion(co.Relative(0.5), model, **old)
    assert co.spike_criterion(co.Relative(0.5), cell) == half == height / 2
    assert co.spike_criterion(7.0, cell) == 7.0
    th = co.threshold(model, 0.0, **old, criterion=co.Relative(0.5), **FAST)
    new = co.coincident_threshold(cell, criterion=co.Relative(0.5), **FAST)
    assert new == th


def test_calibrated_gna2(mode):
    kw = {"rel_tol": 1e-2, "samples": 3, "bracket": (20.0, 400.0)}
    old = co.calibrate_gna2(45.0, 5, model_kw={"mode": mode}, **kw)
    new = co.calibrated_gna2(45.0, Two(node=5), **kw)
    assert isinstance(new, co.GNa2Calibration) and new == old
    with pytest.raises(TypeError, match="needs a Two"):
        co.calibrated_gna2(45.0, Multi())
    with pytest.raises(ValueError, match="cannot set gNa2"):
        co.calibrated_gna2(45.0, Two(params={"gNa2": 50.0}))
