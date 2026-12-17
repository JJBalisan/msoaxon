"""The new API's coincidence names (plan row 15b): thresholds and windows.

Each new entry point must return exactly what the old function it wraps
returns, in native and exact mode, the mode coming from MSOAXON_MODE.
"""

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _fast, coincidence as co, multi, synaptic

# (cell, model, v0, the old functions' model_kw for it)
CELLS = {
    "multi": (Multi(), "multi", -68.0, {}),
    "two": (Two(), "two", -68.0, {}),
    "two-gC": (Two(v0=-65.0, params={"gC": 56.4}), "two", -65.0, {"gC": 56.4}),
}
FAST = {"rel_tol": 1e-2}


EXACT = pytest.param("exact", marks=pytest.mark.exact_equivalence)


@pytest.fixture(params=["native", EXACT])
def mode(request, monkeypatch):
    """As test_api.py's: CI runs the exact half nightly (#228)."""
    if request.param == "native" and _fast.effective("native") != "native":
        pytest.skip("no native extension")
    monkeypatch.setenv("MSOAXON_MODE", request.param)
    return request.param


def old_args(name, mode):
    cell, model, v0, kw = CELLS[name]
    return cell, model, {"v0": v0, "model_kw": {**kw, "mode": mode}}


@pytest.mark.parametrize("name", CELLS)
def test_thresholds(name, mode):
    cell, model, old = old_args(name, mode)
    th = co.threshold(model, 0.1, **old, **FAST)
    assert co.coincident_threshold(cell, 0.1, **FAST) == th
    delays = [0.0, 0.4]
    curve = co.threshold_curve(model, delays, **old, workers=1, **FAST)
    new = co.coincident_threshold_curve(cell, delays, workers=1, **FAST)
    assert np.array_equal(new, curve)
    width = co.half_width(delays, curve, 0.1)
    assert co.threshold_curve_width(delays, curve, 0.1) == width


@pytest.mark.parametrize("name", CELLS)
def test_window(name, mode):
    cell, model, old = old_args(name, mode)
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


@pytest.mark.parametrize("name", ["two-gC"])
def test_window_with_inhibition(name, mode):
    cell, model, old = old_args(name, mode)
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


@pytest.mark.skipif(
    _fast.effective("native") != "native", reason="exact multi is slow"
)
def test_bilateral_spike_height(monkeypatch, fresh_quiet_cache):
    # #219: the second EPSG's site, which only "EPSGbilateral" reads
    monkeypatch.setenv("MSOAXON_MODE", "native")
    morph = multi.with_dendrites()
    k, k2 = int(morph.lateral[2]), int(morph.medial[2])
    sites = {"stim": "EPSGbilateral", "input_node": k, "input_node2": k2}
    cell = Multi(morph=morph)
    co._HEIGHTS.clear()
    height = co.axon_spike_height(cell, **sites)
    half = co.spike_criterion(co.Relative(0.5), cell, **sites)
    co._HEIGHTS.clear()  # the old name measures it again
    old = co.spike_height("multi", model_kw={"morph": morph}, **sites)
    assert height == old and half == old / 2
    assert co.axon_spike_height(cell, **{**sites, "input_node2": k}) != old


@pytest.mark.skipif(
    _fast.effective("native") != "native", reason="exact multi is slow"
)
def test_the_second_site_reaches_the_searches_and_trials(monkeypatch):
    # #240: as above for the other names that forward input_node2
    monkeypatch.setenv("MSOAXON_MODE", "native")
    morph = multi.with_dendrites()
    k, k2 = int(morph.lateral[2]), int(morph.medial[2])
    site = {"stim": "EPSGbilateral", "input_node": k, "input_node2": k2}
    cell, old = Multi(morph=morph), {"model_kw": {"morph": morph}, **site}
    th = co.threshold("multi", 0.1, **old, **FAST)
    assert co.coincident_threshold(cell, 0.1, **site, **FAST) == th
    moved = {**site, "input_node2": k}
    assert co.coincident_threshold(cell, 0.1, **moved, **FAST) != th
    new = co.coincident_threshold_curve(cell, [0.1], workers=1, **site, **FAST)
    assert np.array_equal(new, [th])
    kw = {"delay_tol": 1e-2, "threshold0": th}
    w = co.window("multi", 0.1, **old, **kw)
    assert co.coincidence_window(cell, 0.1, **site, **kw) == w
    kw = {"n_trials": 8, "amp_cv": 0.1, "seed": 2, "workers": 1}
    p = co.probability_trials("multi", [0.1], th, **old, **kw)
    assert np.array_equal(
        co.spike_probability(cell, [0.1], th, **site, **kw), p
    )
    assert np.isfinite(w[0]) and 0 < p[0] < 1

    # the old and new names share their code, so check it on single runs
    def fires(delay, amp):
        _, x = msoaxon.run(
            cell, stim, co.START, co.START + delay, amp, co.T_END, **nodes
        )
        return np.max(x[:, cell.node - 1] - x[:, 0]) >= co.FACTOR

    stim, nodes = site["stim"], {"input_node": k, "input_node2": k2}
    assert fires(0.1, 1.02 * th) and not fires(0.1, 0.98 * th)
    amp, edge = 1.1 * th, w[0] / 2
    delays = [edge - 0.02, edge + 0.02]
    assert [fires(d, amp) for d in delays] == [True, False]
    kw = {"n_trials": 1, "amp_cv": 0.0, "jitter": 0.0, "workers": 1}
    p = co.spike_probability(cell, delays, amp, **site, **kw)
    assert p.tolist() == [1.0, 0.0]


def test_calibrated_gna2(mode):
    kw = {"rel_tol": 1e-2, "samples": 3, "bracket": (20.0, 400.0)}
    old = co.calibrate_gna2(45.0, 5, model_kw={"mode": mode}, **kw)
    new = co.calibrated_gna2(45.0, Two(node=5), **kw)
    assert isinstance(new, co.GNa2Calibration) and new == old
    with pytest.raises(TypeError, match="needs a Two"):
        co.calibrated_gna2(45.0, Multi())
    with pytest.raises(ValueError, match="cannot set gNa2"):
        co.calibrated_gna2(45.0, Two(params={"gNa2": 50.0}))


# trials and sweeps (15b, second part)


@pytest.mark.parametrize("name", CELLS)
def test_spike_probability(name, mode):
    cell, model, old = old_args(name, mode)
    delays = [0.0, 0.2, 0.3, 0.4]
    kw = {"n_trials": 8, "amp_cv": 0.1, "seed": 2, "workers": 1}
    p = co.probability_trials(model, delays, 75.0, **old, **kw)
    assert np.array_equal(co.spike_probability(cell, delays, 75.0, **kw), p)
    assert 0 < p[2] < 1 or 0 < p[1] < 1  # partly spiking: noise matters
    if name == "two-gC":
        kw = {**kw, "dt_inh": -0.2, "inh_jitter": 0.5}
        p = co.probability_trials(model, delays, 75.0, **old, **kw)
        assert np.array_equal(co.spike_probability(cell, delays, 75.0, **kw), p)


@pytest.mark.parametrize("name", CELLS)
def test_prepulse_thresholds(name, mode):
    cell, model, old = old_args(name, mode)
    kw = {"pre_dts": (-0.75,), "rel_tol": 1e-2, "workers": 1}
    th0, ths = co.prepulse_thresholds(model, **old, **kw)
    new = co.prepulse_coincident_thresholds(cell, **kw)
    assert isinstance(new, co.PrepulseThresholds) and new.th0 == th0
    assert np.array_equal(new.thresholds, ths) and ths[0] != th0


@pytest.mark.parametrize("name", ["two-gC"])
def test_event_trials(name, mode):
    cell, model, old = old_args(name, mode)
    trials = [synaptic.PairSource()(0.0, g) for g in (60.0, 66.0, 70.0, 74.0)]
    hits = co.trial_spikes(model, trials, **old, workers=1)
    assert np.array_equal(co.spiking_trials(cell, trials, workers=1), hits)
    assert hits.any() and not hits.all()
    kw = {"n_trials": 3, "repeats": 2, "seed": 1, "workers": 1, "g": 45.0}
    delays = [-0.2, 0.0, 0.2]
    p = co.bilateral_probability(model, delays, **old, **kw)
    assert np.array_equal(co.bilateral_spike_probability(cell, delays, **kw), p)
    assert p.shape == (2, 3) and p.any()
    p, sums = co.fibre_window_trials(model, delays, **old, **kw)
    new = co.fibre_window(cell, delays, **kw)
    assert isinstance(new, co.FibreWindow) and np.array_equal(new[0], p)
    assert repr(new.summaries) == repr(sums)  # repr keeps every bit, nan too
    kw = {"n_trials": 3, "seed": 1, "workers": 1}
    p, summary = co.itd_sweep(model, delays, **old, **kw)
    new = co.itd_tuning(cell, delays, **kw)
    assert isinstance(new, co.ItdTuning) and np.array_equal(new[0], p)
    assert repr(new.summary) == repr(summary)
