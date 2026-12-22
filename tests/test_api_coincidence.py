"""The new API's coincidence names (plan row 15b): thresholds and windows.

Each must return exactly what its body returns on the old functions'
arguments, as a models._Resolved: the old names, gone in 2.0.0 (#323), were
that body, and msoaxon._removed.REMOVED says what replaced them.
"""

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, coincidence as co, models, multi, synaptic

# (cell, model, v0, the old functions' model_kw for it)
CELLS = {
    "multi": (Multi(), "multi", -68.0, {}),
    "two": (Two(), "two", -68.0, {}),
    "two-gC": (Two(v0=-65.0, params={"gC": 56.4}), "two", -65.0, {"gC": 56.4}),
}
FAST = {"rel_tol": 1e-2}


def old_args(name):
    """The cell, and what the old functions took for it, resolved."""
    cell, model, v0, kw = CELLS[name]
    return cell, models._Resolved(model, v0, 3, kw)


@pytest.mark.parametrize("name", CELLS)
def test_thresholds(name):
    cell, old = old_args(name)
    th = co._threshold(old, 0.1, **FAST)
    assert co.coincident_threshold(cell, 0.1, **FAST) == th
    delays = [0.0, 0.4]
    curve = co._threshold_curve(old, delays, workers=1, **FAST)
    new = co.coincident_threshold_curve(cell, delays, workers=1, **FAST)
    assert np.array_equal(new, curve)
    width = co._half_width(delays, curve, 0.1)
    assert co.threshold_curve_width(delays, curve, 0.1) == width


@pytest.mark.parametrize("name", CELLS)
def test_window(name):
    cell, old = old_args(name)
    w = co._window(old, 0.1, delay_tol=1e-2, **FAST)
    new = co.coincidence_window(cell, 0.1, delay_tol=1e-2, **FAST)
    assert isinstance(new, co.Window) and new == w
    w = co._window(old, 0.1, delay_tol=1e-2, threshold0=50.0)
    assert (
        co.coincidence_window(cell, 0.1, delay_tol=1e-2, threshold0=50.0) == w
    )


@pytest.mark.parametrize("name", ["two-gC"])
def test_event_source_windows(name):
    cell, old = old_args(name)
    src = synaptic.PairSource()
    kw = {"events": src, "delay_tol": 0.05, **FAST}
    best = co._best_delay(old, **kw)
    low = co.lowest_threshold(cell, **kw)
    assert isinstance(low, co.LowestThreshold) and low == best
    kw = {"events": src, "delay_tol": 1e-2, "reference": best, **FAST}
    edges = co._window_edges(old, 0.1, **kw)
    assert co.coincidence_window_edges(cell, 0.1, **kw) == edges


@pytest.mark.parametrize("name", ["two-gC"])
def test_window_with_inhibition(name):
    cell, old = old_args(name)
    kw = {"dt_inh": -0.2, "max_delay": 0.5, "delay_tol": 1e-2, **FAST}
    w = co._window(old, 0.1, **kw)
    new = co.coincidence_window(cell, 0.1, **kw)
    assert new == w


@pytest.mark.parametrize("name", CELLS)
def test_spike_height_and_criterion(name, fresh_quiet_cache):
    cell, old = old_args(name)
    co._HEIGHTS.clear()
    height = co._spike_height(old)
    assert co.axon_spike_height(cell) == height
    half = co._resolve_criterion(co.Relative(0.5), old)
    assert co.spike_criterion(cell, co.Relative(0.5)) == half == height / 2
    assert co.spike_criterion(cell, 7.0) == 7.0
    th = co._threshold(old, 0.0, criterion=co.Relative(0.5), **FAST)
    new = co.coincident_threshold(cell, criterion=co.Relative(0.5), **FAST)
    assert new == th


def test_bilateral_spike_height(monkeypatch, fresh_quiet_cache):
    # #219: the second EPSG's site, which only "EPSGbilateral" reads
    morph = multi.with_dendrites()
    k, k2 = int(morph.lateral[2]), int(morph.medial[2])
    sites = {"input_node": k, "input_node2": k2}  # bilateral (#323 PR 5)
    cell = Multi(morph=morph)
    co._HEIGHTS.clear()
    height = co.axon_spike_height(cell, **sites)
    half = co.spike_criterion(cell, co.Relative(0.5), **sites)
    co._HEIGHTS.clear()  # the body measures it again
    old = co._spike_height(
        models._Resolved("multi", -68.0, 3, {"morph": morph}),
        stim="EPSGbilateral",
        **sites,
    )
    assert height == old and half == old / 2
    assert co.axon_spike_height(cell, **{**sites, "input_node2": k}) != old


def test_the_second_site_reaches_the_searches_and_trials(monkeypatch):
    # #240: as above for the other names that forward input_node2
    morph = multi.with_dendrites()
    k, k2 = int(morph.lateral[2]), int(morph.medial[2])
    # the new names: a second site makes the pair bilateral (#323 PR 5)
    site = {"input_node": k, "input_node2": k2}
    body = {"stim": "EPSGbilateral", **site}  # what the bodies take
    cell = Multi(morph=morph)
    old = models._Resolved("multi", -68.0, 3, {"morph": morph})
    th = co._threshold(old, 0.1, **body, **FAST)
    assert co.coincident_threshold(cell, 0.1, **site, **FAST) == th
    moved = {**site, "input_node2": k}
    assert co.coincident_threshold(cell, 0.1, **moved, **FAST) != th
    new = co.coincident_threshold_curve(cell, [0.1], workers=1, **site, **FAST)
    assert np.array_equal(new, [th])
    kw = {"delay_tol": 1e-2, "threshold0": th}
    w = co._window(old, 0.1, **body, **kw)
    assert co.coincidence_window(cell, 0.1, **site, **kw) == w
    kw = {"n_trials": 8, "amp_cv": 0.1, "seed": 2, "workers": 1}
    p = co._probability_trials(old, [0.1], th, **body, **kw)
    assert np.array_equal(
        co.spike_probability(cell, [0.1], th, **site, **kw), p
    )
    assert np.isfinite(w[0]) and 0 < p[0] < 1

    # the new names and their bodies share their code: check it on single runs
    def fires(delay, amp):
        _, x = msoaxon.run(
            cell, stim, co.START, co.START + delay, amp, co.T_END, **nodes
        )
        return np.max(x[:, cell.node - 1] - x[:, 0]) >= co.FACTOR

    stim, nodes = body["stim"], {"input_node": k, "input_node2": k2}
    assert fires(0.1, 1.02 * th) and not fires(0.1, 0.98 * th)
    amp, edge = 1.1 * th, w[0] / 2
    delays = [edge - 0.02, edge + 0.02]
    assert [fires(d, amp) for d in delays] == [True, False]
    kw = {"n_trials": 1, "amp_cv": 0.0, "jitter": 0.0, "workers": 1}
    p = co.spike_probability(cell, delays, amp, **site, **kw)
    assert p.tolist() == [1.0, 0.0]


def test_calibrated_gna2():
    kw = {"rel_tol": 1e-2, "samples": 3, "bracket": (20.0, 400.0)}
    old = co._calibrate_gna2(45.0, models._Resolved("two", -68.0, 5, {}), **kw)
    new = co.calibrated_gna2(Two(node=5), 45.0, **kw)
    assert isinstance(new, co.GNa2Calibration) and new == old
    with pytest.raises(TypeError, match="needs a Two"):
        co.calibrated_gna2(Multi(), 45.0)
    with pytest.raises(ValueError, match="cannot set gNa2"):
        co.calibrated_gna2(Two(params={"gNa2": 50.0}), 45.0)


# trials and sweeps (15b, second part)


@pytest.mark.parametrize("name", CELLS)
def test_spike_probability(name):
    cell, old = old_args(name)
    delays = [0.0, 0.2, 0.3, 0.4]
    kw = {"n_trials": 8, "amp_cv": 0.1, "seed": 2, "workers": 1}
    p = co._probability_trials(old, delays, 75.0, **kw)
    assert np.array_equal(co.spike_probability(cell, delays, 75.0, **kw), p)
    assert 0 < p[2] < 1 or 0 < p[1] < 1  # partly spiking: noise matters
    if name == "two-gC":
        kw = {**kw, "dt_inh": -0.2, "inh_jitter": 0.5}
        p = co._probability_trials(old, delays, 75.0, **kw)
        assert np.array_equal(co.spike_probability(cell, delays, 75.0, **kw), p)


@pytest.mark.parametrize("name", CELLS)
def test_prepulse_thresholds(name):
    cell, old = old_args(name)
    kw = {"pre_dts": (-0.75,), "rel_tol": 1e-2, "workers": 1}
    th0, ths = co._prepulse_thresholds(old, **kw)
    new = co.prepulse_coincident_thresholds(cell, **kw)
    assert isinstance(new, co.PrepulseThresholds) and new.th0 == th0
    assert np.array_equal(new.thresholds, ths) and ths[0] != th0


@pytest.mark.parametrize("name", ["two-gC"])
def test_event_trials(name):
    cell, old = old_args(name)
    trials = [synaptic.PairSource()(0.0, g) for g in (60.0, 66.0, 70.0, 74.0)]
    hits = co._trial_spikes(old, trials, workers=1)
    assert np.array_equal(co.spiking_trials(cell, trials, workers=1), hits)
    assert hits.any() and not hits.all()
    kw = {"n_trials": 3, "repeats": 2, "seed": 1, "workers": 1, "g": 45.0}
    delays = [-0.2, 0.0, 0.2]
    p = co._bilateral_probability(old, delays, **kw)
    assert np.array_equal(co.bilateral_spike_probability(cell, delays, **kw), p)
    assert p.shape == (2, 3) and p.any()
    p, sums = co._fibre_window_trials(old, delays, **kw)
    new = co.fibre_window(cell, delays, **kw)
    assert isinstance(new, co.FibreWindow) and np.array_equal(new[0], p)
    assert repr(new.summaries) == repr(sums)  # repr keeps every bit, nan too
    kw = {"n_trials": 3, "seed": 1, "workers": 1}
    p, summary = co._itd_sweep(old, delays, **kw)
    new = co.itd_tuning(cell, delays, **kw)
    assert isinstance(new, co.ItdTuning) and np.array_equal(new[0], p)
    assert repr(new.summary) == repr(summary)


@pytest.mark.parametrize("name", CELLS)
def test_max_step_is_the_old_model_kw(name, fresh_quiet_cache):
    # max_step=x gives what the old names gave with model_kw={"max_step":
    # x}, and None what they gave without it; the default runs first, so a
    # cache that kept it under the same key would show (#323)
    cell, old = old_args(name)
    fine = old._replace(kw={**old.kw, "max_step": 0.005})
    co._HEIGHTS.clear()
    height = co.axon_spike_height(cell)
    assert co.axon_spike_height(cell, max_step=None) == height
    assert height == co._spike_height(old)
    new = co.axon_spike_height(cell, max_step=0.005)
    assert new == co._spike_height(fine) and new != height
    th = co.coincident_threshold(cell, 0.1, max_step=0.005, **FAST)
    assert th == co._threshold(fine, 0.1, **FAST)


def test_max_step_in_the_cells_keywords_too_is_refused():
    cell = models._Resolved("two", -68.0, 3, {"max_step": 0.01})
    with pytest.raises(
        TypeError,
        match=r"coincident_threshold\(\) got "
        r"multiple values for keyword argument 'max_step'",
    ):
        co.coincident_threshold(cell, 0.1, max_step=0.02)
    with pytest.raises(TypeError, match=r"^spiking_trials\(\) got"):
        co.spiking_trials(cell, [], max_step=0.01)
    th = co.coincident_threshold(cell, 0.1, **FAST)  # None: the cell's own
    assert th == co._threshold(cell, 0.1, **FAST)
