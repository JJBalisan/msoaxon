"""More small tests, each for a planted fault that nothing else caught.

The second deep review planted 135 faults in the package and the crate; these
tests catch those that the test files made for them, or the whole suite, let
through. The code above each test is the fault's name in that review. The
faults of the review before are in tests/test_planted_faults.py.
"""

import re
import warnings

import matplotlib as mpl
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    _common,
    _dispatch,
    _parallel,
    _solve,
    coincidence,
    constants as C,
    measure,
    models,
    multi,
    plotting,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# F07: the last compartment is a valid input_node (and the input enters
# there).
def test_the_last_compartment_takes_the_input():
    # a small EPSG (0.05 nS, below threshold) at the axon's far end
    t, x = msoaxon.run(
        msoaxon.Multi(), "EPSG", 5.0, 10.0, 0.05, 8.0, input_node=45
    )
    rise = (x[:, :45] - x[np.searchsorted(t, 5.0) - 1, :45]).max(axis=0)
    assert (
        int(np.argmax(rise)) + 1 == 45
    )  # it is that compartment that rises most
    assert rise[44] > 3.0


# F10: a hillock that comes with the membrane alone still warns at node 3.
def test_a_hillock_that_comes_with_the_membrane_warns():
    mem = multi.membrane(-68.0, morph=multi.with_axon(ais_start=10.0))
    cell = models._Resolved("multi", -68.0, 3, {"mem": mem})
    with pytest.warns(UserWarning, match="proximal AIS"):
        _dispatch._run(cell, "step", 5.0, 5.5, 100.0, 6.0)


# F21: a pool worker's warning filters keep the parent's order.
def test_a_workers_filters_keep_the_parents_order(monkeypatch):
    # worker_init() sets the first and drops the second: both are put back
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", False)
    monkeypatch.setenv("MSOAXON_MODE", "native")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # behind
        warnings.simplefilter("ignore", msoaxon.UnstableRestWarning)  # in front
        filters = _parallel.warning_filters()
        assert len(filters) >= 2
    with warnings.catch_warnings():
        warnings.resetwarnings()
        _parallel.worker_init(False, filters)
        warnings.warn(
            "as in the parent: ignored",
            msoaxon.UnstableRestWarning,
            stacklevel=1,
        )


# F29: cells are equal whatever the order their knobs were given in.
def test_cells_with_the_same_knobs_in_another_order_are_equal():
    a = msoaxon.Two(params={"gC": 30.0, "r1": 8.0})
    b = msoaxon.Two(params={"r1": 8.0, "gC": 30.0})
    assert a == b and hash(a) == hash(b)
    c = msoaxon.Multi(membrane={"ih_slope": 9.0, "ih_density_scale": 0.5})
    d = msoaxon.Multi(membrane={"ih_density_scale": 0.5, "ih_slope": 9.0})
    assert c == d and hash(c) == hash(d)


# F34: ih_tau_fit with a = 0 (a constant time constant) is allowed, as the
# message says.
def test_a_constant_h_time_constant_is_taken():
    mem = multi.membrane(-68.0, ih_tau_fit=(79.0, 0.0, 61.5, 800.0))
    assert mem is not None


# F36: spiking() re-arms when the compartment is back AT the soma's voltage.
def test_spiking_re_arms_at_the_somas_voltage():
    x = np.array([[0.0, 40.0], [0.0, 0.0], [0.0, 40.0]])
    assert spiking.spiking(x, 30.0, "two")[:, 1].tolist() == [1.0, 0.0, 1.0]


# F37: only EPSGpair thresholds are rounded to 1; a single EPSG's to 10.
def test_a_single_epsg_threshold_is_rounded_to_ten(monkeypatch):
    monkeypatch.setattr(
        threshold._parallel,
        "map_tasks",
        lambda fn, tasks, *a, **k: [47.3, 51.2],
    )
    assert threshold.halving_threshold(
        "EPSG", 1, 3, 10.0, 512.0, workers=1
    ) == ([50.0], [50.0])
    assert threshold.halving_threshold(
        "EPSGpair", 1, 3, 10.0, 512.0, workers=1
    ) == ([47.0], [51.0])


# F39: the centre of a tuning curve is the midpoint of its half-maximum
# points.
def test_the_centre_of_a_lopsided_curve_is_not_its_peak():
    got = measure.tuning_summary(
        [0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.6, 0.6, 0.0]
    )
    assert (got.lo, got.hi) == pytest.approx((0.5, 3.0 + 1.0 / 6.0))
    assert got.centre == pytest.approx((0.5 + 3.0 + 1.0 / 6.0) / 2)


# F41: the train's depolarisation is the mean over one train period.
def test_the_depolarisation_of_the_default_train_is_pinned():
    got = measure.train_resistance(msoaxon.Two())
    assert got.depolarisation == pytest.approx(0.008241596, rel=1e-4)


# F44: D2_MIN = 100 mV/ms2 decides between 1.3x and 1.4x rheobase (Two).
RHEOBASE = 3850.8  # Two(), pA


def test_the_takeoff_is_distinct_at_1_4_times_rheobase_not_at_1_3():
    assert not somatic.ap_amplitude(msoaxon.Two(), 1.3 * RHEOBASE).distinct
    assert somatic.ap_amplitude(msoaxon.Two(), 1.4 * RHEOBASE).distinct


# F45: a curvature maximum at the first point of the search window is no
# takeoff.
# The real runs never put the largest curvature exactly on the window's first
# grid point, so the curvature is edited on its way out of the spline.
AMP = 1.4 * 3850.8  # Two(): 1.4 x rheobase, where the takeoff is distinct


def test_a_curvature_peak_at_the_windows_first_point_is_not_distinct(
    monkeypatch,
):
    plain = somatic.ap_amplitude(msoaxon.Two(), AMP)
    assert plain.distinct
    ts = plain.t_spike
    grid = np.arange(somatic.START + 0.001, ts + 2.0, 0.001)
    lo = max(somatic.START + somatic.CHARGING, ts - somatic.LOOKBACK)
    first = int(np.flatnonzero(grid >= lo)[0])
    real = somatic._spline

    def edited(t, v, at):
        V, d2 = real(t, v, at)
        d2 = np.array(d2)
        d2[first] = d2[: len(grid)].max() + 1000.0
        return V, d2

    monkeypatch.setattr(somatic, "_spline", edited)
    assert not somatic.ap_amplitude(msoaxon.Two(), AMP).distinct


# F59: the step that the figures draw (two.applied_current) is on at start and
# off at stop, as the run's own step is (rust two.rs).
def test_the_drawn_step_is_on_from_start_and_off_at_stop():
    s = _common.stimulus(
        "step", 5.0, 10.0, 100.0, 20.0, msoaxon.SynParams(t_end=20.0)
    )
    assert two.applied_current(5.0, -68.0, "step", s) == 100.0
    assert two.applied_current(10.0, -68.0, "step", s) == 0.0


# F65: ais_cap_scale scales the AIS capacitance and ais_leak_scale its leak
# (not the other way).
def test_each_ais_scale_reaches_its_own_array():
    ais = np.array(multi.LUMPED.labels) == "AIS"
    base = multi.membrane(-68.0)
    cap = multi.membrane(-68.0, ais_cap_scale=2.0)
    leak = multi.membrane(-68.0, ais_leak_scale=3.0)
    np.testing.assert_allclose(cap.cap[ais], 2.0 * base.cap[ais], rtol=1e-12)
    np.testing.assert_array_equal(cap.g_lk, base.g_lk)
    np.testing.assert_allclose(leak.g_lk[ais], 3.0 * base.g_lk[ais], rtol=1e-12)
    np.testing.assert_array_equal(leak.cap, base.cap)


# F70: the unstable-rest warning counts compartments from 1.
def test_the_warning_names_a_node_by_its_1_indexed_number():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        multi.membrane(-58.0, rebalance_rest=True, axon_rest=-58.0)
    (text,) = [
        str(w.message)
        for w in seen
        if issubclass(w.category, msoaxon.UnstableRestWarning)
    ]
    number = int(re.search(r"most at compartment (\d+)", text).group(1))
    assert "node compartments" in text
    assert multi.LUMPED.labels[number - 1] == "node", text


# F72: an array given for a setting is kept in Membrane.settings, also when it
# equals the default.
def test_an_array_setting_is_listed_even_when_it_equals_the_default():
    mem = multi.membrane(
        -68.0, ih_tau_fit=np.array(C.IH_TAU_DORSAL_BAUMANN_2013)
    )
    assert "ih_tau_fit" in dict(mem.settings)


# F76: the trials of spike_probability are the same for a seed (the order of
# the draws is part of it).
def test_the_spike_counts_of_four_seeds_are_pinned():
    counts = []
    for seed in (0, 1, 2, 3):
        p = coincidence.spike_probability(
            msoaxon.Two(),
            [0.15, 0.3],
            49.2,
            n_trials=16,
            jitter=0.1,
            amp_cv=0.0,
            seed=seed,
            workers=1,
        )
        counts.append((p * 16).tolist())
    assert counts == [[5.0, 1.0], [1.0, 2.0], [4.0, 0.0], [6.0, 2.0]]


# F78: the pre-pulse has the peak that g_pre gives.
def test_a_larger_pre_pulse_raises_the_threshold_more():
    small = coincidence.prepulse_coincident_thresholds(
        msoaxon.Two(), (-1.0,), g_pre=5.0, rel_tol=1e-3, workers=1
    )
    large = coincidence.prepulse_coincident_thresholds(
        msoaxon.Two(), (-1.0,), g_pre=50.0, rel_tol=1e-3, workers=1
    )
    assert (
        small.thresholds[0] - small.baseline
        < 5.0
        < 20.0
        < large.thresholds[0] - large.baseline
    )


# F79: an edge of the window is the midpoint of the search's last bracket.
def test_an_edge_is_the_midpoint_of_the_last_bracket(monkeypatch):
    monkeypatch.setattr(
        coincidence._bisect, "crossing", lambda *a, **k: (0.5, 0.3)
    )
    got = coincidence.coincidence_window_edges(
        msoaxon.Two(), 0.03, events=synaptic.PairSource(), reference=(0.0, 48.0)
    )
    assert (got.lo, got.hi) == pytest.approx((-0.4, 0.4))


# F86: inh= alone (no dt_inh) with a second site is a valid call: it reaches
# the runs.
class Reached(Exception):  # noqa: N818  (it is no error)
    pass


def test_inh_alone_with_a_second_site_is_taken(monkeypatch):
    def run(*a, **k):
        raise Reached

    monkeypatch.setattr(coincidence._dispatch, "_run", run)
    morph = multi.with_dendrites()
    with pytest.raises(Reached):
        coincidence.coincidence_window(
            msoaxon.Multi(morph=morph),
            0.03,
            inh=synaptic.Inhibition(-0.2, 40.0),
            input_node=int(morph.lateral[2]),
            input_node2=int(morph.medial[2]),
        )


# F89: a curve's ceiling markers have the curve's colour.
def test_ceiling_markers_have_their_curves_colour():
    fig, ax = plt.subplots()
    hit = plotting.plot_thresholds(
        ax, [1.0, 2.0, 3.0], [10.0, 500.0, 20.0], ceiling=500.0
    )
    assert hit.tolist() == [False, True, False]
    curve, markers = ax.lines
    assert markers.get_color() == curve.get_color()
    plt.close(fig)


# F93: a minimum at the last point of a sweep is not marked.
def test_a_minimum_at_either_end_is_not_marked():
    fig, ax = plt.subplots()
    assert (
        plotting.mark_minimum(ax, [1.0, 2.0, 3.0], [30.0, 20.0, 10.0], "um")
        is None
    )
    assert (
        plotting.mark_minimum(ax, [1.0, 2.0, 3.0], [10.0, 20.0, 30.0], "um")
        is None
    )
    assert not ax.lines
    assert (
        plotting.mark_minimum(ax, [1.0, 2.0, 3.0], [30.0, 10.0, 20.0], "um")
        == 1
    )
    plt.close(fig)


# F95: NodeComparison draws the asked node's column of the 45-compartment run.
def test_node_comparison_draws_the_asked_compartment():
    t = np.linspace(0.0, 10.0, 11)
    # column k holds the value k + 1 (the compartment's number)
    y = np.tile(np.arange(1.0, 46.0), (11, 1))
    x = np.zeros((11, 2))
    graph = {"Type": "NodeComparison", "tEnd": 10.0, "node": 30, "start": 0.0}
    fig = plotting.graphing(graph, t, y, t, x)
    soma, node = fig.axes[:2]
    assert soma.lines[0].get_ydata().tolist() == [1.0] * 11
    assert node.lines[0].get_ydata().tolist() == [30.0] * 11
    plt.close(fig)


# F97: the Input graph's event window follows the run it draws (t2, x).
def test_the_input_graphs_event_window_is_the_two_compartment_runs():
    t = np.linspace(0.0, 20.0, 201)
    y = np.full((201, 45), -68.0)
    y[t >= 3.95] = 0.0  # the 45-compartment run's event, at 4 ms
    x = np.full((201, 2), -68.0)
    x[t >= 11.95] = 0.0  # the two-compartment run's, at 12 ms
    graph = {"Type": "Input", "tEnd": 20.0, "start": 0.0}
    assert plotting.graph_window(graph, t, y, t, x, "event") == pytest.approx(
        (11.0, 16.0)
    )


# R26: a native search's probes read the peak of the whole run, quiet prefix
# included.
# At v0 = -58 mV without a rebalanced rest the axon starts above the soma, so
# the quiet prefix holds the peak of every run that stays below threshold.
# Its far axon fires at the start, so a search refuses it since #430: that
# check is taken out here, as the test is about the node's peaks.
def test_the_rust_search_is_pythons_where_the_quiet_prefix_holds_the_peak(
    monkeypatch,
):
    monkeypatch.setattr(_solve, "start_up_spike", lambda *_: None)
    cell = models._Resolved("multi", -58.0, 3, {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = coincidence._threshold(cell, 0.0)
        monkeypatch.setattr(
            _dispatch, "search", lambda *args, **kw: None
        )  # every probe from Python
        assert coincidence._threshold(cell, 0.0) == got


# R27: pair_trials puts the two onsets in order, as coincidence._trial does.
# The trials of tests/test_driver.py::test_a_trial_chunk_is_each_trials_run
# that come in the other order all leave a quiet prefix; these do not.
TAU = (0.1, 0.18)


@pytest.mark.parametrize("model", ["multi", "two"])
@pytest.mark.parametrize("settled", [False, True])
def test_onsets_in_the_other_order_without_a_quiet_prefix(
    model, settled, monkeypatch
):
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", settled)
    cell = models._Resolved(model, -68.0, 3, {})
    th0 = coincidence._threshold(cell, 0.0, epsg_tau=TAU, rel_tol=1e-3)
    trials = [(1.1 * th0, 0.3, 0.1), (1.1 * th0, 7.0, 0.0)]
    run = (3, -68.0, TAU, ("EPSGpair", 1, None), {}, 10.0)
    search = coincidence._respond(model, 1.0, 0.0, *run[:-1], search=True)
    got = search.pair_trials(TAU, trials, settled)
    want = [
        _dispatch._run(
            cell,
            "EPSGpair",
            min(t1, t2),
            max(t1, t2),
            amp,
            coincidence.T_END,
            syn=synaptic.SynParams(t_end=coincidence.T_END, epsg_tau=TAU),
            stop_on_spike=10.0,
            stop_when_settled=settled,
            _decide=True,
        )[::2]  # (spiked, t_last)
        for amp, t1, t2 in trials
    ]
    assert got == want
