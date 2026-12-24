"""The code findings of the final review of main before 2.0.0rc1."""

import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, coincidence, synaptic

QUICK = {"rel_tol": 0.011, "delay_tol": 0.011}


def test_samples_is_a_whole_number_of_any_type():
    # search-2: np.int64(3) was refused, "samples must be an int"
    kw = {"rel_tol": 1e-2, "bracket": (20.0, 400.0)}
    want = coincidence.calibrated_gna2(Two(), 48.0, samples=3, **kw)
    for samples in (np.int64(3), 3.0, np.array(3)):
        got = coincidence.calibrated_gna2(Two(), 48.0, samples=samples, **kw)
        assert got == want
    for samples, message in (
        (1, "samples must be >= 2, got 1"),
        (2.5, "samples must be a whole number, got 2.5"),
    ):
        with pytest.raises(ValueError, match=message):
            coincidence.calibrated_gna2(Two(), 48.0, samples=samples, **kw)
    with pytest.raises(TypeError, match="samples"):
        coincidence.calibrated_gna2(Two(), 48.0, samples=True, **kw)


def test_a_reference_may_be_an_array():
    # search-3: `reference or ...` asked a two-element array for its truth
    pair = synaptic.PairSource()
    low = coincidence.lowest_threshold(Two(), events=pair, **QUICK)
    edges = [
        coincidence.coincidence_window_edges(
            Two(), 0.1, events=pair, reference=reference, **QUICK
        )
        for reference in (tuple(low), list(low), np.array(low), low)
    ]
    assert all(e == edges[0] for e in edges)
    assert edges[0].th0 == low.threshold


@pytest.mark.parametrize("fn", [list, np.array, tuple])
def test_the_default_kinetics_are_the_default_in_any_container(fn):
    # numbers-2: a list took the exact peak, the tuple MATLAB's 1 / 0.21317
    # (1.76e-6 apart), and an array raised NumPy's truth-value error
    tau = synaptic.EPSG_TAU
    assert synaptic.epsg_inv_peak(fn(tau)) == 1 / synaptic.EPSG_NORM
    t = np.linspace(0.0, 1.0, 7)
    want = synaptic.epsg_unitary(t)
    assert np.array_equal(synaptic.epsg_unitary(t, fn(tau)), want)
    # other kinetics: the exact peak, whatever holds them
    other = synaptic.epsg_inv_peak((0.2, 0.6))
    assert synaptic.epsg_inv_peak(fn((0.2, 0.6))) == other != 1 / 0.21317


@pytest.mark.parametrize("node", [20, 40])
def test_a_run_stops_on_a_spike_before_its_stimulus(node):
    # numbers-1: the cached stretch before the stimulus had no spike
    # event, so the run went on to t_end past a 113 mV crossing
    cell = Multi(v0=-60.0, node=node)  # not at rest: it fires by itself
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        runs = [
            msoaxon.run(
                cell, "step", start, 15.0, 0.0, 20.0, stop_on_spike=10.0
            )
            for start in (0.0, 5.0)
        ]
        free = msoaxon.run(cell, "step", 5.0, 15.0, 0.0, 20.0)
    (t0, x0), (t5, x5) = runs
    assert t0[-1] < 0.5
    assert t5[-1] == pytest.approx(t0[-1], rel=1e-6)
    over = x5[:, node - 1] - x5[:, 0]
    assert over.max() == pytest.approx(10.0, abs=1e-6)
    assert free[0][-1] == 20.0  # without the event the run is whole


def test_a_run_with_a_quiet_start_is_as_it_was():
    # the stretch before the stimulus is the cached one, row for row
    plain = msoaxon.run(Multi(), "step", 5.0, 6.0, 9000.0, 8.0)
    stops = msoaxon.run(
        Multi(), "step", 5.0, 6.0, 9000.0, 8.0, stop_on_spike=10.0
    )
    n = len(stops[0]) - 1
    assert stops[0][-1] < 8.0
    assert np.array_equal(stops[0][:n], plain[0][:n])
    assert np.array_equal(stops[1][:n], plain[1][:n])
