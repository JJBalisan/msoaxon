"""The code findings of the final review of main before 2.0.0rc1."""

import numpy as np
import pytest

from msoaxon import Two, coincidence, synaptic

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
