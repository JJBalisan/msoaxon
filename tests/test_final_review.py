"""The code findings of the final review of main before 2.0.0rc1."""

import numpy as np
import pytest

from msoaxon import Two, coincidence, measure, synaptic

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
    assert edges[0].threshold == low.threshold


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


def test_a_probe_of_the_default_kinetics_is_one_probe_in_any_container():
    # numbers-2 reaches one measurement: train_resistance hands probe_tau
    # to epsg_unitary as it was given, so a list of (0.1, 0.18) took the
    # exact peak (rin_rest 3.099959696165849 for this call) and the tuple
    # MATLAB's (3.0999542334432113). An array raised.
    want = measure.train_resistance(Two(), n=3, probe_tau=(0.1, 0.18))
    assert want.rin_rest == 3.0999542334432113
    for holder in (list, np.array):
        got = measure.train_resistance(
            Two(), n=3, probe_tau=holder((0.1, 0.18))
        )
        assert got == want


def outcome(call):
    try:
        call()
    except (TypeError, ValueError) as error:
        return type(error).__name__, str(error)
    return "taken"


@pytest.mark.parametrize(
    "fn",
    [synaptic.epsg_inv_peak, lambda tau: synaptic.epsg_unitary(0.13, tau)],
    ids=["epsg_inv_peak", "epsg_unitary"],
)
@pytest.mark.parametrize("shape", [(2, 1), (1, 2), (2, 1, 1)])
def test_the_default_kinetics_are_taken_in_no_other_shape(fn, shape):
    # the review of #509: a column of (0.1, 0.18) was taken as the default
    # kinetics (its two one-element rows are "equal" to 0.1 and 0.18),
    # where a column of any other kinetics is refused
    def column(tau):
        return np.array(tau).reshape(shape)

    default = outcome(lambda: fn(column(synaptic.EPSG_TAU)))
    assert default == outcome(lambda: fn(column((0.2, 0.6))))
    if np.lib.NumpyVersion(np.__version__) >= "2.4.0":
        # an older NumPy makes a number of a one-element array, and warns
        assert default[0] in ("TypeError", "ValueError")
