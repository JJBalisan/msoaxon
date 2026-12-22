"""EPSG kinetics, 2-compartment recalibration and the coincidence windows."""

import math

import numpy as np
import pytest

import msoaxon
from msoaxon import _solve, coincidence, measure, models, synaptic, two

GOLDWYN_KW = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}


@pytest.mark.parametrize("tau", [(0.1, 0.18), (0.1, 0.3), (0.05, 0.5)])
def test_epsg_waveforms_peak_at_one(tau):
    t = np.linspace(0, 3, 300001)
    assert np.isclose(synaptic.epsg_unitary(t, tau).max(), 1.0, atol=1e-4)


def test_default_epsg_is_the_matlab_expression():
    t = np.linspace(-1, 3, 4001)
    expected = (1 / 0.21317) * (t > 0) * (np.exp(-t / 0.18) - np.exp(-t / 0.1))
    np.testing.assert_array_equal(synaptic.epsg_unitary(t), expected)


def _passive_response(v0=-68.0, **kw):
    r = measure.passive_response(
        models._Resolved("two", v0, 3, {"model_type": "passive", **kw}),
        n_grid=399001,
    )
    return r.rin_steady, r.tau


def test_goldwyn_calibration_hits_its_passive_targets():
    r_in, tau = _passive_response(**two.GOLDWYN_2019)
    assert np.isclose(r_in, 8.5, rtol=1e-3)
    assert np.isclose(tau, 0.34, atol=0.005)
    r_in, tau = _passive_response()  # TwoCpt.m's own values
    assert np.isclose(r_in, 10.0, rtol=1e-3)
    assert np.isclose(tau, 0.71, atol=0.01)


def test_prestimulus_cache_separates_calibrations(fresh_quiet_cache):
    args = ("EPSGpair", 5, 5.2, 30, 3, "active-full", 20, -68.0, 1)
    msoaxon.two_cpt(*args)  # fills the cache for the default calibration
    t1, x1 = msoaxon.two_cpt(*args, **GOLDWYN_KW)
    _solve.clear_quiet_cache()
    t2, x2 = msoaxon.two_cpt(*args, **GOLDWYN_KW)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(x1, x2)


def test_slower_epsg_lowers_the_pair_threshold():
    fast = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.0, rel_tol=1e-3
    )
    slow = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}),
        0.0,
        epsg_tau=(0.1, 0.3),
        rel_tol=1e-3,
    )
    assert 46.9 < fast <= 48.05  # inside the ported search's bracket
    assert slow < fast


def test_threshold_is_the_spike_boundary():
    th = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.1, rel_tol=1e-4
    )
    syn = msoaxon.SynParams(t_end=20)
    for amp, expect in ((th * 1.001, True), (th * 0.999, False)):
        t, x = msoaxon.two_cpt(
            "EPSGpair", 5, 5.1, amp, 3, "active-full", 20, -68, 1, syn
        )
        assert ((x[:, 1] - x[:, 0]) > 10).any() == expect


def test_half_width_on_a_known_curve():
    delays = np.linspace(0, 0.5, 51)
    thresholds = 50 * (1 + delays**2)  # crosses 1.03x at sqrt(0.03)
    assert np.isclose(
        coincidence.threshold_curve_width(delays, thresholds, 0.03),
        2 * np.sqrt(0.03),
        atol=2e-3,
    )
    assert np.isnan(coincidence.threshold_curve_width(delays, thresholds, 5.0))


INF = math.inf


@pytest.mark.parametrize("kind", [float, np.float32])
@pytest.mark.parametrize(
    "thresholds, margin, width",
    [
        # nothing fires at 0.1 ms: the crossing is somewhere before it
        ([80.0, INF, INF, INF], 0.5, math.nan),
        ([80.0, INF, 130.0, 140.0], 0.5, math.nan),
        ([80.0, 82.0, INF, 140.0], 0.5, math.nan),
        ([80.0, 82.0, 100.0, INF], 0.5, math.nan),
        # at the level on a sample: the curve crosses it after that sample
        ([80.0, 120.0, INF, INF], 0.5, math.nan),
        ([80.0, INF, INF, INF], 0.0, math.nan),
        ([INF, 80.0, 90.0, 100.0], 0.5, math.nan),
        ([INF, INF, INF, INF], 0.5, math.nan),
        ([-INF, 80.0, 90.0, 100.0], 0.5, math.nan),
        # inf after the crossing does not matter
        ([80.0, 100.0, 140.0, INF], 0.5, 0.3),
        ([80.0, 160.0, INF, 140.0], 0.5, 0.1),
        # nan next to the crossing, and after it
        ([80.0, math.nan, 160.0, 170.0], 0.5, math.nan),
        ([math.nan, 80.0, 90.0, 100.0], 0.5, math.nan),
        ([80.0, 160.0, math.nan, INF], 0.5, 0.1),
        # the level is never reached
        ([80.0, 85.0, 90.0, 100.0], 0.5, math.nan),
    ],
)
def test_half_width_needs_finite_thresholds_around_the_crossing(
    thresholds, margin, width, kind
):
    """Interpolating towards inf gave the last finite delay (#277).

    The crate computes it for a float margin, and numpy for a float32 one.
    """
    delays = [0.0, 0.1, 0.2, 0.3]
    got = coincidence.threshold_curve_width(delays, thresholds, kind(margin))
    np.testing.assert_allclose(got, width, rtol=1e-12)  # nan equals nan


def test_a_curve_with_no_spike_at_a_delay_has_no_width():
    """#277's cell: its width was 0, where coincidence_window has 0.193 ms."""
    cell = msoaxon.Two(params={"gNa2": 43.0})
    delays = [0.0, 0.1]
    curve = coincidence.coincident_threshold_curve(cell, delays, workers=1)
    assert np.isfinite(curve[0]) and curve[1] == np.inf
    assert np.isnan(coincidence.threshold_curve_width(delays, curve, 0.5))
