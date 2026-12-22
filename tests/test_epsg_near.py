"""The unitary EPSG near equal time constants and for very short ones (A5).

Where the two time constants nearly agree, exp(-t / decay) - exp(-t /
rise) cancels: at 1 ulp apart it gave 2.0 for a unit peak. Pairs closer
than synaptic.EPSG_NEAR of the shorter now take expm1 and log1p; every
other pair keeps the plain difference bit for bit. And a rise of 0.001 ms
made exp(-t / rise) overflow 1 ms before onset, so 0 * inf gave NaN.
"""

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest

import msoaxon
from msoaxon import _common, synaptic

ULP = (1.0, math.nextafter(1.0, 2.0))
NEAR = (0.1, 0.1000000000000001)


def exact(t, tau):
    """The waveform over its peak, in 60 digits."""
    getcontext().prec = 60
    r, d = (Decimal(x) for x in tau)
    t_peak = (d / r).ln() * r * d / (d - r)

    def f(x):
        return (-x / d).exp() - (-x / r).exp()

    return float(f(Decimal(float(t))) / f(t_peak))


def alpha(t, tau):
    """The limit of equal time constants: (t / tau) e^(1 - t / tau)."""
    return t / tau * math.exp(1 - t / tau)


@pytest.mark.parametrize("tau", [ULP, NEAR])
def test_equal_time_constants_give_the_alpha_function(tau):
    rise = tau[0]
    for t in (0.5 * rise, rise, 1.5 * rise, 4 * rise):
        got = float(synaptic.epsg_unitary(t, tau))
        assert got == pytest.approx(alpha(t, rise), rel=1e-14)


@pytest.mark.parametrize("delta", [0.2, 0.1, 1e-2, 1e-4, 1e-8, 1e-12])
def test_near_pairs_keep_their_digits(delta):
    for tau in (
        (1.0, 1.0 + delta),
        (1.0 + delta, 1.0),
        (0.1, 0.1 * (1 + delta)),
    ):
        assert synaptic.epsg_near(*tau)
        t = np.linspace(0.01, 10, 60) * min(tau)
        want = np.array([exact(x, tau) for x in t])
        np.testing.assert_allclose(
            synaptic.epsg_unitary(t, tau), want, rtol=5e-15
        )


def test_no_step_where_the_formula_switches():
    # 1.25 x rise is the plain difference, the float below it the factored
    # one: they differ by no more than the plain one's own rounding, a few
    # units in the last place of its exponentials (1e-15 on Linux)
    for rise in (1.0, 0.5, 7.3):
        plain = (rise, 1.25 * rise)
        factored = (rise, math.nextafter(1.25 * rise, 0.0))
        assert not synaptic.epsg_near(*plain)
        assert synaptic.epsg_near(*factored)
        t = np.linspace(0.01, 10, 400) * rise
        np.testing.assert_allclose(
            synaptic.epsg_unitary(t, plain),
            synaptic.epsg_unitary(t, factored),
            rtol=0,
            atol=1e-14,  # of a peak of 1
        )
        assert synaptic.epsg_inv_peak(plain) == pytest.approx(
            synaptic.epsg_inv_peak(factored), rel=1e-15
        )


@pytest.mark.parametrize(
    "tau", [(0.1, 0.3), (0.3, 0.1), (0.2, 0.4), (1.0, 1.26)]
)
def test_other_pairs_keep_the_plain_difference_bit_for_bit(tau):
    rise, decay = tau
    assert not synaptic.epsg_near(rise, decay)
    t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
    inv_peak = 1 / (np.exp(-t_peak / decay) - np.exp(-t_peak / rise))
    assert synaptic.epsg_inv_peak(tau) == inv_peak
    t = np.linspace(-0.9, 6.0, 691)
    tc = np.maximum(t, -1.0)
    want = inv_peak * (t > 0) * (np.exp(-tc / decay) - np.exp(-tc / rise))
    assert synaptic.epsg_unitary(t, tau).tobytes() == want.tobytes()


@pytest.mark.parametrize(
    "tau", [(0.001, 0.2), (0.2, 0.001), (1e-5, 1e-5 * 1.1)]
)
def test_no_nan_before_onset(tau):
    t = np.array([-200.0, -71.0, -1.0, -0.5, -1e-3, 0.0])
    w = synaptic.epsg_unitary(t, tau)
    assert np.all(w == 0)
    assert np.all(np.signbit(w[:-1]))  # -0.0 before onset, as it always was
    for x in t:
        assert synaptic.epsg_unitary(float(x), tau) == 0


def test_no_nan_in_event_currents_before_onset():
    ev = synaptic.event_arrays(
        (
            synaptic.Event(5.0, 1, 10.0, (0.001, 0.2)),
            synaptic.Event(5.0, 2, 10.0, NEAR),
            synaptic.Event(5.0, 3, 10.0),
        )
    )
    for t in (0.0, 3.9, 5.0, 5.05):
        i = synaptic.event_currents(t, np.full(3, -60.0), ev, 1.0)
        assert np.all(np.isfinite(i))
    i = synaptic.event_currents(5.1, np.full(3, -60.0), ev, 1.0)
    # g (e_rev - v) at the alpha function's peak
    w = (60.0 * 10.0) * alpha(0.1, 0.1)
    assert i[1] == pytest.approx(w, rel=1e-14)


@pytest.mark.parametrize("cell", [msoaxon.Two(), msoaxon.Multi()])
def test_a_1_us_rise_runs(cell):
    # failed after 51 Newton failures at 5 ms: NaN from the first EPSG at
    # the second's onset - 1 ms
    syn = synaptic.SynParams(epsg_tau=(0.001, 0.2))
    t, y = msoaxon.run(cell, "EPSGpair", 5.0, 6.0, 10.0, 10.0, syn=syn)
    assert np.all(np.isfinite(y))
    assert y[:, 0].max() > y[0, 0] + 0.1


def test_runs_near_equal_constants_take_the_alpha_function():
    # a run's EPSG with time constants 1 ulp apart follows the alpha
    # function (its peak was twice that, after the cancellation)
    ulp = synaptic.SynParams(epsg_tau=NEAR)
    alpha_like = synaptic.SynParams(epsg_tau=(0.1, 0.10001))
    for cell in (msoaxon.Two(), msoaxon.Multi()):
        a = msoaxon.run(cell, "EPSG", 5.0, 9.0, 20.0, 10.0, syn=ulp)[1]
        b = msoaxon.run(cell, "EPSG", 5.0, 9.0, 20.0, 10.0, syn=alpha_like)[1]
        peak = a[:, 0].max() - a[0, 0]
        assert peak == pytest.approx(b[:, 0].max() - b[0, 0], rel=1e-3)


def test_epsg_after_near_pairs():
    # _common.epsg_after (StimulusWarning's 1% cut) for a near pair: the
    # alpha function's tail, (1 + t / tau) e^(-t / tau)
    for t in (0.05, 0.3, 1.0):
        want = (1 + t / 0.1) * math.exp(-t / 0.1)
        assert _common.epsg_after(t, NEAR) == pytest.approx(want, rel=1e-13)


@pytest.mark.parametrize("tau", [(0.001, 0.0012), (0.17, 0.2), (0.3, 0.3001)])
def test_either_order_of_a_near_pair_is_one_waveform(tau):
    """exp(-t / rise) factored out overflowed expm1 long after onset."""
    t = np.linspace(-20.0, 200.0, 4401)
    with np.errstate(over="raise", invalid="raise"):
        one = synaptic.epsg_unitary(t, tau)
        other = synaptic.epsg_unitary(t, tau[::-1])
    assert np.isfinite(one).all()
    np.testing.assert_allclose(other, one, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("cell", [msoaxon.Two(), msoaxon.Multi()])
def test_a_near_pair_with_the_shorter_decay_runs(cell):
    args = ("EPSG", 5.0, 15.0, 10.0, 15.0)
    a, b = (
        msoaxon.run(cell, *args, syn=synaptic.SynParams(epsg_tau=tau))[1]
        for tau in [(0.0012, 0.001), (0.001, 0.0012)]
    )
    assert np.abs(a[-1] - b[-1]).max() < 1e-4


def test_tiny_near_constants_stay_finite():
    tau = (1e-170, 1.1e-170)
    assert np.isfinite(synaptic.epsg_inv_peak(tau))
    assert synaptic.epsg_unitary(1.0, tau) == 0.0


def test_the_types_of_the_numbers_do_not_matter():
    for pair in [(1, 2), (2, 1), (4, 5), (5, 4)]:
        unsigned = tuple(map(np.uint64, pair))
        assert synaptic.epsg_unitary(0.1, unsigned) == synaptic.epsg_unitary(
            0.1, tuple(map(float, pair))
        )
    t = np.linspace(-2, 5, 50, dtype=np.float32)
    c = np.maximum(t, -1.0)  # in float32, as before the floor by tau
    plain = np.exp(-c / 0.18) - np.exp(-c / 0.1)
    wave = 1 / synaptic.EPSG_NORM * (t > 0) * plain
    assert np.array_equal(synaptic.epsg_unitary(t), wave)
