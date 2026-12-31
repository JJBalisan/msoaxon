"""The searches in msoaxon/_bisect.py, driven by cheap fake predicates.

No ODE solves: each fake stands in for a model run, records what it was asked,
and refuses to run more than MAX_CALLS times, so a search that would never end
fails instead of hanging.
"""

import fractions
import math
import subprocess
import sys
import warnings

import msoaxon_core
import numpy as np
import pytest
import python_searches

from msoaxon import (
    Multi,
    Two,
    _bisect,
    _checks,
    _dispatch,
    coincidence,
    models,
    resonance,
    somatic,
)

LEVEL = 10.0  # the searches' spike criterion, axon - soma [mV]
MAX_CALLS = 200
MAX = sys.float_info.max


class Fake:
    """A model stand-in: spikes at x >= threshold, peak rising smoothly below.

    The peak below threshold is LEVEL * (x / threshold) ** power, like the
    models' axon - soma rising convexly through 10 mV; `peak` overrides it.
    """

    def __init__(self, threshold, power=12, peak=None):
        self.threshold, self.power, self.peak = threshold, power, peak
        self.calls = []

    def respond(self, x):
        self.calls.append(x)
        if len(self.calls) > MAX_CALLS:
            raise RuntimeError(f"search did not end ({MAX_CALLS} runs)")
        spiked = x >= self.threshold
        if self.peak is not None:
            return spiked, LEVEL if spiked else self.peak(x)
        if spiked:
            return True, LEVEL
        return False, LEVEL * (x / self.threshold) ** self.power

    def fires(self, x):
        return self.respond(x)[0]


# --- smallest_firing: doubling, then bisection --------------------------------


@pytest.mark.parametrize("threshold", [3.0, 37.0, 50.0, 1500.0])
def test_smallest_firing_brackets_the_threshold(threshold):
    fake = Fake(threshold)
    hi = _bisect.smallest_firing(fake.fires, 50.0, 2000.0, 1e-4)
    assert threshold <= hi <= threshold * (1 + 1e-4)
    # tolerance termination: the last bracket [lo, hi] is within rel_tol
    lo = max((x for x in fake.calls if x < threshold), default=0.0)
    assert hi - lo <= 1e-4 * hi


def test_smallest_firing_gives_up_when_nothing_fires():
    fake = Fake(math.inf)
    assert _bisect.smallest_firing(fake.fires, 1.0, 100.0, 1e-3) == np.inf
    assert max(fake.calls) <= 100.0  # never tries past the ceiling


def test_smallest_firing_tests_zero_once_when_the_guess_is_quiet():
    # a cell off rest can fire with no input and not at the guess (#477)
    fake = Fake(400.0)
    _bisect.smallest_firing(fake.fires, 50.0, 2000.0, 1e-4)
    assert fake.calls.count(0.0) == 1


def test_smallest_firing_tests_zero_once_when_the_guess_fires():
    fake = Fake(3.0)
    _bisect.smallest_firing(fake.fires, 50.0, 2000.0, 1e-4)
    assert fake.calls.count(0.0) == 1


def test_smallest_firing_fails_when_the_cell_fires_at_rest():
    fake = Fake(0.0)  # fires with no input
    with pytest.raises(_bisect.FiresWithoutInputError, match="no input"):
        _bisect.smallest_firing(fake.fires, 50.0, 2000.0, 1e-4)
    assert len(fake.calls) == 2  # the guess, then zero


def test_fires_without_input_error_is_a_value_error():
    assert issubclass(_bisect.FiresWithoutInputError, ValueError)


class Plain(fractions.Fraction):
    """A Fraction as Python 3.11 has it: it takes no format but the empty."""

    def __format__(self, spec):
        if spec:
            raise TypeError("unsupported format string passed to Fraction")
        return str(self)


@pytest.mark.parametrize("number", [fractions.Fraction, Plain])
def test_the_message_of_a_cell_that_fires_takes_a_fraction(number):
    # Python 3.11: TypeError from the message's ":.4g" (#449), so the caller
    # saw that and not that the cell fires
    as_float = "reached 12 mV (the criterion is 10.5 mV)"
    with pytest.raises(_bisect.FiresWithoutInputError, match="t = 5 ms") as e:
        _bisect.check_quiet_prefix(number(12), number(21, 2), number(5))
    assert as_float in str(e.value)
    with pytest.raises(_bisect.FiresWithoutInputError) as plain:
        _bisect.check_quiet_prefix(12.0, 10.5, 5.0)
    assert str(plain.value) == str(e.value)
    assert _bisect.check_quiet_prefix(number(1), number(21, 2), 5.0) is None
    # a far compartment crossed it: the other message, of the same numbers
    far = (40, 1.0, 20.0, 15.0)
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        _bisect.check_quiet_prefix(number(1), number(21, 2), number(5), far)
    assert "the criterion is 10.5 mV" in str(e.value)
    assert "reached only 1 mV" in str(e.value)


@pytest.mark.parametrize("number", [fractions.Fraction, Plain])
def test_a_criterion_just_above_the_peak_is_not_reached(number):
    # as a float the criterion is 12.0, the peak: only the message may use
    # the float, never the comparison (#449)
    above = number(12) + number(1, 2**60)
    assert float(above) == 12.0
    assert _bisect.check_quiet_prefix(12.0, above, 5.0) is None
    with pytest.raises(_bisect.FiresWithoutInputError, match="reached 12 mV"):
        _bisect.check_quiet_prefix(above, above, 5.0)


def test_a_number_too_large_for_a_float_is_no_error_of_its_own():
    huge = fractions.Fraction(10**400)  # float(huge): OverflowError
    # no message, so no float is made
    assert _bisect.check_quiet_prefix(12.0, huge, 5.0) is None
    # a message: the number as it is written, where it has no float
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        _bisect.check_quiet_prefix(huge, 10.5, 5.0)
    assert f"reached {huge} mV (the criterion is 10.5 mV)" in str(e.value)
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        _bisect.check_quiet_prefix(1.0, huge, huge, (40, 1.0, 20.0, 15.0))
    assert f"at t = {huge} ms," in str(e.value)
    assert f"(the criterion is {huge} mV, and both" in str(e.value)
    assert "reached only 1 mV" in str(e.value)


def test_rheobase_takes_the_float_next_above_the_quiet_peak():
    # v0 = -80 mV is not this cell's rest: before the input, axon - soma
    # reaches the float next below this number, and no more. The public
    # function takes plain numbers only (#431), so the regression of #449
    # is held with the two floats on either side; the comparison of a
    # Fraction as given is held on check_quiet_prefix, above
    exact = fractions.Fraction("0.02615657380586356")
    peak = float(exact)
    assert peak < exact < math.nextafter(peak, math.inf)
    cell = Multi(v0=-80.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # it says that -80 mV is no rest
        with pytest.raises(_bisect.FiresWithoutInputError):
            somatic.rheobase_current(cell, criterion=peak)
        got = somatic.rheobase_current(
            cell, criterion=math.nextafter(peak, math.inf)
        )
    assert got == 1982.666015625  # [pA], as before the message's fix


def test_rheobase_refuses_a_fraction_criterion():
    # #431: where a number is expected, only a plain one is taken
    criterion = fractions.Fraction("0.02615657380586356")
    with pytest.raises(_checks.NotPlainError, match="criterion"):
        somatic.rheobase_current(Multi(v0=-80.0), criterion=criterion)


# --- smallest_crossing: the predictive (B4) search ----------------------------


@pytest.mark.parametrize("threshold", [3.0, 37.0, 49.9, 50.0, 1500.0])
def test_smallest_crossing_brackets_the_threshold(threshold):
    fake = Fake(threshold)
    hi = _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert threshold <= hi <= threshold * (1 + 1e-4)


def test_smallest_crossing_gives_up_past_the_ceiling():
    fake = Fake(5000.0)
    assert (
        _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
        == np.inf
    )
    assert max(fake.calls) <= 2000.0


@pytest.mark.parametrize("threshold", [1001.0, 1500.0, 1999.0, 2000.0])
def test_smallest_crossing_tries_the_ceiling_before_giving_up(threshold):
    # #299: the step up from 1000 is past the ceiling, or ends at it
    fake = Fake(threshold, peak=lambda x: 1.0 + 1e-6 * x)
    hi = _bisect.smallest_crossing(fake.respond, 1000.0, 2000.0, 1e-4, LEVEL)
    assert threshold <= hi <= min(threshold * (1 + 1e-4), 2000.0)
    assert max(fake.calls) <= 2000.0


def test_smallest_crossing_tries_a_silent_ceiling_once():
    # then halves from the guess, BELOW_STEPS times (deep review B3)
    fake = Fake(np.inf, peak=lambda x: 1.0)
    got = _bisect.smallest_crossing(fake.respond, 1500.0, 2000.0, 1e-4, LEVEL)
    below = [1500.0 / 2**k for k in range(1, python_searches.BELOW_STEPS + 1)]
    assert got == np.inf and fake.calls == [1500.0, 0.0, 2000.0, *below]


def test_smallest_crossing_tests_zero_once_when_the_guess_is_quiet():
    fake = Fake(400.0)
    _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert fake.calls.count(0.0) == 1


def test_smallest_crossing_tests_zero_once_when_the_guess_fires():
    fake = Fake(3.0)
    _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert fake.calls.count(0.0) == 1


def test_smallest_crossing_fails_when_the_cell_fires_at_rest():
    # today's descent would halve towards zero for ever
    fake = Fake(0.0)
    with pytest.raises(_bisect.FiresWithoutInputError, match="no input"):
        _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert len(fake.calls) == 2


def test_smallest_crossing_falls_back_when_peaks_say_nothing():
    # a flat sub-threshold peak gives no prediction; the search must still
    # step up and bisect to the threshold
    fake = Fake(300.0, peak=lambda x: 2.0)
    hi = _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert 300.0 <= hi <= 300.0 * (1 + 1e-4)


# --- rheobase: smallest_crossing on step responses (issue #19) ---------------

RHEOBASE = 3784.1  # the 45-compartment model's [pA]


def _step_peak(threshold):
    """Like the multi and two step responses: smooth up to 10 mV."""
    return lambda x: LEVEL * np.exp(-6 * (1 - x / threshold))


def _all_or_none(threshold):
    """Like KLT-blocked steps: ~0.3 mV just below, then a spike."""
    return lambda x: 0.3 * (x / threshold) ** 4


def test_smallest_crossing_descent_sets_the_first_step_down():
    fake = Fake(300.0, peak=_step_peak(300.0))
    _bisect.smallest_crossing(
        fake.respond, 2000.0, 1e6, 1e-4, LEVEL, descent=2.0
    )
    assert fake.calls[:3] == [2000.0, 0.0, 1000.0]
    default = Fake(300.0, peak=_step_peak(300.0))
    _bisect.smallest_crossing(default.respond, 2000.0, 1e6, 1e-4, LEVEL)
    assert default.calls[:3] == [2000.0, 0.0, 1600.0]  # 1.25, as before


def test_smallest_crossing_on_an_all_or_none_response_is_bisection():
    # the peaks below threshold are tiny and flat, so every prediction falls
    # outside the bracket: with descent 2 the search makes bisection's runs
    fake = Fake(199.5, peak=_all_or_none(199.5))
    hi = _bisect.smallest_crossing(
        fake.respond, 2000.0, 1e6, 1e-4, LEVEL, descent=2.0
    )
    bisection = Fake(199.5)
    assert _bisect.smallest_firing(bisection.fires, 2000.0, 1e6, 1e-4) == hi
    assert fake.calls == bisection.calls


def test_smallest_crossing_finds_a_smooth_rheobase_in_fewer_runs():
    fake = Fake(RHEOBASE, peak=_step_peak(RHEOBASE))
    hi = _bisect.smallest_crossing(
        fake.respond, 2000.0, 1e6, 1e-4, LEVEL, descent=2.0
    )
    assert RHEOBASE <= hi <= RHEOBASE * (1 + 1e-4)
    bisection = Fake(RHEOBASE)
    _bisect.smallest_firing(bisection.fires, 2000.0, 1e6, 1e-4)
    assert len(fake.calls) < len(bisection.calls)


def test_rheobase_predicts_from_the_step_responses(monkeypatch):
    calls = []
    peak = _step_peak(RHEOBASE)

    def response(model, stim, start, stop, amp, *args, factor, **kw):
        assert stim == "step" and factor == LEVEL
        calls.append(amp)
        assert len(calls) <= MAX_CALLS
        return amp >= RHEOBASE, LEVEL if amp >= RHEOBASE else peak(amp)

    monkeypatch.setattr(somatic._dispatch, "response", response)
    monkeypatch.setattr(somatic._dispatch, "search", lambda *a, **k: None)
    rb = somatic.rheobase_current(Two())
    assert RHEOBASE <= rb <= RHEOBASE * (1 + 1e-4)
    bisection = Fake(RHEOBASE)
    _bisect.smallest_firing(bisection.fires, 2000.0, 1e6, 1e-4)
    assert len(calls) < len(bisection.calls)


# --- crossing: narrowing a known bracket --------------------------------------


def _midpoints(lo, hi, tol):
    """The probes plain bisection makes on [lo, hi] for a boundary above."""
    out = []
    while hi - lo > tol:
        mid = (lo + hi) / 2
        out.append(mid)
        lo, hi = (lo, mid) if mid >= 0.7 else (mid, hi)
    return out


def test_crossing_bisects_when_there_is_no_prediction():
    fake = Fake(0.7, peak=lambda x: 2.0)  # equal peaks: nothing to fit
    no, yes = _bisect.crossing(fake.respond, 0.0, 1.0, lambda n, y: 1e-3, LEVEL)
    assert fake.calls == _midpoints(0.0, 1.0, 1e-3)
    assert no < 0.7 <= yes and yes - no <= 1e-3


def test_crossing_bisects_when_the_prediction_leaves_the_bracket():
    # peaks that fall as x rises point the fit away from the boundary, below
    # the bracket, so each such step must halve instead
    fake = Fake(0.7, peak=lambda x: LEVEL * (1.0 - x))
    no, yes = _bisect.crossing(
        fake.respond, 0.0, 1.0, lambda n, y: 1e-3, LEVEL, [(0.0, LEVEL)]
    )
    assert no < 0.7 <= yes and yes - no <= 1e-3
    assert fake.calls[0] == 0.5
    assert len(fake.calls) <= len(_midpoints(0.0, 1.0, 1e-3)) + 2


def test_crossing_predicts_a_smooth_boundary_in_few_runs():
    fake = Fake(0.7)
    no, yes = _bisect.crossing(
        fake.respond,
        0.5,
        1.0,
        lambda n, y: 1e-6,
        LEVEL,
        [(0.5, Fake(0.7).respond(0.5)[1])],
    )
    assert no < 0.7 <= yes and yes - no <= 1e-6
    assert len(fake.calls) < len(_midpoints(0.5, 1.0, 1e-6))


def _steepening(threshold):
    """A peak whose log rises ever more steeply into the threshold.

    Like the bilateral-dendrite responses of issue #18: interpolation from
    below overshoots, each prediction lands just past the threshold, and the
    next one (no new non-spiking point) is the same, so the search used to
    alternate overshoot, midpoint, overshoot.
    """
    return lambda x: LEVEL * np.exp(-4 * max(1 - x / threshold, 0) ** 0.6)


def test_smallest_crossing_after_an_overshoot_probes_just_short_of_it():
    fake = Fake(94.24, peak=_steepening(94.24))
    hi = _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert 94.24 <= hi <= 94.24 * (1 + 1e-4)
    assert fake.calls.pop(1) == 0  # the run with no input (#477)
    spiked = [x >= 94.24 for x in fake.calls]
    # 50, 76.4 (quiet), 137 and 107 (spike), 91.6, 92.7 (quiet), then the
    # first prediction inside the bracket, 94.47, overshoots
    assert spiked[:7] == [False, False, True, True, False, False, True]
    no, over = fake.calls[5], fake.calls[6]
    assert fake.calls[7] == pytest.approx(
        over - python_searches.HEDGE * (over - no)
    )
    assert not spiked[7]  # just short of the threshold, not the midpoint
    bisection = Fake(94.24, peak=_steepening(94.24))
    _bisect.smallest_firing(bisection.fires, 50.0, 2000.0, 1e-4)
    # was 18, alternating overshoot and midpoint, against bisection's 15
    assert bisection.calls.pop(1) == 0
    assert len(fake.calls) <= len(bisection.calls) == 15


def test_crossing_stops_alternating_overshoot_and_midpoint():
    fake = Fake(0.7, peak=_steepening(0.7))
    no, yes = _bisect.crossing(
        fake.respond,
        0.0,
        1.0,
        lambda n, y: 1e-4,
        LEVEL,
        [(0.0, _steepening(0.7)(0.0))],
    )
    assert no < 0.7 <= yes and yes - no <= 1e-4
    sides = "".join("Y" if x >= 0.7 else "." for x in fake.calls)
    assert ".Y.Y.Y.Y" not in sides  # the issue #18 pattern
    assert len(fake.calls) == 15  # 18 before


@pytest.mark.parametrize("power", [4, 6, 8, 12, 20])
def test_crossing_on_a_smooth_boundary_takes_as_many_runs_as_before(power):
    # predictions approach a convex power-law peak from below and never
    # overshoot, so nothing changes
    fake = Fake(0.7, power=power)
    no, yes = _bisect.crossing(
        fake.respond,
        0.5,
        1.0,
        lambda n, y: 1e-6,
        LEVEL,
        [(0.5, Fake(0.7, power=power).respond(0.5)[1])],
    )
    assert no < 0.7 <= yes and yes - no <= 1e-6
    assert len(fake.calls) == 6


@pytest.mark.parametrize(
    "threshold, runs",
    # with the run at zero, which a silent guess had none of before #477
    [(3.0, 13), (37.0, 10), (49.9, 8), (60.0, 8), (300.0, 12)],
)
def test_smallest_crossing_on_a_smooth_boundary_takes_as_many_runs_as_before(
    threshold, runs
):
    # not the power law of Fake: in log x its predictions are exact, land on
    # the threshold itself, and the count then turns on the last bit (it
    # differs between platforms); this peak's never are
    def peak(x):
        return LEVEL * np.exp(-3 * (1 - x / threshold))

    fake = Fake(threshold, peak=peak)
    _bisect.smallest_crossing(fake.respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert len(fake.calls) == runs


def test_crossing_stops_at_once_inside_the_tolerance():
    fake = Fake(0.7)
    assert _bisect.crossing(
        fake.respond, 0.69, 0.71, lambda n, y: 0.05, LEVEL
    ) == (0.69, 0.71)
    assert fake.calls == []


# --- the callers name the configuration ---------------------------------------


def test_threshold_reports_a_cell_that_fires_at_rest(monkeypatch):
    calls = []

    def respond(model, amp, *args, **kw):
        calls.append(amp)
        assert len(calls) <= MAX_CALLS
        return True, LEVEL

    monkeypatch.setattr(coincidence, "_respond", respond)
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        coincidence._threshold(models._Resolved("multi", -68.0, 5, {}), 0.1)
    msg = str(err.value)
    assert "Multi(v0=-68.0, node=5)" in msg and "delay=0.1" in msg
    assert "rebalance_rest=True" in msg


@pytest.mark.parametrize("native", [False, True])
def test_rheobase_reports_a_cell_that_fires_at_rest(monkeypatch, native):
    calls = []

    def response(cell, amp, *args, **kw):
        calls.append(amp)
        assert len(calls) <= MAX_CALLS
        return True, LEVEL

    def search(*args, **kw):
        _bisect._check_quiet(True)  # what msoaxon_core raises from Rust

    monkeypatch.setattr(somatic, "_response", response)
    # the crate's whole search raises the same error from Rust
    monkeypatch.setattr(
        _dispatch, "search", lambda *a, **k: search if native else None
    )
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        somatic.rheobase_current(Multi(v0=-60.0))
    msg = str(err.value)
    assert "Multi(v0=-60.0, node=3)" in msg
    assert "rebalance_rest=True" in msg


def test_predict_from_a_flat_response_overflows_quietly():
    # peaks 1e-7 apart extrapolate the log-amplitude to ~5e7, past exp: the
    # prediction is inf (searches.rs tests it), so the first probe bisects
    fake = Fake(30.0, peak=lambda _: 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _bisect.crossing(
            *(fake.respond, 2.0, 100.0, lambda *_: 90.0, LEVEL),
            [(1.0, 5.0), (2.0, 5.0000001)],
            log=True,
        )
    assert fake.calls == [51.0]


def test_smallest_crossing_climbs_a_flat_response_to_the_ceiling_quietly():
    fake = Fake(np.inf, peak=lambda x: 5.0 + 1e-9 * math.log(x or 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _bisect.smallest_crossing(fake.respond, 1.0, 100.0, 1e-3, LEVEL)
    assert got == np.inf


# --- lowest_crossing: a train's firing ranges (#305) --------------------------

W = _bisect.MIN_WIDTH


class Ranges:
    """Spikes from `top` up and in each [a, b) of `ranges`; counts the runs.

    The peak rises as x^17, to 60% of the level 3% below `top` as a train's
    does, and is 0.9 of it in the 2% below where the ranges lie.
    """

    def __init__(self, top, *ranges):
        self.top, self.ranges, self.calls = top, ranges, []

    def __call__(self, x):
        self.calls.append(x)
        if x >= self.top or any(a <= x < b for a, b in self.ranges):
            return True, LEVEL
        peak = LEVEL * (x / self.top) ** 17
        low = min((a for a, _ in self.ranges), default=self.top)
        return False, 0.9 * LEVEL if x > 0.998 * low else peak


def wide(a, width):
    """A range from a, `width` times the least width that counts."""
    return a, a * (1 + width * W)


def lowest(fake, rel_tol=1e-3, guess=50.0, ceiling=2000.0):
    return _bisect.lowest_crossing(fake, guess, ceiling, rel_tol, LEVEL)


@pytest.mark.parametrize("shift", np.linspace(0, 1e-3, 7))
def test_a_lower_range_just_wide_enough_is_found(shift):
    a = 82.3 * (1 + shift)
    fake = Ranges(83.4, wide(a, 1.12), (82.9, 83.1))
    assert _bisect.smallest_crossing(fake, 50.0, 2000.0, 1e-3, LEVEL) > 82.8
    assert a <= lowest(fake) <= a * (1 + python_searches.EDGE_TOL)


@pytest.mark.parametrize("shift", np.linspace(0, 1e-3, 7))
@pytest.mark.parametrize("width", [0.05, 0.3, 0.7, 0.98])
def test_a_range_too_narrow_is_left_out(width, shift):
    a = 82.3 * (1 + shift)
    got = lowest(Ranges(83.4, wide(a, width), (82.9, 83.1)))
    assert 82.9 <= got <= 82.9 * (1 + python_searches.EDGE_TOL)


def test_the_range_the_first_search_lands_in_is_tested_too():
    """A narrow range from 82.9 up is no threshold, though nothing is below.

    The first search ends there, so the scan below finds no range at all.
    """
    fake = Ranges(83.4, wide(82.9, 0.8))
    plain = _bisect.smallest_crossing(fake, 82.95, 2000.0, 1e-3, LEVEL)
    assert 82.9 <= plain < 83.0
    assert (
        83.4
        <= lowest(fake, guess=82.95)
        <= 83.4 * (1 + python_searches.EDGE_TOL)
    )


@pytest.mark.parametrize("shift", np.linspace(0, 1e-3, 5))
def test_the_last_point_of_the_width_test_decides(shift):
    """A range 0.95 of the width passes every point of the test but that."""
    a = 82.3 * (1 + shift)
    fake = Ranges(83.4, wide(a, 0.95))
    assert lowest(fake) >= 83.4
    edge = min(x for x in fake.calls if x >= a)
    tests = [x for x in fake.calls if edge < x < edge * (1 + 1.01 * W)]
    last = edge * (1 + W)
    assert any(x == pytest.approx(last, rel=1e-12) for x in tests)


def test_a_range_with_a_gap_is_two_ranges():
    """A gap above a fifth of the width is seen, wherever it lies."""
    for at in np.linspace(0.05, 0.75, 8):
        a, b = wide(82.3, at)
        fake = Ranges(83.4, (a, b), (b * (1 + 0.21 * W), 82.3 * (1 + 1.1 * W)))
        assert lowest(fake) >= 83.4


@pytest.mark.parametrize("rel_tol", [0.5, 1e-2, 1e-3, 1e-4, 1e-6])
@pytest.mark.parametrize("guess", [20.0, 82.31, 82.95, 83.2, 300.0])
def test_neither_tolerance_nor_guess_decides_a_clear_range(guess, rel_tol):
    """guess 82.31 and 82.95 lie in narrow ranges."""
    fake = Ranges(83.4, wide(82.3, 0.5), wide(82.6, 1.5), wide(82.9, 0.7))
    got = lowest(fake, rel_tol, guess)
    assert 82.6 <= got <= 82.6 * (1 + min(rel_tol, python_searches.EDGE_TOL))


def test_a_range_below_a_lower_range_is_found():
    """Each range found moves the end of the scan down with it."""
    fake = Ranges(100.0, (96.0, 96.2), (92.0, 92.2))
    assert 92.0 <= lowest(fake) <= 92.2


def test_only_narrow_ranges_below_the_ceiling_give_inf():
    fake = Ranges(3000.0, wide(82.3, 0.5), wide(82.9, 0.5))
    assert lowest(fake, guess=82.31) == math.inf
    assert max(fake.calls) <= 2000.0
    # and above all of them the search goes on upwards
    assert 3000.0 <= lowest(fake, guess=82.31, ceiling=1e4) <= 3000.3


def test_a_range_is_tested_past_the_ceiling():
    """Its edge is below the ceiling; its width may reach over it."""
    fake = Ranges(83.4)
    got = lowest(fake, guess=83.42, ceiling=83.43)
    assert 83.4 <= got <= 83.41 and 83.43 < max(fake.calls) < 83.43 * (1 + W)


def test_one_threshold_costs_few_more_runs():
    old, new = Ranges(83.4), Ranges(83.4)
    th = _bisect.smallest_crossing(old, 50.0, 2000.0, 1e-3, LEVEL)
    assert lowest(new) == pytest.approx(th, rel=1e-3)
    assert new.calls[: len(old.calls)] == old.calls
    assert len(new.calls) - len(old.calls) <= 32
    assert len(set(new.calls)) == len(new.calls)  # nothing is run twice


def test_a_response_that_never_spikes_is_not_scanned():
    fake = Ranges(3000.0)
    assert lowest(fake) == math.inf
    assert max(fake.calls) <= 2000.0
    assert sorted(fake.calls)[:2] == [0.0, 50.0]


def test_a_flat_peak_ends_the_scan_at_its_span():
    runs = []

    def respond(x):
        runs.append(x)
        return x >= 83.4, 0.9 * LEVEL

    got = _bisect.lowest_crossing(respond, 50.0, 2000.0, 1e-3, LEVEL)
    assert 83.4 <= got <= 83.4 * (1 + python_searches.EDGE_TOL)
    scan = [x for x in runs if 77 < x < 83.3]
    assert (
        python_searches.SCAN_STEPS - 4
        <= len(scan)
        <= python_searches.SCAN_STEPS + 4
    )
    assert 0.94 * got < min(scan) < 0.95 * got


def rust_or_skip(python):
    """The extension's search of that name, for python=False."""
    if python:
        return _bisect.lowest_crossing
    return msoaxon_core.lowest_crossing


class Flat(Ranges):
    """Ranges whose silent peak is 0.9 of the level everywhere."""

    def __init__(self, *ranges):
        super().__init__(math.inf, *ranges)

    def __call__(self, x):
        return (True, LEVEL) if super().__call__(x)[0] else (False, 0.9 * LEVEL)


def six_points_fire(fake, x):
    """The rule itself, at the value a search returned."""
    return all(fake(x * (1 + j / 5 * W))[0] for j in range(6))


@pytest.mark.parametrize("python", [True, False])
def test_the_value_returned_passes_the_width_test_itself(python):
    """The edge of the range moved down over a gap after the test."""
    fake = Flat((99.002, 99.0217), (99.0237, 200.0))
    got = rust_or_skip(python)(fake, 100.0, 200.0, 1e-7, LEVEL)
    assert 99.0237 <= got <= 99.0237 * (1 + 1e-7)
    assert six_points_fire(fake, got)


@pytest.mark.parametrize("python", [True, False])
@pytest.mark.parametrize("guess", [50.0, 99.4, 99.96, 100.0])
def test_a_known_firing_value_bounds_the_search_on_upwards(guess, python):
    """guess=100 gave inf: the step up from 99.42 went past the ceiling."""
    fake = Flat((99.38, 99.42), (99.95, 200.0))
    got = rust_or_skip(python)(fake, guess, 100.0, 1e-3, LEVEL)
    assert 99.95 <= got <= 99.95 * (1 + python_searches.EDGE_TOL)


def test_a_wide_range_just_below_a_silent_ceiling_is_found():
    """The step up passes over it and the ceiling itself is silent."""
    fake = Flat(wide(99.5, 2))
    assert 99.5 <= lowest(fake, guess=99.4, ceiling=100.0) <= 99.51
    assert lowest(fake, guess=99.4, ceiling=99.4) == math.inf


@pytest.mark.parametrize("rust", [False, True])
def test_a_tolerance_below_the_spacing_of_floats_ends(rust):
    """The middle of the bracket was one of its ends, for ever."""
    search = msoaxon_core if rust else _bisect
    runs = []

    def respond(x):
        runs.append(x)
        assert len(runs) < 300
        return x >= 48.1, LEVEL * min(x / 48.1, 1) ** 6

    assert search.smallest_crossing(respond, 40.0, 1e4, 1e-20, LEVEL) == 48.1
    assert search.lowest_crossing(respond, 40.0, 1e4, 1e-20, LEVEL) == 48.1
    runs.clear()
    got = search.smallest_firing(lambda x: respond(x)[0], 40.0, 1e4, 1e-20)
    assert got == 48.1
    runs.clear()
    _, got = search.crossing(
        respond, 40.0, 50.0, lambda no, yes: 1e-20, LEVEL, [], False
    )
    assert got == 48.1


ENDLESS = """
import sys
from msoaxon import Two, coincidence, resonance, somatic
call = sys.argv[1]
for tol in (1e-4, 1e-20):
    print(eval(call))
"""


@pytest.mark.parametrize(
    "call",
    [  # smallest_crossing, twice; crossing; lowest_crossing
        "coincidence.coincident_threshold(Two(), 0.1, rel_tol=tol)",
        "somatic.rheobase_current(somatic.models.Two(), rel_tol=tol)",
        "coincidence.coincidence_window(Two(), 0.2, delay_tol=tol)[0]",
        "resonance.sine_threshold_current(Two(), 1e3, dur=1, rel_tol=tol)",
    ],
)
def test_public_searches_end_at_any_tolerance(call):
    """#337: they never returned; a process of its own can be stopped.

    No public function uses smallest_firing.
    """
    cmd = [sys.executable, "-W", "ignore", "-c", ENDLESS, call]
    r = subprocess.run(  # noqa: S603  (this interpreter on the code above)
        cmd, capture_output=True, text=True, timeout=120, check=True
    )
    usual, finest = map(float, r.stdout.split())
    assert 0 < usual < math.inf
    assert finest == pytest.approx(usual, rel=3e-4)


@pytest.mark.parametrize("rust", [False, True])
@pytest.mark.parametrize(
    ("peak", "extra"),
    [(lambda x: 3 * x / (x + 50), 1), (lambda x: 5.0, 72)],
)
def test_a_silent_cell_costs_one_scan(rust, peak, extra):
    """What the scan below a silent ceiling adds where nothing spikes."""
    search = msoaxon_core if rust else _bisect
    runs = []

    def respond(x):
        runs.append(x)
        return False, peak(x)

    assert search.smallest_crossing(respond, 50.0, 1e4, 1e-3, LEVEL) == math.inf
    # less the halvings below the guess, which lowest_crossing leaves to its
    # scan (deep review B3)
    before = len(runs) - python_searches.BELOW_STEPS
    runs.clear()
    assert search.lowest_crossing(respond, 50.0, 1e4, 1e-3, LEVEL) == math.inf
    assert before < len(runs) <= before + extra
    assert len(set(runs)) == len(runs)


SEARCHES = ["smallest_crossing", "lowest_crossing"]


def module(rust):
    return msoaxon_core if rust else _bisect


@pytest.mark.parametrize("rust", [False, True])
def test_the_scan_reaches_all_its_steps_below_the_edge(rust):
    """The first point can lie a step above the edge; it ended at 0.9501."""
    fake = Flat((0.948, 0.9495), (1.001, math.inf))
    got = module(rust).lowest_crossing(fake, 1.001, 2.0, 1e-3, LEVEL)
    assert 0.948 <= got <= 0.948 * (1 + python_searches.EDGE_TOL)


def run_search(rust, search, fake, *args):
    """The search's result and probes; args: guess, ceiling, rel_tol."""
    fake.calls.clear()
    f = getattr(module(rust), search)
    if search == "smallest_firing":
        return f(lambda x: fake(x)[0], *args), list(fake.calls)
    return f(fake, *args, LEVEL), list(fake.calls)


@pytest.mark.parametrize("rust", [False, True])
@pytest.mark.parametrize("search", ["smallest_firing", *SEARCHES])
@pytest.mark.parametrize(
    ("which", "args"),
    [
        (0, (100.0, 2000.0, 2**-10)),  # the points of the width test round
        (1, (1000.2, 2000.0, 2**-10)),  # 2000.4 is not above it in float16
        (2, (1e8, 1e9, 2**-14)),  # its product with 1e8 overflows in float16
    ],
)
def test_searches_compute_in_floats(which, args, search, rust):
    """Each argument alone; an array has no hash, too."""
    fake = Flat((100.0, 100.115), (101.0, 500.0), (2000.2, 3e3), (1e8, 2e9))
    want = run_search(rust, search, fake, *args)
    # smallest_crossing finds (101, 500) below the guess (deep review B3)
    silent = which == 1 and search != "smallest_crossing"
    assert want[0] == math.inf if silent else want[0] < math.inf
    for kind in (np.float16, np.array):
        if kind is np.float16 and args[which] > 65504:
            continue
        given = [kind(a) if i == which else a for i, a in enumerate(args)]
        exact = [float(a) for a in given]
        got = run_search(rust, search, fake, *given)
        assert got == run_search(rust, search, fake, *exact)
        assert {type(x) for x in (got[0], *got[1])} == {float}


def test_a_public_train_search_takes_an_array():
    kw = {"dur": 1.0, "ceiling": 4000.0}
    got, want = (
        resonance.sine_threshold_current(Two(), 1e3, guess=g, **kw)
        for g in (np.array(3999.0), 3999.0)
    )
    assert got == want


@pytest.mark.parametrize("rust", [False, True])
@pytest.mark.parametrize("search", ["smallest_firing", *SEARCHES])
@pytest.mark.parametrize("guess", [5e-324, 1e-305, 50.0, 1e305, MAX])
def test_searches_stay_in_their_range(search, guess, rust):
    """A step up went to infinity, one down rounded back up, for ever."""
    least, most = _bisect.LEAST, _bisect.MOST

    def probes(fake, ceiling=math.inf):
        got, xs = run_search(rust, search, fake, guess, ceiling, 1e-20)
        # the scan and the width test go a few percent further
        assert all(x == 0 or 0.94 * least < x < 1.01 * most for x in xs)
        return got

    assert probes(Flat()) == math.inf
    fires = Flat((5e-324, math.inf))
    with pytest.raises(_bisect.FiresWithoutInputError):
        probes(fires)
    # a guess outside is no error: it finds the threshold, and one above
    # the ceiling starts there (deep review B4)
    fake = Flat((48.1, math.inf))
    assert probes(fake) == 48.1
    if search == "smallest_firing":  # tries any guess, but not the ceiling
        return
    assert probes(fake, 2000.0) == 48.1
    assert probes(Flat((0.9 * most, math.inf))) == pytest.approx(0.9 * most)


@pytest.mark.parametrize("rust", [False, True])
def test_the_scan_starts_at_the_ceiling_itself(rust):
    """The grid's point there rounds to just below it: one run more."""
    fake, top = Fake(math.inf, peak=lambda x: 5.0), 2.2832503046091994
    n = math.log(top) / python_searches.SCAN_STEP
    assert math.exp(round(n) * python_searches.SCAN_STEP) < top
    module(rust).lowest_crossing(fake.respond, top, top, 1e-3, LEVEL)
    assert fake.calls.pop(1) == 0  # the run with no input (#477)
    assert (
        len(fake.calls)
        == 1 + python_searches.SCAN_STEPS + python_searches.SCAN_COARSE
    )


@pytest.mark.parametrize("rust", [False, True])
def test_a_finer_tolerance_can_decide_whether_a_range_counts(rust):
    """As resonance's rel_tol says: the width is tested from the edge found."""
    search = module(rust).lowest_crossing
    fake = Flat((99.0, 99.102), (100.0, math.inf))
    assert search(fake, 100.0, 200.0, 1e-7, LEVEL) < 99.0001
    assert search(fake, 100.0, 200.0, 1e-4, LEVEL) >= 100.0


def random_ranges(rng):
    """Up to 7 ranges in the 4.5% below `top`, from which on it may fire."""
    top = x = 100 * rng.uniform(0.5, 2)
    ranges = []
    for _ in range(rng.integers(0, 8)):
        x *= 1 - 10 ** rng.uniform(-4.3, -2.2)
        width = W * rng.choice([0.005, 0.05, 0.2, 0.4, 0.7, 0.95, 1.05, 1.5, 3])
        ranges.append((x * (1 - width), x))
        x *= 1 - width
        if x < 0.955 * top:
            break
    if not ranges or rng.random() < 0.75:
        ranges.insert(0, (top, math.inf))
    return ranges[::-1]


@pytest.mark.parametrize("python", [True, False])
@pytest.mark.parametrize("seed", range(4))
def test_random_ranges_give_what_the_rule_says(seed, python):
    """Whatever rel_tol, guess and ceiling are, inside ranges or not."""
    search, rng = rust_or_skip(python), np.random.default_rng(seed)
    for _ in range(200):
        ranges = random_ranges(rng)
        fake = Flat(*ranges)
        middles = [(a + min(b, 1.01 * a)) / 2 for a, b in ranges]
        starts = [a * (1 + 1e-9) for a, _ in ranges]
        ends = [b * (1 + 1e-6) for _, b in ranges if b < math.inf]
        low, high = ranges[0][0], ranges[-1][0]
        for guess in [0.6 * low, 0.999 * low, *starts, *middles, 1.7 * high]:
            ceiling = float(rng.choice([1e4, *middles, *ends]))
            rel_tol = 10 ** rng.uniform(-7, -3)
            fake.calls.clear()
            got = search(fake, guess, ceiling, rel_tol, LEVEL)
            case = ranges, guess, ceiling, rel_tol, got
            assert len(fake.calls) < 500, case
            if guess > ceiling:  # starts at the ceiling (deep review B4)
                calls = list(fake.calls)
                fake.calls.clear()
                assert got == search(fake, ceiling, ceiling, rel_tol, LEVEL), (
                    case
                )
                assert fake.calls == calls, case
                continue
            if got < math.inf:
                assert got <= ceiling and six_points_fire(fake, got), case
                tol = min(rel_tol, python_searches.EDGE_TOL)
                below = [x for x in fake.calls if x < got]
                silent = max(x for x in below if not fake(x)[0])
                assert got - silent <= tol * got * (1 + 1e-9), case
            # every range clearly wide enough, if the scan reaches it: within
            # 5% of where it fires for good, or of the ceiling
            fires_on = ranges[-1][1] == math.inf and high <= ceiling
            reach = 0.95 * (high if fires_on else ceiling)
            edges = [
                a * (1 + python_searches.EDGE_TOL)
                for a, b in ranges
                if b > a * (1 + 1.11 * W)
            ]
            for edge in edges:
                if reach < edge <= ceiling:
                    assert got <= edge * (1 + 1e-9), case


@pytest.mark.parametrize(
    ("ranges", "lo"),
    [
        (((100.0, 500.0),), 100.0),
        (((2.9, 3.1),), 2.9),  # 3000 / 2**10 = 2.93, the last step
        (((1.0, 2.0),), math.inf),  # under the last step
        (((1e-299, 500.0),), 1e-299),  # halves on down to it
        (((3500.0, math.inf),), 3500.0),  # above the guess, as before
        (((20.0, 30.0), (700.0, 800.0)), 20.0),  # the lower of two ranges
    ],
)
def test_a_range_below_a_silent_guess_is_found(ranges, lo):
    """Python and Rust halve from the guess alike (deep review B3)."""
    fake = Flat(*ranges)
    got, calls = run_search(
        False, "smallest_crossing", fake, 3000.0, 4000.0, 1e-6
    )
    assert lo <= got <= lo * (1 + 1e-6)
    assert (got, calls) == run_search(
        True, "smallest_crossing", fake, 3000.0, 4000.0, 1e-6
    )
    assert calls.pop(1) == 0  # the run with no input (#477)
    assert all(x >= _bisect.LEAST for x in calls)
