"""Resonance of the MSO soma: impedance, sine-train and EPSG-train thresholds.

Mikiel-Hunter, Kotak & Rinzel 2016 (PLoS Comput Biol 12:e1005166) report three
frequencies for their gerbil MSO model at 35 C, all tied to KLT: subthreshold
resonance 242 Hz (the peak of the soma's impedance), spike resonance 285 Hz
(the sine frequency with the lowest firing threshold) and the EPSC-train
threshold minimum 317 Hz. This module measures the same three in both models:

- soma_impedance(), subthreshold_resonance_scan(): the soma's impedance from
  small sine currents, one frequency per run;
- sine_threshold_current(), spike_resonance_scan(): the smallest sine train
  that fires, over frequency;
- epsg_train_threshold_conductance(), epsg_resonance_scan(): the smallest EPSG
  train (an "Events" list at one rate) that fires, over rate.

Each takes a cell, a models.Multi or models.Two. best_frequency() is the scan
over frequency that the three scans share.

The stimulus is the models' "sine": a half-wave rectified sine,
amp * max(sin, 0), on from start to stop. There is no chirp (a new stimulus
would need the Rust side), so the impedance comes from a series of runs, and
the paper's own discrete-frequency protocol is a series too. Rectification
does not bias the estimate: the half-wave sine is amp/pi + (amp/2) sin(wt)
plus even harmonics, so over whole cycles the response at the fundamental
divides by amp/2, which is read off the stimulus itself, and the mean and
harmonics are orthogonal to it. They do add a mean current of amp/pi, 6 pA at
the default 20 pA, about 20 uV across the soma. The paper's sine is
symmetric apart from a hyperpolarising half scaled by 0.5; the rectified one
is the nearest the models have.

Spike resonance differs from the paper's in three ways: the criterion is the
repo's (an axon compartment 10 mV above the soma, not dV/dt); the train lasts
`dur` ms (50, the paper's 500: the threshold keeps falling slowly with the
train length, from 50 to 500 ms by up to 12% for sines, most at 100 Hz, and by
up to 4% for EPSGs); and the sine is rectified. The
EPSG train has the repo's EPSG (rise and decay 0.1 and 0.18 ms), not the
paper's 0.3 ms alpha.
"""

import inspect
import math
from collections.abc import Callable
from concurrent import futures
from typing import Any, NamedTuple

import numpy as np

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _dispatch,
    _fast,
    _keywords,
    _parallel,
    _removed,
    models,
    synaptic,
)

START = _common.START  # stimulus onset [ms]
V0 = -68.0
NODE = 3  # the compartment compared with the soma, the AIS
FACTOR = _common.FACTOR  # spike = NODE rises this far above the soma [mV]

# impedance: the small-signal protocol
AMP = 20.0  # sine amplitude [pA]; the response is linear to ~1% up to 80 pA
SETTLE = 30.0  # discarded after onset [ms]
CYCLES = 10  # whole cycles analysed
# fewer: over one cycle the detrend in _fundamental takes up part of the
# sine, and |Z| was 27% to 48% off (deep review B6)
MIN_CYCLES = 2
STEPS_PER_CYCLE = 64  # solver max_step = period / this
# coarse frequencies [Hz]; 20 is the reference for Q (the lowest frequency)
IMPEDANCE_FREQS = (20.0, 50.0, *np.arange(100.0, 801.0, 50.0))

# The smallest response amplitude [mV] soma_impedance divides by the current's:
# its fit is of a few mV-scale terms (the drift polynomial) and a sine, and
# below this the sine's share is lost in the others' rounding.
IMPEDANCE_RESOLUTION = 1e-6
# From this amp [pA] on, soma_impedance does not run the drift without the sine
# to compare the response with: 1 pA gives some 1e-3 mV, far above the 1e-6.
IMPEDANCE_TRUSTED_AMP = 1.0

# thresholds
DUR = 50.0  # train length [ms]; thresholds fall 0-12% by 500 ms
TAIL = 5.0  # run time after the last input [ms]
SINE_FREQS = tuple(np.arange(100.0, 801.0, 50.0))
# the EPSG-train threshold dips only near the period of the membrane's ring
EPSG_RATES = tuple(np.arange(100.0, 801.0, 25.0))
SINE_GUESS = 2000.0  # first sine amplitude tried [pA]
SINE_CEILING = 2e4
EPSG_GUESS = 50.0  # first EPSG peak conductance tried [nS]
EPSG_CEILING = 2000.0
REL_TOL = 1e-4  # the largest that _bisect.lowest_crossing uses
N_FINE = 9  # points of the second, local pass
# A peak of |Z| (or dip of a threshold) is resonance only if it differs from
# the lowest frequency's value by more than this ratio: a membrane that is flat
# to 0.1% would otherwise have a "resonance" at a random frequency.
MIN_RATIO = 1.05


def _fundamental(phase: np.ndarray, y: np.ndarray, detrend: int = 2) -> complex:
    """Returns the complex amplitude c of y's component at the sine's phase.

    y ~ Im(c * exp(i * phase)) = a sin(phase) + b cos(phase), c = a + ib,
    fitted by least squares together with a polynomial in time, which
    removes the slow drift (the default membrane relaxes for tens of ms
    after the start, and the half-wave sine's mean current shifts it).
    Over whole cycles the polynomial is nearly orthogonal to the sine.

    Args:
        phase: The sine's phase at each sample [rad].
        y: The samples.
        detrend: Degree of the polynomial.

    Returns:
        c; abs(c) is the amplitude and angle(c) the phase lead of y over
        sin(phase).
    """
    x = np.linspace(-1.0, 1.0, len(y))
    cols = [np.sin(phase), np.cos(phase)] + [x**k for k in range(detrend + 1)]
    a, b = np.linalg.lstsq(np.stack(cols, axis=1), y, rcond=None)[0][:2]
    return complex(a, b)


@_checks.own
class Scan(NamedTuple):
    """best_frequency's result.

    Attributes:
        f_best: The extremum's frequency [Hz]: the vertex of a parabola
            through the runs around the best one, or that end of the coarse
            frequencies if at_edge. nan if no run gave a finite number.
        value: fn's result at the best run, which is at one of freqs and
            not at f_best, in fn's unit. If no run gave a finite number,
            the first run's result.
        at_edge: Whether the extremum is at an end of the coarse
            frequencies, so that the true one may lie outside them. Also
            True if no run gave a finite number.
        freqs: Every run's frequency, increasing [Hz].
        values: fn's result at each of freqs.
    """

    f_best: float
    value: Any
    at_edge: bool
    freqs: list[float]
    values: list[Any]


@_checks.own
class SubthresholdResonance(NamedTuple):
    """subthreshold_resonance_scan's result.

    Attributes:
        f_res: The resonance frequency, a parabola's vertex [Hz]; nan
            unless resonant.
        z_peak: The largest of z [MOhm]; nan unless resonant.
        q: The largest of z over z_low, a ratio; a number also where the
            cell is not resonant.
        z_low: ``|Z|`` at f_low [MOhm].
        f_low: The lowest frequency of the scan [Hz].
        resonant: Whether the peak is inside the coarse frequencies and q
            is above MIN_RATIO.
        freqs: Every run's frequency, increasing [Hz].
        z: The soma's impedance ``|Z|`` at each of freqs [MOhm].
        phase: The impedance's phase at each of freqs [degrees].
    """

    f_res: float
    z_peak: float
    q: float
    z_low: float
    f_low: float
    resonant: bool
    freqs: list[float]
    z: list[float]
    phase: list[float]


@_checks.own
class ThresholdResonance(NamedTuple):
    """spike_resonance_scan's and epsg_resonance_scan's result.

    The thresholds are in pA for spike_resonance_scan() and in nS per event
    for epsg_resonance_scan().

    Attributes:
        f_best: The frequency of the lowest threshold [Hz]: a parabola's
            vertex, or that end of the coarse frequencies if at_edge. nan if
            nothing fires at any frequency.
        threshold: The lowest of thresholds [pA or nS], which is at one of
            freqs and not at f_best; inf if nothing fires.
        dip: The threshold at the lowest frequency over the lowest one, a
            ratio; inf if nothing fires at the lowest frequency, nan if
            nothing fires at any.
        resonant: Whether the lowest threshold is inside the coarse
            frequencies and dip is finite and above MIN_RATIO.
        at_edge: Whether the lowest threshold is at an end of the coarse
            frequencies, or nothing fires.
        freqs: Every search's frequency (an EPSG train's rate), increasing
            [Hz].
        thresholds: The threshold at each of freqs [pA or nS]; inf where the
            search found none.
    """

    f_best: float
    threshold: float
    dip: float
    resonant: bool
    at_edge: bool
    freqs: list[float]
    thresholds: list[float]


def _times(freq: float, settle: float, cycles: int) -> np.ndarray:
    """impedance_times without the check of the environment."""
    _checks.check_finite(freq=freq, settle=settle)
    _bisect.check_positive("freq", freq)
    _bisect.check_positive("settle", settle)
    cycles = _checks.count("cycles", cycles, MIN_CYCLES)
    step = 1000.0 / freq / STEPS_PER_CYCLE
    return START + settle + np.arange(cycles * STEPS_PER_CYCLE) * step


@_checks.numbers_first
def impedance_times(
    freq: float, *, settle: float = SETTLE, cycles: int = CYCLES
) -> np.ndarray:
    """Returns the times of soma_impedance()'s analysed samples [ms].

    STEPS_PER_CYCLE per cycle for `cycles` whole cycles from START +
    settle, exactly cycles * STEPS_PER_CYCLE of them (np.arange over a
    float step can return one more).

    Args:
        freq: Frequency [Hz].
        settle: Time from the onset to the window [ms], > 0 as
            soma_impedance() takes it.
        cycles: Whole cycles in the window.

    Returns:
        The sample times, cycles * STEPS_PER_CYCLE of them.

    Raises:
        ValueError: If freq or settle is not > 0, one of them is
            not finite, or cycles is not a whole number >= 2; or if
            MSOAXON_MODE asks for a mode 2.0.0 removed.
    """
    _checks.check_environment()  # as every name of the package does (#321)
    return _times(freq, settle, cycles)


@_keywords.checked
def soma_impedance(
    cell: models.Cell,
    freq: float,
    *,
    amp: float = AMP,
    settle: float = SETTLE,
    cycles: int = CYCLES,
    max_step: float | None = None,
) -> complex:
    """Returns the soma's impedance at freq from a small rectified-sine run.

    One run. The current enters the soma; the voltage is the soma's,
    whatever cell.node is (for a Two, the compartment it stands for).
    The response over the last `cycles` whole cycles is projected on the
    sine (see _fundamental) and divided by the stimulus' own projection,
    which for the half-wave sine is amp / 2. Between the solver's steps the
    voltage is read by a cubic spline, so that the result hardly depends on
    where the steps fall, which differs between platforms: in the cases
    tried (IMPEDANCE_FREQS, both models) a change of v0 in its last bits
    moved abs() of it by 2.8e-5 (relative) at most (#518).

    Args:
        cell: A models.Multi or models.Two.
        freq: Frequency [Hz].
        amp: Peak current [pA]; small enough to stay linear (the result
            moves by 1% from 20 to 80 pA). The result holds for small
            amplitudes only; no upper limit is checked.
        settle: Time from the onset to the analysed window [ms].
        cycles: Whole cycles in the window.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The impedance [MOhm]; angle() is the voltage's lead over the
        current.

    Raises:
        ValueError: If freq, amp or settle is not positive and finite, or
            cycles is not a whole number >= 2 (over one cycle the fit
            that removes the drift takes up part of the response), or the
            response is smaller than IMPEDANCE_RESOLUTION (1e-6 mV:
            rounding, not a response); the message gives the amp to use.
    """
    model, v0, node, kw = models._enter(
        cell,
        fn="soma_impedance",
        run={"max_step": max_step},
    )
    _bisect.check_positive("freq", freq)
    _bisect.check_positive("amp", amp)
    cycles = _checks.count("cycles", cycles, MIN_CYCLES)
    if not settle > 0:
        raise ValueError(f"settle must be > 0, got {_checks.quoted(settle)}")
    if settle == math.inf:
        # an infinite one is an infinite t_end to the model: its words
        # (stored tests hold their start), and then whose it is
        raise _checks.fault(
            ValueError,
            f"t_end must be finite, got {_checks.quoted(settle)}",
            "settle",
            "soma_impedance",
        )
    period = 1000.0 / freq
    t0 = START + settle
    t_end = t0 + cycles * period
    run_kw: dict[str, Any] = {"max_step": period / STEPS_PER_CYCLE, **kw}

    def grid() -> tuple[np.ndarray, np.ndarray]:
        """Returns the analysis times and the sine's phase at them."""
        g = _times(freq, settle, cycles)
        return g, 2 * np.pi * freq * (g - START) / 1000.0

    def fitted(current_amp: float) -> complex:
        """Returns the response's fundamental to a sine of this amp."""
        t, x = _dispatch._run(
            models._Resolved(model, v0, node, run_kw),
            "sine",
            START,
            t_end,
            current_amp,
            t_end,
            input_node=1,
            syn=synaptic.SynParams(t_end=t_end, sine_freq=freq),
        )
        g, phase = grid()
        # between the steps by a cubic spline: a linear read is 4e-4 to 9e-4
        # low, which moves with the steps, and so with the platform (#518)
        (soma,) = _fast._ext.cubic_spline(t, x[:, 0], g, [0])
        return _fundamental(phase, soma)

    response = fitted(amp)
    phase = grid()[1]
    current = amp * np.maximum(np.sin(phase), 0.0)
    if amp < IMPEDANCE_TRUSTED_AMP:
        # the default membrane drifts, and the fit takes some of that for
        # the sine's: judge the response by what the sine adds to it
        drift = fitted(0.0)
        _checks.check_resolved(
            "soma_impedance",
            amp,
            abs(response - drift),
            IMPEDANCE_RESOLUTION,
            abs(drift),
        )
    # mV / pA = GOhm
    return response / _fundamental(phase, current) * 1e3


@_keywords.checked
def sine_threshold_current(
    cell: models.Cell,
    freq: float,
    *,
    dur: float = DUR,
    rel_tol: float = REL_TOL,
    guess: float = SINE_GUESS,
    ceiling: float = SINE_CEILING,
    max_step: float | None = None,
) -> float:
    """Finds the smallest rectified-sine train that fires [pA].

    Searches. The sine is on for `dur` ms from START and the run lasts
    TAIL ms longer; a spike is cell.node rising FACTOR mV above the soma.
    Near resonance the cell can fire in several ranges of the current;
    this is the lower edge of the lowest one found that is at least 0.1%
    wide. Narrower ranges can exist below it and are left out on purpose,
    and a range almost exactly 0.1% wide can tip either way, so the
    threshold can step from one frequency to the next
    (_bisect.lowest_crossing).

    What it can still miss (#557): it returns the lowest such range that
    it finds, and it does not test every amplitude. A range 0.111% wide or
    wider that lies wholly in the 0.32% below the value returned is always
    found. Further down the search passes over steps of 0.32% where the
    peak without a spike is under 0.8 * FACTOR and rises with the input,
    and it stops at the first of them with a peak under 0.6 * FACTOR, or
    about 5.3% down. A range that lies there is missed, and the value is
    then too high; this is rare.

    Args:
        cell: A models.Multi or models.Two.
        freq: Frequency [Hz].
        dur: Train length [ms].
        rel_tol: The relative tolerance of the threshold; above 1e-4 it
            acts as 1e-4. A smaller one can decide whether a range about
            0.1% wide counts, and so which range is found.
        guess: The first amplitude tried [pA]; one above `ceiling` starts
            the search there.
        ceiling: The largest amplitude worth trying [pA]. With inf, a search
            that finds no firing range ends where the solver fails, far
            outside any real input, and returns inf with
            msoaxon.SearchLimitWarning, which gives the largest amplitude
            that ran and the one that failed: inf then means "no firing
            range at least 0.1% wide among the amplitudes that ran"
            (#429). If the run at the guess itself fails, or something
            spikes next to a failed run, the solver's RuntimeError is
            raised.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The threshold peak current [pA], or inf if no range at least 0.1%
        wide is found up to `ceiling`, also where narrower ones fire.

    Raises:
        ValueError: If freq, dur, rel_tol or guess is not positive and
            finite, or ceiling is nan.
        ValueError: If the cell fires with no input.
        RuntimeError: If the solver fails on a run, with a finite ceiling:
            the message names the amplitude; give a lower ceiling.
    """
    cell = models._enter(
        cell, fn="sine_threshold_current", run={"max_step": max_step}
    )
    _bisect.check_positive("freq", freq)
    if not dur > 0:
        raise ValueError(f"dur must be > 0, got {_checks.quoted(dur)}")
    if dur == math.inf:
        # an infinite one is an infinite t_end to the model: its words
        # (stored tests hold their start), and then whose it is
        raise _checks.fault(
            ValueError,
            f"t_end must be finite, got {_checks.quoted(dur)}",
            "dur",
            "sine_threshold_current",
        )
    stop = START + dur
    t_end = stop + TAIL
    syn = synaptic.SynParams(t_end=t_end, sine_freq=freq)
    run = (cell, "sine", START, stop, t_end, syn)
    return _threshold(run, guess, ceiling, rel_tol)


def _threshold(
    run: tuple[models._Resolved, str, float, float, float, synaptic.SynParams],
    guess: float,
    ceiling: float,
    rel_tol: float,
) -> float:
    """The lowest amplitude from which a run makes cell.node spike.

    The whole search runs in Rust on one run's setup (_dispatch.search):
    _bisect.lowest_crossing over _dispatch.response, with the same values
    to the bit. Near resonance a
    train fires in several ranges of the amplitude with gaps between them;
    this is the edge of the lowest that is at least _bisect.MIN_WIDTH wide.
    lowest_crossing defines that, and says what it can miss (#305).

    Args:
        run: (cell, stim, start, stop, t_end, syn) of _dispatch.response.
        guess: The first amplitude tried.
        ceiling: The largest amplitude worth trying.
        rel_tol: The relative tolerance of the threshold; above 1e-4 it
            acts as 1e-4. A smaller one can decide whether a range about
            0.1% wide counts, and so which range is found.

    Returns:
        The threshold, or inf if no range at least _bisect.MIN_WIDTH wide
        is found up to `ceiling`.
    """
    _bisect.check_positive("rel_tol", rel_tol)
    _bisect.check_positive("guess", guess)
    _checks.check_finite_or_inf(ceiling=ceiling)
    cell, stim, start, stop, t_end, syn = run
    guess = _bisect.start(guess, ceiling)

    # the search ends at its own solver failure (#429, #477): its runs are
    # marked as its own down at the call of the solver, and those in Python
    # are kept (_dispatch.unbounded)
    mine = _bisect.Own()

    def respond(amp: float) -> tuple[bool, float]:
        return _dispatch.response(
            *(cell, stim, start, stop, amp, t_end),
            input_node=1,
            syn=syn,
            factor=FACTOR,
            _own=mine,
        )

    probes = _bisect.Probes(respond, mine)

    def find(ceiling: float, own: _bisect.Response | None = None) -> float:
        # the call's ceiling, or the guess after a failed search with none;
        # own: that search in Python over it (_dispatch.unbounded)
        if own is not None:  # after a failure: with what Rust was given
            return _bisect.lowest_crossing(
                own, guess, ceiling, mine.rel_tol(rel_tol), FACTOR
            )
        if not guess > ceiling:
            search = _dispatch.search(
                *(cell, stim, start, stop, guess, t_end),
                input_node=1,
                syn=syn,
                factor=FACTOR,
                _own=mine,
            )
            if search is not None:
                return search(guess, ceiling, rel_tol, scan=True)
        return _bisect.lowest_crossing(probes, guess, ceiling, rel_tol, FACTOR)

    # with ceiling=inf, a cell that cannot fire is driven until the solver
    # fails: inf then, with a warning (#429)
    unit = "nS" if stim == "Events" else "pA"
    return _dispatch.unbounded(
        find, probes, guess, ceiling, FACTOR, unit, width=_bisect.MIN_WIDTH
    )


def _train(freq: float, dur: float, node: int) -> tuple[synaptic.Event, ...]:
    """epsg_train_events without the check of the environment."""
    _checks.check_finite(freq=freq, dur=dur)
    _bisect.check_positive("freq", freq)
    _checks.check_not_negative(dur=dur)
    node = _checks.whole("input_node", node)
    n = max(1, math.ceil(freq * dur / 1000.0 - 1e-9))
    return tuple(
        synaptic.Event(START + k * 1000.0 / freq, node, 1.0) for k in range(n)
    )


@_checks.numbers_first
def epsg_train_events(
    freq: float, *, dur: float = DUR, input_node: int = 1
) -> tuple[synaptic.Event, ...]:
    """Returns an EPSG train: events every 1/freq from START for dur ms.

    Args:
        freq: Events per second [Hz].
        dur: Train length [ms]: the train has every event that starts
            before it, ceil(freq * dur / 1000) of them, at least one, so
            it lasts up to dur (not rounded to the nearest count, which
            would make the length jump with freq).
        input_node: The compartment every event enters, 1-indexed.

    Returns:
        A tuple of synaptic.Event, each of peak 1 nS (the `amp` of the
        run scales them).

    Raises:
        ValueError: If freq is not > 0 or dur not >= 0, one of them is
            not finite, or input_node is not a whole number; or if
            MSOAXON_MODE asks for a mode 2.0.0 removed.
    """
    _checks.check_environment()  # as every name of the package does (#321)
    return _train(freq, dur, input_node)


@_keywords.checked
def epsg_train_threshold_conductance(
    cell: models.Cell,
    freq: float,
    *,
    dur: float = DUR,
    rel_tol: float = REL_TOL,
    guess: float = EPSG_GUESS,
    ceiling: float = EPSG_CEILING,
    max_step: float | None = None,
) -> float:
    """Finds the smallest EPSG train at one frequency that fires [nS per event].

    Searches. The events are epsg_train_events(freq, dur=dur) at the
    soma, all of one peak conductance (the waveform of the Events
    stimulus, rise and decay 0.1 and 0.18 ms, reversal 0 mV); a spike is
    cell.node rising FACTOR mV above the soma. Near resonance the cell
    can fire in several ranges of the conductance; this is the lower edge
    of the lowest one found that is at least 0.1% wide. Narrower ranges
    can exist below it and are left out on purpose, and a range almost
    exactly 0.1% wide can tip either way, so the threshold can step from
    one frequency to the next (_bisect.lowest_crossing).

    What it can still miss (#557): it returns the lowest such range that
    it finds, and it does not test every amplitude. A range 0.111% wide or
    wider that lies wholly in the 0.32% below the value returned is always
    found. Further down the search passes over steps of 0.32% where the
    peak without a spike is under 0.8 * FACTOR and rises with the input,
    and it stops at the first of them with a peak under 0.6 * FACTOR, or
    about 5.3% down. A range that lies there is missed, and the value is
    then too high; this is rare.

    Args:
        cell: A models.Multi or models.Two.
        freq: Events per second [Hz].
        dur: Train length [ms].
        rel_tol: The relative tolerance of the threshold; above 1e-4 it
            acts as 1e-4. A smaller one can decide whether a range about
            0.1% wide counts, and so which range is found.
        guess: The first peak conductance tried [nS]; one above
            `ceiling` starts the search there.
        ceiling: The largest peak conductance worth trying [nS]. With inf, a
            search that finds no firing range ends where the solver fails,
            far outside any real input, and returns inf with
            msoaxon.SearchLimitWarning, which gives the largest amplitude
            that ran and the one that failed: inf then means "no firing
            range at least 0.1% wide among the amplitudes that ran"
            (#429). If the run at the guess itself fails, or something
            spikes next to a failed run, the solver's RuntimeError is
            raised.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The threshold peak conductance per event [nS], or inf if no range
        at least 0.1% wide is found up to `ceiling`, also where narrower
        ones fire.

    Raises:
        ValueError: If freq, dur, rel_tol or guess is not positive and
            finite, or ceiling is nan.
        ValueError: If the cell fires with no input.
        RuntimeError: If the solver fails on a run, with a finite ceiling:
            the message names the amplitude; give a lower ceiling.
    """
    cell = models._enter(
        cell,
        fn="epsg_train_threshold_conductance",
        run={"max_step": max_step},
    )
    _bisect.check_positive("freq", freq)
    _bisect.check_positive("dur", dur)
    events = _train(freq, dur, 1)
    t_end = events[-1].t + TAIL
    syn = synaptic.SynParams(t_end=t_end, events=events)
    run = (cell, "Events", START, t_end, t_end, syn)
    return _threshold(run, guess, ceiling, rel_tol)


def _call(task: tuple[Callable[..., Any], Any, float, dict[str, Any]]) -> Any:
    """Runs fn(cell, f, **kw); module-level so workers can import it."""
    fn, cell, f, kw = task
    return fn(cell, f, **kw)


def _vertex(f: np.ndarray, y: np.ndarray, i: int) -> float:
    """Returns the vertex of the parabola through y around index i.

    A least-squares parabola over up to five points centred on i. If it
    is not convex towards the extremum, or its vertex is outside the
    points, f[i] is returned.

    Args:
        f: The abscissae, increasing.
        y: The values (finite near i).
        i: The index of the extremum, with a neighbour on both sides.

    Returns:
        The vertex abscissa.
    """
    lo, hi = max(i - 2, 0), min(i + 3, len(f))
    a, b, _ = np.polyfit(f[lo:hi], y[lo:hi], 2)
    if a == 0 or (a < 0) != (y[i] >= np.median(y[lo:hi])):
        return float(f[i])
    v = -b / (2 * a)
    return float(v) if f[lo] <= v <= f[hi - 1] else float(f[i])


# the functions best_frequency gets the cell resolved for, so that it is
# resolved, and warns, once (#317) and not for each frequency
_ON_CELL: tuple[Callable[..., Any], ...] = (
    soma_impedance,
    sine_threshold_current,
    epsg_train_threshold_conductance,
)

# the name each one's frequency had before 2.0.0 (#438, #550)
_OLD_FREQUENCY = {
    soma_impedance: ("f",),
    sine_threshold_current: ("f",),
    epsg_train_threshold_conductance: ("rate",),
}
# their own first two arguments, which a kw must not give again
_FIRST = {fn: tuple(inspect.signature(fn).parameters)[:2] for fn in _ON_CELL}
# the same two under the names they had before 2.0.0: all that a key which
# is not a plain str is compared with, as it was before the rename
_FIRST_BEFORE = {
    fn: (first[0], *_OLD_FREQUENCY[fn]) for fn, first in _FIRST.items()
}


def _old_frequency(fn: Callable[..., Any], k: str) -> TypeError:
    """The refusal of k, a plain str: the old name of fn's frequency.

    The message is made from the table's own name. A key that is not a
    plain str never comes here (best_frequency): it has the text it had
    when the name was fn's own argument.
    """
    olds = _OLD_FREQUENCY[fn]
    old = olds[olds.index(k)]
    valid = _keywords.describe(old, _keywords.keywords(fn))
    return TypeError(
        f"{fn.__name__}() got an unexpected keyword argument {old!r}. "
        f"{_removed.keyword(fn, old)} {valid}"
    )


def _check_scan_keys(fn: Callable[..., Any], kw: dict[str, Any]) -> None:
    """Refuse keywords that duplicate arguments supplied by the scan."""
    # fn's own first two arguments (1.x's model and f or rate, now
    # cell and freq): refused before any pool gets work
    for k in kw:
        # the type first: nothing of a caller's own key (its __eq__,
        # __hash__, __repr__) runs for the new name or for a hint. It
        # is asked what it was asked before the rename, no more
        names = _FIRST[fn] if type(k) is str else _FIRST_BEFORE[fn]
        if (
            fn is epsg_train_threshold_conductance
            and type(k) is str
            and k in ("rate", "freq")
        ):
            reason = (
                "rate was renamed to freq"
                if k == "rate"
                else "got multiple values for argument 'freq'"
            )
            raise TypeError(
                f"{fn.__name__}() {reason}. "
                "best_frequency supplies freq for each run. Please "
                f"leave {k} out of kw and pass the frequencies as freqs=."
            )
        if k in ("model", *names):
            raise TypeError(
                f"{fn.__name__}() got multiple values for argument {k!r}"
            )
        # the name 2.0.0 took from fn's frequency (#438): refused here
        # too, as it was under its old name
        if type(k) is str and k in _OLD_FREQUENCY[fn]:
            raise _old_frequency(fn, k)


@_keywords.checked
def best_frequency(
    fn: Callable[..., float | complex],
    cell: models.Cell,
    freqs: tuple[float, ...] | np.ndarray,
    *,
    maximum: bool,
    kw: dict[str, Any] | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    key: Callable[[Any], float] = float,
    n_fine: int = N_FINE,
) -> Scan:
    """Finds the frequency that extremises ``fn(cell, freq, **kw)``.

    Two passes: a coarse one over `freqs`, then `n_fine` points between the
    extremum's two neighbours, and the vertex of a parabola over the five
    points around the best.

    Args:
        fn: soma_impedance, sine_threshold_current or
            epsg_train_threshold_conductance, or a function of one's own
            that takes ``(cell, freq, **kw)``.
        cell: A models.Multi or models.Two.
        freqs: The coarse frequencies, increasing [Hz].
        maximum: True to find the largest key(fn(...)), False the
            smallest.
        kw: Keywords for fn.
        workers: Processes for the independent runs (default: all CPUs,
            or 1 in a process that multiprocessing started; 1 runs
            in-process).
        executor: An existing process pool to use instead.
        key: Maps fn's result to the number being extremised (abs for
            the impedance).
        n_fine: Points of the second pass, spread evenly between the
            extremum's neighbours; one that is in `freqs` is not run
            again. 0 adds none.

    Returns:
        Scan(f_best, value, at_edge, freqs, values): the extremum's
        frequency (the vertex), the best run's value (that run is at one
        of the result's freqs, not at f_best), whether the extremum sits
        at an end of the coarse `freqs` (then f_best is that end and no
        second pass ran), and every run, sorted by frequency (values
        are fn's results). If no run has a finite key (nothing fired
        at any frequency), f_best is nan and at_edge True.

    Raises:
        ValueError: If freqs is empty, falls anywhere or is not finite,
            or n_fine is not a whole number >= 0.
        TypeError: For one of the three functions above, if kw gives what
            the cell does (v0, node, model_kw) or the function's own first
            two arguments, before any run.
    """
    # by identity: a callback need not be hashable
    ours = any(fn is own for own in _ON_CELL)
    # the cell first: asking kw whether it is empty can run code
    on: Any = models._resolve(cell) if ours else cell
    kw = kw or {}
    if ours:
        # a copy, as 1.x's: what key or fn do to the caller's kw later
        # does not reach the runs still to come. Made once, first: it is
        # what is checked below and what every run is given
        kw = dict(kw)
        # the cell gives these, as 1.x's dict(v0=..., node=..., model_kw=...,
        # **kw) did: a kw that gives one too is refused before anything else
        for k in kw:
            if k in ("v0", "node", "model_kw"):
                raise TypeError(
                    "best_frequency() got multiple values for keyword "
                    f"argument {k!r}"
                )
    _checks.check_environment()  # before the arguments, as since #321
    _checks.only_plain("freqs", freqs)
    freqs = np.asarray(freqs, dtype=float)
    _checks.check_all_finite("freqs", freqs)  # before the first run
    _checks.check_increasing("freqs", freqs)
    n_fine = _checks.count("n_fine", n_fine, 0)
    if ours:
        _checks.refuse_mode(kw)  # as each of its runs would
        _checks.handed_on("kw", kw, "best_frequency", fn)
        _check_scan_keys(fn, kw)
        if fn is soma_impedance and "cycles" in kw:
            # each run would refuse it, but only once the pool is up
            _checks.count("cycles", kw["cycles"], MIN_CYCLES)

    # what the runs are given: a function of the caller's its own cell
    # and kw as they are, as in 1.x; one of msoaxon's the resolved cell,
    # for an executor of the caller's as objects of this call alone
    mine = ours and executor is not None
    sent = on._replace(kw=models._handed(on.kw, executor)) if mine else on

    def run(fs: np.ndarray) -> list[Any]:
        tasks = [(fn, sent, float(f), kw) for f in fs]
        return _parallel.map_tasks(_call, tasks, workers, executor)

    def numbers(vals: list[Any]) -> np.ndarray:
        y = np.array([key(v) for v in vals], dtype=float)
        return np.where(np.isfinite(y), y, np.nan)

    vals = run(freqs)
    y = numbers(vals)
    if np.isnan(y).all():  # nothing fired anywhere, say
        return Scan(
            f_best=float("nan"),
            value=vals[0],
            at_edge=True,
            freqs=[float(f) for f in freqs],
            values=vals,
        )
    pick = np.nanargmax if maximum else np.nanargmin
    i = int(pick(y))
    at_edge = i in (0, len(freqs) - 1)
    f_best = float(freqs[i])
    if not at_edge:
        lo, hi = freqs[i - 1], freqs[i + 1]
        fine = np.linspace(lo, hi, n_fine + 2)[1:-1]
        fine = fine[~np.isin(fine, freqs)]
        vals += run(fine)
        allf = np.concatenate([freqs, fine])
        order = np.argsort(allf)
        allf, vals = allf[order], [vals[k] for k in order]
        y = numbers(vals)
        near = np.flatnonzero((allf >= lo) & (allf <= hi))
        j = int(near[pick(y[near])])
        f_best = _vertex(allf, y, j)
        i, freqs = j, allf
    return Scan(
        f_best=f_best,
        value=vals[i],
        at_edge=at_edge,
        freqs=[float(f) for f in freqs],
        values=vals,
    )


def _dip(r: Scan) -> ThresholdResonance:
    """Returns a threshold curve's resonance, with its dip."""
    th = [float(v) for v in r.values]
    dip = th[0] / float(r.value)
    # a lowest-frequency threshold that is inf (nothing fired up to the
    # ceiling) is no reference to measure a dip against
    ok = math.isfinite(dip) and not r.at_edge
    return ThresholdResonance(
        f_best=r.f_best,
        threshold=float(r.value),
        dip=dip,
        resonant=ok and dip > MIN_RATIO,
        at_edge=r.at_edge,
        freqs=r.freqs,
        thresholds=th,
    )


def _scan_on(
    fn: Callable[..., Any],
    names: tuple[str, str],
    cell: models.Cell,
    freqs: tuple[float, ...] | np.ndarray | None,
    maximum: bool,
    options: tuple[int | None, futures.Executor | None, int],
    kw: dict[str, Any],
    key: Callable[[Any], float] = float,
) -> Scan:
    """best_frequency of fn on cell, after the checks every scan makes.

    names: (the scan's name, for errors; 1.x's name of the grid, "freqs" or
    "rates"). options: (workers, executor, n_fine). kw: fn's own keywords.

    1.x's scans called their old function as old(model, *grid,
    model_kw=..., workers=..., executor=..., n_fine=..., v0=..., node=...,
    **kw), with grid empty for freqs None. Its binding stays, before
    anything else is looked at (#323): a kw that gives one of those is a
    TypeError, and after MSOAXON_MODE and mode= (the old names' wrapper
    looked at those first) so is one that gives model, or the grid when
    freqs is given too. With freqs None the grid may come in kw (epsg's
    rates=).
    """
    name, grid = names
    on = models._enter(
        cell,
        kw,
        fn=name,
        early=("model_kw", "workers", "executor", "n_fine", "v0", "node"),
        late=("model", grid) if freqs is not None else ("model",),
    )
    kw = dict(kw)
    if freqs is None:
        freqs = kw.pop(grid, _GRIDS[fn])
    workers, executor, n_fine = options
    try:
        return best_frequency(
            fn,
            on,
            freqs,
            maximum=maximum,
            kw=kw,
            workers=workers,
            executor=executor,
            key=key,
            n_fine=n_fine,
        )
    except TypeError as error:
        better = _scan_refusal(error, fn, name, kw)
        if better is None:
            raise
        raise better from None


def _scan_refusal(
    error: TypeError, fn: Callable[..., Any], name: str, kw: dict[str, Any]
) -> TypeError | None:
    """The scan's own message for a keyword of its ** that fn refused.

    Only fn's refusal of a keyword that the scan was given, as fn's
    _keywords.checked words it (a refusal by fn's own call, in a worker
    too): the scan's keywords then come first, and those it hands on after.
    None for any other error, which stays as it was.
    """
    found = _keywords.refused_by(error, fn)
    if found is None:
        return None
    # The old name of fn's frequency (#438) is looked for among the keys
    # that are plain strs, found by their type alone, and never in the
    # caller's dict: a lookup there asks any key of the same hash whether
    # it is that name. Any other refusal is looked up as it always was.
    old = found in _OLD_FREQUENCY.get(fn, ())
    if old:
        if found not in [k for k in kw if type(k) is str]:
            return None
    elif found not in kw:
        return None
    own = _keywords.keywords(globals()[name])
    # not fn's cell and frequency, which the scan sets
    skip = {*own, "freq"}
    handed = [k for k in _keywords.keywords(fn) if k not in skip]
    valid = _keywords.describe(found, [*own, *handed])
    removed = _removed.keyword(globals()[name], found)
    if removed is not None:
        valid = f"{removed} {valid}"
    if old:
        # 2.0.0 named fn's frequency anew (#438): no scan ever took it
        new = _FIRST[fn][1]
        valid = (
            f"{name}() gives each run its {new} itself, and takes the "
            f"frequencies to scan as freqs=. {valid}"
        )
    return TypeError(
        f"{name}() got an unexpected keyword argument {found!r}. {valid}"
    )


def _given(kw: dict[str, Any], **options: float | None) -> dict[str, Any]:
    """Adds a scan's run options that are not None to its function's kw."""
    return {**kw, **{k: v for k, v in options.items() if v is not None}}


# each scan's coarse grid when freqs is None
_GRIDS: dict[Callable[..., Any], tuple[float, ...]] = {
    soma_impedance: IMPEDANCE_FREQS,
    sine_threshold_current: SINE_FREQS,
    epsg_train_threshold_conductance: EPSG_RATES,
}


@_keywords.checked
def subthreshold_resonance_scan(
    cell: models.Cell,
    *,
    freqs: tuple[float, ...] | np.ndarray | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    max_step: float | None = None,
    **kw: Any,
) -> SubthresholdResonance:
    """Measures the soma's resonance: where ``|Z|`` peaks, and how sharply.

    Scans (many runs, in parallel). Q is the peak ``|Z|`` over ``|Z|`` at the
    lowest frequency of `freqs` (20 Hz by default, so it is not over the
    DC input resistance the paper uses; the slow gates, Ih and KLT
    inactivation, lower ``|Z|`` there a little below it). Resonance needs an
    interior peak with Q > MIN_RATIO; a passive low-pass membrane peaks
    at the lowest frequency, and one that is flat has a Q of 1.

    Args:
        cell: A models.Multi or models.Two.
        freqs: The coarse frequencies, increasing [Hz]; None is
            IMPEDANCE_FREQS.
        workers: Processes (see best_frequency).
        executor: An existing process pool.
        n_fine: Points of the second pass (see best_frequency).
        max_step: The solver's largest step [ms]; None: the function's default.
        **kw: amp, settle or cycles for soma_impedance().

    Returns:
        SubthresholdResonance(f_res, z_peak, q, z_low, f_low, resonant,
        freqs, z, phase): f_res (a parabola's vertex) and z_peak, the
        largest ``|Z|`` of the runs [MOhm] (both nan unless resonant), Q,
        ``|Z|`` at f_low, and the curve (``|Z|`` in MOhm, phase in degrees).
    """
    r = _scan_on(
        soma_impedance,
        ("subthreshold_resonance_scan", "freqs"),
        cell,
        freqs,
        True,
        (workers, executor, n_fine),
        _given(kw, max_step=max_step),
        key=abs,
    )
    z = np.array([abs(v) for v in r.values])
    q = float(np.nanmax(z) / z[0])
    resonant = not r.at_edge and q > MIN_RATIO
    nan = float("nan")
    return SubthresholdResonance(
        f_res=r.f_best if resonant else nan,
        z_peak=float(abs(r.value)) if resonant else nan,
        q=q,
        z_low=float(z[0]),
        f_low=r.freqs[0],
        resonant=resonant,
        freqs=r.freqs,
        z=[float(v) for v in z],
        phase=[float(np.degrees(np.angle(v))) for v in r.values],
    )


@_keywords.checked
def spike_resonance_scan(
    cell: models.Cell,
    *,
    freqs: tuple[float, ...] | np.ndarray | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    max_step: float | None = None,
    **kw: Any,
) -> ThresholdResonance:
    """Finds the sine frequency with the lowest firing threshold.

    Scans (many searches, in parallel) sine_threshold_current over
    frequency; the spike is cell.node rising FACTOR mV above the soma.

    Args:
        cell: A models.Multi or models.Two.
        freqs: The coarse frequencies, increasing [Hz]; None is
            SINE_FREQS.
        workers: Processes (see best_frequency).
        executor: An existing process pool.
        n_fine: Points of the second pass (see best_frequency).
        max_step: The solver's largest step [ms]; None: the function's default.
        **kw: dur, rel_tol, guess or ceiling for sine_threshold_current().
            With ceiling=inf, each frequency whose search finds no firing
            range gives inf, and msoaxon.SearchLimitWarning gives the
            largest amplitude that ran there. Where the run at the guess
            itself fails, or something spikes next to a failed run, the
            solver's RuntimeError is raised and ends the scan, as that
            function says.

    Returns:
        ThresholdResonance(f_best, threshold, dip, resonant, at_edge,
        freqs, thresholds): the frequency of the lowest threshold (a
        parabola's vertex), the lowest threshold of the runs [pA], the
        threshold at the lowest frequency over it (the dip), whether the
        minimum is interior with a finite dip above MIN_RATIO, and the
        curve.
    """
    return _dip(
        _scan_on(
            sine_threshold_current,
            ("spike_resonance_scan", "freqs"),
            cell,
            freqs,
            False,
            (workers, executor, n_fine),
            _given(kw, max_step=max_step),
        )
    )


@_keywords.checked
def epsg_resonance_scan(
    cell: models.Cell,
    *,
    freqs: tuple[float, ...] | np.ndarray | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    max_step: float | None = None,
    **kw: Any,
) -> ThresholdResonance:
    """Finds the EPSG-train rate with the lowest firing threshold.

    Scans (many searches, in parallel) epsg_train_threshold_conductance
    over rate; the spike is cell.node rising FACTOR mV above the soma.

    Args:
        cell: A models.Multi or models.Two.
        freqs: The coarse rates, increasing [Hz]; None is EPSG_RATES.
        workers: Processes (see best_frequency).
        executor: An existing process pool.
        n_fine: Points of the second pass (see best_frequency).
        max_step: The solver's largest step [ms]; None: the function's default.
        **kw: dur, rel_tol, guess or ceiling for
            epsg_train_threshold_conductance(); with freqs None, also
            rates, 1.x's name of the rates. With ceiling=inf, as
            spike_resonance_scan(): inf and a warning, or the solver's
            RuntimeError where the run at the guess fails or something
            spikes next to a failed run.

    Returns:
        ThresholdResonance(f_best, threshold, dip, resonant, at_edge,
        freqs, thresholds): the rate of the lowest threshold (a
        parabola's vertex), the lowest threshold of the runs [nS per
        event], the threshold at the lowest rate over it (the dip),
        whether the minimum is interior with a finite dip above
        MIN_RATIO, and the curve.
    """
    return _dip(
        _scan_on(
            epsg_train_threshold_conductance,
            ("epsg_resonance_scan", "rates"),
            cell,
            freqs,
            False,
            (workers, executor, n_fine),
            _given(kw, max_step=max_step),
        )
    )


__getattr__ = _removed.hook(__name__)
