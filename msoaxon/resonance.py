"""Resonance of the MSO soma: impedance, sine-train and EPSG-train thresholds.

Mikiel-Hunter, Kotak & Rinzel 2016 (PLoS Comput Biol 12:e1005166) report three
frequencies for their gerbil MSO model at 35 C, all tied to KLT: subthreshold
resonance 242 Hz (the peak of the soma's impedance), spike resonance 285 Hz
(the sine frequency with the lowest firing threshold) and the EPSC-train
threshold minimum 317 Hz. This module measures the same three in both models:

- impedance(), subthreshold(): the soma's impedance from small sine currents,
  one frequency per run;
- sine_threshold(), spike_resonance(): the smallest sine train that fires, over
  frequency;
- epsg_train_threshold(), epsg_resonance(): the smallest EPSG train (an
  "Events" list at one rate) that fires, over rate.

The stimulus is the models' "sine": a half-wave rectified sine, I * max(sin, 0),
on from start to stop. There is no chirp (a new stim_type would need the Rust
side), so the impedance comes from a series of runs, and the paper's own
discrete-frequency protocol is a series too. Rectification does not bias the
estimate: the half-wave sine is I/pi + (I/2) sin(wt) plus even harmonics, so
over whole cycles the response at the fundamental divides by I/2, which is read
off the stimulus itself, and the mean and harmonics are orthogonal to it. They
do add a mean current of I/pi, 6 pA at the default 20 pA, about 20 uV across
the soma. The paper's sine is symmetric apart from a hyperpolarising half
scaled by 0.5; the rectified one is the nearest the models have.

Spike resonance differs from the paper's in three ways: the criterion is the
repo's (an axon compartment 10 mV above the soma, not dV/dt); the train lasts
`dur` ms (50, the paper's 500: the threshold keeps falling slowly with the
train length, from 50 to 500 ms by up to 12% for sines, most at 100 Hz, and by
up to 4% for EPSGs); and the sine is rectified. The
EPSG train has the repo's EPSG (rise and decay 0.1 and 0.18 ms), not the
paper's 0.3 ms alpha.
"""

import math
from collections.abc import Callable
from concurrent import futures
from typing import Any, NamedTuple

import numpy as np

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _deprecate,
    _dispatch,
    _parallel,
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
STEPS_PER_CYCLE = 64  # solver max_step = period / this
# coarse frequencies [Hz]; 20 is the reference for Q (the lowest frequency)
IMPEDANCE_FREQS = (20.0, 50.0, *np.arange(100.0, 801.0, 50.0))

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
REL_TOL = 1e-3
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


@_deprecate.renamed("resonance.impedance_times")
def sample_times(
    f: float, settle: float = SETTLE, cycles: int = CYCLES
) -> np.ndarray:
    """Returns the times of impedance()'s analysed samples [ms].

    STEPS_PER_CYCLE per cycle for `cycles` whole cycles from START +
    settle, exactly cycles * STEPS_PER_CYCLE of them (np.arange over a
    float step can return one more).

    Args:
        f: Frequency [Hz].
        settle: Time from the onset to the window [ms].
        cycles: Whole cycles in the window.

    Returns:
        The sample times, cycles * STEPS_PER_CYCLE of them.

    Raises:
        ValueError: If f is not > 0 or settle not >= 0, one of them is
            not finite, or cycles is not a whole number >= 1.
    """
    _checks.check_finite(f=f, settle=settle)
    _bisect.check_positive("f", f)
    _checks.check_not_negative(settle=settle)
    cycles = _checks.count("cycles", cycles)
    step = 1000.0 / f / STEPS_PER_CYCLE
    return START + settle + np.arange(cycles * STEPS_PER_CYCLE) * step


@_deprecate.renamed("resonance.soma_impedance")
def impedance(
    model: str,
    f: float,
    amp: float = AMP,
    settle: float = SETTLE,
    cycles: int = CYCLES,
    v0: float = V0,
    model_kw: dict[str, Any] | None = None,
    *,
    node: int = NODE,
) -> complex:
    """Returns the soma's impedance at f from a small rectified-sine run.

    The current enters the soma; the voltage is the soma's. The response
    over the last `cycles` whole cycles is projected on the sine (see
    _fundamental) and divided by the stimulus' own projection, which for
    the half-wave sine is amp / 2.

    Args:
        model: "multi" or "two".
        f: Frequency [Hz].
        amp: Peak current [pA]; small enough to stay linear (the result
            moves by 1% from 20 to 80 pA).
        settle: Time from the onset to the analysed window [ms].
        cycles: Whole cycles in the window.
        v0: Initial potential [mV].
        model_kw: Further model keywords, e.g. mem, model_type,
            or r1/tau_est for "two".
        node: The model's node (for "two", the compartment it stands
            for); the voltage read is the soma's whatever it is.

    Returns:
        The impedance [MOhm]; angle() is the voltage's lead over the
        current.

    Raises:
        ValueError: If f, amp or settle is not positive and finite, or
            cycles is not a whole number >= 1.
    """
    _bisect.check_positive("f", f)
    _bisect.check_positive("amp", amp)
    cycles = _checks.count("cycles", cycles)
    if not settle > 0:  # an infinite one is an infinite t_end to the model
        raise ValueError(f"settle must be > 0, got {settle!r}")
    period = 1000.0 / f
    t0 = START + settle
    t_end = t0 + cycles * period
    kw: dict[str, Any] = {
        "max_step": period / STEPS_PER_CYCLE,
        **(model_kw or {}),
    }
    t, x = _dispatch._run(
        models._Resolved(model, v0, node, kw),
        "sine",
        START,
        t_end,
        amp,
        t_end,
        input_node=1,
        syn=synaptic.SynParams(t_end=t_end, f=f),
    )
    g = sample_times(f, settle, cycles)
    phase = 2 * np.pi * f * (g - START) / 1000.0
    current = amp * np.maximum(np.sin(phase), 0.0)
    # mV / pA = GOhm
    return (
        _fundamental(phase, np.interp(g, t, x[:, 0]))
        / _fundamental(phase, current)
        * 1e3
    )


@_deprecate.renamed("resonance.sine_threshold_current")
def sine_threshold(
    model: str,
    f: float,
    dur: float = DUR,
    node: int = NODE,
    v0: float = V0,
    model_kw: dict[str, Any] | None = None,
    rel_tol: float = REL_TOL,
    guess: float = SINE_GUESS,
    ceiling: float = SINE_CEILING,
) -> float:
    """Finds the smallest rectified-sine train that makes `node` spike.

    The sine is on for `dur` ms from START and the run lasts TAIL ms
    longer; a spike is `node` rising FACTOR mV above the soma. Near
    resonance the cell can fire in several ranges of the current; this is
    the lower edge of the lowest one at least 0.1% wide. Narrower ranges
    can exist below it and are left out on purpose, and a range almost
    exactly 0.1% wide can tip either way, so the threshold can step from
    one frequency to the next (_bisect.lowest_crossing).

    Args:
        model: "multi" or "two".
        f: Frequency [Hz].
        dur: Train length [ms].
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        model_kw: Further model keywords, e.g. mem or max_step.
        rel_tol: The relative tolerance of the threshold; above 1e-4 it
            acts as 1e-4. A smaller one can decide whether a range about
            0.1% wide counts, and so which range is found.
        guess: The first amplitude tried [pA].
        ceiling: The largest amplitude worth trying [pA].

    Returns:
        The threshold peak current [pA], or inf if no range at least 0.1%
        wide is found up to `ceiling`, also where narrower ones fire.

    Raises:
        ValueError: If f, dur, rel_tol or guess is not positive and
            finite, or ceiling is nan.
        _bisect.FiresWithoutInputError: If the cell fires with no input.
    """
    _bisect.check_positive("f", f)
    if not dur > 0:  # an infinite one is an infinite t_end to the model
        raise ValueError(f"dur must be > 0, got {dur!r}")
    stop = START + dur
    t_end = stop + TAIL
    syn = synaptic.SynParams(t_end=t_end, f=f)
    kw = model_kw or {}

    run = (model, "sine", START, stop)
    return _threshold(run, (node, t_end, v0, syn), kw, guess, ceiling, rel_tol)


def _threshold(
    run: tuple[str, str, float, float],
    where: tuple[int, float, float, synaptic.SynParams],
    kw: dict[str, Any],
    guess: float,
    ceiling: float,
    rel_tol: float,
) -> float:
    """The lowest amplitude from which a run makes `node` spike.

    The whole search runs in Rust on one run's setup (_dispatch.search):
    _bisect.lowest_crossing over _dispatch.response, with the same values
    to the bit. Near resonance a
    train fires in several ranges of the amplitude with gaps between them;
    this is the edge of the lowest that is at least _bisect.MIN_WIDTH wide.
    lowest_crossing defines that, and says what it can miss (#305).

    Args:
        run: (model, stim, start, stop) of _dispatch.response.
        where: (node, t_end, v0, syn) of _dispatch.response.
        kw: Further model keywords.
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
    model, stim, start, stop = run
    node, t_end, v0, syn = where
    cell = models._Resolved(model, v0, node, kw)
    if not guess > ceiling:
        search = _dispatch.search(
            *(cell, stim, start, stop, guess, t_end),
            input_node=1,
            syn=syn,
            factor=FACTOR,
        )
        if search is not None:
            return search(guess, ceiling, rel_tol, scan=True)

    def respond(amp: float) -> tuple[bool, float]:
        return _dispatch.response(
            *(cell, stim, start, stop, amp, t_end),
            input_node=1,
            syn=syn,
            factor=FACTOR,
        )

    return _bisect.lowest_crossing(respond, guess, ceiling, rel_tol, FACTOR)


@_deprecate.renamed("resonance.epsg_train_events")
def epsg_train(rate: float, dur: float = DUR, node: int = 1) -> tuple:
    """Returns an EPSG train: events every 1/rate from START for dur ms.

    Args:
        rate: Events per second.
        dur: Train length [ms]: the train has every event that starts
            before it, ceil(rate * dur / 1000) of them, at least one, so
            it lasts up to dur (not rounded to the nearest count, which
            would make the length jump with the rate).
        node: The compartment every event enters, 1-indexed.

    Returns:
        A tuple of synaptic.Event, each of peak 1 nS (the `I` of the
        run scales them).

    Raises:
        ValueError: If rate is not > 0 or dur not >= 0, one of them is
            not finite, or node (the new name's input_node) is not a
            whole number.
    """
    _checks.check_finite(rate=rate, dur=dur)
    _bisect.check_positive("rate", rate)
    _checks.check_not_negative(dur=dur)
    node = _checks.whole("input_node", node)
    n = max(1, math.ceil(rate * dur / 1000.0 - 1e-9))
    return tuple(
        synaptic.Event(START + k * 1000.0 / rate, node, 1.0) for k in range(n)
    )


@_deprecate.renamed("resonance.epsg_train_threshold_conductance")
def epsg_train_threshold(
    model: str,
    rate: float,
    dur: float = DUR,
    node: int = NODE,
    v0: float = V0,
    model_kw: dict[str, Any] | None = None,
    rel_tol: float = REL_TOL,
    guess: float = EPSG_GUESS,
    ceiling: float = EPSG_CEILING,
) -> float:
    """Finds the smallest EPSG train, at one rate, that makes `node` spike.

    The events are epsg_train(rate, dur) at the soma, all of one peak
    conductance (the waveform of the Events stimulus, rise and decay
    0.1 and 0.18 ms, reversal 0 mV). Near resonance the cell can fire in
    several ranges of the conductance; this is the lower edge of the lowest
    one at least 0.1% wide. Narrower ranges can exist below it and are left
    out on purpose, and a range almost exactly 0.1% wide can tip either way,
    so the threshold can step from one rate to the next
    (_bisect.lowest_crossing).

    Args:
        model: "multi" or "two".
        rate: Events per second.
        dur: Train length [ms].
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        model_kw: Further model keywords, e.g. mem or max_step.
        rel_tol: The relative tolerance of the threshold; above 1e-4 it
            acts as 1e-4. A smaller one can decide whether a range about
            0.1% wide counts, and so which range is found.
        guess: The first peak conductance tried [nS].
        ceiling: The largest peak conductance worth trying [nS].

    Returns:
        The threshold peak conductance per event [nS], or inf if no range
        at least 0.1% wide is found up to `ceiling`, also where narrower
        ones fire.

    Raises:
        ValueError: If rate, dur, rel_tol or guess is not positive and
            finite, or ceiling is nan.
        _bisect.FiresWithoutInputError: If the cell fires with no input.
    """
    _bisect.check_positive("rate", rate)
    _bisect.check_positive("dur", dur)
    events = epsg_train(rate, dur)
    t_end = events[-1].t + TAIL
    syn = synaptic.SynParams(t_end=t_end, events=events)
    kw = model_kw or {}

    run = (model, "Events", START, t_end)
    return _threshold(run, (node, t_end, v0, syn), kw, guess, ceiling, rel_tol)


def _call(task: tuple[Callable[..., Any], str, float, dict[str, Any]]) -> Any:
    """Runs fn(model, f, **kw); module-level so workers can import it."""
    fn, model, f, kw = task
    return fn(model, f, **kw)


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


@_deprecate.renamed("resonance.best_frequency")
def scan(
    fn: Callable[..., float | complex],
    model: str,
    freqs: tuple[float, ...] | np.ndarray,
    maximum: bool,
    kw: dict[str, Any] | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    key: Callable[[Any], float] = float,
    n_fine: int = N_FINE,
) -> dict[str, Any]:
    """Finds the frequency that extremises fn(model, f), in two passes.

    A coarse pass over `freqs`, then `n_fine` points between the
    extremum's two neighbours, and the vertex of a parabola over the five
    points around the best.

    Args:
        fn: impedance, sine_threshold or epsg_train_threshold.
        model: "multi" or "two".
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
        n_fine: Points of the second pass, between the extremum's
            neighbours; the middle one is already known, so 1 skips it.

    Returns:
        dict(f_best, value, at_edge, freqs, values): the extremum's
        frequency (the vertex) and value there (the best run's), whether
        it sits at an end of `freqs` (then f_best is that end and no
        second pass ran), and every run, sorted by frequency (values
        are fn's results). If no run has a finite key (nothing fired
        at any frequency), f_best is nan and at_edge True.

    Raises:
        ValueError: If freqs is empty, falls anywhere or is not finite,
            or n_fine is not a whole number >= 0.
    """
    kw = kw or {}
    freqs = np.asarray(freqs, dtype=float)
    _checks.check_all_finite("freqs", freqs)  # before the first run
    _checks.check_increasing("freqs", freqs)
    n_fine = _checks.count("n_fine", n_fine, 0)

    def run(fs: np.ndarray) -> list[Any]:
        tasks = [(fn, model, float(f), kw) for f in fs]
        return _parallel.map_tasks(_call, tasks, workers, executor)

    def numbers(vals: list[Any]) -> np.ndarray:
        y = np.array([key(v) for v in vals], dtype=float)
        return np.where(np.isfinite(y), y, np.nan)

    vals = run(freqs)
    y = numbers(vals)
    if np.isnan(y).all():  # nothing fired anywhere, say
        return {
            "f_best": float("nan"),
            "value": vals[0],
            "at_edge": True,
            "freqs": [float(f) for f in freqs],
            "values": vals,
        }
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
    return {
        "f_best": f_best,
        "value": vals[i],
        "at_edge": at_edge,
        "freqs": [float(f) for f in freqs],
        "values": vals,
    }


def _dip(r: dict[str, Any]) -> dict[str, Any]:
    """Returns scan's result for a threshold curve, with its dip."""
    th = [float(v) for v in r["values"]]
    dip = th[0] / float(r["value"])
    # a lowest-frequency threshold that is inf (nothing fired up to the
    # ceiling) is no reference to measure a dip against
    ok = math.isfinite(dip) and not r["at_edge"]
    return {
        "f_best": r["f_best"],
        "threshold": float(r["value"]),
        "dip": dip,
        "resonant": ok and dip > MIN_RATIO,
        "at_edge": r["at_edge"],
        "freqs": r["freqs"],
        "thresholds": th,
    }


@_deprecate.renamed("resonance.subthreshold_resonance_scan")
def subthreshold(
    model: str,
    freqs: tuple[float, ...] | np.ndarray = IMPEDANCE_FREQS,
    model_kw: dict[str, Any] | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    **impedance_kw: Any,
) -> dict[str, Any]:
    """Measures the soma's resonance: where |Z| peaks, and how sharply.

    Q is the peak |Z| over |Z| at the lowest frequency of `freqs` (20 Hz
    by default, so it is not over the DC input resistance the paper uses;
    the slow gates, Ih and KLT inactivation, lower |Z| there a little
    below it). Resonance needs an interior peak with Q > MIN_RATIO; a
    passive low-pass membrane peaks at the lowest frequency, and one
    that is flat has a Q of 1.

    Args:
        model: "multi" or "two".
        freqs: The coarse frequencies, increasing [Hz].
        model_kw: Further model keywords (see impedance).
        workers: Processes (see scan).
        executor: An existing process pool.
        n_fine: Points of the second pass (see scan).
        **impedance_kw: amp, settle, cycles or v0 for impedance().

    Returns:
        dict(f_res, z_peak, q, z_low, f_low, resonant, freqs, z, phase):
        f_res and z_peak [MOhm] (nan unless resonant), Q, |Z| at f_low,
        and the curve (|Z| in MOhm, phase in degrees).
    """
    r = scan(
        impedance,
        model,
        freqs,
        True,
        {"model_kw": model_kw, **impedance_kw},
        workers,
        executor,
        key=abs,
        n_fine=n_fine,
    )
    z = np.array([abs(v) for v in r["values"]])
    q = float(np.nanmax(z) / z[0])
    resonant = not r["at_edge"] and q > MIN_RATIO
    nan = float("nan")
    return {
        "f_res": r["f_best"] if resonant else nan,
        "z_peak": float(abs(r["value"])) if resonant else nan,
        "q": q,
        "z_low": float(z[0]),
        "f_low": r["freqs"][0],
        "resonant": resonant,
        "freqs": r["freqs"],
        "z": [float(v) for v in z],
        "phase": [float(np.degrees(np.angle(v))) for v in r["values"]],
    }


@_deprecate.renamed("resonance.spike_resonance_scan")
def spike_resonance(
    model: str,
    freqs: tuple[float, ...] | np.ndarray = SINE_FREQS,
    model_kw: dict[str, Any] | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    **threshold_kw: Any,
) -> dict[str, Any]:
    """Finds the sine frequency with the lowest firing threshold.

    Args:
        model: "multi" or "two".
        freqs: The coarse frequencies, increasing [Hz].
        model_kw: Further model keywords (see sine_threshold).
        workers: Processes (see scan).
        executor: An existing process pool.
        n_fine: Points of the second pass (see scan).
        **threshold_kw: dur, node, v0, rel_tol, guess or ceiling.

    Returns:
        dict(f_best, threshold, dip, resonant, at_edge, freqs,
        thresholds): the frequency of the lowest threshold (a parabola's
        vertex), that threshold [pA], the threshold at the lowest
        frequency over it (the dip), whether the minimum is interior
        with a finite dip above MIN_RATIO, and the curve.
    """
    r = scan(
        sine_threshold,
        model,
        freqs,
        False,
        {"model_kw": model_kw, **threshold_kw},
        workers,
        executor,
        n_fine=n_fine,
    )
    return _dip(r)


@_deprecate.renamed("resonance.epsg_resonance_scan")
def epsg_resonance(
    model: str,
    rates: tuple[float, ...] | np.ndarray = EPSG_RATES,
    model_kw: dict[str, Any] | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    **threshold_kw: Any,
) -> dict[str, Any]:
    """Finds the EPSG-train rate with the lowest firing threshold.

    Args:
        model: "multi" or "two".
        rates: The coarse rates, increasing [Hz].
        model_kw: Further model keywords (see epsg_train_threshold).
        workers: Processes (see scan).
        executor: An existing process pool.
        n_fine: Points of the second pass (see scan).
        **threshold_kw: dur, node, v0, rel_tol, guess or ceiling.

    Returns:
        dict(f_best, threshold, dip, resonant, at_edge, freqs,
        thresholds): the rate of the lowest threshold (a parabola's
        vertex), that threshold [nS per event], the threshold at the
        lowest rate over it (the dip), whether the minimum is interior
        with a finite dip above MIN_RATIO, and the curve.
    """
    r = scan(
        epsg_train_threshold,
        model,
        rates,
        False,
        {"model_kw": model_kw, **threshold_kw},
        workers,
        executor,
        n_fine=n_fine,
    )
    return _dip(r)


# The new API (plan row 15a): the functions above under new names, taking a
# models.Multi or models.Two; each computes what its old function does.


class Scan(NamedTuple):
    """best_frequency's result: scan()'s dict as fields."""

    f_best: float  # the extremum's frequency, a parabola's vertex [Hz]
    value: Any  # fn's result at the best run
    at_edge: bool  # the extremum is at an end of the coarse frequencies
    freqs: list[float]  # every run's frequency, increasing [Hz]
    values: list[Any]  # fn's result for each


class SubthresholdResonance(NamedTuple):
    """subthreshold_resonance_scan's result: subthreshold()'s dict."""

    f_res: float  # [Hz]; nan unless resonant
    z_peak: float  # [MOhm]; nan unless resonant
    q: float  # the peak |Z| over |Z| at f_low
    z_low: float  # [MOhm]
    f_low: float  # the lowest frequency [Hz]
    resonant: bool
    freqs: list[float]  # [Hz]
    z: list[float]  # |Z| [MOhm]
    phase: list[float]  # [deg]


class ThresholdResonance(NamedTuple):
    """spike_resonance_scan's and epsg_resonance_scan's result."""

    f_best: float  # the frequency or rate of the lowest threshold [Hz]
    threshold: float  # there [pA for spike, nS per event for epsg]
    dip: float  # the threshold at the lowest frequency over it
    resonant: bool
    at_edge: bool
    freqs: list[float]  # [Hz]
    thresholds: list[float]


def impedance_times(
    f: float, *, settle: float = SETTLE, cycles: int = CYCLES
) -> np.ndarray:
    """The times of soma_impedance's analysed samples [ms]: sample_times()."""
    return sample_times(f, settle, cycles)


def soma_impedance(
    cell: models.Cell,
    f: float,
    *,
    amp: float = AMP,
    settle: float = SETTLE,
    cycles: int = CYCLES,
) -> complex:
    """The soma's impedance at f [MOhm]: impedance() on cell.

    One run; see impedance() for the arguments and the errors.
    """
    model, v0, node, kw = models._resolve(cell)
    return impedance(model, f, amp, settle, cycles, v0, kw, node=node)


def sine_threshold_current(
    cell: models.Cell,
    f: float,
    *,
    dur: float = DUR,
    rel_tol: float = REL_TOL,
    guess: float = SINE_GUESS,
    ceiling: float = SINE_CEILING,
) -> float:
    """The smallest rectified-sine train that fires [pA]: sine_threshold().

    Searches; the spike is cell.node rising FACTOR mV above the soma. Firing
    ranges narrower than 0.1% can exist below the value and are left out.
    See sine_threshold() for that, the arguments, inf and the errors.
    """
    model, v0, node, kw = models._resolve(cell)
    return sine_threshold(model, f, dur, node, v0, kw, rel_tol, guess, ceiling)


def epsg_train_events(
    rate: float, *, dur: float = DUR, input_node: int = 1
) -> tuple[synaptic.Event, ...]:
    """An EPSG train of 1 nS events every 1/rate from START: epsg_train().

    input_node is the compartment every event enters (epsg_train's node).
    """
    return epsg_train(rate, dur, input_node)


def epsg_train_threshold_conductance(
    cell: models.Cell,
    rate: float,
    *,
    dur: float = DUR,
    rel_tol: float = REL_TOL,
    guess: float = EPSG_GUESS,
    ceiling: float = EPSG_CEILING,
) -> float:
    """The smallest EPSG train at one rate that fires [nS per event].

    epsg_train_threshold() on cell: searches; the spike is cell.node
    rising FACTOR mV above the soma. Firing ranges narrower than 0.1% can
    exist below the value and are left out; see it for that, the
    arguments, inf and the errors.
    """
    model, v0, node, kw = models._resolve(cell)
    return epsg_train_threshold(
        model, rate, dur, node, v0, kw, rel_tol, guess, ceiling
    )


# what best_frequency runs for the functions it names, so that the cell is
# resolved, and warns, once (#317) and not for each frequency
_ON_MODEL: tuple[tuple[Callable[..., Any], Callable[..., Any]], ...] = (
    (soma_impedance, impedance),
    (sine_threshold_current, sine_threshold),
    (epsg_train_threshold_conductance, epsg_train_threshold),
)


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
    """The frequency that extremises `fn(cell, f, **kw)`: scan() on cell.

    fn is soma_impedance, sine_threshold_current or
    epsg_train_threshold_conductance (key=abs for the impedance); see
    scan() for the rest.
    """
    on: Any = cell
    # by identity: a callback need not be hashable
    on_model = next((m for c, m in _ON_MODEL if fn is c), None)
    if on_model is not None:
        fn = on_model
        on, v0, node, model_kw = models._resolve(cell)
        # dict() refuses a kw that sets one of these, as the cell does
        kw = dict(v0=v0, node=node, model_kw=model_kw, **(kw or {}))
    return Scan(
        **scan(fn, on, freqs, maximum, kw, workers, executor, key, n_fine)
    )


def _resonance(
    fn: Callable[..., dict[str, Any]],
    result: type[SubthresholdResonance] | type[ThresholdResonance],
    cell: models.Cell,
    freqs: tuple[float, ...] | np.ndarray | None,
    workers: int | None,
    executor: futures.Executor | None,
    n_fine: int,
    kw: dict[str, Any],
) -> Any:
    """Runs fn (subthreshold, spike_resonance or epsg_resonance) on cell."""
    model, v0, node, model_kw = models._resolve(cell)
    grid = () if freqs is None else (freqs,)
    r = fn(
        model,
        *grid,
        model_kw=model_kw,
        workers=workers,
        executor=executor,
        n_fine=n_fine,
        v0=v0,
        node=node,
        **kw,
    )
    return result(**r)


def subthreshold_resonance_scan(
    cell: models.Cell,
    *,
    freqs: tuple[float, ...] | np.ndarray | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    **kw: Any,
) -> SubthresholdResonance:
    """Where the soma's `|Z|` peaks, and how sharply: subthreshold() on cell.

    Scans (many runs, in parallel). freqs None is IMPEDANCE_FREQS; kw:
    amp, settle, cycles. See subthreshold() for the rest.
    """
    return _resonance(
        subthreshold,
        SubthresholdResonance,
        cell,
        freqs,
        workers,
        executor,
        n_fine,
        kw,
    )


def spike_resonance_scan(
    cell: models.Cell,
    *,
    freqs: tuple[float, ...] | np.ndarray | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    **kw: Any,
) -> ThresholdResonance:
    """The sine frequency with the lowest firing threshold [pA].

    spike_resonance() on cell: scans (many searches, in parallel); the
    spike is cell.node rising FACTOR mV above the soma. freqs None is
    SINE_FREQS; kw: dur, rel_tol, guess, ceiling.
    """
    return _resonance(
        spike_resonance,
        ThresholdResonance,
        cell,
        freqs,
        workers,
        executor,
        n_fine,
        kw,
    )


def epsg_resonance_scan(
    cell: models.Cell,
    *,
    freqs: tuple[float, ...] | np.ndarray | None = None,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    n_fine: int = N_FINE,
    **kw: Any,
) -> ThresholdResonance:
    """The EPSG-train rate with the lowest firing threshold [nS per event].

    epsg_resonance() on cell: scans (many searches, in parallel); the
    spike is cell.node rising FACTOR mV above the soma. freqs (the rates)
    None is EPSG_RATES; kw: dur, rel_tol, guess, ceiling.
    """
    return _resonance(
        epsg_resonance,
        ThresholdResonance,
        cell,
        freqs,
        workers,
        executor,
        n_fine,
        kw,
    )
