"""Somatic action potential size, measured the way Scott et al 2005 did.

Scott, Mathews & Golding 2005 (J Neurosci 25:7887): spikes evoked by 100 ms
somatic current steps, amplitude measured "relative to the inflection point".
Mature MSO neurons: 17 +/- 2 mV, 5-15 mV near threshold and graded with the
stimulus; dendrotoxin (Kv1/KLT block) raised it from 15 to 37 mV (P20-21).

MSO neurons fire once, at step onset, while the membrane is still charging at
tens of mV/ms. So a fixed dV/dt criterion latches onto the charging, and the
inflection is taken instead as the peak of d2V/dt2 on the soma, searched after
the charging transient and shortly before the axonal spike.

A step fires when the axon rises `criterion` above the soma: 10 mV (FACTOR) by
default, or coincidence.Relative(f), a fraction f of the model's spike height
(coincidence.spike_height, measured with a coincident EPSG pair on the same
membrane).
"""

from typing import Any, NamedTuple

import numpy as np
from scipy import interpolate

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _deprecate,
    _dispatch,
    _fast,
    coincidence,
    models,
    multi,
    synaptic,
)

START, STOP, T_END = _common.START, 105.0, 110.0
FACTOR = _common.FACTOR  # spike = axon rises this far above soma
CHARGING = 0.15  # ms after step onset excluded from the inflection search
LOOKBACK = 0.5  # ms before the spike-detection time searched for the takeoff
# Smallest d2V/dt2 at the inflection [mV/ms^2] that counts as a distinct one.
# Set from the multi and two models' scan of step size (issue #38): the peak is
# 0-11 up to 1.25x rheobase (concave throughout, the smooth hump), 60-66 at
# 1.3x, 105-129 at 1.35x, 240-327 at 1.5x and 1600-1950 at 3x. 100 sits between
# 1.3x and 1.35x, 2.4x below the weakest published point (two, 1.5x).
D2_MIN = 100.0
# _sharpest() fits seven samples only if no two are closer than this times the
# widest gap between neighbours: a closer pair turns the solver's error into a
# wild polynomial. In the published spikes the smallest ratio is 0.66.
MIN_GAP = 0.01


def _merge_kw(
    mem: multi.Membrane | None, model_kw: dict[str, Any] | None
) -> dict[str, Any]:
    """Folds the `mem` shorthand into the model keywords.

    Args:
        mem: Channel overrides from multi.membrane(), or None. A
            shorthand for model_kw={"mem": mem}.
        model_kw: Further model keywords, or None.

    Returns:
        A new dict of the model keywords, with mem among them if given.

    Raises:
        ValueError: If mem is given both as `mem` and in model_kw.
    """
    kw = dict(model_kw or {})
    if mem is not None:
        if kw.get("mem") is not None:
            raise ValueError(
                "mem is given twice: as mem= and in model_kw; use one"
            )
        kw["mem"] = mem
    return kw


def _factor(
    criterion: coincidence.Criterion,
    model: str,
    node: int,
    v0: float,
    model_kw: dict[str, Any],
) -> float:
    """Resolves a criterion to mV, a Relative one on this configuration."""
    return coincidence.resolve_criterion(
        criterion, model, node, v0, model_kw=model_kw
    )


def _run_args(
    I: float, events: synaptic.EventsLike | None
) -> tuple[tuple[Any, ...], float, synaptic.SynParams | None]:
    """Returns the stimulus arguments of one run: the step, or the events.

    Returns:
        (stim, start, stop), I and syn for _dispatch: the 100 ms step of
        amplitude I, or, with events, the "Events" stimulus of
        events scaled by I (events as in coincidence.threshold(), with
        delay 0), run for T_END ms.

    Raises:
        ValueError: If I is not finite, or the models would refuse the
            events (here, before a Relative criterion's runs).
    """
    _checks.check_finite(I=I)
    if events is None:
        return ("step", START, STOP), I, None
    syn = synaptic.event_syn(synaptic.as_source(events), 0.0, I, T_END)
    synaptic.check_events(syn.events, None, T_END)
    return ("Events", 0.0, 0.0), 1.0, syn


@_deprecate.renamed("somatic.step_fires")
def fires(
    model: str,
    I: float,
    node: int = 3,
    v0: float = -68.0,
    mem: multi.Membrane | None = None,
    *,
    criterion: coincidence.Criterion = FACTOR,
    model_kw: dict[str, Any] | None = None,
    events: synaptic.EventsLike | None = None,
) -> bool:
    """Returns whether a 100 ms somatic step makes compartment `node` spike.

    Args:
        model: "multi" or "two".
        I: Step amplitude [pA].
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        mem: Channel overrides from multi.membrane(), or None. A
            shorthand for model_kw={"mem": mem}.
        criterion: The spike criterion: axon - soma [mV], or a
            coincidence.Relative fraction of the spike height.
        model_kw: Further model keywords, as in coincidence.threshold():
            mode, morph, model_type, max_step, or r1/tau_est for "two"
            (Goldwyn 2019: v0=-58, r1=8.5, tau_est=0.34, gKHT=0).
        events: Drive the cell with an event list instead of the step
            (an event tuple, or a source called with delay 0: see
            coincidence.threshold()), its peaks scaled by `I`: a train
            of EPSGs over the run's 110 ms, say. I is then a scale, not
            a current.

    Returns:
        True if it spikes.

    Raises:
        ValueError: If mem is given both as `mem` and in model_kw, or I
            is not finite.
    """
    kw = _merge_kw(mem, model_kw)
    (stim, start, stop), amp, syn = _run_args(I, events)
    return _dispatch.spikes(
        model,
        stim,
        start,
        stop,
        amp,
        node,
        T_END,
        v0,
        1,
        syn,
        factor=_factor(criterion, model, node, v0, kw),
        **kw,
    )


@_deprecate.renamed("somatic.step_response")
def response(
    model: str,
    I: float,
    node: int = 3,
    v0: float = -68.0,
    mem: multi.Membrane | None = None,
    *,
    criterion: coincidence.Criterion = FACTOR,
    model_kw: dict[str, Any] | None = None,
    events: synaptic.EventsLike | None = None,
    _check_quiet: bool = False,
) -> tuple[bool, float]:
    """Runs a 100 ms somatic step like fires(), and says how close it came.

    Args:
        model: "multi" or "two".
        I: Step amplitude [pA].
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        mem: Channel overrides from multi.membrane(), or None. A
            shorthand for model_kw={"mem": mem}.
        criterion: The spike criterion (see fires()).
        model_kw: Further model keywords (see fires()).
        events: An event list to run instead of the step (see fires()).
        _check_quiet: Private, for rheobase()'s probes: see
            _dispatch.response.

    Returns:
        (spiked, peak): fires()'s answer, and the largest axon - soma of
        the run [mV] (about the criterion if it spiked). A spike before
        the input starts counts in peak, not in spiked (#280).

    Raises:
        ValueError: If mem is given both as `mem` and in model_kw, or I
            is not finite.
    """
    kw = _merge_kw(mem, model_kw)
    (stim, start, stop), amp, syn = _run_args(I, events)
    return _dispatch.response(
        model,
        stim,
        start,
        stop,
        amp,
        node,
        T_END,
        v0,
        1,
        syn,
        factor=_factor(criterion, model, node, v0, kw),
        check_quiet=_check_quiet,
        **kw,
    )


@_deprecate.renamed("somatic.rheobase_current")
def rheobase(
    model: str,
    node: int = 3,
    v0: float = -68.0,
    mem: multi.Membrane | None = None,
    rel_tol: float = 1e-4,
    guess: float = 2000.0,
    *,
    criterion: coincidence.Criterion = FACTOR,
    model_kw: dict[str, Any] | None = None,
    events: synaptic.EventsLike | None = None,
) -> float:
    """Finds the smallest 100 ms somatic step that fires.

    By the predictive search (_bisect.smallest_crossing), as for the EPSG
    thresholds: in the multi and two models the step's peak axon - soma
    rises smoothly through the criterion (9.96 mV at 0.9999 rheobase,
    10.02 at 1.00005), so a few runs below it predict where it lies,
    10-11 runs instead of bisection's 15 (issue #19). With KLT blocked the
    response is all or none (0.3 mV just below rheobase, a 15 mV spike
    just above): no prediction lands inside the bracket and the search,
    halving down from `guess` (descent 2), makes exactly bisection's runs.

    Args:
        model: "multi" or "two".
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        mem: Channel overrides from multi.membrane(), or None. A
            shorthand for model_kw={"mem": mem}.
        rel_tol: The relative tolerance.
        guess: The first amplitude tried [pA].
        criterion: The spike criterion (see fires()).
        model_kw: Further model keywords (see fires()).
        events: An event list (see fires()): the search then finds the
            smallest scale of its peaks that fires, an EPSG train's
            rheobase in the sense of "how much synaptic drive". `guess`
            and the ceiling (1e6) are then in that scale's units: pass a
            guess near the answer (the default 2000 suits pA).

    Returns:
        The rheobase [pA], or inf if nothing up to 1e6 pA fires; with
        events, the scale of the list (inf above 1e6).

    Raises:
        _bisect.FiresWithoutInputError: If the cell fires with no input.
        ValueError: If rel_tol or guess is not > 0 and finite, or if mem
            is given both as `mem` and in model_kw.
    """
    _bisect.check_positive("rel_tol", rel_tol)
    _bisect.check_positive("guess", guess)
    kw = _merge_kw(mem, model_kw)
    coincidence._check_source(coincidence._source(events), T_END)
    factor = _factor(criterion, model, node, v0, kw)
    ceiling = 1e6
    try:
        # native mode: the step search whole in Rust, its runs set up once
        search = None
        if events is None and not guess > ceiling:
            (stim, start, stop), amp, _ = _run_args(guess, None)
            search = _dispatch.search(
                model,
                stim,
                start,
                stop,
                amp,
                node,
                T_END,
                v0,
                1,
                factor=factor,
                **kw,
            )
        if search is not None:
            return search(guess, ceiling, rel_tol, descent=2.0)
        return _bisect.smallest_crossing(
            lambda I: response(
                model,
                I,
                node,
                v0,
                criterion=factor,
                model_kw=kw,
                events=events,
                # a source's first onset may move with I; the step's does not
                _check_quiet=events is not None,
            ),
            guess,
            ceiling,
            rel_tol,
            factor,
            descent=2.0,
        )
    except _bisect.FiresWithoutInputError as e:
        extra = sorted(k for k in kw if k != "mem")
        config = _dispatch.describe(
            model,
            node,
            v0,
            kw.get("mem"),
            kw.get("morph"),
            **({"model_kw": extra} if extra else {}),
            **({} if events is None else {"events": True}),
        )
        raise _bisect.FiresWithoutInputError(
            f"somatic.rheobase({config}): {e}"
        ) from e


def _spline(
    t: np.ndarray, v: np.ndarray, grid: np.ndarray, mode: str | None
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates the not-a-knot cubic spline through (t, v) on `grid`.

    scipy's CubicSpline, or in native mode the crate's port
    (msoaxon_fast.cubic_spline: equal to it to rel 1e-12 and, on linux
    x86_64, to the bit on the solver's samples).

    Returns:
        (V, d2V/dt2) on the grid.
    """
    if _fast.effective(mode) == "native":
        V, d2 = _fast._ext.cubic_spline(t, v, grid, [0, 2])
        return V, d2
    spline = interpolate.CubicSpline(t, v)
    return spline(grid), spline(grid, 2)


def _sharpest(
    t: np.ndarray,
    v: np.ndarray,
    d2: np.ndarray,
    near: float,
    window: tuple[float, float],
) -> tuple[float, float] | None:
    """Finds where d2V/dt2 peaks, between the samples and not at one.

    The spline's d2V/dt2 is linear between samples, so its own peak is always
    at a sample. This takes the polynomial of degree 6 through the sharpest
    sample and the three on each side, and solves for d3V/dt3 = 0 between
    that sample's neighbours.

    Args:
        t: The sample times [ms], strictly increasing.
        v: The soma's voltage there [mV].
        d2: The spline's d2V/dt2 there [mV/ms^2].
        near: The peak's time on the 1 us grid [ms].
        window: The first and last time [ms] the peak may lie at.

    Returns:
        (time [ms], V [mV]) of the peak. None where the polynomial does not
        settle it, and near is the answer: fewer than three samples on a
        side, two samples much closer together than the rest, the step's
        onset or end among the seven, not exactly one root, or a root
        outside the window.
    """
    # the grid's pick is within one grid step of the sharpest sample
    k = int(np.argmax(np.where(np.abs(t - near) < 0.002, d2, -np.inf)))
    if k < 3 or k + 4 > len(t):
        return None
    i = slice(k - 3, k + 4)
    gap = np.diff(t[i])
    if gap.min() < MIN_GAP * gap.max() or any(
        t[k - 3] < at < t[k + 3] for at in (START, STOP)
    ):
        return None
    fit = np.polynomial.Polynomial.fit(t[i] - t[k], v[i], 6)
    at = fit.deriv(3).roots()
    at = at[np.isreal(at)].real
    at = at[(at > t[k - 1] - t[k]) & (at < t[k + 1] - t[k])]
    if len(at) != 1 or not window[0] <= t[k] + at[0] <= window[1]:
        return None
    return float(t[k] + at[0]), float(fit(at[0]))


@_deprecate.renamed("somatic.ap_amplitude")
def spike_amplitude(
    model: str,
    I: float,
    node: int = 3,
    v0: float = -68.0,
    mem: multi.Membrane | None = None,
    *,
    criterion: coincidence.Criterion = FACTOR,
    model_kw: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Measures the somatic spike amplitude from the inflection point.

    The inflection exists only for part of the range of step sizes. In the
    multi and two models with the default criterion that is about 1.35x to 4.5x
    rheobase. Below it the soma is a smooth hump with no upstroke curvature
    (d2V/dt2 never rises above ~0 before the peak). Above it the axon crosses
    the criterion so early that the takeoff falls in the first CHARGING ms,
    which the search skips, and the picker would land on the upstroke next to
    the peak. In both cases the step still fires, so the result is not None,
    but `distinct` is False and the inflection fields are None instead of a
    number from the wrong feature. The limits move with the membrane and the
    criterion: with KLT removed the inflection stays distinct up to 10x.

    The inflection is where the second derivative of the soma's voltage
    peaks. A cubic spline through the solver's own samples, evaluated on a
    1 us grid, finds the peak and decides whether it is distinct; _sharpest()
    then places it between the samples, or leaves it on the grid where they
    do not settle it (at very loose tolerances). The soma rises
    by up to 0.5 mV per us there, so a pick on the grid itself was up to 0.2 mV
    off, and flipped by a whole step when the peak lay midway between two grid
    points. Differentiating
    a linear interpolant of the trace twice (the rule before issue #56) turns
    every solver step into a tooth of d2V/dt2 and the argmax into a lottery
    over the teeth, so a different platform's step placement moved a steep
    takeoff's amplitude by ~1 mV (issue #56).

    The inflection is distinct when all of these hold:
      - the d2V/dt2 peak in the search window is the largest before the
        spike peak, so the takeoff was not left out of the window;
      - that peak is not at either end of the window; and
      - it is at least D2_MIN, a real convex takeoff.

    Args:
        model: "multi" or "two".
        I: Step amplitude [pA].
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        mem: Channel overrides from multi.membrane(), or None. A
            shorthand for model_kw={"mem": mem}.
        criterion: The spike criterion (see fires()); it also sets
            t_spike, which anchors the inflection search.
        model_kw: Further model keywords (see fires()); the finely
            sampled second run keeps its own max_step of 0.005 ms.

    Returns:
        dict(amplitude, distinct, peak_above_rest, t_spike, t_inflection,
        v_inflection, trace) in mV and ms, where trace = (t, x) is the
        finely sampled run up to 2 ms after the spike. `distinct` says
        whether the soma has an inflection; when it is False, amplitude,
        t_inflection and v_inflection are None, while peak_above_rest,
        t_spike and trace are still valid. None if the step doesn't fire.

    Raises:
        ValueError: If mem is given both as `mem` and in model_kw, or I
            is not finite.
    """
    _checks.check_finite(I=I)
    kw = _merge_kw(mem, model_kw)
    t0, _ = _dispatch.run_model(
        model,
        "step",
        START,
        STOP,
        I,
        node,
        T_END,
        v0,
        1,
        **{**kw, "stop_on_spike": _factor(criterion, model, node, v0, kw)},
    )
    ts = t0[-1]
    if ts >= T_END:
        return None
    t, x = _dispatch.run_model(
        model,
        "step",
        START,
        STOP,
        I,
        node,
        ts + 2.0,
        v0,
        1,
        **{**kw, "max_step": 0.005},
    )
    grid = np.arange(START + 0.001, ts + 2.0, 0.001)
    keep = (t > START) & np.r_[True, np.diff(t) > 0]
    tk, vk = t[keep], x[keep, 0]
    V, d2 = _spline(tk, vk, np.r_[grid, tk], kw.get("mode"))
    V, d2, d2k = V[: len(grid)], d2[: len(grid)], d2[len(grid) :]
    i_pk = int(np.argmax(np.where(grid > ts - 0.3, V, -np.inf)))
    lo = max(START + CHARGING, ts - LOOKBACK)
    win = np.flatnonzero((grid >= lo) & (np.arange(len(grid)) < i_pk))
    result = {
        "amplitude": None,
        "distinct": False,
        "peak_above_rest": V[i_pk] - v0,
        "t_spike": ts,
        "t_inflection": None,
        "v_inflection": None,
        "trace": (t, x),
    }
    if win.size == 0:
        return result
    i_inf = win[np.argmax(d2[win])]
    before_peak = np.arange(len(grid)) < i_pk
    i_takeoff = np.argmax(np.where(before_peak, d2, -np.inf))
    if (
        i_takeoff != i_inf  # the sharpest curvature precedes the window
        or i_inf in (win[0], win[-1])
        or d2[i_inf] < D2_MIN
    ):
        return result
    window = grid[win[0]], grid[win[-1]]
    t_inf, v_inf = _sharpest(tk, vk, d2k, grid[i_inf], window) or (
        grid[i_inf],
        V[i_inf],
    )
    result.update(
        amplitude=V[i_pk] - v_inf,
        distinct=True,
        t_inflection=t_inf,
        v_inflection=v_inf,
    )
    return result


# The new API (plan row 15a): the functions above under new names, taking a
# models.Multi or models.Two; each computes what its old function does.


class Response(NamedTuple):
    """step_response's result."""

    spiked: bool
    peak: float  # the run's largest axon - soma [mV]


def step_fires(
    cell: models.Cell,
    amp: float,
    *,
    criterion: coincidence.Criterion = FACTOR,
    events: synaptic.EventsLike | None = None,
) -> bool:
    """Whether a 100 ms somatic step of amp [pA] spikes: fires() on cell.

    One run. criterion and events as in fires(); with events, amp scales
    their peaks.
    """
    model, v0, node, kw = models._args(cell)
    return fires(
        model, amp, node, v0, criterion=criterion, model_kw=kw, events=events
    )


def step_response(
    cell: models.Cell,
    amp: float,
    *,
    criterion: coincidence.Criterion = FACTOR,
    events: synaptic.EventsLike | None = None,
) -> Response:
    """step_fires(), and how close the run came: response() on cell."""
    model, v0, node, kw = models._args(cell)
    return Response(
        *response(
            model,
            amp,
            node,
            v0,
            criterion=criterion,
            model_kw=kw,
            events=events,
        )
    )


class SpikeAmplitude(NamedTuple):
    """ap_amplitude's result: spike_amplitude's dict as fields [mV, ms]."""

    amplitude: float | None
    distinct: bool
    peak_above_rest: float
    t_spike: float
    t_inflection: float | None
    v_inflection: float | None
    trace: tuple[np.ndarray, np.ndarray] | None  # with_trace=True only


def rheobase_current(
    cell: models.Cell,
    *,
    criterion: coincidence.Criterion = FACTOR,
    rel_tol: float = 1e-4,
    guess: float = 2000.0,
    events: synaptic.EventsLike | None = None,
) -> float:
    """The smallest 100 ms somatic step that fires [pA]: rheobase() on cell.

    Searches (seconds, not one run); see rheobase() for the arguments,
    inf and the errors.
    """
    model, v0, node, kw = models._args(cell)
    return rheobase(
        model,
        node,
        v0,
        None,
        rel_tol,
        guess,
        criterion=criterion,
        model_kw=kw,
        events=events,
    )


def ap_amplitude(
    cell: models.Cell,
    amp: float,
    *,
    criterion: coincidence.Criterion = FACTOR,
    with_trace: bool = False,
) -> SpikeAmplitude | None:
    """The somatic spike's amplitude from its inflection: spike_amplitude().

    Args:
        cell: The model.
        amp: Step amplitude [pA].
        criterion: The spike criterion (see fires()).
        with_trace: Keep the finely sampled run (t, x) in `trace`.

    Returns:
        spike_amplitude()'s fields, trace None unless with_trace; None if
        the step does not fire.
    """
    model, v0, node, kw = models._args(cell)
    r = spike_amplitude(model, amp, node, v0, criterion=criterion, model_kw=kw)
    if r is None:
        return None
    return SpikeAmplitude(**{**r, "trace": r["trace"] if with_trace else None})
