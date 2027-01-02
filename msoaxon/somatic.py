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
(coincidence.axon_spike_height, measured with a coincident EPSG pair on the same
membrane).
"""

import inspect
import math
from typing import Any, NamedTuple

import numpy as np

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _dispatch,
    _fast,
    _keywords,
    _namespaces,
    _solve,
    coincidence,
    models,
    synaptic,
)

START, STOP, T_END = _common.START, 105.0, 110.0
FACTOR = coincidence.FACTOR  # spike = axon rises this far above soma
CHARGING = 0.15  # ms after step onset excluded from the inflection search
LOOKBACK = 0.5  # ms before the spike-detection time searched for the takeoff
# Smallest d2V/dt2 at the inflection [mV/ms^2] that counts as a distinct one.
# Set from the multi and two models' scan of step size (issue #38). The peak
# (multi, two) is below 10 up to 1.25x rheobase (concave throughout, the smooth
# hump), then 60 and 45 at 1.3x, 120 and 84 at 1.35x, 180 and 122 at 1.4x, 305
# and 199 at 1.5x, 1902 and 1421 at 3x. 100 is passed near 1.35x, 2x below the
# weakest published point (two, 1.5x).
D2_MIN = 100.0
# _sharpest() fits seven samples only if no two are closer than this times the
# widest gap between neighbours: a closer pair turns the solver's error into a
# wild polynomial. In the published spikes the smallest ratio is 0.66.
MIN_GAP = 0.01


def _factor(criterion: coincidence.Criterion, cell: models._Resolved) -> float:
    """Resolves a criterion to mV, a Relative one on this configuration."""
    return coincidence._resolve_criterion(criterion, cell)


def _run_args(
    I: float,
    events: synaptic.EventsLike | None,
    kept: tuple[Any, ...] = (),
) -> tuple[tuple[Any, ...], float, synaptic.SynParams | None]:
    """Returns the stimulus arguments of one run: the step, or the events.

    Returns:
        (stim, start, stop), I and syn for _dispatch: the 100 ms step of
        amplitude I, or, with events, the "Events" stimulus of
        events scaled by I (events as in coincidence.coincident_threshold(),
        with delay 0), run for T_END ms. kept: events that the run
        will have besides (a search's probe at zero: the protocol's, at
        no conductance, _dispatch.Stretch), so a source that gives no
        event at zero is no empty list there.

    Raises:
        ValueError: If I is not finite, or the models would refuse the
            events (here, before a Relative criterion's runs).
    """
    _checks.check_finite(amp=I)
    if events is None:
        return ("step", START, STOP), I, None
    syn = synaptic.event_syn(synaptic.as_source(events), 0.0, I, T_END)
    synaptic.check_events((*syn.events, *kept), None, T_END)
    return ("Events", 0.0, 0.0), 1.0, syn


@_checks.own
class Response(NamedTuple):
    """step_response's result.

    Attributes:
        spiked: Whether the run spiked by the criterion after its input
            started, as step_fires() says.
        peak: The run's largest axon - soma [mV], at the cell's node: about
            the criterion if it spiked, since the run stops there. A spike
            before the input counts here and not in spiked. For a Cell
            it is the largest rise of the node above its voltage at the
            start of the run. A Cell that already stands above the
            criterion when the input starts (it is not at rest) has no
            reliable spiked: the run watches for the node crossing the
            criterion, which it may never do again. peak is then the
            criterion or more at every input, and a search refuses
            such a cell.
    """

    spiked: bool
    peak: float


@_keywords.checked
def step_fires(
    cell: models.Cell,
    amp: float,
    *,
    criterion: coincidence.Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    max_step: float | None = None,
) -> bool:
    """Returns whether a 100 ms somatic step makes the cell's node spike.

    One run. The compartment compared with the soma is cell.node. In a
    msoaxon.Cell the node is compared with its own voltage at the start.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell. Its v0, node
            and options set the run.
        amp: Step amplitude [pA].
        criterion: The spike criterion [mV]: for a Multi and a Two axon -
            soma, 10 if left out; for a msoaxon.Cell its node above the
            voltage it had at the start of the run, 23.5 if left out. Or a
            coincidence.Relative fraction of the spike height.
        events: Drive the cell with an event list instead of the step
            (an event tuple, or a source called with delay 0: see
            coincidence.coincident_threshold()), its peaks scaled by
            `amp`: a train of EPSGs over the run's 110 ms, say. amp is
            then a scale, not a current. The time the events start matters: a
            default Multi is still settling early in a run, so events before the
            usual 5 ms can give another answer. membrane={"rebalance_rest":
            True} removes this (docs/events.md).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        True if it spikes once the input has started. A spike before
        that does not count (see Response).

    Raises:
        ValueError: If amp is not finite.
    """
    cell = models._enter(cell, fn="step_fires", run={"max_step": max_step})
    (stim, start, stop), amp, syn = _run_args(amp, events)
    return _dispatch.spikes(
        cell,
        stim,
        start,
        stop,
        amp,
        T_END,
        input_node=1,
        syn=syn,
        factor=_factor(criterion, cell),
    )


def _response(
    cell: models._Resolved,
    amp: float,
    criterion: coincidence.Criterion,
    events: synaptic.EventsLike | None,
    check_quiet: bool | _dispatch.Stretch,
    **own: _bisect.Own,
) -> tuple[bool, float]:
    """Runs step_response's run on a resolved cell.

    check_quiet is for rheobase_current's probes: see _dispatch.response;
    a _dispatch.Stretch with events, whose probes all check the stretch
    of the list as given, not of the list scaled by this probe's amp. So
    is own, its `_own`: the search this run is a probe of (_bisect.Own).
    """
    scale, kept = amp, ()
    protocol = type(check_quiet) is _dispatch.Stretch
    if protocol and amp == 0 and models._of(cell).silent_events:
        kept = check_quiet.inert  # response() adds them to this run
    (stim, start, stop), amp, syn = _run_args(amp, events, kept)
    if type(check_quiet) is _dispatch.Stretch:
        check_quiet = syn is None or check_quiet.of(syn.events, scale, T_END)
    return _dispatch.response(
        cell,
        stim,
        start,
        stop,
        amp,
        T_END,
        input_node=1,
        syn=syn,
        factor=_factor(criterion, cell),
        check_quiet=check_quiet,
        **own,
    )


@_keywords.checked
def step_response(
    cell: models.Cell,
    amp: float,
    *,
    criterion: coincidence.Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    max_step: float | None = None,
) -> Response:
    """Runs a 100 ms somatic step like step_fires(), and says how close it came.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        amp: Step amplitude [pA].
        criterion: The spike criterion (see step_fires()).
        events: An event list to run instead of the step (see
            step_fires()). The time the events start matters: a default Multi is
            still settling early in a run, so events before the usual 5 ms can
            give another answer. membrane={"rebalance_rest": True} removes this
            (docs/events.md).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        Response(spiked, peak): step_fires()'s answer, and the largest
        axon - soma of the run [mV] (about the criterion if it spiked).
        A spike before the input starts counts in peak, not in spiked
        (#280), for a Cell too: see Response.

    Raises:
        ValueError: If amp is not finite.
    """
    cell = models._enter(cell, fn="step_response", run={"max_step": max_step})
    return Response(*_response(cell, amp, criterion, events, False))


@_keywords.checked
def rheobase_current(
    cell: models.Cell,
    *,
    criterion: coincidence.Criterion = _common.FACTOR,
    rel_tol: float = 1e-4,
    guess: float = 2000.0,
    ceiling: float = 1e6,
    events: synaptic.EventsLike | None = None,
    max_step: float | None = None,
) -> float:
    """Finds the smallest 100 ms somatic step that fires [pA].

    By the predictive search (_bisect.smallest_crossing), as for the EPSG
    thresholds: in the multi and two models the step's peak axon - soma
    rises smoothly through the criterion (9.97 mV at 0.9999 rheobase and
    10.00 at 1.00005, where the run stops at the criterion), so a few runs
    below it predict where it lies,
    10-11 runs instead of bisection's 15 (issue #19). With KLT blocked the
    response is all or none (0.3 mV just below rheobase, a 15 mV spike
    just above): no prediction lands inside the bracket and the search,
    halving down from `guess` (descent 2), makes exactly bisection's runs.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        criterion: The spike criterion (see step_fires()).
        rel_tol: The relative tolerance.
        guess: The first amplitude tried [pA]; one above the ceiling
            starts the search there. Where no step from it up to the
            ceiling fires (from about 1e5 pA a step no longer spikes by
            the criterion), the search halves down from it too.
        ceiling: The largest step worth trying [pA]. With inf, a search
            that finds no spike ends where the solver fails, far outside
            any real input, and returns inf with
            msoaxon.SearchLimitWarning, as coincident_threshold() does
            (see there).
        events: An event list (see step_fires()): the search then finds
            the smallest scale of its peaks that fires, an EPSG train's
            rheobase in the sense of "how much synaptic drive". `guess`
            and `ceiling` are then in that scale's units: pass a
            guess near the answer (the default 2000 suits pA). The time the
            events start matters: a default Multi is still settling early in a
            run, so events before the usual 5 ms can give another answer.
            membrane={"rebalance_rest": True} removes this (docs/events.md).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The rheobase [pA], or inf if none is found: the search steps up
        from `guess` to `ceiling`, then halves down from it
        (up to ten times); with events, the scale of the list
        (inf above `ceiling`).

    Raises:
        ValueError: If the cell fires with no input.
        ValueError: If rel_tol or guess is not > 0 and finite, or ceiling
            is nan.
        RuntimeError: If the solver fails on a run: the message names the
            amplitude, and a ceiling below it is the way out. With
            ceiling=inf that is a warning instead, unless the run at the
            guess itself fails or a run spiked.
    """
    given, first_guess = cell, guess
    cell = models._enter(
        cell, fn="rheobase_current", run={"max_step": max_step}
    )
    _bisect.check_positive("rel_tol", rel_tol)
    _bisect.check_positive("guess", guess)
    _checks.check_finite_or_inf(ceiling=ceiling)
    source = coincidence._source(events)
    coincidence._check_source(source, T_END)
    factor = _factor(criterion, cell)
    guess = _bisect.start(guess, ceiling)
    # the search ends at its own solver failure (#429, #477): its runs are
    # marked as its own, and those in Python are kept
    own = _bisect.Own()
    # the stretch before the input, one for all probes (#430)
    stretch = _dispatch.Stretch()

    def respond(I: float) -> tuple[bool, float]:
        # a list's events are scaled by I; the step's onset is fixed
        quiet = events is not None and stretch
        return _response(cell, I, factor, events, quiet, _own=own)

    probes = _bisect.Probes(respond, own)

    def find(top: float, run: _bisect.Response | None = None) -> float:
        # top is the ceiling, or the guess after a failed search with none;
        # run: that search in Python over it (_dispatch.unbounded)
        if run is not None:  # with what Rust was given
            tol, level = own.rel_tol(rel_tol), own.level(factor)
            return _bisect.smallest_crossing(
                run, guess, top, tol, level, descent=2.0
            )
        # the step search whole in Rust, its runs set up once
        search = None
        if events is None and not guess > top:
            (stim, start, stop), amp, _ = _run_args(guess, None)
            search = _dispatch.search(
                cell,
                stim,
                start,
                stop,
                amp,
                T_END,
                input_node=1,
                factor=factor,
                _own=own,
            )
        if search is not None:
            return search(guess, top, rel_tol, descent=2.0)
        return _bisect.smallest_crossing(
            probes, guess, top, rel_tol, factor, descent=2.0
        )

    unit = "pA" if events is None else coincidence._amplitude_unit(source)
    try:
        return _dispatch.unbounded(find, probes, guess, ceiling, factor, unit)
    except _bisect.FiresWithoutInputError as e:
        _checks.let_handlers_pass()
        raise _bisect.FiresWithoutInputError(
            _dispatch.named(
                "somatic.rheobase_current",
                cell,
                e,
                given=given,
                more=_shown(
                    criterion=_common.FACTOR
                    if coincidence._own_height(cell, criterion)
                    else criterion,
                    rel_tol=rel_tol,
                    guess=first_guess,
                    ceiling=ceiling,
                    events=events,
                ),
            )
        ) from e


def _shown(**values: object) -> str:
    """rheobase_current's settings as its error's call ends with them (#460).

    The call is code to paste, which must be the call that was made: each
    setting that is not the function's default, as code or, with no short
    form, as a part in <angle brackets>, and a Relative criterion as its
    own call, not as the mV it comes to. The run option max_step is the
    cell's by then (_dispatch.describe shows it).

    It is made where the error is, after the call's own checks and runs,
    and it does not fail: a value that cannot be compared with its default
    is shown.
    """
    defaults = inspect.signature(rheobase_current).parameters
    text = ""
    for name, value in values.items():
        try:
            if coincidence._is_default(value, defaults[name].default):
                continue
        except Exception:  # noqa: BLE001, S110  (then it is no default)
            _checks.let_handlers_pass()
            pass
        if isinstance(value, coincidence.Relative):
            fraction = models._code(
                coincidence._fraction(value)
                if type(value) is coincidence.Relative
                else value.fraction
            )
            text += f", {name}=coincidence.Relative({fraction})"
        else:
            text += f", {name}={models._code(value)}"
    return text


def _spline(
    t: np.ndarray, v: np.ndarray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates the not-a-knot cubic spline through (t, v) on `grid`.

    msoaxon_core.cubic_spline: equal to scipy's CubicSpline to rel 1e-12
    and, on linux x86_64, to the bit on the solver's samples.

    Returns:
        (V, d2V/dt2) on the grid.
    """
    V, d2 = _fast._ext.cubic_spline(t, v, grid, [0, 2])
    return V, d2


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


def _rest(cell: models._Resolved, t: np.ndarray, x: np.ndarray) -> float:
    """The soma's potential that ap_amplitude's peak is measured from [mV].

    v0 where the cell starts at rest, as every Two does (two.initial_state)
    and a Multi at -68 mV or with rebalance_rest (multi.starts_at_rest).
    Another Multi has drifted from v0 by the time the step starts, so the
    soma's voltage just before the step, at START, is taken (#430).

    Args:
        cell: The cell.
        t: The run's times [ms].
        x: Its states; the soma's voltage is the first.
    """
    if models._of(cell).rests(cell.v0, cell.kw):
        return cell.v0
    return float(np.interp(START, t, x[:, 0]))


@_checks.own
class SpikeAmplitude(NamedTuple):
    """ap_amplitude's result [mV, ms], whether the step fired or not.

    A number that does not exist is nan, as in msoaxon's other results,
    and never None. The result of a step that does not fire is no None
    either, and a tuple with fields is always true, so ask `r.fired`.

    ================  =============  ===================  ===============
    field             does not fire  fires, not distinct  fires, distinct
    ================  =============  ===================  ===============
    fired             False          True                 True
    distinct          False          False                True
    peak_above_rest   nan            a number             a number
    t_spike           nan            a number             a number
    amplitude         nan            nan                  a number
    t_inflection      nan            nan                  a number
    v_inflection      nan            nan                  a number
    trace             None           if asked for         if asked for
    ================  =============  ===================  ===============

    peak_above_rest is the soma's peak above v0, the potential the cell
    rests at. A Multi that does not start at rest (another v0 than -68 mV
    and no rebalance_rest, see msoaxon.NotAtRestWarning) has left v0 when
    the step starts: its peak is measured from the soma's voltage just
    before the step.

    In a sweep over v0 the value jumps at -68 mV, where the reference
    changes from v0 to the soma before the step: the default cell gives
    33.766 mV at -68 mV and 33.894 mV just beside it (the soma of a cell
    at rest settles 0.13 mV before the step). With membrane settings that
    move the rest away from -68 mV without rebalance_rest the cell at
    -68 mV counts as at rest though it is not, and the jump is larger:
    2.24 mV with soma_klt_scale=2, 4.89 mV with 5. Use rebalance_rest
    for such a sweep.
    """

    amplitude: float  # nan unless distinct
    distinct: bool
    peak_above_rest: float  # nan unless fired
    t_spike: float  # nan unless fired
    t_inflection: float  # nan unless distinct
    v_inflection: float  # nan unless distinct
    trace: tuple[np.ndarray, np.ndarray] | None  # with_trace=True only
    fired: bool  # last, so that the others keep their places


@_keywords.checked
def ap_amplitude(
    cell: models.Cell,
    amp: float,
    *,
    criterion: coincidence.Criterion = _common.FACTOR,
    with_trace: bool = False,
    max_step: float | None = None,
) -> SpikeAmplitude:
    """Measures the somatic spike amplitude from the inflection point.

    The inflection exists only for part of the range of step sizes. In the
    multi and two models with the default criterion that is about 1.4x to 4.6x
    rheobase. Below it the soma is a smooth hump with no upstroke curvature
    (d2V/dt2 never rises above ~0 before the peak). Above it the axon crosses
    the criterion so early that the takeoff falls in the first CHARGING ms,
    which the search skips, and the picker would land on the upstroke next to
    the peak. In both cases the step still fires, so `fired` is True, but
    `distinct` is False and the inflection fields are nan instead of a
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
        cell: The cell: a Multi, a Two or a msoaxon.Cell. The finely sampled
            second run keeps its own max_step of 0.005 ms.
        amp: Step amplitude [pA].
        criterion: The spike criterion (see step_fires()); it also sets
            t_spike, which anchors the inflection search.
        with_trace: Keep the finely sampled run (t, x) in `trace`.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        SpikeAmplitude(amplitude, distinct, peak_above_rest, t_spike,
        t_inflection, v_inflection, trace, fired) in mV and ms, where
        trace = (t, x) is the finely sampled run up to 2 ms after the
        spike, and None unless with_trace. `fired` says whether the step
        fires; when it is False every number is nan, and trace is None,
        as there is no spike to sample. `distinct` says whether the soma
        has an inflection; when it is False, amplitude, t_inflection and
        v_inflection are nan, while peak_above_rest and t_spike are still
        valid if the step fired. The result is never None: test
        `r.fired`, not `r is None`. peak_above_rest is the
        soma's peak above v0 where the cell starts at rest: every Two, and
        a Multi at -68 mV or with rebalance_rest. A Multi that starts away
        from its rest (msoaxon.NotAtRestWarning) drifts before the step,
        so there it is the peak above the soma's voltage just before the
        step, at 5 ms (#430). In a sweep over v0 it therefore jumps at
        -68 mV (0.13 mV for the default cell; more with membrane settings
        that move the rest, see SpikeAmplitude).

    Raises:
        ValueError: If amp is not finite.
    """
    # no stop_on_spike: the runs set their own stops, and one below the peak
    # would cut the sampled run short and give a wrong amplitude
    cell = models._enter(cell, fn="ap_amplitude", run={"max_step": max_step})
    _checks.check_finite(amp=amp)
    _dispatch.check_spike_site(cell)  # node 1 would never stop the first run
    factor = _factor(criterion, cell)
    # where the step's spike is: asked as a search asks, so that a crossing
    # before the step (a cell that is not at rest) does not end this run.
    # A cell measured from its start is checked as a search's probe is:
    # one that met the criterion before the step has no spike to read
    decide = "checked" if models._of(cell).from_start else True
    with _dispatch.advising(cell):
        first = _dispatch._run(
            models._Resolved(
                cell.model,
                cell.v0,
                cell.node,
                {**cell.kw, "stop_on_spike": factor, "_decide": decide},
            ),
            "step",
            START,
            STOP,
            amp,
            T_END,
            input_node=1,
        )
    if isinstance(first, _solve.Decision):
        ts = np.float64(first.t_last)  # the type a run's last time has
    else:  # a stand-in's (t, x)
        ts = first[0][-1]
    if ts <= START and models._of(cell).from_start:
        # the run stopped before the step: the cell met the criterion
        # with no input, and there is no spike of the step to read
        with _dispatch.advising(cell):
            _bisect.check_drift(START, factor, factor)
    if ts >= T_END:
        return SpikeAmplitude(
            amplitude=math.nan,
            distinct=False,
            peak_above_rest=math.nan,
            t_spike=math.nan,
            t_inflection=math.nan,
            v_inflection=math.nan,
            trace=None,
            fired=False,
        )
    t, x = _dispatch._run(
        models._Resolved(
            cell.model, cell.v0, cell.node, {**cell.kw, "max_step": 0.005}
        ),
        "step",
        START,
        STOP,
        amp,
        ts + 2.0,
        input_node=1,
    )
    grid = np.arange(START + 0.001, ts + 2.0, 0.001)
    keep = (t > START) & np.r_[True, np.diff(t) > 0]
    tk, vk = t[keep], x[keep, 0]
    V, d2 = _spline(tk, vk, np.r_[grid, tk])
    V, d2, d2k = V[: len(grid)], d2[: len(grid)], d2[len(grid) :]
    i_pk = int(np.argmax(np.where(grid > ts - 0.3, V, -np.inf)))
    lo = max(START + CHARGING, ts - LOOKBACK)
    win = np.flatnonzero((grid >= lo) & (np.arange(len(grid)) < i_pk))

    def done(r: dict[str, Any]) -> SpikeAmplitude:
        return SpikeAmplitude(
            **{**r, "trace": r["trace"] if with_trace else None}
        )

    result = {
        "amplitude": math.nan,  # the one nan object: equal results are ==
        "distinct": False,
        "peak_above_rest": V[i_pk] - _rest(cell, t, x),
        "t_spike": ts,
        "t_inflection": math.nan,
        "v_inflection": math.nan,
        "trace": (t, x),
        "fired": True,
    }
    if win.size == 0:
        return done(result)
    i_inf = win[np.argmax(d2[win])]
    before_peak = np.arange(len(grid)) < i_pk
    i_takeoff = np.argmax(np.where(before_peak, d2, -np.inf))
    if (
        i_takeoff != i_inf  # the sharpest curvature precedes the window
        or i_inf in (win[0], win[-1])
        or d2[i_inf] < D2_MIN
    ):
        return done(result)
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
    return done(result)


_namespaces.register(__name__)
