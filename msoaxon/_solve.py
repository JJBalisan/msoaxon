"""ode15s stand-in: scipy's or Rust's BDF, split at stimulus breakpoints."""

import functools
from collections.abc import Callable, Hashable
from typing import Any, NamedTuple

import numpy as np

from msoaxon import _bisect

# f(t, x) -> dx/dt, and a solve_ivp event function g(t, x)
Rhs = Callable[[float, np.ndarray], np.ndarray | list[float]]
Event = Callable[[float, np.ndarray], float]

_QUIET_CACHE = {}
_QUIET_CACHE_SIZE = 64


def store(
    cache: dict[Any, Any], size: int, key: Hashable, value: object
) -> None:
    """Stores value in cache, dropping the oldest if size are there.

    Other threads may do so at the same time, without a lock: each step
    on the dict is atomic. If another thread gets in the way, the value
    may not be kept, so a caller goes on with its own. At most one entry
    too many per thread is kept, until a later call drops it.
    """
    if key not in cache:
        try:
            for _ in range(len(cache) - size + 1):
                cache.pop(next(iter(cache)), None)
        except StopIteration:
            pass  # emptied between iter() and next()
        except RuntimeError:
            return  # changed between iter() and next()
        if len(cache) >= size:
            return  # another thread dropped the same entry, or was faster
    cache[key] = value


# msoAxon.m and TwoCptODE.m hardcode 5 ms in the ramp stimuli: "ramp" is gated
# on 5 < t <= stop + 5, and "ramp2" in two_cpt rises from t = 5 whatever
# `start` is. One name for all of those sites (breakpoints, multi, two).
RAMP_RISE = 5.0  # [ms]
# input_end: an EPSG has decayed to ~2e-9 of its peak 20 decay constants after
# its last onset.
EPSG_TAIL = 20
# The searches stop a run early for one of two reasons, and spikes() tells them
# apart by the final state of axon - soma (in units of the criterion `factor`):
# a spike stop ends at factor (spike_event); a settled stop (settled_event)
# needs axon - soma below SETTLED_FRACTION * factor, so it ends at or below
# that. The test sits between them at SPIKE_TEST_FRACTION * factor, away from
# both: the settled event can fire exactly as axon - soma falls through
# SETTLED_FRACTION * factor, so testing there misread three near-threshold ramp
# runs as spikes.
SETTLED_FRACTION = 0.5
SPIKE_TEST_FRACTION = 0.75
# A settled stop also needs every voltage below this [mV]: a cell that a strong
# input leaves depolarised can pause there and still spike ms later (#293). In
# random sweeps -40 mV still left a few wrong stops, -50 mV none.
SETTLED_BELOW = -50.0
# The largest step of the numerical Jacobian, relative to the state (_BDF).
# Columns that are not zero stayed under 2e-3 in 2865 random runs; num_jac
# tries ten times the factor it is given, and a gate's fourth power still
# fits a float at 1e31.
JAC_FACTOR_MAX = 1e30


class Decision(NamedTuple):
    """A run that stops on spikes, read out (spike_decision)."""

    spiked: bool  # ended before t_end, axon - soma above the test
    peak: float  # the largest axon - soma of the run [mV]
    t_last: float  # where the run ended [ms]


# integrate(decide="search")'s native search: (guess, ceiling, rel_tol) ->
# the smallest amplitude that spikes, or inf (_bisect.smallest_crossing's
# contract at the spike factor, each probe this run at that amplitude)
Search = Callable[[float, float, float], float]


def breakpoints(
    stim_type: str,
    start: float,
    stop: float,
    t_end: float,
    onsets: Any = (),
) -> list[float]:
    """Returns the times where the stimulus switches on or off.

    Restarting the integrator there keeps it from stepping over a narrow
    EPSG onset after a long quiet stretch. ode15s had no explicit
    equivalent, but it only affects accuracy, not the model.

    Args:
        stim_type: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        t_end: End of the run [ms].
        onsets: Further switch times [ms]: every onset of "Events" (each
            one restarts the integrator, so a dense list means many
            short segments; the policy for hundreds of events is open).

    Returns:
        The sorted breakpoints strictly between 0 and t_end.
    """
    pts = {start, stop, *(float(o) for o in onsets)}
    if stim_type in ("ramp", "ramp2"):
        pts |= {RAMP_RISE, stop + RAMP_RISE}
    return sorted(p for p in pts if 0 < p < t_end)


def input_end(
    stim_type: str,
    start: float,
    stop: float,
    t_end: float,
    epsg_tau: tuple[float, float],
    ev_decay: Any = None,
) -> float:
    """Returns the time after which the stimulus no longer drives the cell.

    EPSGs: the last onset plus EPSG_TAIL decay constants, when the conductance
    is below ~2e-9 of its peak (neither model's EPSG ends sooner:
    two_cpt never cuts it off). "Events": the last onset (`stop`) plus
    EPSG_TAIL times the slowest event's decay. step, ramp, sine and the
    synaptic inputs are off after `stop`. ramp2 holds its current to
    t_end, so it never ends.

    Args:
        stim_type: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        t_end: End of the run [ms].
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        ev_decay: The decay time constants of the events [ms], for
            "Events"; None gives the safe answer, t_end.

    Returns:
        The time [ms]; t_end for a stimulus that never ends.
    """
    if stim_type == "Events":
        if ev_decay is None:
            return t_end
        return max(start, stop) + EPSG_TAIL * float(np.max(ev_decay))
    if stim_type in ("EPSG", "EPSGpair", "EPSGbilateral"):
        last = start if stim_type == "EPSG" else max(start, stop)
        return last + EPSG_TAIL * max(epsg_tau)
    if stim_type in ("step", "ramp", "sine", "Synaptic", "SynapticPair"):
        return max(start, stop)
    return t_end


def pre_stimulus_is_quiet(cuts: list[float], start: float, stop: float) -> bool:
    """Returns whether no stimulus acts before the first breakpoint.

    If so, the solution on [0, cuts[0]] can be shared between runs.

    Args:
        cuts: The breakpoints (see breakpoints()).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].

    Returns:
        True when the first segment is stimulus-free.
    """
    return bool(cuts) and cuts[0] <= min(start, stop)


@functools.cache
def _bdf() -> type:
    """Returns _BDF, built at the first run that needs scipy's solver."""
    from scipy import integrate as scipy_integrate  # noqa: PLC0415

    class _BDF(scipy_integrate.BDF):
        """scipy's BDF with the steps of its numerical Jacobian kept finite.

        num_jac perturbs each state by jac_factor times its size, and raises
        the factor tenfold at every Jacobian while the state's column is
        zero. A gate that the model type freezes has a zero column in every
        compartment without its conductance, so after some 90 Jacobians in one
        segment the perturbation overflowed, the Jacobian held nan and the run
        failed with "Factor is exactly singular" (#276). BDF keeps the factors
        in self.jac_factor between Jacobians; here they stop at JAC_FACTOR_MAX.
        Such a column is zero at any finite factor, so nothing else changes.

        jac_factor is not public scipy. A scipy that keeps its factors
        elsewhere would never set this property: every run would be as without
        the cap, and tests/test_solve.py would fail.
        """

        @property
        def jac_factor(self) -> np.ndarray | None:
            return self._jac_factor

        @jac_factor.setter
        def jac_factor(self, factor: np.ndarray | None) -> None:
            if factor is not None:
                factor = np.minimum(factor, JAC_FACTOR_MAX)
            self._jac_factor = factor

    return _BDF


def _segment(
    rhs: Rhs,
    a: float,
    b: float,
    y: np.ndarray,
    rtol: float,
    atol: float,
    max_step: float,
    jac_sparsity: Any,
    events: Event | list[Event] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Solves one segment.

    A right-hand side with a `segment` method (_fast.Native,
    mode="native") solves it itself, in Rust; any other goes to scipy's
    BDF.

    Returns (t, y, stopped), where stopped means a terminal event fired.
    """
    segment = getattr(rhs, "segment", None)
    if segment is not None:
        return segment(a, b, y, rtol, atol, max_step, events)
    # only "exact" and "fast" need scipy's solver, so no default path loads it
    # (tests/test_no_scipy_integrate.py; #28's exit condition 4)
    from scipy import integrate as scipy_integrate  # noqa: PLC0415

    if events is not None:
        listed = events if isinstance(events, list | tuple) else [events]
        events = [_locatable(event) for event in listed]
    sol = scipy_integrate.solve_ivp(
        rhs,
        (a, b),
        y,
        method=_bdf(),
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        jac_sparsity=jac_sparsity,
        events=events,
    )
    if not sol.success:
        raise RuntimeError(f"integration failed on [{a}, {b}]: {sol.message}")
    return sol.t, sol.y, sol.status == 1


def spike_event(axon_col: int, factor: float) -> Event:
    """Returns a terminal event: the axon rises `factor` mV above the soma.

    The continuous-time version of count_spikes' first detection.

    Args:
        axon_col: The state column of the compared compartment.
        factor: The spike criterion: axon - soma [mV].

    Returns:
        An event function for solve_ivp (terminal, rising).
    """

    # solve_ivp calls events as g(t, x); this one needs only x
    def event(t: float, x: np.ndarray) -> float:  # noqa: ARG001
        return x[axon_col] - x[0] - factor

    event.terminal = True
    event.direction = 1
    event.spec = ("spike", axon_col, factor)  # for mode="native"
    return event


def settled_event(dv: Rhs, t_off: float, axon_col: int, factor: float) -> Event:
    """Returns a terminal event: after t_off, stop once the run has settled.

    Fires at the first time after t_off when axon - soma is below
    SETTLED_FRACTION * factor (factor / 2), every compartment's voltage
    is falling and below SETTLED_BELOW (-50 mV), and axon - soma is not
    growing. t_off (input_end)
    guarantees the input has stopped driving the cell. Falling voltages
    alone are not enough: the soma can fall faster than the axon, and
    axon - soma then still grows, past a criterion below 10 mV (#279).

    Nor is falling enough while the cell is depolarised: after a strong
    step on a cell without KLT, axon - soma can fall for a moment and
    then climb to a second peak milliseconds later, hence the cutoff
    (#293). A cell that lingers above it runs on, which takes
    "active-sodium" Multi searches up to twice the steps.

    This is a heuristic for "no spike will follow", not a proof. With
    the cutoff, random sweeps of 807,700 decisions (native mode, criteria
    2.5-40 mV) found none that differs from the full run's.
    The searches, which only need a run's yes/no, stop here instead of
    integrating the return to rest (scripts/benchmark_search.py measures
    the saving and checks the answers).

    The event is -1 until then and only switches sign when the condition
    holds, so it never alters the solver's steps: a run that doesn't
    stop is identical to one without the event, and one that does is
    identical up to the stop. spikes() tells the two stops apart by the
    final state: a spike stop ends with axon - soma at factor, a settled
    stop at or below SETTLED_FRACTION * factor (see SPIKE_TEST_FRACTION).

    Only the voltage derivatives are needed, so the models pass a
    function that computes those alone (multi._dv, two._dv), bit for bit
    the leading entries of their right-hand side.

    Args:
        dv: The model's voltage derivatives, f(t, x) -> dV/dt for every
            compartment.
        t_off: When the input stops driving the cell (input_end) [ms].
        axon_col: The state column of the compared compartment.
        factor: The spike criterion: axon - soma [mV].

    Returns:
        An event function for solve_ivp (terminal, rising).
    """

    def event(t: float, x: np.ndarray) -> float:
        if t < t_off or x[axon_col] - x[0] >= factor * SETTLED_FRACTION:
            return -1.0
        d = np.asarray(dv(t, x))
        if not np.all(x[: len(d)] < SETTLED_BELOW):
            return -1.0
        return 1.0 if d[axon_col] <= d[0] and np.all(d < 0) else -1.0

    event.terminal = True
    event.direction = 1
    # for mode="native", whose Rust root takes dV from its own right-hand
    # side, the one `dv` slices there
    event.spec = ("settled", t_off, axon_col, factor * SETTLED_FRACTION)
    return event


def _locatable(event: Event) -> Event:
    """Returns the event in a form whose crossing scipy can always locate.

    solve_ivp sees an event rise between two solver steps, then calls
    brentq on the dense output, which differs from the steps in the last
    digits. settled_event jumps between -1 and +1, so that can flip its
    sign at one end, and brentq raises "f(a) and f(b) must have different
    signs" (#275). The wrapper then returns 0 at the step's end, which
    brentq takes as the root: the run stops there.

    Every other value is the event's own, so a run whose two ends differ
    in sign is unchanged to the bit. The callers are told apart by t:
    solve_ivp's own calls move forwards, and brentq begins with the
    step's two ends, the earlier one first. Any event but settled_event
    is returned as it is, so failing to locate a spike still raises.

    Args:
        event: A stop event of one segment.

    Returns:
        event, or for settled_event a wrapper for one solve_ivp call.
    """
    if getattr(event, "spec", ("",))[0] != "settled":
        return event
    t_old = t_new = -np.inf  # the last two accepted steps
    g_old = 0.0  # the event at t_old on the dense output

    def located(t: float, x: np.ndarray) -> float:
        nonlocal t_old, t_new, g_old
        g = event(t, x)
        if t > t_new:  # solve_ivp, at a new step
            t_old, t_new, g_old = t_new, t, 0.0
        elif t == t_old:
            g_old = g
        elif t == t_new and g == g_old:
            return 0.0
        return g

    located.terminal = event.terminal
    located.direction = event.direction
    return located


def _quiet_prefix(
    key: Hashable,
    rhs: Rhs,
    b: float,
    y0: np.ndarray,
    rtol: float,
    atol: float,
    max_step: float,
    jac_sparsity: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the solution on [0, b] with no stimulus.

    Computed once per (model settings, y0, b) and cached; in native mode
    (an rhs with a quiet_prefix method, _fast.Native) by Rust, in its own
    cache, keyed the same way.
    """
    quiet_prefix = getattr(rhs, "quiet_prefix", None)
    if quiet_prefix is not None:
        return quiet_prefix(key, b, y0, rtol, atol, max_step)
    full_key = (
        key,
        np.asarray(y0, dtype=float).tobytes(),
        b,
        rtol,
        atol,
        max_step,
    )
    hit = _QUIET_CACHE.get(full_key)
    if hit is None:
        hit = _segment(rhs, 0.0, b, y0, rtol, atol, max_step, jac_sparsity)[:2]
        store(_QUIET_CACHE, _QUIET_CACHE_SIZE, full_key, hit)
    return hit


def quiet_cache_len() -> int:
    """Returns how many prefixes are cached: here, and in Rust (native)."""
    return len(_QUIET_CACHE) + _native_quiet("quiet_cache_len", lambda: 0)()


def clear_quiet_cache() -> None:
    """Empties the quiet-prefix caches: here, and native mode's in Rust."""
    _QUIET_CACHE.clear()
    _native_quiet("quiet_cache_clear", lambda: None)()


def _native_quiet(name: str, default: Callable[[], Any]) -> Callable[[], Any]:
    """msoaxon_fast's `name` function, or `default` without the extension."""
    from msoaxon import _fast  # noqa: PLC0415 (_fast imports this module)

    return getattr(_fast._ext, name, default)


def integrate(
    rhs: Rhs,
    y0: np.ndarray,
    t_end: float,
    cuts: list[float],
    rtol: float,
    atol: float,
    max_step: float,
    jac_sparsity: Any = None,
    quiet: tuple[Hashable, Rhs] | None = None,
    stop_event: Event | list[Event] | None = None,
    decide: bool | str = False,
) -> tuple[np.ndarray, np.ndarray] | Decision | Search | None:
    """Integrates from 0 to t_end in pieces split at the breakpoints.

    Like ode15s without a tspan vector, the output is every accepted
    solver step.

    Args:
        rhs: The right-hand side, f(t, y).
        y0: The initial state.
        t_end: End of the run [ms].
        cuts: The breakpoints (see breakpoints()).
        rtol: Relative tolerance of the BDF solver.
        atol: Absolute tolerance of the BDF solver.
        max_step: Largest solver step [ms].
        jac_sparsity: Optional sparsity pattern of the Jacobian.
        quiet: Optional (key, rhs_without_stimulus). When given, the
            first segment [0, cuts[0]] is taken from a cache shared by
            every run with the same key; in a threshold sweep that is
            every run, since only the stimulus changes. `key` must
            capture everything the stimulus-free dynamics depend on.
        stop_event: Optional terminal event, or a list of them
            (spike_event and settled_event); integration ends where one
            fires, so the returned t ends before t_end. Not applied to
            the cached quiet prefix, where there is no input to drive it.
        decide: Return spike_decision()'s Decision for the spike
            event in stop_event, not (t, y); native mode computes it in
            Rust, and no trajectory crosses the binding. "search": in
            native mode, return a Search whose every probe is this run
            with its amplitude changed, all in Rust; else None (nothing
            is solved but the cached prefix). The prefix is checked here,
            once for all the probes: FiresWithoutInputError if the cell
            spikes in it. "pairs": that Search without the check (for
            trials, each a single run). "checked": the Decision, after
            the same check of this run's own prefix (for probes whose
            first onset may move). "trials": in native mode,
            return Native.event_trials over this "Events" run (quiet
            given), solving nothing here; else None.

    Returns:
        (t, y) with y shaped (n_times, n_states); with decide, a
        Decision; with decide="search" or "pairs", a Search or None.

    Raises:
        _bisect.FiresWithoutInputError: With decide="search" or
            "checked", if axon - soma reaches the criterion in the
            quiet prefix.
        RuntimeError: If the solver fails on a segment.
    """
    if decide == "trials":  # each trial finds its own edges and prefix
        trials = getattr(rhs, "event_trials", lambda *_: None)
        return trials(y0, t_end, rtol, atol, max_step, stop_event, quiet)
    edges = [0.0, *cuts, t_end]
    y = np.asarray(y0, dtype=float)
    ts, ys = [], []
    first = 0
    if quiet is not None and cuts:
        t, sol_y = _quiet_prefix(
            quiet[0], quiet[1], cuts[0], y, rtol, atol, max_step, jac_sparsity
        )
        ts.append(t)
        ys.append(sol_y)
        y = sol_y[:, -1]
        first = 1
    spike = _spike_spec(stop_event) if decide else None
    early = _prefix_peak(ts, ys, *spike, t_end) if decide else -np.inf
    if decide in ("search", "checked"):
        _bisect.check_quiet_prefix(early, spike[1], edges[1])
    if decide in ("search", "pairs"):
        # these runs differ only in the amplitude: one prefix serves them all
        search = getattr(rhs, "search", None)
        if search is None:
            return None
        return search(
            edges[first:],
            y,
            rtol,
            atol,
            max_step,
            stop_event,
            early,
            quiet=(quiet[1], np.asarray(y0, dtype=float)) if first else None,
        )
    decide_segments = getattr(rhs, "decide_segments", None)
    if decide and decide_segments is not None:  # native: no trajectory back
        spiked, peak, t_last = decide_segments(
            edges[first:], y, rtol, atol, max_step, stop_event
        )
        # the prefix's rows count towards the peak too
        peak = float(np.max([early, peak]))
        return Decision(spiked, peak, t_last)
    run_segments = getattr(rhs, "run_segments", None)
    if run_segments is not None:  # mode="native": the loop below, in Rust
        t, sol_y, _ = run_segments(
            edges[first:], y, rtol, atol, max_step, stop_event
        )
        if first:  # drop the duplicated segment start, as below
            t = np.concatenate([ts[0], t[1:]])
            sol_y = np.vstack([ys[0].T, sol_y[1:]])
    else:
        for i in range(first, len(edges) - 1):
            t, sol_y, stopped = _segment(
                rhs,
                edges[i],
                edges[i + 1],
                y,
                rtol,
                atol,
                max_step,
                jac_sparsity,
                stop_event,
            )
            skip = 0 if i == 0 else 1  # drop the duplicated segment start
            ts.append(t[skip:])
            ys.append(sol_y[:, skip:])
            y = sol_y[:, -1]
            if stopped:
                break
        t, sol_y = np.concatenate(ts), np.concatenate(ys, axis=1).T
    return spike_decision(t, sol_y, *spike, t_end) if decide else (t, sol_y)


def _prefix_peak(
    ts: list, ys: list, axon_col: int, factor: float, t_end: float
) -> float:
    """The largest axon - soma in integrate()'s quiet prefix, or -inf."""
    if not ts:
        return -np.inf
    return spike_decision(ts[0], ys[0].T, axon_col, factor, t_end).peak


def _spike_spec(stop_event: Event | list[Event] | None) -> tuple[int, float]:
    """The spike event's (axon_col, factor), for integrate(decide=True).

    Raises:
        ValueError: If stop_event has no spike event.
    """
    events = (
        stop_event if isinstance(stop_event, list | tuple) else [stop_event]
    )
    for event in events:
        spec = getattr(event, "spec", None)
        if spec is not None and spec[0] == "spike":
            return int(spec[1]), float(spec[2])
    raise ValueError("decide=True needs a spike_event in stop_event")


def spike_decision(
    t: np.ndarray, y: np.ndarray, axon_col: int, factor: float, t_end: float
) -> Decision:
    """Reads a run that stops on spikes.

    Spiked: the run ended before t_end with axon - soma above
    SPIKE_TEST_FRACTION * factor (_dispatch.spikes() explains the
    fraction).

    Args:
        t: The output times.
        y: The states, shaped (n_times, n_states).
        axon_col: The state column of the compared compartment.
        factor: The spike criterion: axon - soma [mV].
        t_end: End of the run [ms].
    """
    margin = y[:, axon_col] - y[:, 0]
    spiked = bool(t[-1] < t_end and margin[-1] > SPIKE_TEST_FRACTION * factor)
    return Decision(spiked, float(margin.max()), float(t[-1]))
