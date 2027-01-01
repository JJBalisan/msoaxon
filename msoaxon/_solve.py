"""ode15s stand-in: Rust's BDF, split at the stimulus breakpoints.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
(the other MATLAB files: the same address with their name)
"""

import dataclasses
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from msoaxon import _bisect, _checks

if TYPE_CHECKING:  # _fast imports this module
    from msoaxon import _fast

# how many stimulus-free prefixes msoaxon_core keeps (consts.rs)
_QUIET_CACHE_SIZE = 64
# and how many bytes of them at most, 256 MiB (consts.rs): those used
# longest ago go first, and a prefix larger than this is not kept (#432).
# Both are copies that no run reads: the cache is Rust's, with its own
# numbers, so setting one here changes nothing. Tests read them, and
# tests/test_fast.py holds each equal to Rust's (#439)
_QUIET_CACHE_BYTES = 256 * 2**20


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
            _checks.let_handlers_pass()
            pass  # emptied between iter() and next()
        except RuntimeError:
            _checks.let_handlers_pass()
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


@_checks.own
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


@_checks.own
class SpikeStop(NamedTuple):
    """Stops a run where the axon rises `factor` mV above the soma."""

    axon_col: int  # the state column of the compared compartment
    factor: float  # axon - soma [mV]


@dataclasses.dataclass(frozen=True)
class BaseStop:
    """Stops a run where a compartment rises `factor` mV above `base`.

    For a cell whose kind measures from the voltage that its read
    compartment starts at (models._Kind.from_start, #621). A class of
    its own, and no tuple: it is never equal to a SpikeStop.
    """

    axon_col: int  # the state column of the compared compartment
    factor: float  # its voltage less the base [mV]
    base: float  # [mV]


Spike = SpikeStop | BaseStop


@_checks.own
class SettledStop(NamedTuple):
    """Stops a run once it has settled after t_off (settled_event)."""

    t_off: float  # when the input stops driving the cell [ms]
    axon_col: int  # the state column of the compared compartment
    below: float  # axon - soma has to be under this [mV]


Event = SpikeStop | BaseStop | SettledStop


def spike_event(
    axon_col: int, factor: float, base: float | None = None
) -> Spike:
    """Returns a stop where the axon rises `factor` mV above the soma.

    The continuous-time version of count_spikes' first detection.

    Args:
        axon_col: The state column of the compared compartment.
        factor: The spike criterion: axon - soma [mV].
        base: The voltage to measure from in place of the soma's [mV].
    """
    if base is None:
        return SpikeStop(axon_col, factor)
    return BaseStop(axon_col, factor, base)


def settled_event(t_off: float, axon_col: int, factor: float) -> SettledStop:
    """Returns a stop after t_off, once the run has settled.

    It ends the run at the first time after t_off when axon - soma is below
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

    This is a heuristic for "no spike will follow", not a proof. Near an
    unstable rest it fails: a cell can hesitate for milliseconds, with
    every voltage falling, and then fire (#363). So the searches no
    longer stop here by default (_dispatch.STOP_WHEN_SETTLED);
    scripts/benchmark_search.py measures the saving and checks the
    answers.

    It never alters the solver's steps: a run that doesn't stop is
    identical to one without it, and one that does is identical up to the
    stop. spikes() tells the two stops apart by the final state: a spike
    stop ends with axon - soma at factor, a settled stop at or below
    SETTLED_FRACTION * factor (see SPIKE_TEST_FRACTION).

    Args:
        t_off: When the input stops driving the cell (input_end) [ms].
        axon_col: The state column of the compared compartment.
        factor: The spike criterion: axon - soma [mV].
    """
    return SettledStop(t_off, axon_col, factor * SETTLED_FRACTION)


def quiet_cache_len() -> int:
    """Returns how many stimulus-free prefixes msoaxon_core has cached."""
    from msoaxon import _fast  # noqa: PLC0415 (_fast imports this module)

    return _fast._ext.quiet_cache_len()


def quiet_cache_bytes() -> int:
    """Returns the bytes of the prefixes msoaxon_core has cached.

    Never more than _QUIET_CACHE_BYTES.
    """
    from msoaxon import _fast  # noqa: PLC0415 (_fast imports this module)

    return _fast._ext.quiet_cache_bytes()


def clear_quiet_cache() -> None:
    """Empties msoaxon_core's cache of stimulus-free prefixes.

    The cache only saves time: it holds each run's stretch before the
    stimulus, for the next run of the same cell, up to _QUIET_CACHE_SIZE of
    them and _QUIET_CACHE_BYTES in all. Clearing it drops them all and
    changes no result. A run that a caller still holds stays, and whether
    the system gets the memory back is the allocator's choice.
    """
    from msoaxon import _fast  # noqa: PLC0415 (_fast imports this module)

    _fast._ext.quiet_cache_clear()


def integrate(
    rhs: "_fast.Native",
    y0: np.ndarray,
    t_end: float,
    cuts: list[float],
    rtol: float,
    atol: float,
    max_step: float,
    quiet: tuple[Hashable, "_fast.Native"] | None = None,
    stop_event: Event | list[Event] | None = None,
    decide: bool | str = False,
    n_volt: int | None = None,
    own: _bisect.Own | None = None,
    lead: tuple[Hashable, "_fast.Native", float] | None = None,
    arm: tuple["_fast.Native", float] | None = None,
) -> tuple[np.ndarray, np.ndarray] | Decision | Search:
    """Integrates from 0 to t_end in pieces split at the breakpoints.

    Like ode15s without a tspan vector, the output is every accepted
    solver step.

    Args:
        rhs: The run's right-hand side (_fast.Native).
        y0: The initial state.
        t_end: End of the run [ms].
        cuts: The breakpoints (see breakpoints()).
        rtol: Relative tolerance of the BDF solver.
        atol: Absolute tolerance of the BDF solver.
        max_step: Largest solver step [ms].
        quiet: Optional (key, rhs_without_stimulus). When given, the
            first segment [0, cuts[0]] is taken from a cache shared by
            every run with the same key; in a threshold sweep that is
            every run, since only the stimulus changes. `key` must
            capture everything the stimulus-free dynamics depend on.
        stop_event: Optional terminal event, or a list of them
            (spike_event and settled_event); integration ends where one
            fires, so the returned t ends before t_end. The cached quiet
            prefix is solved without it: a run whose prefix reaches the
            spike event's criterion is solved again from 0 with the
            event, and stops where a run with no prefix stops.
        decide: Return spike_decision()'s Decision for the spike
            event in stop_event, not (t, y); Rust computes it, and no
            trajectory crosses the binding. "search": return a Search
            whose every probe is this run with its amplitude changed, all
            in Rust. The prefix is checked here, once for all the probes:
            FiresWithoutInputError if the cell spikes in it. "pairs":
            that Search without the check (for trials, each a single
            run). "checked": the Decision, after the same check of this
            run's own prefix (for probes whose first onset may move).
            "trials": return Native.event_trials over this "Events" run
            (quiet given), solving nothing here.
        n_volt: The number of compartments, whose voltages are the first
            states: the check of the prefix looks at every one of them
            (start_up_spike). None: no check.
        lead: (key, rhs_without_stimulus, until) of an "Events" run, or
            of a run that shares no quiet prefix although it has one (a
            Two's step and synaptic inputs, #476),
            the first two as in `quiet`: the check of decide="search"
            and "checked" reads the stretch from 0 to `until` [ms], and
            that alone, whatever this run lists. It is the time before
            the first event with a conductance (events of zero
            conductance may start earlier, and they end the quiet prefix
            or leave none, though the cell has no input yet), the whole
            run (`until` = t_end) if no event has one; for a search's
            probe at zero it is the protocol's (_dispatch.Stretch).
            Where it is not the quiet prefix it is solved here with no
            stimulus, for the check alone; the run itself is as without
            `lead`. `until` is never before the quiet prefix's end: the
            caller makes it a breakpoint of the run (multi._cut_at_stretch), so
            the run's own spike event watches from there on. None: the
            check reads the quiet prefix.
        arm: (rhs_without_stimulus, until) of a search's "Events" run,
            as in `lead`: decide="search" and "checked" watch for a
            spike from `until` on, where the input starts. Events of no
            conductance may come earlier, and a drift that meets the
            criterion there answers no input (#476). None: they watch
            from the end of the quiet prefix.
        own: The search this run is a probe of, if that search ends at
            its own solver failure (_bisect.Own): handed on to each call
            of the solver here, where alone a failure is claimed for it
            (_fast._solver), and to a Search returned. Not for "trials".

    Returns:
        (t, y) with y shaped (n_times, n_states); with decide, a
        Decision; with decide="search" or "pairs", a Search.

    Raises:
        _bisect.FiresWithoutInputError: With decide="search" or
            "checked", if a compartment spikes before the input
            (start_up_spike).
        RuntimeError: If the solver fails on a segment.
    """
    if decide == "trials":  # each trial finds its own edges and prefix
        return rhs.event_trials(
            y0, t_end, rtol, atol, max_step, stop_event, quiet
        )
    edges = [0.0, *cuts, t_end]
    y = np.asarray(y0, dtype=float)
    prefix = None
    # the search these runs are probes of, for the calls of the solver
    mine = {} if own is None else {"own": own}
    if quiet is not None and cuts:
        prefix = quiet[1].quiet_prefix(
            quiet[0], cuts[0], y, rtol, atol, max_step, **mine
        )
        y = prefix[1][:, -1]
        edges = edges[1:]
        # (asked in this order: a deciding run of the papers' rule does
        # not read the prefix here)
        if (not decide or (decide is True and _based(stop_event))) and _crosses(
            prefix, stop_event, t_end
        ):
            # the cell crosses before its input (a cell that is not at
            # rest): the prefix has no event, so it ran on past it. A
            # deciding run of the papers' rule does not look there; one
            # with a base does, so that it answers as the run does
            prefix, y, edges = None, np.asarray(y0, dtype=float), [0.0, *edges]
    spike = _spike_stop(stop_event) if decide else None
    early = _prefix_peak(prefix, spike, t_end) if decide else -np.inf
    if decide in ("search", "checked"):
        first = cuts[0] if cuts else t_end
        before = prefix
        if lead is not None and not (prefix is not None and lead[2] == first):
            # the stretch to read is lead's and not this run's quiet
            # prefix, which ends at the first event listed: events of no
            # conductance came first, or (a search's probe at zero) the
            # protocol's stretch ends before what this run lists
            first = min(lead[2], t_end)
            before = None
            if first > 0:
                before = lead[1].quiet_prefix(
                    lead[0],
                    first,
                    np.asarray(y0, float),
                    rtol,
                    atol,
                    max_step,
                    **mine,
                )
        none = lead is not None and lead[2] >= t_end
        _bisect.check_quiet_prefix(
            first, start_up_spike(before, n_volt), no_input=none
        )
        if arm is not None:
            tols = rtol, atol, max_step
            part = _unwatched(arm[0], edges, y, arm[1], tols, spike, mine)
            if part is not None:
                edges = [arm[1], *(e for e in edges if e > arm[1])]
                y = part[1][:, -1]
                early = np.max([early, _prefix_peak(part, spike, t_end)])
        if isinstance(spike, BaseStop):
            # with a base, a drift above the criterion is a spike too:
            # in the stretch that no probe watches (a stretch that a
            # probe does watch fires its run at zero)
            _bisect.check_drift(first, early, spike.factor, no_input=none)
    if decide in ("search", "pairs"):
        # these runs differ only in the amplitude: one prefix serves them all
        return rhs.search(
            edges,
            y,
            rtol,
            atol,
            max_step,
            stop_event,
            early,
            quiet=None if prefix is None else (quiet[1], np.asarray(y0, float)),
            **mine,
        )
    if decide:
        spiked, peak, t_last = rhs.decide_segments(
            edges, y, rtol, atol, max_step, stop_event, **mine
        )
        # the prefix's rows count towards the peak too
        return Decision(spiked, float(np.max([early, peak])), t_last)
    t, sol_y, _ = rhs.run_segments(
        edges, y, rtol, atol, max_step, stop_event, **mine
    )
    if prefix is not None:  # drop the duplicated segment start
        t = np.concatenate([prefix[0], t[1:]])
        sol_y = np.vstack([prefix[1].T, sol_y[1:]])
    return t, sol_y


def _unwatched(
    silent: "_fast.Native",
    edges: list[float],
    y: np.ndarray,
    arm: float,
    tols: tuple[float, float, float],
    spike: Spike,
    mine: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """A search's run from its first edge to `arm`, solved with no event.

    None where the run needs no such part: `arm` is its first edge, or its
    end (it has no input at all), or the spike event does not stop it
    before `arm`: it is then left in one piece, with every bit as it was.

    Args:
        silent: The run's equations without its stimulus: the state at
            `arm` is then the same at every amplitude of a search.
        edges: The run's edges [ms], with `arm` among them.
        y: The state at the first edge.
        arm: See integrate().
        tols: (rtol, atol, max_step).
        spike: The run's spike event.
        mine: {"own": own} for a probe that has one, else {}.

    Returns:
        (t, y), y shaped (n_states, len(t)), as a quiet prefix; or None.
    """
    if not edges[0] < arm < edges[-1]:
        return None
    before = [*(e for e in edges if e < arm), arm]
    if not silent.run_segments(before, y, *tols, spike, **mine)[2]:
        return None
    t, x, _ = silent.run_segments(before, y, *tols, **mine)
    return t, x.T


def _based(stop_event: Event | list[Event] | None) -> bool:
    """Whether a run's spike event measures from a base (BaseStop)."""
    events = stop_event if isinstance(stop_event, list) else [stop_event]
    return any(isinstance(event, BaseStop) for event in events)


def _crosses(
    prefix: tuple[np.ndarray, np.ndarray],
    stop_event: Event | list[Event] | None,
    t_end: float,
) -> bool:
    """Whether a quiet prefix reaches the criterion of a run's spike event."""
    events = stop_event if isinstance(stop_event, list) else [stop_event]
    return any(
        _prefix_peak(prefix, event, t_end) >= event.factor
        for event in events
        if isinstance(event, Spike)
    )


def _prefix_peak(
    prefix: tuple[np.ndarray, np.ndarray] | None,
    spike: Spike,
    t_end: float,
) -> float:
    """The largest axon - soma in integrate()'s quiet prefix, or -inf."""
    if prefix is None:
        return -np.inf
    t, y = prefix
    return spike_decision(
        *(t, y.T, spike.axon_col, spike.factor, t_end),
        getattr(spike, "base", None),
    ).peak


@_checks.own
class StartUp(NamedTuple):
    """A compartment that spiked before the input (start_up_spike)."""

    compartment: int  # 1-indexed
    t: float  # when it was highest [ms]
    rise: float  # its voltage then, above its own at t = 0 [mV]
    upstroke: float  # its fastest rise [mV/ms]


def start_up_spike(
    prefix: tuple[np.ndarray, np.ndarray] | None, n_volt: int | None
) -> StartUp | None:
    """The rule for "the cell spiked before the input" (#476).

    The start of a cell that is not at rest can fire, also far from the
    compartment a search watches (#430). It did if one compartment, in
    the stretch before the input, both

    - rises by at least _bisect.START_UP_RISE above its own voltage at
      t = 0, and
    - has an upstroke of at least _bisect.START_UP_UPSTROKE: the largest
      forward difference over consecutive solver steps.

    The two need not come at the same time. Every compartment counts, the
    soma and the cell's node too, and the search's spike criterion does
    not: a slow drift is no spike, however far it goes, and nor is a far
    axon that rests above its soma.

    This is the whole rule. To change it, change this function.

    Args:
        prefix: (t, y) of the stretch before the input, y shaped
            (n_states, len(t)), from t = 0; or None.
        n_volt: The number of compartments, whose voltages are the first
            states; None: no check.

    Returns:
        Of the compartments that spiked, the one that rose most; None if
        none did. Fewer than two samples hold no rise, so no spike.
    """
    if prefix is None or n_volt is None:
        return None
    t, y = prefix
    if len(t) < 2:
        return None
    rise = y[:n_volt] - y[:n_volt, :1]
    high = np.flatnonzero(rise.max(axis=1) >= _bisect.START_UP_RISE)
    if not high.size:  # nearly every cell
        return None
    upstroke = (np.diff(y[high]) / np.diff(t)).max(axis=1)
    fast = upstroke >= _bisect.START_UP_UPSTROKE
    if not fast.any():
        return None
    high, upstroke = high[fast], upstroke[fast]
    n = int(rise[high].max(axis=1).argmax())
    k = int(high[n])
    i = int(rise[k].argmax())
    return StartUp(k + 1, float(t[i]), float(rise[k, i]), float(upstroke[n]))


def _spike_stop(stop_event: Event | list[Event] | None) -> Spike:
    """The spike event of stop_event, for integrate(decide=True).

    Raises:
        ValueError: If stop_event has no spike event.
    """
    events = stop_event if isinstance(stop_event, list) else [stop_event]
    for event in events:
        if isinstance(event, Spike):
            return event
    raise ValueError("decide=True needs a spike_event in stop_event")


def spike_decision(  # noqa: PLR0913
    t: np.ndarray,
    y: np.ndarray,
    axon_col: int,
    factor: float,
    t_end: float,
    base: float | None = None,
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
        base: The voltage to measure from in place of the soma's [mV].
    """
    margin = y[:, axon_col] - (y[:, 0] if base is None else base)
    spiked = bool(t[-1] < t_end and margin[-1] > SPIKE_TEST_FRACTION * factor)
    return Decision(spiked, float(margin.max()), float(t[-1]))
