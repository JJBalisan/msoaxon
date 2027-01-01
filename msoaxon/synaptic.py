"""Synaptic input conductance (port of Synaptic.m).

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Synaptic.m
(the other MATLAB files: the same address with their name)
"""

import contextlib
import ctypes
import dataclasses
import functools
import itertools
import os
import pathlib
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from msoaxon import _checks, _namespaces, _watch

EPSG_TAU = (
    0.1,
    0.18,
)  # (rise, decay) [ms], the Franken et al 2015 waveform used by the MATLAB

# The unitary EPSG's peak for EPSG_TAU, from the MATLAB code. Kept as the
# literal (_fast._epsg and rust/src/lib.rs hold their own copies).
EPSG_NORM = 0.21317
# epsg_unitary clamps t to at least this [ms] inside its exponentials, or to
# minus the shorter time constant if that is higher (see epsg_floor); below
# onset the waveform is masked to zero whatever they hold.
EPSG_T_FLOOR = -1.0
# synaptic()'s table keeps a grid point this share of a step (relative to the
# step count) after t_end, which is t_end itself but for rounding
GRID_ALLOWANCE = 1e-9
# Time constants closer than this share of the shorter one are "near"
# (epsg_near): there the two exponentials of the waveform agree in their
# leading bits, and their difference is taken with expm1 instead (with
# log1p for the peak time), which keeps its digits up to the alpha-function
# limit. Every other pair keeps the plain difference, bit for bit.
EPSG_NEAR = 0.25


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class Event:
    """One synaptic conductance event of the "Events" stimulus.

    The conductance is g times the unitary EPSG waveform (epsg_unitary,
    peak 1) from t, driving the compartment's voltage towards e_rev; an
    event never ends (it decays). Events add; any number may share a
    compartment or an onset.

    Event.of(obj) makes one from an object of a class of your own.

    Attributes:
        t: Onset [ms], at or after 0 and before the run's t_end.
        node: The compartment it enters, 1-indexed. In two_cpt, 1 is the
            soma and anything else the axon compartment.
        g: Peak conductance [nS]; mso_axon's and two_cpt's `amp` scales
            every event's g, so pass amp=1.0 to use the peaks as given.
        tau: The (rise, decay) time constants [ms], 0 < rise < decay.
        e_rev: Reversal potential [mV]: 0 for an EPSG, below rest for a
            glycinergic IPSG.
    """

    t: float
    node: int = 1
    g: float = 1.0
    tau: tuple[float, float] = EPSG_TAU
    e_rev: float = 0.0

    of = _checks.of

    def __post_init__(self) -> None:
        """Keeps node as a Python int.

        Raises:
            ValueError: If node is not a whole number.
            TypeError: For True or False as one of its numbers (#431).
        """
        if type(self) is not Event:
            # an object of a class of the caller's: as in 1.x
            if type(self.node) is not int:
                object.__setattr__(
                    self, "node", _checks.whole_1x("node", self.node)
                )
            return
        tau = self.tau
        if not (
            type(self.t) is float
            and type(self.g) is float
            and type(self.e_rev) is float
            and (
                tau is EPSG_TAU
                or (
                    type(tau) is tuple
                    and len(tau) == 2
                    and type(tau[0]) is float
                    and type(tau[-1]) is float
                )
            )
        ):  # floats hold no bool: many events are made in a search
            _checks.plain_fields(self)
        if type(self.node) is not int:
            object.__setattr__(
                self, "node", _checks.whole("node", self.node, "Event")
            )


# The unitary inhibitory waveform of the in vitro MSO papers: rise 0.28 ms
# (Roberts et al 2013) and decay 1.5 ms (Myoga et al 2014; Roberts et al 2013
# used 1.85 ms), glycinergic, reversing below rest. In vivo IPSG kinetics are
# not in the literature: these are slice values, and the dt_inh results
# inherit that.
IPSG_TAU = (0.28, 1.5)
IPSG_E_REV = -80.0  # [mV]
IPSG_G = 40.0  # [nS]; the papers span 30 to 60
# A conductance event driven from this far away is a current source to within
# the swing of v over it (7e-4 at rest, under 1e-3 for |v| < 100 mV):
# current_event uses it for EPSC-shaped currents.
CURRENT_E_REV = 1e5  # [mV]
# The default onset [ms] of the protocol builders (_common.START, which this
# module cannot import).
T0 = 5.0


@_checks.numbers_first
def ipsg(
    t: float,
    g: float = IPSG_G,
    node: int = 1,
    tau: tuple[float, float] = IPSG_TAU,
    e_rev: float = IPSG_E_REV,
) -> Event:
    """Returns one inhibitory conductance event.

    Args:
        t: Onset [ms].
        g: Peak conductance [nS].
        node: The compartment it enters, 1-indexed.
        tau: The (rise, decay) time constants [ms].
        e_rev: Reversal potential [mV].

    Returns:
        An Event with the glycinergic defaults.

    Raises:
        ValueError: If t, g, e_rev or a time constant is not finite.
        TypeError: For True or False as one of the numbers (#431).
    """
    _checks.finite(t=t, g=g, e_rev=e_rev)
    return Event(t, node, g, _pair("tau", tau), e_rev)


@_checks.numbers_first
def current_event(
    t: float,
    amp: float,
    node: int = 1,
    tau: tuple[float, float] = EPSG_TAU,
) -> Event:
    """Returns an event that injects an EPSC-shaped current, not a conductance.

    The event is a conductance of amp / CURRENT_E_REV nS driven from a
    reversal of CURRENT_E_REV mV, so its current, g * (e_rev - v), stays
    amp * waveform to within the swing of v (1e-3 of it). A run's amp
    scales it like any event.

    Args:
        t: Onset [ms].
        amp: Peak current [pA]; negative hyperpolarises.
        node: The compartment it enters, 1-indexed.
        tau: The (rise, decay) time constants [ms].

    Returns:
        The Event.

    Raises:
        ValueError: If t, amp or a time constant is not finite.
        TypeError: For True or False as one of the numbers (#431).
    """
    _checks.finite(t=t, amp=amp)
    return Event(t, node, amp / CURRENT_E_REV, _pair("tau", tau), CURRENT_E_REV)


def _pair(name: str, tau: Any) -> tuple[Any, ...]:
    """Returns tuple(tau), plain numbers and finite.

    tuple(tau) is what every builder of events always made of its tau,
    and what the Event then holds. The default is known and costs one
    look.
    """
    if tau is EPSG_TAU or tau is IPSG_TAU:
        return tau
    _checks.only_plain(name, tau)
    _checks.all_finite(name, tau)
    return tuple(tau)


@_checks.numbers_first
def epsc_train(
    n: int,
    freq: float,
    amp: float,
    t0: float = T0,
    node: int = 1,
    tau: tuple[float, float] = EPSG_TAU,
) -> tuple[Event, ...]:
    """Returns a regular train of EPSC-shaped current events.

    Args:
        n: The number of pulses.
        freq: The pulses per second [Hz].
        amp: Each pulse's peak current [pA].
        t0: The first onset [ms].
        node: The compartment it enters, 1-indexed.
        tau: The (rise, decay) time constants of each pulse [ms].

    Returns:
        n current events, 1000 / freq ms apart.

    Raises:
        ValueError: If n is not a whole number >= 1, freq is not
            finite and > 0, or amp, t0 or a time constant is not finite.
    """
    n = _checks.count("n", n)
    _checks.check_finite(freq=freq)
    if freq <= 0:
        raise ValueError(f"freq must be > 0, got {freq!r}")
    _checks.finite(amp=amp, t0=t0)
    tau = _pair("tau", tau)  # once: every pulse has the same
    return tuple(
        current_event(t0 + k * 1000.0 / freq, amp, node, tau) for k in range(n)
    )


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class Inhibition:
    """An inhibitory event timed against the first EPSG of a pair.

    Inhibition.of(obj) makes one from an object of a class of your own.

    Attributes:
        dt: Onset relative to the pair's first EPSG [ms]; negative leads.
        g: Peak conductance [nS]. It does not scale with the searched
            amplitude: the search varies the excitation only.
        tau: The (rise, decay) time constants [ms].
        e_rev: Reversal potential [mV].
        node: The compartment it enters, 1-indexed.
    """

    dt: float = 0.0
    g: float = IPSG_G
    tau: tuple[float, float] = IPSG_TAU
    e_rev: float = IPSG_E_REV
    node: int = 1

    of = _checks.of

    def __post_init__(self) -> None:
        """Refuses True or False as one of its numbers (#431).

        Of an Inhibition itself: an object of a class derived from it is
        made unread.
        """
        if type(self) is Inhibition:
            _checks.plain_fields(self)


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class Fixed:
    """A fixed event list whose peaks scale with the searched amplitude.

    The simplest event source (see Source): the list is the shape of
    the input, and the search's amplitude multiplies every g, as `amp`
    does in mso_axon("Events", ...). It has no delay.

    Fixed.of(obj) makes one from an object of a class of your own.

    Attributes:
        events: The events; their g is the peak at amplitude 1.
    """

    events: tuple[Event, ...]

    of = _checks.of

    def __post_init__(self) -> None:
        """Refuses an Event in a list or tuple with a number not plain.

        Of a Fixed itself. Its call checks every Event again, in whatever
        holds them.
        """
        if type(self) is Fixed:
            _own_events(self.events, "Fixed")

    @functools.partial(_checks.numbers_first, own=True)
    def __call__(self, _delay: float, amp: float) -> tuple[Event, ...]:
        """Returns the events with every peak multiplied by amp.

        An Event itself is checked here as it is now (it may have been
        changed since it was made). An event of a class of the caller's
        is used unchecked; Fixed.of() converts it.

        Raises:
            ValueError: If amp is not finite.
            TypeError: For a number of an Event that is not plain.
        """
        if not (type(amp) is float and amp - amp == 0.0):
            _checks.finite(amp=amp)
        out = []
        for i, e in enumerate(self.events):
            if type(e) is Event:
                t, node, g, tau, e_rev = _event_read(e, f"events[{i}]", "Fixed")
                out.append(Event(t, node, g * amp, tau, e_rev))
            else:
                out.append(dataclasses.replace(e, g=e.g * amp))
        return tuple(out)


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class PairSource:
    """Two EPSGs `delay` apart, with optional pre-pulses and inhibition.

    The first EPSG is at `start` and the second at start + delay, so a
    negative delay puts the second first; both have the searched amplitude.
    Pre-pulses and the IPSG are timed against the first EPSG and keep
    their own peaks. With a node2 the two EPSGs enter different
    compartments, as EPSGbilateral does.

    PairSource.of(obj) makes one from an object of a class of your own.

    Attributes:
        start: The first EPSG's onset [ms].
        tau: The EPSGs' (rise, decay) time constants [ms].
        node: Where the first EPSG enters, 1-indexed.
        node2: Where the second enters, or None for node.
        pre: (dt, g) pairs: an EPSG of peak g [nS] at start + dt, with
            the pair's kinetics and node.
        inh: An Inhibition, or None.
    """

    start: float = T0
    tau: tuple[float, float] = EPSG_TAU
    node: int = 1
    node2: int | None = None
    pre: tuple[tuple[float, float], ...] = ()
    inh: Inhibition | None = None

    of = _checks.of

    def __post_init__(self) -> None:
        """Refuses True or False as one of its numbers (#431).

        Of a PairSource itself: an object of a class derived from it is
        made unread.
        """
        if type(self) is PairSource:
            _checks.plain_fields(self)

    @functools.partial(_checks.numbers_first, own=True)
    def __call__(self, delay: float, amp: float) -> tuple[Event, ...]:
        """Returns the events of one trial at this delay and amplitude.

        The pre-pulses and the time constants of a PairSource itself are
        checked again here, and its Inhibition if that is an Inhibition
        itself: a field may have changed since the source was made. An
        object of a class of the caller's is used unchecked;
        PairSource.of() converts it.

        Raises:
            ValueError: If delay, amp or a time constant is not finite.
            TypeError: For a number that is used and is not plain.
        """
        if not (
            type(delay) is float
            and type(amp) is float
            and delay - delay == 0.0
            and amp - amp == 0.0
        ):  # finite floats, as in nearly every call of a search
            _checks.finite(delay=delay, amp=amp)
        if type(self) is not PairSource:
            return _pair_events(self, delay, amp)
        start, node, node2, tau, pre, inh = (
            self.start,
            self.node,
            self.node2,
            self.tau,
            self.pre,
            self.inh,
        )
        if not (
            type(start) is float
            and type(node) is int
            and (node2 is None or type(node2) is int)
            and tau is EPSG_TAU
            and type(pre) is tuple
            and not pre
        ):  # floats hold no bool; anything else is looked at, as read
            _checks.fields_checked(
                ("start", "node", "node2", "tau", "pre"),
                (start, node, node2, tau, pre),
                "PairSource",
                "PairSource",
                PairSource,
            )
            tau = _pair("tau", tau)
        out = [Event(start + dt, node, g, tau) for dt, g in pre]
        if inh is not None and type(inh) is not Inhibition:
            # of a class of the caller's: as in 1.x, statement for
            # statement (ipsg(self.start + i.dt, i.g, i.node, i.tau,
            # i.e_rev) there). The Event that is made checks its numbers
            t, g, inh_node, inh_tau, e_rev = (
                start + inh.dt,
                inh.g,
                inh.node,
                inh.tau,
                inh.e_rev,
            )
            out.append(Event(t, inh_node, g, tuple(inh_tau), e_rev))
        elif inh is not None:
            # As ipsg, without its refusal of what is not finite: a run
            # refuses that in its own words (check_events)
            dt, g, inh_tau, e_rev, inh_node = _inhibition_read(
                inh, "PairSource"
            )
            out.append(Event(start + dt, inh_node, g, inh_tau, e_rev))
        out.append(Event(start, node, amp, tau))
        out.append(
            Event(start + delay, node if node2 is None else node2, amp, tau)
        )
        return tuple(out)


def _pair_events(self: Any, delay: float, amp: float) -> tuple[Event, ...]:
    """PairSource.__call__ for an object of a class of the caller's.

    As in 1.x, statement for statement: each field of it is read where
    and as often as it was there. An Inhibition itself that it holds is
    msoaxon's own object: it is read once and checked at that read
    (_inhibition_read), as in a PairSource itself.
    """
    tau = tuple(self.tau)
    out = [Event(self.start + dt, self.node, g, tau) for dt, g in self.pre]
    if self.inh is not None:
        i = self.inh  # the second reading, as in 1.x: this one is used
        if type(i) is Inhibition:
            dt, g, inh_tau, e_rev, node = _inhibition_read(i, "PairSource")
            out.append(Event(self.start + dt, node, g, inh_tau, e_rev))
        else:
            t, g, node, inh_tau, e_rev = (
                self.start + i.dt,
                i.g,
                i.node,
                i.tau,
                i.e_rev,
            )
            out.append(Event(t, node, g, tuple(inh_tau), e_rev))
    out.append(Event(self.start, self.node, amp, tau))
    node2 = self.node if self.node2 is None else self.node2
    out.append(Event(self.start + delay, node2, amp, tau))
    return tuple(out)


def _event_read(e: Event, name: str, where: str) -> tuple[Any, ...]:
    """Returns (t, node, g, tau, e_rev) of an Event itself, read once.

    The one reading of an Event of msoaxon's own class by a function
    that computes with it: each field is read into a local here, the
    locals are checked as plain, and the function computes with what
    this returns, never with the Event again. So what the caller's code
    does to the Event afterwards (a property of another event in the
    same list, a source that is called later) changes nothing.

    Raises:
        TypeError: For a number that is not plain.
    """
    t, node, g, tau, e_rev = e.t, e.node, e.g, e.tau, e.e_rev
    if not (
        type(t) is float
        and type(g) is float
        and type(e_rev) is float
        and type(node) is int
        and (
            tau is EPSG_TAU
            or (
                type(tau) is tuple
                and len(tau) == 2
                and type(tau[0]) is float
                and type(tau[1]) is float
            )
        )
    ):  # floats hold no bool
        _checks.fields_checked(
            ("t", "node", "g", "tau", "e_rev"),
            (t, node, g, tau, e_rev),
            name,
            where,
            Event,
        )
    return t, node, g, tau, e_rev


def _inhibition_read(inh: Inhibition, where: str) -> tuple[Any, ...]:
    """Returns (dt, g, tau, e_rev, node) of an Inhibition itself, read once.

    As _event_read, for an Inhibition of msoaxon's own class, whatever
    holds it: a PairSource itself or a source of a class of the
    caller's. The tau is returned as a tuple.

    Raises:
        TypeError: For a number that is not plain.
    """
    dt, g, tau, e_rev, node = inh.dt, inh.g, inh.tau, inh.e_rev, inh.node
    if not (
        type(dt) is float
        and type(g) is float
        and type(node) is int
        and type(e_rev) is float
        and tau is IPSG_TAU
    ):
        _checks.fields_checked(
            ("dt", "g", "tau", "e_rev", "node"),
            (dt, g, tau, e_rev, node),
            "inh",
            where,
            Inhibition,
        )
        if type(tau) is not tuple:
            tau = tuple(tau)
    return dt, g, tau, e_rev, node


# An event source: (delay, amp) -> the events of one run. The coincidence and
# somatic searches run it with I = 1 and vary amp, so a source can hold some
# events fixed (an IPSG, a pre-pulse) while it scales the rest.
Source = Callable[[float, float], tuple[Event, ...]]
# what the searches' `events=` takes: a source, or a tuple of Events (see Fixed)
EventsLike = tuple[Event, ...] | Source


def as_source(events: EventsLike) -> Source:
    """Returns an event source for a list of events or a source.

    Args:
        events: A source (returned as given), or a non-empty sequence of
            Events, wrapped in Fixed.

    Returns:
        The source.

    Raises:
        ValueError: If events is an empty sequence.
    """
    if callable(events):
        return events
    events = tuple(events)
    if not events:
        raise ValueError('"Events" needs at least one Event')
    return Fixed(events)


def fibre_events(
    n: int,
    rng: np.random.Generator | int | None,
    t0: float = T0,
    g: float = 37.0,
    g_sd: float = 0.0,
    jitter: float = 0.0,
    node: int = 1,
    tau: tuple[float, float] = EPSG_TAU,
    release_p: float = 1.0,
    rate: float | None = None,
    duration: float = 0.0,
) -> tuple[Event, ...]:
    """Draws the excitatory events of n fibres (or synapses).

    Couchman et al 2010: MSO neurons get 4 to 8 fibres of 37 +/- 4 nS.
    With rate None every fibre fires once, at t0 plus a Gaussian jitter
    (the first-spike jitter of an AVCN bushy cell); with a rate each
    fibre fires a Poisson process of that rate over [t0, t0 + duration),
    its spikes uniform in the window. Each spike releases with
    probability release_p, and each release is an EPSG of peak
    g * N(1, g_sd / g) (never below 0).

    Args:
        n: The number of fibres.
        rng: A numpy Generator, or a seed for one.
        t0: The nominal onset [ms] (the start of the window with a rate).
        g: The mean peak [nS].
        g_sd: The standard deviation of the peak [nS] (Couchman: 4).
        jitter: The standard deviation of each onset [ms], with rate
            None.
        node: The compartment the events enter, 1-indexed.
        tau: The (rise, decay) time constants [ms].
        release_p: The probability a spike releases.
        rate: The Poisson rate per fibre [Hz], or None for one jittered
            spike each.
        duration: The window of the Poisson process [ms].

    Returns:
        The events, sorted by onset (none if nothing released), onsets
        clipped to be at least 0.

    Raises:
        ValueError: If n, g, g_sd, jitter or rate is negative,
            release_p is outside [0, 1], rate is given with a duration
            that is not positive, a time, peak or rate is not finite,
            tau is not 0 < rise < decay, or n or node is not a whole
            number (also when nothing is released).
    """
    try:  # in the body: the function has no wrapper (see below)
        _checks.plain_arguments(
            fibre_events.numbers,  # type: ignore[attr-defined]
            (n, rng, t0, g, g_sd, jitter, node, tau, release_p, rate, duration),
            _checks.NO_KEYWORDS,
        )
        node = _checks.whole("node", node)
        n = _checks.whole("n", n)
        # before the onsets are clipped at 0, which makes one at -inf valid
        _checks.check_finite(
            t0=t0, g=g, g_sd=g_sd, jitter=jitter, rate=rate, duration=duration
        )
        _checks.check_not_negative(g=g, g_sd=g_sd, jitter=jitter, rate=rate)
        _checks.check_tau("tau", tau)
        if n < 0 or not 0 <= release_p <= 1:
            raise _checks.fault(
                ValueError,
                f"fibre_events needs n >= 0 and 0 <= release_p <= 1, got "
                f"{n}, {release_p}",
                "n" if n < 0 else "release_p",
            )
        rng = _checks.check_seed("rng", rng)
        rng = _checks.default_rng(rng)
        if rate is None:
            times = (
                t0 + jitter * rng.standard_normal(n)
                if jitter
                else np.full(n, t0)
            )
        else:
            if duration <= 0:
                raise ValueError(
                    f"a Poisson drive needs duration > 0, got {duration}"
                )
            counts = rng.poisson(rate * duration / 1000.0, n)
            times = t0 + duration * rng.random(counts.sum())
        released = rng.random(len(times)) < release_p
        times = times[released]
        peaks = g + g_sd * rng.standard_normal(len(times))
        order = np.argsort(times, kind="stable")
        tau = tuple(tau)
        return tuple(
            Event(
                float(max(times[i], 0.0)), node, float(max(peaks[i], 0.0)), tau
            )
            for i in order
        )
    except (TypeError, ValueError) as error:
        _checks.let_handlers_pass()
        _checks.name_caller(error, fibre_events.numbers)  # type: ignore[attr-defined]
        raise


def bilateral_events(
    delay: float,
    rng: np.random.Generator | int | None,
    n: int = 4,
    nodes: tuple[int, int] = (1, 1),
    t0: float = T0,
    **kw: Any,
) -> tuple[Event, ...]:
    """Draws the events of two sides, the second `delay` after the first.

    Each side is fibre_events(n, ...): the sides differ in the onset
    window (t0 and t0 + delay) and node. With the default 4 fibres of
    37 nS this is the Couchman et al 2010 input; with n = 125 and a
    release_p of 0.45 it is the Casarez et al 2026 one.

    Args:
        delay: Onset of the second side relative to the first [ms];
            negative puts it first.
        rng: A numpy Generator, or a seed for one; both sides draw from it.
        n: The number of fibres (synapses) per side.
        nodes: The compartment of each side, 1-indexed.
        t0: The first side's nominal onset [ms].
        **kw: Further fibre_events arguments (g, g_sd, jitter, tau,
            release_p, rate, duration), the same for both sides.

    Returns:
        The events of both sides, sorted by onset.

    Raises:
        ValueError: If delay is not finite or nodes is not two whole
            numbers, or see fibre_events.
    """
    try:  # in the body: the function has no wrapper (see below)
        _checks.plain_arguments(
            bilateral_events.numbers,  # type: ignore[attr-defined]
            (delay, rng, n, nodes, t0),
            _checks.NO_KEYWORDS,
        )
        delay, t0 = _checks.double(delay), _checks.double(t0)
        _checks.check_finite(delay=delay)
        if np.shape(nodes) != (2,):
            raise ValueError(f"nodes must be two compartments, got {nodes!r}")
        nodes = [_checks.whole("nodes", node) for node in nodes]
        rng = _checks.check_seed("rng", rng)
        rng = _checks.default_rng(rng)
        first = fibre_events(n, rng, t0, node=nodes[0], **kw)
        second = fibre_events(n, rng, t0 + delay, node=nodes[1], **kw)
        return tuple(sorted(first + second, key=lambda e: e.t))
    except (TypeError, ValueError) as error:
        _checks.let_handlers_pass()
        _checks.name_caller(error, bilateral_events.numbers)  # type: ignore[attr-defined]
        raise


# The numbers of the two drives. They check them in their own bodies and
# have no wrapper: coincidence tells by their code objects whose call
# refused a keyword (_BILATERAL_CODE). Kept on the functions: a constant of
# this module is one that a script may rebind (_watch).
fibre_events.numbers = _checks.numeric_arguments(fibre_events)  # type: ignore[attr-defined]
bilateral_events.numbers = _checks.numeric_arguments(bilateral_events)  # type: ignore[attr-defined]


def _check_event(
    name: str, read: tuple[Any, ...], n_max: int | None, t_end: float
) -> None:
    """check_events for one Event itself, as _event_read returned it."""
    t, node, g, tau, e_rev = read
    if isinstance(tau, list | tuple) and len(tau) != 2:
        raise ValueError(f"{name}.tau needs (rise, decay), got {tau}")
    rise, decay = tau
    if n_max is not None and not 1 <= node <= n_max:
        raise ValueError(
            f"{name}.node must be 1..{n_max} (1-indexed), got {node}"
        )
    if not _checks.starts_in_run(t, t_end):
        raise ValueError(f"{name}.t must be in [0, t_end={t_end}), got {t}")
    if not 0 < rise < decay:
        raise ValueError(f"{name}.tau needs 0 < rise < decay, got {tau}")
    if not np.isfinite(decay):
        raise ValueError(f"{name}.tau must be finite, got {tau}")
    if not (np.isfinite(g) and np.isfinite(e_rev)):
        raise ValueError(f"{name} needs finite g and e_rev, got {g}, {e_rev}")


def check_events(
    events: tuple[Event, ...],
    n_max: int | None,
    t_end: float,
    *,
    name: str = "events",
) -> None:
    """Rejects an "Events" list the right-hand sides could not evaluate.

    Args:
        events: The SynParams.events tuple.
        n_max: The number of compartments an event may enter, or None
            to skip that check.
        t_end: End of the run [ms].
        name: What a message calls the list.

    Raises:
        ValueError: If there is no event, a node is out of range, an
            onset is before 0 or not before t_end, rise is not below
            decay (epsg_inv_peak divides by their difference) or either
            is not positive, or decay, g or e_rev is not finite.
    """
    if not events:
        raise ValueError('"Events" needs at least one Event in syn.events')
    for i, e in enumerate(events):
        if type(e) is Event:
            # an Event itself: read once, checked as plain, and judged
            # as read
            read = _event_read(e, f"{name}[{i}]", "check_events")
            _check_event(f"{name}[{i}]", read, n_max, t_end)
            continue
        # an event of a class of the caller's: as in 1.x
        rise, decay = e.tau
        if n_max is not None and not 1 <= e.node <= n_max:
            raise ValueError(
                f"{name}[{i}].node must be 1..{n_max} (1-indexed), got {e.node}"
            )
        if not _checks.starts_in_run(e.t, t_end):
            raise ValueError(
                f"{name}[{i}].t must be in [0, t_end={t_end}), got {e.t}"
            )
        if not 0 < rise < decay:
            raise ValueError(
                f"{name}[{i}].tau needs 0 < rise < decay, got {e.tau}"
            )
        if not np.isfinite(decay):
            raise ValueError(f"{name}[{i}].tau must be finite, got {e.tau}")
        if not (np.isfinite(e.g) and np.isfinite(e.e_rev)):
            raise ValueError(
                f"{name}[{i}] needs finite g and e_rev, got {e.g}, {e.e_rev}"
            )


def event_arrays(events: tuple[Event, ...]) -> dict[str, np.ndarray]:
    """Lays the events out as read-only arrays for the right-hand sides.

    Of an Event itself it refuses a number that is not plain (an event
    may have been changed after it was made). It checks nothing else:
    check_events refuses a value that is not finite, and a run calls that
    first. An event of a class of the caller's is read as in 1.x.

    Args:
        events: The SynParams.events tuple (see check_events).

    Returns:
        dict with t, k (0-based compartment), g, rise, decay, inv_peak
        (epsg_inv_peak per event) and e_rev, one entry per event.
    """
    if not (type(events) is list or type(events) is tuple):
        # a deque, a named tuple, an iterator: read once, here
        events = tuple(events)
    # An Event itself is read here, once, before anything of the
    # caller's is: its numbers are checked and laid out as read, so a
    # property of another event cannot change them in between. None for
    # an event of a class of the caller's, which is read below as in
    # 1.x, column by column, where and as often as it was there
    own = [
        _event_read(e, f"events[{i}]", "event_arrays")
        if type(e) is Event
        else None
        for i, e in enumerate(events)
    ]
    both = list(zip(events, own, strict=True))
    out = {
        "t": np.array(
            [e.t if r is None else r[0] for e, r in both], dtype=float
        ),
        "k": np.array(
            [(e.node if r is None else r[1]) - 1 for e, r in both],
            dtype=np.intp,
        ),
        "g": np.array(
            [e.g if r is None else r[2] for e, r in both], dtype=float
        ),
        "rise": np.array(
            [(e.tau if r is None else r[3])[0] for e, r in both], dtype=float
        ),
        "decay": np.array(
            [(e.tau if r is None else r[3])[1] for e, r in both], dtype=float
        ),
        "inv_peak": np.array(
            [_inv_peak(tuple(e.tau if r is None else r[3])) for e, r in both],
            dtype=float,
        ),
        "e_rev": np.array(
            [e.e_rev if r is None else r[4] for e, r in both], dtype=float
        ),
    }
    for a in out.values():
        a.flags.writeable = False
    return out


def first_input(ev: dict[str, np.ndarray], t_end: float) -> float:
    """When the first event with a conductance starts [ms].

    Events of no conductance are no input. A list in which none has one
    is no input at all: t_end then, the whole run.

    Args:
        ev: event_arrays' dict.
        t_end: End of the run [ms].
    """
    real = ev["t"][ev["g"] != 0]
    return float(real.min()) if real.size else float(t_end)


def _is_input(ev: dict[str, np.ndarray]) -> np.ndarray:
    """Which events a trial is run with: a mask over event_arrays' rows.

    Those with a conductance. One of zero conductance is no input
    (first_input), yet listed it is a cut of the run, and the first
    listed is where a trial's watch for a spike starts: a trial is run
    without it, so it changes no trial's result (#649). Where no event has
    a conductance a run still needs one, and all are kept: such a trial
    is watched from the first event listed.

    Args:
        ev: event_arrays' dict.
    """
    real = ev["g"] != 0
    return real if real.any() else ~real


def _input_alone(ev: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """event_arrays' dict with the rows of _is_input, read-only as it is.

    The dict itself where that is every row: nothing is copied.
    """
    keep = _is_input(ev)
    if keep.all():
        return ev
    out = {name: a[keep] for name, a in ev.items()}
    for a in out.values():
        a.flags.writeable = False
    return out


def epsg_near(rise: Any, decay: Any) -> Any:
    """Returns whether (rise, decay) are near: |decay - rise| < EPSG_NEAR * min.

    Such pairs take the waveform from _near_diff and the peak time from
    log1p; elementwise for arrays.

    Raises:
        TypeError: For True or False as either, or among either's
            values (#431).
        ValueError: For nan or inf as either, or among either's values.
    """
    for name, value in (("rise", rise), ("decay", decay)):
        _checks.only_plain(name, value, "epsg_near")
        _checks.all_finite(name, value, "epsg_near")
    # one number that is no double is the double of its value, as at the
    # entry of every public function; an array keeps its type
    return _near(_checks.double(rise), _checks.double(decay))


def _near(rise: Any, decay: Any) -> Any:
    """epsg_near for time constants that were checked already."""
    return np.abs(decay - rise) < EPSG_NEAR * np.minimum(rise, decay)


def epsg_floor(rise: Any, decay: Any) -> Any:
    """Returns the lowest t [ms] the waveform's exponentials are taken at.

    EPSG_T_FLOOR, or minus the shorter time constant if that is higher, so
    that no exponential exceeds e before onset: exp(1 / 0.001) overflowed,
    and 0 * inf gave NaN, for a rise of 0.001 ms (A5). The masked value
    before onset is still -0.0, as it was.

    Args:
        rise: The rise time constant [ms], a number or an array.
        decay: The decay time constant [ms], likewise. The two are taken
            alike: only the shorter one counts.

    Returns:
        The floor [ms], negative; elementwise for arrays.

    Raises:
        TypeError: For True or False as either, or among either's
            values (#431).
        ValueError: For nan or inf as either, or among either's values.
    """
    for name, value in (("rise", rise), ("decay", decay)):
        _checks.only_plain(name, value, "epsg_floor")
        _checks.all_finite(name, value, "epsg_floor")
    # as epsg_near: one number that is no double is used as its double
    return _floor(_checks.double(rise), _checks.double(decay))


def _floor(rise: Any, decay: Any) -> Any:
    """epsg_floor for time constants that were checked already."""
    return np.maximum(EPSG_T_FLOOR, -np.minimum(rise, decay))


def _near_diff(t: Any, rise: Any, decay: Any) -> Any:
    """Returns exp(-t / decay) - exp(-t / rise) without the cancellation.

    -exp(-t / decay) * expm1(-t (decay - rise) / (rise decay)) for rise <
    decay: the slower exponential factored out, the remainder from expm1,
    whose argument is then never above 0 after onset. With decay the shorter,
    the same with the two exchanged and the sign turned. decay - rise is
    exact for near pairs (they are within a factor of 2).
    """
    slow = np.maximum(rise, decay)
    rate = np.abs(decay - rise) / rise / decay  # rise * decay can underflow
    sign = np.sign(decay - rise)
    return -np.exp(-t / slow) * np.expm1(-t * rate) * sign


@_checks.numbers_first
def epsg_inv_peak(tau: tuple[float, float] = EPSG_TAU) -> float:
    """Returns the factor that makes epsg_unitary's peak 1.

    The default kinetics keep the MATLAB expression, 1 / EPSG_NORM, so
    results are unchanged; other (rise, decay) pairs are normalised
    exactly. The default kinetics are 0.1 and 0.18 in a tuple, a list or
    an array. Before 2.0.0 only the tuple took the MATLAB expression: a
    list of them took the exact peak, 1.76e-6 lower in proportion, and
    an array raised. So for the list this result, epsg_unitary's and
    measure.train_resistance's (as probe_tau) changed with 2.0.0.

    Args:
        tau: The (rise, decay) time constants [ms].

    Returns:
        1 / peak of the difference of exponentials.

    Raises:
        ValueError: If a time constant is not finite.
        TypeError: For True or False as one (#431).
    """
    if tau is EPSG_TAU:
        return 1 / EPSG_NORM
    return _inv_peak(tau, finite=True)


def _inv_peak(tau: Any, finite: bool = False) -> float:
    """epsg_inv_peak's body: tau is read as it always was, once.

    A run reads the time constants from its SynParams whatever its
    stimulus, and a step with kinetics that no EPSG could have still
    runs (nan is its factor). With `finite`, for the public function,
    the two that were read must be finite.
    """
    # as a tuple, as a run reads them (tuple(epsg_tau)): a list or an
    # array of the default kinetics is the default kinetics
    pair = tuple(tau)
    # two numbers: an array of one element is "equal" to a number too, so
    # a column of the default kinetics would pass for them, where a
    # column of other kinetics is refused below
    if pair == EPSG_TAU and not (np.ndim(pair[0]) or np.ndim(pair[1])):
        return 1 / EPSG_NORM
    rise, decay = map(float, pair)
    if finite:
        _checks.all_finite("tau", (rise, decay))
    if _near(rise, decay):
        d = decay - rise
        t_peak = np.log1p(d / rise) * (rise / d) * decay
        return float(1 / _near_diff(t_peak, rise, decay))
    t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
    peak = np.exp(-t_peak / decay) - np.exp(-t_peak / rise)
    return float(1 / peak)


@_checks.numbers_first
def epsg_unitary(
    t: float | np.ndarray,
    tau: tuple[float, float] = EPSG_TAU,
    inv_peak: float | None = None,
) -> float | np.ndarray:
    """Returns the unitary EPSG waveform (difference of exponentials).

    The peak is 1 (see epsg_inv_peak).

    Args:
        t: Time since onset [ms]; zero for t <= 0.
        tau: The (rise, decay) time constants [ms].
        inv_peak: epsg_inv_peak(tau) if the caller has it already (the
            models read it from Stimulus.inv_peak, computed once per
            run); None computes it here.

    Returns:
        The waveform at t. Negative t gives -0.0, not 0.0, as it always
        has: the mask is 0 times a negative difference of exponentials.
    """
    _checks.all_finite("t", t)
    if tau is not EPSG_TAU:
        _checks.all_finite("tau", tau)
    if inv_peak is not None:
        _checks.finite(inv_peak=inv_peak)
    return _unitary(t, tau, inv_peak)


def _unitary(t: Any, tau: Any, inv_peak: float | None) -> Any:
    """epsg_unitary for a run's own numbers, which the run has checked.

    A model's right-hand side calls it at every step.
    """
    if inv_peak is None:
        inv_peak = _inv_peak(tau)
    rise, decay = tau
    # The exponentials are evaluated at t clamped to >= epsg_floor: far enough
    # before onset exp(-t / rise) overflows and 0 * inf is nan. The mask
    # zeroes those values anyway, and the clamped difference keeps its sign,
    # so negative t keeps its -0.0.
    # Python floats: NumPy's unsigned types wrap at a minus, and a float64
    # floor would widen a float32 t.
    pair = float(rise), float(decay)
    tc = np.maximum(t, float(_floor(*pair)))
    if _near(*pair):
        return inv_peak * (t > 0) * _near_diff(tc, *pair)
    return inv_peak * (t > 0) * (np.exp(-tc / decay) - np.exp(-tc / rise))


@_checks.own
class DefaultTEnd(float):
    """The float that stands for a SynParams.t_end left out.

    Equal to the number in every way but its type, which tells
    _common.warn_short_input that nobody chose it.
    """


@_checks.input_class
@dataclasses.dataclass
class SynParams:
    """Stand-in for the MATLAB `Syn` struct.

    Only the fields the chosen stimulus uses need to be meaningful.

    SynParams.of(obj) makes one from an object of a class of your own.

    Attributes:
        t_end: End of the conductance table [ms]; there is no input after
            it. Give it the run's length: a run that is cut short because
            it was left out issues msoaxon.ShortInputWarning.
        syn_freq: Input frequency of the synaptic noise [Hz].
        gE: EPSG conductance (non-meaningful units).
        VsynE: Excitatory reversal potential [mV].
        random_in: RNG seed.
        diff: Time offset of the second input for SynapticPair [ms].
        sine_freq: Sine frequency [Hz]. While the sine is on, a run takes about
            4 steps a period or more, whatever the tolerance; from about a
            million steps on it warns first (msoaxon.StimulusWarning).
        epsg_tau: EPSG/EPSGpair (rise, decay) [ms]; Myoga et al 2014
            used decay 0.3.
        events: The "Events" stimulus: any number of Event records (see
            Event); ignored by the other stimuli.
    """

    t_end: float = DefaultTEnd(20.0)
    syn_freq: float = 350.0  # input frequency [Hz]
    gE: float = 1.3e7  # epsg conductance (non-meaningful units)
    VsynE: float = 0.0  # excitatory reversal potential [mV]
    random_in: int = 1396  # RNG seed
    diff: float = 1.0  # time offset of the second input for SynapticPair [ms]
    sine_freq: float = 200.0  # sine frequency [Hz]
    # EPSG/EPSGpair (rise, decay) [ms]; Myoga et al 2014 used decay 0.3
    epsg_tau: tuple = EPSG_TAU
    events: tuple[Event, ...] = ()  # the "Events" stimulus (see Event)

    of = _checks.of

    # no attributes (_checks.OLD_FIELDS), also of a derived class's object:
    # one set there would never be read
    freq = _checks.NoAttribute()
    f = _checks.NoAttribute()

    def __setstate__(self, state: Any) -> None:
        """Loads a pickle or a copy, also one that msoaxon 1.x wrote.

        There syn_freq was freq and sine_freq was f: left under those
        names, the two would load as the defaults, in silence.
        """
        # (fields, slots) for a derived class that has __slots__
        fields, slots = state if type(state) is tuple else (state, None)
        fields = dict(fields or {})
        for after, before in _checks.OLD_FIELDS["SynParams"].items():
            if before in fields:
                value = fields.pop(before)
                if after in fields and fields[after] != value:
                    raise ValueError(
                        f"Conflicting values for {before!r} and {after!r} "
                        "in a SynParams pickle."
                    )
                fields.setdefault(after, value)
        vars(self).update(fields)
        for name, value in (slots or {}).items():
            setattr(self, name, value)

    def __post_init__(self) -> None:
        """Checks the EPSG kinetics (check_epsg_tau).

        Raises:
            TypeError: For True or False as one of its numbers (#431).
        """
        if type(self) is SynParams:
            self.only_plain()
            check_epsg_tau(self.epsg_tau, "SynParams")
        else:
            # an object of a class of the caller's is not read here but
            # for its epsg_tau, as in 1.x
            _epsg_tau_1x(self.epsg_tau)

    def only_plain(self, stim: str = "") -> None:
        """Raises TypeError for one of its numbers that is not plain (#431).

        When it is made, and again before a run of `stim`: a field can be
        set later. Also for an epsg_tau that is no pair, and for a nested
        diff where the run converts it.
        """
        if not (
            type(self.t_end) is float
            and type(self.syn_freq) is float
            and type(self.gE) is float
            and type(self.VsynE) is float
            and type(self.random_in) is int
            and type(self.diff) is float
            and type(self.sine_freq) is float
        ):  # what nearly every one is
            _checks.plain_fields(self)
        _own_events(self.events, "SynParams")
        if self.epsg_tau is not EPSG_TAU:
            # looked at for every run, also one that does not read it
            try:
                _checks.only_plain("epsg_tau", self.epsg_tau, "SynParams")
            except _checks.TooDeepError:
                _checks.let_handlers_pass()
                pass  # no pair of numbers: an EPSG's own check refuses it
            except (TypeError, ValueError) as error:
                _checks.let_handlers_pass()
                _checks.settle(error)
                raise
            else:
                _check_pair(
                    self.epsg_tau, "syn.epsg_tau" if stim else "epsg_tau"
                )
        # a list in "SynapticPair" is named by the run's own check
        nested = (np.ndarray, list, tuple)[: 3 if stim == "Synaptic" else 1]
        if (
            stim in ("Synaptic", "SynapticPair")
            and isinstance(self.diff, nested)
            and (not isinstance(self.diff, np.ndarray) or self.diff.ndim)
        ):
            text = f"syn.diff must be a number, got {_checks.shown(self.diff)}"
            raise TypeError(text)


def _check_pair(tau: Any, name: str, where: str = "SynParams") -> None:
    """Raises for time constants of plain numbers that are not two of them.

    A NotPlainError is a TypeError and a ValueError: which of them it was
    depended on the stimulus.
    """
    held = isinstance(tau, list | tuple) or np.ndim(tau) > 0
    pair = tuple(tau) if held else ()
    if len(pair) != 2 or any(
        isinstance(x, list | tuple) or np.ndim(x) > 0 for x in pair
    ):
        raise _checks.fault(
            _checks.NotPlainError,
            f"{name} must be two numbers (rise, decay), "
            f"got {_checks.shown(tau)}",
            name,
            where,
        )


# a run uses only the fields of its stimulus (_checks._fields_of)
_checks.PARTLY_USED.add(id(SynParams))


def _own_events(events: Any, where: str) -> None:
    """Raises for a number that is not plain in an Event of a list or tuple.

    For what holds events when it is made (a SynParams, a Fixed): each
    Event itself is checked as it is now, all five fields. Events in
    another holder (a deque, an iterator, which this must not use up)
    and events of a class of the caller's are not looked at here: every
    function that computes with events checks each Event itself where it
    reads it, whatever holds them.
    """
    if type(events) is not tuple and type(events) is not list:
        return
    for i, e in enumerate(events):
        if type(e) is Event:
            try:
                _event_read(e, f"events[{i}]", where)
            except (TypeError, ValueError) as error:
                _checks.let_handlers_pass()
                _checks.settle(error)  # the holder's, not a later caller's
                raise


def _own_copy(syn: SynParams) -> SynParams:
    """Returns msoaxon's own copy of a SynParams itself, read once.

    The fields as they are at this moment, in a new SynParams that the
    caller cannot reach: what checks it and what computes with it read
    the copy, so nothing that the caller's code does to its own object
    afterwards is computed with. Nothing is checked here. The events are
    the caller's objects, in the holder that it gave.
    """
    return _checks.own_copy(syn)


def _field(syn: Any, name: str) -> Any:
    """Reads a field of a syn of a class of the caller's (_checks.field)."""
    return _checks.field(SynParams, syn, name)


def _epsg_tau_1x(epsg_tau: Any) -> None:
    """check_epsg_tau as in 1.x: for a syn of a class of the caller's."""
    rise, decay = epsg_tau
    if not (rise > 0 and decay > 0 and rise != decay):
        raise ValueError(
            "epsg_tau needs two different positive time constants, "
            f"got {epsg_tau!r}"
        )
    if not np.isfinite(rise + decay):
        raise ValueError(f"epsg_tau must be finite, got {epsg_tau!r}")


def check_epsg_tau(
    epsg_tau: tuple[float, float], where: str = "check_epsg_tau"
) -> None:
    """Rejects EPSG time constants that give NaN conductances.

    SynParams checks its own when it is built, and the models again
    before a run with an EPSG, since the field can be set later.

    Args:
        epsg_tau: The (rise, decay) time constants [ms].
        where: Whose they are, for the message about a bool.

    Raises:
        ValueError: If either time constant is not > 0 or not finite, or
            the two are equal: epsg_inv_peak divides by their difference.
        TypeError: For True or False as one of them (#431).
    """
    if epsg_tau is EPSG_TAU:
        return
    try:
        _checks.only_plain("epsg_tau", epsg_tau, where)
        rise, decay = epsg_tau
        if type(rise) is not float or type(decay) is not float:
            _checks.only_plain("epsg_tau", rise, where)
            _checks.only_plain("epsg_tau", decay, where)
    except (TypeError, ValueError) as error:
        _checks.let_handlers_pass()
        _checks.settle(error)  # SynParams's, not the run's that was given it
        raise
    if not (rise > 0 and decay > 0 and rise != decay):
        raise ValueError(
            "epsg_tau needs two different positive time constants, "
            f"got {epsg_tau!r}"
        )
    if not np.isfinite(rise + decay):
        raise ValueError(f"epsg_tau must be finite, got {epsg_tau!r}")


@_checks.numbers_first
def event_syn(
    source: Source, delay: float, amp: float, t_end: float
) -> SynParams:
    """Returns the SynParams of one run of an event source.

    Args:
        source: See as_source.
        delay: The delay passed to the source [ms].
        amp: The amplitude passed to the source.
        t_end: End of the run [ms].

    Returns:
        SynParams(t_end, events=source(delay, amp)).

    Raises:
        ValueError: If delay or amp is not finite, or t_end is nan or
            -inf.
    """
    _checks.finite(delay=delay, amp=amp)
    _checks.check_finite_or_inf(t_end=t_end)
    # SynParams checks the Events among them (plain_fields)
    return SynParams(t_end=t_end, events=tuple(source(delay, amp)))


# One table at a time. threadpoolctl's limit is set and put back by the same
# thread, with no other of msoaxon's between the two: overlapping limits in
# several threads put back each other's count, and left BLAS at one thread
# for the rest of the process (#433). Reentrant, for a signal's handler or a
# finalizer that computes a table in the middle of one.
_blas_lock = threading.RLock()

# How often a table is computed before it is given up, when another thread
# changes the BLAS thread count during each pass (#645). One pass more is
# enough for a limit that ends; only a thread that sets limits all the time
# uses them up.
_TABLE_TRIES = 5


def _loaded(path: pathlib.Path) -> ctypes.CDLL | None:
    """The library of this file if the process has it, or None.

    It never loads one. On Windows it is the one of that name, wherever it
    came from, as that is the one that NumPy was given.
    """
    if sys.platform == "win32":
        find = ctypes.WinDLL("kernel32").GetModuleHandleW
        find.argtypes, find.restype = [ctypes.c_wchar_p], ctypes.c_void_p
        handle = find(path.name)
        return ctypes.CDLL(str(path), handle=handle) if handle else None
    try:
        return ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
    except OSError:
        _checks.let_handlers_pass()
        return None


@functools.cache
def _wheel_blas() -> tuple[tuple[Any, Any], ...]:
    """The thread count of the OpenBLAS in NumPy's wheel: (get, set) pairs.

    For _one_blas_thread. The library is looked for in the folders where a
    wheel keeps it, and by "openblas" anywhere in its name, whose beginning
    can change. Empty for another BLAS (conda, MKL, Accelerate).
    """
    if not getattr(np, "__file__", None):  # from a loader without files
        return ()
    home = os.path.dirname(np.__file__)
    found = []
    for folder in (f"{home}.libs", os.path.join(home, ".dylibs")):
        for path in pathlib.Path(folder).glob("*openblas*"):
            library = _loaded(path)
            for prefix, suffix in itertools.product(
                ("scipy_", ""), ("64_", "_64", "")
            ):
                name = f"{prefix}openblas_%s_num_threads{suffix}"
                count = getattr(library, name % "get", None)
                limit = getattr(library, name % "set", None)
                if count is not None and limit is not None:
                    count.argtypes, count.restype = [], ctypes.c_int
                    limit.argtypes, limit.restype = [ctypes.c_int], None
                    found.append((count, limit))
                    break
    return tuple(found)


@contextlib.contextmanager
def _one_blas_thread() -> Iterator[Callable[[], bool]]:
    """Gives NumPy's BLAS one thread, and then the number it had.

    Yields a function that says if the count is still one. Ask it after the
    work: False means that another thread changed the count meanwhile, and
    that the work may have the last digits of several threads (#645). It
    reads the library of NumPy's wheel only, so with another BLAS (conda,
    MKL, Accelerate) such a change is not seen. Nor is one that was set
    back to one before the question.

    In two ways, always both. threadpoolctl knows a library by its file name
    and says nothing when it does not know one (NumPy 2.6.0 on Windows,
    #604), nor when another thread holds a limit of its own. The library in
    the folder of NumPy's wheel is asked itself, but need not be the one that
    NumPy uses in an unusual installation.
    A count that somebody else changed meanwhile is left as it is, unless
    they set it to one: that looks like ours (#645).
    """
    with _blas_lock:
        had = [(get, limit, get()) for get, limit in _wheel_blas()]
        left = [1] * len(had)
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                try:
                    for _, limit, _ in had:
                        limit(1)
                    yield lambda: all(get() == 1 for get, _, _ in had)
                finally:  # before threadpoolctl puts back what it found
                    left = [get() for get, _, _ in had]
        finally:
            for (_, limit, before), now in zip(had, left, strict=True):
                limit(before if now == 1 else now)


def _synaptic_1x(syn: Any) -> tuple[np.ndarray, np.ndarray]:
    """synaptic() for a syn of a class of the caller's: as in 1.x."""
    given = {f"syn.{k}": _field(syn, k) for k in ("t_end", "syn_freq", "gE")}
    _checks.number_1x(**given)
    t_end = float(given["syn.t_end"])
    if not 0 <= t_end < float("inf"):
        raise ValueError(f"syn.t_end must be finite and >= 0, got {t_end!r}")
    return _table(
        *map(float, given.values()),
        _checks.count_1x("syn.random_in", syn.random_in, 0),
    )


def synaptic(syn: SynParams) -> tuple[np.ndarray, np.ndarray]:
    """Makes the synaptic conductance: filtered noise convolved with an EPSG.

    The noise is gammatone-filtered and rectified. numpy's RNG differs
    from MATLAB's rng/randn, so the same seed gives a different
    (statistically equivalent) noise realisation.

    The table depends only on t_end, syn_freq, gE and random_in, and every
    Synaptic or SynapticPair run asks for it again, so recent tables are
    kept (see _table). The arrays are shared between calls and read-only.

    Args:
        syn: The settings (t_end, syn_freq, gE, random_in).

    Returns:
        (tSyn, gSyn): the time grid [ms] and the conductance on it, both
        read-only.

    Raises:
        ValueError: If t_end, syn_freq or gE is not a number, t_end is not
            finite and >= 0, or random_in not a whole number >= 0.
        RuntimeError: If another thread kept changing the BLAS thread
            count while a noise table was computed (docs/port.md).
    """
    if type(syn) is not SynParams:
        return _synaptic_1x(syn)
    syn = _own_copy(syn)  # read once: checked and used as read
    _checks.held("syn", syn, "synaptic")  # a field may have been set since
    given = {f"syn.{k}": getattr(syn, k) for k in ("t_end", "syn_freq", "gE")}
    _checks.check_number(**given)
    t_end = float(given["syn.t_end"])
    if not 0 <= t_end < float("inf"):
        raise ValueError(f"syn.t_end must be finite and >= 0, got {t_end!r}")
    # Python's floats: a float32 equals its double, so it finds the same entry,
    # but the table computed from it differs
    values = tuple(map(float, given.values()))
    for name, value in zip(given, values, strict=True):
        if value - value != 0.0:  # nan or inf: a nan gE gave a table of nan
            raise _checks.fault(
                ValueError,
                f"{name} must be finite, got {given[name]!r}",
                name,
                "synaptic",
            )
    return _table(*values, _checks.count("syn.random_in", syn.random_in, 0))


@functools.lru_cache(maxsize=16)
def _table(
    t_end: float, freq: float, g_e: float, random_in: int
) -> tuple[np.ndarray, np.ndarray]:
    """Computes synaptic()'s tables, cached on the fields that fix them."""
    dt = 0.01
    # MATLAB's 0:dt:t_end: the grid points up to t_end, and none after it.
    # A t_end on the grid but for rounding (0.3 / dt is 29.999999999999996)
    # keeps its point. The arange is the one an end on the grid always had,
    # so such ends keep their bits; one off the grid used to round to the
    # nearest point, up to half a step after t_end (A13).
    steps = t_end / dt
    nt = int(np.floor(steps + GRID_ALLOWANCE * max(1.0, steps))) + 1
    t = np.arange(0, t_end + dt / 2, dt)[:nt]
    n = np.random.default_rng(random_in).standard_normal(nt)

    wc = freq * 2 * np.pi / 1000  # center frequency
    gw = 24.7 * (4.37 * wc / (2 * np.pi) + 1)
    gam_filter = (
        (t / 1000) ** 4 * np.exp(-2 * np.pi * t * gw / 1000) * np.cos(t * wc)
    )
    # 17.57 normalises so max is G, 37 is the unitary epsg amplitude (Lehnert et
    # al)
    epsg = (
        g_e * 37 * 17.57 * ((1 - np.exp(-t / 1.0)) ** 1.3 * np.exp(-t / 0.27))
    )
    # np.convolve is BLAS dot products. One BLAS thread keeps the table's bits
    # the same however many threads the machine has, and stops pool workers
    # each starting a BLAS thread per core (a sweep ran 50x slower that way).
    # A pass during which another thread changed the count is thrown away
    # (#645): its digits must not reach the caller or the cache.
    for _ in range(_TABLE_TRIES):
        with _one_blas_thread() as still_one:
            rect_gam = np.maximum(np.convolve(gam_filter, n)[:nt], 0)
            g = np.convolve(rect_gam, epsg)[:nt]
            if still_one():
                break
    else:
        raise RuntimeError(
            "another thread changed the BLAS thread count during each of "
            f"{_TABLE_TRIES} passes over a noise table, so its last digits "
            "are not sure. Do not set BLAS limits in other threads while "
            "msoaxon computes"
        )
    t.flags.writeable = g.flags.writeable = False  # shared by every caller
    return t, g


@_checks.numbers_first
def interp_g(t_syn: np.ndarray, g_syn: np.ndarray, t: float) -> float:
    """Interpolates the conductance table like interp1q, but 0 outside it.

    MATLAB's interp1q gives NaN outside the table; TwoCptODE's guard
    against that is applied everywhere.

    Args:
        t_syn: The table's times [ms].
        g_syn: The table's conductances.
        t: The time [ms].

    Returns:
        The conductance at t as a float.

    Raises:
        ValueError: If t_syn is not finite and increasing, or g_syn is not
            one value for each of its times (np.interp does not look).
    """
    _checks.finite(t=t)
    # a list is made an array once, for the checks and for np.interp, which
    # would each make one of it; np.interp makes the same array of a list
    table = _checks.as_arrays(t_syn, g_syn)
    try:
        _checks.check_curve("t_syn", table[0], "g_syn", table[1])
        _checks.all_finite("g_syn", table[1])
    except ValueError:
        _checks.let_handlers_pass()
        if table[0] is t_syn and table[1] is g_syn:
            raise
        # in the words for what was given: a list is shown as a list
        _checks.check_curve("t_syn", t_syn, "g_syn", g_syn)
        _checks.all_finite("g_syn", g_syn)
        raise
    return _interp_g(table[0], table[1], t)


def _interp_g(t_syn: np.ndarray, g_syn: np.ndarray, t: float) -> float:
    """interp_g without its checks, for the tables this module built.

    A stimulus asks for it at every time step, and its tables are made
    here, in order.
    """
    return float(np.interp(t, t_syn, g_syn, left=0.0, right=0.0))


_watch.watch(__name__)  # caches are keyed by its constants (_watch.key)

_namespaces.register(__name__)
