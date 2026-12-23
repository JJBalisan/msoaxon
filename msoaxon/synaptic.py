"""Synaptic input conductance (port of Synaptic.m).

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Synaptic.m
(the other MATLAB files: the same address with their name)
"""

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from msoaxon import _checks, _watch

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

    Attributes:
        t: Onset [ms], at or after 0 and before the run's t_end.
        node: The compartment it enters, 1-indexed. In two_cpt, 1 is the
            soma and anything else the axon compartment.
        g: Peak conductance [nS]; mso_axon's and two_cpt's `I` scales
            every event's g, so pass I=1.0 to use the peaks as given.
        tau: The (rise, decay) time constants [ms], 0 < rise < decay.
        e_rev: Reversal potential [mV]: 0 for an EPSG, below rest for a
            glycinergic IPSG.
    """

    t: float
    node: int = 1
    g: float = 1.0
    tau: tuple[float, float] = EPSG_TAU
    e_rev: float = 0.0

    def __post_init__(self) -> None:
        """Keeps node as a Python int.

        Raises:
            ValueError: If node is not a whole number.
            TypeError: For True or False as one of its numbers (#431).
        """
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
    amp * waveform to within the swing of v (1e-3 of it). A run's I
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
    rate: float,
    amp: float,
    t0: float = T0,
    node: int = 1,
    tau: tuple[float, float] = EPSG_TAU,
) -> tuple[Event, ...]:
    """Returns a regular train of EPSC-shaped current events.

    Args:
        n: The number of pulses.
        rate: The pulse rate [Hz].
        amp: Each pulse's peak current [pA].
        t0: The first onset [ms].
        node: The compartment it enters, 1-indexed.
        tau: The (rise, decay) time constants of each pulse [ms].

    Returns:
        n current events, 1000 / rate ms apart.

    Raises:
        ValueError: If n is not a whole number >= 1, rate is not
            finite and > 0, or amp, t0 or a time constant is not finite.
    """
    n = _checks.count("n", n)
    _checks.check_finite(rate=rate)
    if rate <= 0:
        raise ValueError(f"rate must be > 0, got {rate!r}")
    _checks.finite(amp=amp, t0=t0)
    tau = _pair("tau", tau)  # once: every pulse has the same
    return tuple(
        current_event(t0 + k * 1000.0 / rate, amp, node, tau) for k in range(n)
    )


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class Inhibition:
    """An inhibitory event timed against the first EPSG of a pair.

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

    def __post_init__(self) -> None:
        """Refuses True or False as one of its numbers (#431)."""
        _checks.plain_fields(self)


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class Fixed:
    """A fixed event list whose peaks scale with the searched amplitude.

    The simplest event source (see Source): the list is the shape of
    the input, and the search's amplitude multiplies every g, as `I`
    does in mso_axon("Events", ...). It has no delay.

    Attributes:
        events: The events; their g is the peak at amplitude 1.
    """

    events: tuple[Event, ...]

    @functools.partial(_checks.numbers_first, own=True)
    def __call__(self, _delay: float, amp: float) -> tuple[Event, ...]:
        """Returns the events with every peak multiplied by amp.

        Raises:
            ValueError: If amp is not finite.
        """
        _checks.finite(amp=amp)
        # a Fixed, or events in it, of a class of the caller's: viewed
        own = _checks.taken(self, 2, (), None, "Fixed", "Fixed")
        events = own.events
        if not (type(events) is tuple or type(events) is list):
            # a deque, a named tuple: read once, and its events checked as
            # those of a tuple are (one may have been changed since)
            events = tuple(events)
            _checks.held("events", events, "Fixed")
        out = []
        fields = ("t", "node", "g", "tau", "e_rev")
        for i, e in enumerate(events):
            # read once, checked, and the product is of what was checked
            # (fields_read): by name, whatever the event's class is, and
            # the error says which event it is
            g = _checks.fields_read(e, fields, f"events[{i}]", "Fixed", Event)[
                2
            ]
            out.append(_checks.replaced(e, g=g * amp))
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

    def __post_init__(self) -> None:
        """Refuses True or False as one of its numbers (#431)."""
        _checks.plain_fields(self)

    @functools.partial(_checks.numbers_first, own=True)
    def __call__(self, delay: float, amp: float) -> tuple[Event, ...]:
        """Returns the events of one trial at this delay and amplitude.

        The pre-pulses and the time constants are checked again here: a
        list may have changed since the source was made.

        Raises:
            ValueError: If delay, amp or a time constant is not finite.
            TypeError: For a number that is used and is not plain.
        """
        _checks.finite(delay=delay, amp=amp)
        # of a class of the caller's, or with such an inh: viewed
        own = _checks.taken(self, 2, (), None, "PairSource", "PairSource")
        # every field that is read here, by name: one may have been
        # changed since the source was made
        # and each is read once: what is computed with below is what was
        # checked here (a property of a derived class may say another
        # value at each reading)
        start, node, node2, tau, pre = _checks.fields_read(
            own,
            ("start", "node", "node2", "tau", "pre"),
            "PairSource",
            "PairSource",
            PairSource,
        )
        inh = own.inh
        tau = _pair("tau", tau)
        out = [Event(start + dt, node, g, tau) for dt, g in pre]
        if inh is not None:
            # the fields read here, by name, whatever inh's class is: an
            # Event in its place has no checked dt. As ipsg, without its
            # refusal of what is not finite: a run refuses that in its own
            # words (check_events)
            dt, inh_node, g, e_rev, inh_tau = _checks.fields_read(
                inh,
                ("dt", "node", "g", "e_rev", "tau"),
                "inh",
                "PairSource",
                Inhibition,
            )
            out.append(Event(start + dt, inh_node, g, tuple(inh_tau), e_rev))
        out.append(Event(start, node, amp, tau))
        out.append(
            Event(start + delay, node if node2 is None else node2, amp, tau)
        )
        return tuple(out)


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
    # nothing of an event is read here: the Fixed reads what it is called
    # for, and a run what it uses
    events = tuple(events)
    if not events:
        raise ValueError('"Events" needs at least one Event')
    return Fixed(events)


def _own_events(events: Any, name: str, where: str = "") -> tuple[Event, ...]:
    """Returns the events as a tuple of Events of the class Event itself.

    For events that come from the caller (a list, a source's result,
    syn.events): an Event itself is kept, and anything else (an object of
    a class derived from Event, an object that is only like one) is put
    behind a view (_checks.view_of), one for each object. Nothing of it
    is read here. What a run, a search or a probe then reads of a view is
    read of the caller's object once, checked then and kept, so no
    property of a class of the caller's can say one value to a check and
    another to the run, and a field that nothing uses is never read. An
    Event changed after it was made is still as it was changed: each
    reader checks the fields it reads (fields_read).

    A tuple of nothing but Events is returned as it is.

    Args:
        events: The events, in any holder that can be read once.
        name: What holds them, for the message: "events".
        where: The function, if no wrapper names it.

    """
    if type(events) is tuple and all(map(_is_event, events)):
        return events
    if not (type(events) is tuple or type(events) is list):
        events = tuple(events)  # a deque, an iterator: read once
    seen: dict[int, Any] = {}  # one view for an object that is there twice
    return tuple(
        [
            e
            if type(e) is Event or _checks.is_view(e, Event)
            else _checks.view_of(e, Event, seen, f"{name}[{i}]", where)
            for i, e in enumerate(events)
        ]
    )


def _is_event(event: Any) -> bool:
    """Whether it is an Event of the class Event itself."""
    return type(event) is Event


def _own_inhibition(inh: Any) -> Inhibition:
    """_own_events for a PairSource's inh: an Inhibition itself."""
    if type(inh) is Inhibition:
        return inh
    dt, g, tau, e_rev, node = _checks.fields_read(
        inh, ("dt", "g", "tau", "e_rev", "node"), "inh", "", Inhibition
    )
    return Inhibition(dt, g, tau, e_rev, node)


def _own_syn(syn: Any, check: bool = True, where: str = "") -> "SynParams":
    """_own_events for a run's syn: a SynParams of the class itself.

    A model's wrapper calls it (_read_syn, _checks.no_mode), so the
    wrapper's check and the run read the same copy: one reading for a run.

    A SynParams itself is returned as it is (the run checks it). An
    object of a class derived from it, or one that is only like it (a
    SimpleNamespace with an epsg_tau), is put behind a view
    (_checks.view_of): the run reads of it the fields of its stimulus,
    each once, checked as plain then, and a field that it has not is the
    default. Only what gets its fields from a __getattr__ is read here,
    every field, into a SynParams. That the EPSG's time constants suit
    an EPSG is checked by the run that uses them.

    Raises:
        TypeError: For a number that is not plain, and for what has no
            field of a SynParams at all (text, a dict).
    """
    if type(syn) is SynParams:
        return syn
    own = _checks.viewed(syn, SynParams, "syn", where)
    if own is not None:
        # of a derived class, or with fields of a SynParams: a view, which
        # reads and checks a field when the run first uses it
        return own
    # what gets its fields from a __getattr__: every field is asked for
    own = object.__new__(SynParams)  # no check of fields that are not used
    found = False
    for field in dataclasses.fields(SynParams):
        value = getattr(syn, field.name, _checks._MISSING)
        if value is _checks._MISSING:
            value = field.default
        else:
            found = True
        setattr(own, field.name, value)
    if not found:
        raise _checks.fault(
            TypeError,
            f"syn must be a SynParams, got {_checks.shown(syn)}: it has "
            "none of a SynParams' fields. Pass synaptic.SynParams(...)",
            "syn",
            "",
        )
    if check:  # not for a model's wrapper, which checks what it gets back
        own.only_plain()
    return own


def _read_syn(syn: Any, where: str = "") -> Any:
    """Returns a run's syn as msoaxon's own: None, a SynParams or a view."""
    if syn is None or type(syn) is SynParams:
        return syn
    return _own_syn(syn, False, where)


_checks.READ_SYN.append(_read_syn)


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
        _checks.check_seed("rng", rng)
        rng = np.random.default_rng(rng)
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
        _checks.check_finite(delay=delay)
        if np.shape(nodes) != (2,):
            raise ValueError(f"nodes must be two compartments, got {nodes!r}")
        nodes = [_checks.whole("nodes", node) for node in nodes]
        _checks.check_seed("rng", rng)
        rng = np.random.default_rng(rng)
        first = fibre_events(n, rng, t0, node=nodes[0], **kw)
        second = fibre_events(n, rng, t0 + delay, node=nodes[1], **kw)
        return tuple(sorted(first + second, key=lambda e: e.t))
    except (TypeError, ValueError) as error:
        _checks.name_caller(error, bilateral_events.numbers)  # type: ignore[attr-defined]
        raise


# The numbers of the two drives. They check them in their own bodies and
# have no wrapper: coincidence tells by their code objects whose call
# refused a keyword (_BILATERAL_CODE). Kept on the functions: a constant of
# this module is one that a script may rebind (_watch).
fibre_events.numbers = _checks.numeric_arguments(fibre_events)  # type: ignore[attr-defined]
bilateral_events.numbers = _checks.numeric_arguments(bilateral_events)  # type: ignore[attr-defined]


def check_events(
    events: tuple[Event, ...], n_max: int | None, t_end: float
) -> None:
    """Rejects an "Events" list the right-hand sides could not evaluate.

    Args:
        events: The SynParams.events tuple.
        n_max: The number of compartments an event may enter, or None
            to skip that check.
        t_end: End of the run [ms].

    Raises:
        ValueError: If there is no event, a node is out of range, an
            onset is before 0 or not before t_end, rise is not below
            decay (epsg_inv_peak divides by their difference) or either
            is not positive, or decay, g or e_rev is not finite.
    """
    if not events:
        raise ValueError('"Events" needs at least one Event in syn.events')
    # the one reading of events that are not Events themselves (of a class
    # derived from Event, or only like one): what is checked below is that
    events = _own_events(events, "events", "check_events")
    for i, e in enumerate(events):
        if type(e.tau) is not tuple:  # the pair itself, before it is read
            _checks.only_plain(f"events[{i}].tau", e.tau, "check_events")
        rise, decay = e.tau
        if not (
            type(e.t) is float
            and type(e.g) is float
            and type(e.e_rev) is float
            and type(rise) is float
            and type(decay) is float
            and type(e.node) is int
        ):  # what the run reads, as it is now: floats hold no bool
            for name, value in (
                ("t", e.t),
                ("node", e.node),
                ("g", e.g),
                ("tau", rise),
                ("tau", decay),
                ("e_rev", e.e_rev),
            ):
                _checks.only_plain(f"events[{i}].{name}", value, "check_events")
        if n_max is not None and not 1 <= e.node <= n_max:
            raise ValueError(
                f"events[{i}].node must be 1..{n_max} (1-indexed), got {e.node}"
            )
        if not 0 <= e.t < t_end:
            raise ValueError(
                f"events[{i}].t must be in [0, t_end={t_end}), got {e.t}"
            )
        if not 0 < rise < decay:
            raise ValueError(
                f"events[{i}].tau needs 0 < rise < decay, got {e.tau}"
            )
        if not np.isfinite(decay):
            raise ValueError(f"events[{i}].tau must be finite, got {e.tau}")
        if not (np.isfinite(e.g) and np.isfinite(e.e_rev)):
            raise ValueError(
                f"events[{i}] needs finite g and e_rev, got {e.g}, {e.e_rev}"
            )


def event_arrays(events: tuple[Event, ...]) -> dict[str, np.ndarray]:
    """Lays the events out as read-only arrays for the right-hand sides.

    Of a list or a tuple of events it refuses a number that is not plain
    (an event may have been changed after it was made). It checks nothing
    else: check_events refuses a value that is not finite, and a run calls
    that first.

    Args:
        events: The SynParams.events tuple (see check_events).

    Returns:
        dict with t, k (0-based compartment), g, rise, decay, inv_peak
        (epsg_inv_peak per event) and e_rev, one entry per event.
    """
    if not (type(events) is list or type(events) is tuple):
        # a deque, a named tuple, an iterator: read once, here, and its
        # events checked as those of a tuple are
        events = tuple(events)
    # an event of a class of the caller's: one view for each object, so
    # one that is there twice is read once
    events = _own_events(events, "events", "event_arrays")
    # Each field is read once, here, and what was read is checked and
    # then computed with: by name, whatever the event's class is (one
    # derived from Inhibition with a t of its own has no checked t)
    ts, nodes, gs, taus, e_revs = [], [], [], [], []
    for e in events:
        ts.append(e.t)
        nodes.append(e.node)
        gs.append(e.g)
        taus.append(e.tau)
        e_revs.append(e.e_rev)
    _checks.column("events", "t", ts, float, "event_arrays")
    _checks.column("events", "node", nodes, int, "event_arrays")
    _checks.column("events", "g", gs, float, "event_arrays")
    _checks.column("events", "e_rev", e_revs, float, "event_arrays")
    for i, tau in enumerate(taus):
        if not (
            type(tau) is tuple
            and len(tau) == 2
            and type(tau[0]) is float
            and type(tau[1]) is float
        ):
            _checks.only_plain(f"events[{i}].tau", tau, "event_arrays")
    out = {
        "t": np.array(ts, dtype=float),
        "k": np.array([node - 1 for node in nodes], dtype=np.intp),
        "g": np.array(gs, dtype=float),
        "rise": np.array([tau[0] for tau in taus], dtype=float),
        "decay": np.array([tau[1] for tau in taus], dtype=float),
        "inv_peak": np.array(
            [_inv_peak(tuple(tau)) for tau in taus], dtype=float
        ),
        "e_rev": np.array(e_revs, dtype=float),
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


@_checks.numbers_first
def event_currents(
    t: float, v: np.ndarray, ev: dict[str, np.ndarray], scale: float
) -> np.ndarray:
    """Returns each event's current [pA] at time t; positive depolarises.

    scale * g * (e_rev - v) * waveform per event, the waveform being
    epsg_unitary's expression with the same float order (the mask
    (t > 0), the clamp at epsg_floor and near pairs' _near_diff included).

    Args:
        t: Time [ms].
        v: The voltage [mV] of each event's compartment, one per event.
        ev: event_arrays(...).
        scale: The run's I, multiplying every peak.

    Returns:
        The currents, one per event.

    Raises:
        ValueError: If v is not one voltage for each event: NumPy would
            repeat a short one and make a table of a column. Also if t
            or scale, a voltage or a value of ev that is read here is
            not finite.
        TypeError: For True or False as t or scale, or among the arrays
            of ev that are read here (#431).
    """
    _checks.finite(t=t, scale=scale)
    _checks.all_finite("v", v)
    # each entry is read once: what is checked is what is computed from
    keys = ("t", "g", "rise", "decay", "inv_peak", "e_rev")
    onset, g, rise, decay, inv_peak, e_rev = read = [ev[key] for key in keys]
    for key, value in zip(keys, read, strict=True):
        _checks.only_plain(f"ev[{key!r}]", value, "event_currents")
        _checks.all_finite(f"ev[{key!r}]", value, "event_currents")
    if np.shape(v) != np.shape(onset):
        raise ValueError(
            "v must be one voltage for each event, got shapes "
            f"{np.shape(v)} and {np.shape(onset)}"
        )
    te = t - onset
    tc = np.maximum(te, _floor(rise, decay))
    diff = np.exp(-tc / decay) - np.exp(-tc / rise)
    near = _near(rise, decay)
    if near.any():
        diff = np.where(near, _near_diff(tc, rise, decay), diff)
    wave = inv_peak * (te > 0) * diff
    return scale * g * (e_rev - v) * wave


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
    return _near(rise, decay)


def _near(rise: Any, decay: Any) -> Any:
    """epsg_near for time constants that were checked already."""
    return np.abs(decay - rise) < EPSG_NEAR * np.minimum(rise, decay)


def epsg_floor(rise: Any, decay: Any) -> Any:
    """Returns the lowest t [ms] the waveform's exponentials are taken at.

    EPSG_T_FLOOR, or minus the shorter time constant if that is higher, so
    that no exponential exceeds e before onset: exp(1 / 0.001) overflowed,
    and 0 * inf gave NaN, for a rise of 0.001 ms (A5). The masked value
    before onset is still -0.0, as it was.

    Raises:
        TypeError: For True or False as either, or among either's
            values (#431).
        ValueError: For nan or inf as either, or among either's values.
    """
    for name, value in (("rise", rise), ("decay", decay)):
        _checks.only_plain(name, value, "epsg_floor")
        _checks.all_finite(name, value, "epsg_floor")
    return _floor(rise, decay)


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
    exactly.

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
    if tau == EPSG_TAU:
        return 1 / EPSG_NORM
    rise, decay = map(float, tau)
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

    Attributes:
        t_end: End of the conductance table [ms]; there is no input after
            it. Give it the run's length: a run that is cut short because
            it was left out issues msoaxon.ShortInputWarning.
        freq: Input frequency [Hz].
        gE: EPSG conductance (non-meaningful units).
        VsynE: Excitatory reversal potential [mV].
        random_in: RNG seed.
        diff: Time offset of the second input for SynapticPair [ms].
        f: Sine frequency [Hz].
        epsg_tau: EPSG/EPSGpair (rise, decay) [ms]; Myoga et al 2014
            used decay 0.3.
        events: The "Events" stimulus: any number of Event records (see
            Event); ignored by the other stimuli.
    """

    t_end: float = DefaultTEnd(20.0)
    freq: float = 350.0  # input frequency [Hz]
    gE: float = 1.3e7  # epsg conductance (non-meaningful units)
    VsynE: float = 0.0  # excitatory reversal potential [mV]
    random_in: int = 1396  # RNG seed
    diff: float = 1.0  # time offset of the second input for SynapticPair [ms]
    f: float = 200.0  # sine frequency [Hz]
    # EPSG/EPSGpair (rise, decay) [ms]; Myoga et al 2014 used decay 0.3
    epsg_tau: tuple = EPSG_TAU
    events: tuple[Event, ...] = ()  # the "Events" stimulus (see Event)

    def __post_init__(self) -> None:
        """Checks the EPSG kinetics (check_epsg_tau).

        Raises:
            TypeError: For True or False as one of its numbers (#431).
        """
        self.only_plain()
        check_epsg_tau(self.epsg_tau, "SynParams")

    def only_plain(self) -> None:
        """Raises TypeError for one of its numbers that is not plain (#431).

        When it is made, and again before a run: a field can be set later.
        Not for a view of a caller's object (_checks.view_of), which
        checks each field as the run first reads it and reads no other.
        """
        if _checks.is_view(self):
            return
        if not (
            type(self.t_end) is float
            and type(self.freq) is float
            and type(self.gE) is float
            and type(self.VsynE) is float
            and type(self.random_in) is int
            and type(self.diff) is float
            and type(self.f) is float
        ):  # what nearly every one is
            _checks.plain_fields(self)
        if self.epsg_tau is not EPSG_TAU:
            # looked at for every run, also one that does not read it
            try:
                _checks.only_plain("epsg_tau", self.epsg_tau, "SynParams")
            except _checks.TooDeepError:
                pass  # no pair of numbers: an EPSG's own check refuses it
            except (TypeError, ValueError) as error:
                _checks.settle(error)
                raise


# a run uses only the fields of its stimulus (_checks._fields_of)
_checks.PARTLY_USED.add(id(SynParams))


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
    # nothing of an event is read here: the run that is given the syn
    # reads what it uses, once
    return SynParams(t_end=t_end, events=source(delay, amp))


def _event_syn(
    source: Source, delay: float, amp: float, t_end: float
) -> "SynParams":
    """event_syn for a search, a probe or a measure of msoaxon's own.

    What the source returns is put behind views here (_own_events), so
    every run that the function then makes of this syn reads the same
    views: an event of a class of the caller's is read once, however
    many runs use it.
    """
    _checks.finite(delay=delay, amp=amp)
    _checks.check_finite_or_inf(t_end=t_end)
    events = _own_events(source(delay, amp), "events", "event_syn")
    return SynParams(t_end=t_end, events=events)


def synaptic(syn: SynParams) -> tuple[np.ndarray, np.ndarray]:
    """Makes the synaptic conductance: filtered noise convolved with an EPSG.

    The noise is gammatone-filtered and rectified. numpy's RNG differs
    from MATLAB's rng/randn, so the same seed gives a different
    (statistically equivalent) noise realisation.

    The table depends only on t_end, freq, gE and random_in, and every
    Synaptic or SynapticPair run asks for it again, so recent tables are
    kept (see _table). The arrays are shared between calls and read-only.

    Args:
        syn: The settings (t_end, freq, gE, random_in).

    Returns:
        (tSyn, gSyn): the time grid [ms] and the conductance on it, both
        read-only.

    Raises:
        ValueError: If t_end, freq or gE is not a number, t_end is not finite
            and >= 0, or random_in not a whole number >= 0.
    """
    syn = _read_syn(syn, "synaptic")  # a syn of another class: a view
    _checks.held("syn", syn, "synaptic")  # a field may have been set since
    given = {f"syn.{k}": getattr(syn, k) for k in ("t_end", "freq", "gE")}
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
    with threadpool_limits(limits=1, user_api="blas"):
        rect_gam = np.maximum(np.convolve(gam_filter, n)[:nt], 0)
        g = np.convolve(rect_gam, epsg)[:nt]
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
