"""Coincidence-detection windows comparable to Myoga et al 2014.

Myoga et al 2014: Nat Commun 5:3790.

Their protocol: two identical EPSGs at relative times stepped in 20 us, peak
conductance set just above G_t (50% spike probability for coincident inputs),
spike probability measured per delay, and the width of that curve at half
maximum reported (221 us without inhibition, 35 C, adult gerbil).

With a fixed input size G, a model spikes at delay dt exactly when its threshold
there is at or below G. With symmetric trial-to-trial noise in the effective
threshold, probability is 50% where threshold(dt) == G, so the 50%-probability
delays follow from a finely resolved threshold curve. That equals the width at
half maximum when probability peaks near 100%, which is how Myoga et al set up
their protocol. If noise keeps the peak lower (e.g. 85%), the half-maximum width
comes out wider than this estimate (~10% in the two-compartment model).
`spike_probability` checks this with noisy runs.

A run spikes when the axon rises `criterion` above the soma: 10 mV (FACTOR) by
default, as in the MATLAB EPSG-pair sweeps, or a fraction of the model's own
spike height, criterion=Relative(0.5) (issue #21; see axon_spike_height).

This is new analysis code, not part of the MATLAB port: it uses the predictive
search of _bisect (bisection helped by interpolation) rather than
BinarySearch.m's halving search.

Event lists (issue #78). The searches above drive an EPSG pair; passing
`events=` drives them with the "Events" stimulus instead, and the protocols
at the end of the module (fibre counts, pre-pulses, Casarez-style ITD sweeps,
and the `dt_inh` axis of issue #77) are built on it. `events` is an event
*source*, a callable (delay, amp) -> tuple of synaptic.Event, or a plain event
tuple, which scales with the searched amplitude; the search runs it with
I = 1 and varies amp, so a source can hold some events fixed (a pre-pulse, an
IPSG) while it scales the rest. Calls without `events` are untouched.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import contextvars
import dataclasses
import functools
import inspect
import math
from collections.abc import Callable, Sequence
from concurrent import futures
from typing import Any, NamedTuple, TypeVar

import numpy as np
from scipy import optimize

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _dispatch,
    _fast,
    _keywords,
    _namespaces,
    _parallel,
    _solve,
    _watch,
    measure,
    models,
    multi,
    synaptic,
)

START = _common.START
T_END = _common.T_END
# spike = axon rises this far above soma (as in the EPSGpair sweeps)
# The papers' criterion [mV], a plain number: give it and a cell of any
# kind gets 10 mV. A protocol that is given no criterion has
# _common.FACTOR, which a Cell reads as its own height (models._height).
FACTOR = 10.0
# lowest_threshold's check for a lower minimum: at least this many delays,
# and more for a span above 0.5 ms, so that they are never further apart
# than GRID_STEP (#442)
GRID_DELAYS = 21
GRID_STEP = 0.05  # [ms]
# axon_spike_height's run, as a multiple of the 10 mV threshold
HEIGHT_AT = 2.0
HEIGHT_REL_TOL = 1e-3  # that threshold's tolerance: the height is flat there


@_checks.input_class
@dataclasses.dataclass(frozen=True)
class Relative:
    """A spike criterion as a fraction of the model's own spike height.

    criterion=Relative(0.5) asks for axon - soma to reach half of
    axon_spike_height() for the same configuration, instead of FACTOR mV.

    The height is that of the call's own EPSG pair, coincident, at twice
    its 10 mV threshold: the reference follows the call (#428).

    - A call with the pair (no events): the pair with its epsg_tau, at its
      input_node and input_node2.
    - events=synaptic.PairSource(...): the source's pair, with its tau,
      node and node2.
    - dt_inh= or inh= (or a PairSource with inh=): that pair with the
      IPSG, at its own peak and timing, so the spike the cell fires under
      the inhibition.
    - A pre-pulse (prepulse_coincident_thresholds(), or a PairSource with
      pre=): the pair with the pre-pulse; the threshold with no pre-pulse
      keeps the plain pair's.
    - Event lists (spiking_trials(), or a tuple of events): the pair read
      from all the excitatory events (reversal at or above 0 mV) together.
      Its time constants are those that carry the most peak conductance,
      and its sites the one or two compartments that receive the most;
      the two are chosen each by itself, and a tie goes to the shorter
      time constants and the lower compartment. Inhibitory events are left
      out: only a PairSource brings its IPSG and pre-pulses into the
      reference. spiking_trials() has one criterion for all its lists, so
      a list can spike in one batch and not in another: to compare
      batches, give the criterion in mV (spike_criterion()).
    - bilateral_spike_probability(), fibre_window() and itd_tuning(): one
      EPSG a side with the drive's tau, at its nodes.
    - An event source that is a function of your own cannot be read: the
      pair with the call's epsg_tau, at its input_node and input_node2.

    Where a call with events also names the pair, with an epsg_tau other
    than the default or an input_node other than 1 or an input_node2,
    that setting of the reference is the call's. Each setting
    is taken by itself: a call that names only epsg_tau still has the
    source's sites. Only coincident_threshold() and its curve take sites
    with events; coincidence_window() and spike_probability() refuse an
    input_node other than 1 and an input_node2 with events, as before.
    With the default time constants and sites and no inhibition or
    pre-pulse the reference is the plain pair's, as it always was.

    In two_cpt every conductance uses its own compartment's voltage.
    For reproducibility, an event source at the axon keeps an event
    reference, including both sites of a split pair in either order.
    A somatic pair alone uses the plain pair. A two_cpt accepts a second
    site through events only.

    The reference is measured with the values given, as doubles: a
    float16 timing counts as the double of the same value, and so does
    the fraction.

    Relative.of(obj) makes one from an object of a class of your own.

    Attributes:
        fraction: The fraction of the spike height, strictly between 0
            and 1.
    """

    fraction: float

    of = _checks.of

    def __post_init__(self) -> None:
        """Checks the fraction.

        Raises:
            ValueError: If the fraction is not strictly between 0 and 1.
            TypeError: If it is True or False (#431).
        """
        if type(self) is Relative:  # one of a caller's class: as in 1.x
            _checks.plain_fields(self)
        if not 0 < self.fraction < 1:
            raise _checks.fault(
                ValueError,
                f"Relative needs a fraction strictly between 0 and 1, got "
                f"{self.fraction!r}",
                "fraction",
                "Relative",
            )


# a float is absolute [mV]; a Relative is a fraction of axon_spike_height()
Criterion = float | Relative


class _Largest:
    """What the largest run of a search was given, to make it once more.

    For coincident_threshold's check of a search that found nothing
    (_check_elsewhere). It holds what msoaxon had read and built for the
    run, so that nothing of the caller's is called again: an event source
    need not give the same events twice.

    Attributes:
        given: Of the last _respond: its cell, stimulus, start, stop,
            amplitude, input_node and SynParams.
        ran: (the search's amplitude, given) of the largest run that
            ended, of those made in Python; None if there was none.
    """

    def __init__(self) -> None:
        self.given: tuple[Any, ...] | None = None
        self.ran: tuple[float, tuple[Any, ...]] | None = None

    def ended(self, I: float) -> None:
        """Notes that the last run, at the search's amplitude I, ended."""
        if self.given is not None and (self.ran is None or self.ran[0] < I):
            self.ran = I, self.given

    def run(self, ceiling: float) -> tuple[float, tuple[Any, ...]] | None:
        """Returns (amplitude, given) of the search's largest run, or None.

        A search in Rust that ended by itself ran at its ceiling: given is
        then the run it was built from, which this puts at that amplitude
        as the search does (of a source's events only the last two, the
        pair: _respond's hold). None: the search made no run, as with a
        ceiling below the least amplitude that a search tries.
        """
        if ceiling < _bisect.LEAST:
            return None
        if self.ran is not None or self.given is None:
            return self.ran
        top = float(min(ceiling, _bisect.MOST))
        cell, stim, start, stop, amp, input_node, syn = self.given
        if stim == "Events":
            pair = [
                dataclasses.replace(e, g=e.g * top) for e in syn.events[-2:]
            ]
            syn = dataclasses.replace(syn, events=(*syn.events[:-2], *pair))
        else:
            amp = top
        return top, (cell, stim, start, stop, amp, input_node, syn)


def _give(numbers: np.ndarray, last: int | None) -> tuple[str, bool]:
    """Returns which node to give a cell that fired elsewhere, and if any.

    numbers: the compartments that met the criterion, 1-indexed. last:
    the cell's last node (multi._last_node), or None for a morphology of
    a class of the caller's, whose range is not read here. Only a node
    that the cell takes is advised (#606): a compartment after its last
    node, a dendrite's or one behind them, is refused by Multi(node=...).
    The second value is False where none of them can be read: the text
    then says so.
    """
    give = "Give the cell a node that met the criterion, Multi(node=...) with "
    if last is None or numbers[-1] <= last:
        return f"{give}one of those compartments", True
    readable = numbers[numbers <= last]
    if not readable.size:
        return (
            "The compartments that fired lie beyond the nodes that can be "
            f"read, 1 to {last}"
        ), False
    which = _compartments(readable)
    one_of = "one of " if readable.size > 1 else ""
    return (f"{give}{one_of}{which} (the cell's nodes are 1 to {last})"), True


def _reads_as_silence(found: str, give: str, any_node: bool) -> ValueError:
    """coincident_threshold's error where the axon fired elsewhere (#506).

    found: _check_elsewhere's sentence, without its full stop. give,
    any_node: _give's advice and whether it names a node.
    """
    lower = (
        ", or give a lower criterion"
        if any_node
        else ". Give a lower criterion"
    )
    return ValueError(
        f"{found}. A threshold of inf would read as no spike anywhere. "
        f"{give}{lower}"
    )


def _check_elsewhere(
    largest: _Largest,
    ceiling: float,
    factor: float,
    unit: str,
    error: Callable[[str, str, bool], ValueError],
) -> None:
    """Raises if a search found no spike, but the axon met the criterion.

    An input beyond the cell's node, or one that only a compartment
    further down answers, can fire the axon without a spike at the node:
    inf would read as "nothing fires" (#506). One more run, the search's
    largest, says which compartments rose `factor` mV above the soma.
    If one also stands `factor` above its own start, at one moment once the
    input has started (_stands), the same cell is run once more without the
    input, and only what the input adds to that run counts (_by_input): not
    a drift from a start away from rest, before the input or still under
    way when it starts, nor a spike that comes without it (#476). If the
    solver fails on that run there is nothing to compare with, and what
    _stands found is reported.

    Left out, and inf is then the answer: a cell with no sodium current
    (_has_sodium), which cannot fire; the dendrites, which an input there
    depolarises with no spike; a Two, whose one axon compartment is the
    one that the search reads.

    Raises:
        ValueError: If a compartment of the axon other than the cell's
            node met the criterion in that run: what `error` makes of
            the sentence that says so and of the advice (_give).
    """
    # This reads the other compartments above the soma, whatever the cell
    # measures its criterion from (models._Kind.from_start): comparing the
    # kinds by one rule is #626's work, and until then it stays the papers'.
    run = largest.run(ceiling)
    if run is None:
        return
    largest_amp, (cell, stim, start, stop, amp, input_node, syn) = run
    if models._of(cell).lack(models._AXON) or not _has_sodium(cell):
        return
    own = _bisect.Own()
    try:
        # no stop: the node does not spike, but it can drift past the
        # criterion before the input, and a stop there would end the run
        t, x = _dispatch._run(
            cell, stim, start, stop, amp, T_END, input_node=input_node, syn=syn,
            _own=own,
        )  # fmt: skip
    except RuntimeError as e:
        _checks.let_handlers_pass()
        if own.failed(e):
            return  # no more is known than the search found
        raise
    morph = (cell.kw or {}).get("morph")
    morph = multi.LUMPED if morph is None else multi._read_once(morph)
    n = morph.n
    v = x[:, :n]
    above_soma = v - v[:, :1]
    node = _dispatch.axon_column(cell)
    # each onset is a time of the run
    during = t >= (_first_event(syn) if stim == "Events" else min(start, stop))
    met = _stands(v, during, factor)
    met[[0, node]] = False
    dendrites = (morph.lateral, morph.medial)
    for dendrite in dendrites:
        if dendrite is not None:
            met[np.asarray(dendrite) - 1] = False
    if not met.any():
        return
    if stim == "Events":
        syn = _silenced(syn)
    try:
        alone, x = _dispatch._run(
            cell, stim, start, stop, 0.0, T_END, input_node=input_node, syn=syn,
            _own=own,
        )  # fmt: skip
    except RuntimeError as e:
        _checks.let_handlers_pass()
        if not own.failed(e):
            raise
    else:
        onset = t[during][0]
        met &= _by_input(t, v, alone, x[:, :n], onset, factor)
        if not met.any():
            return
    # the nodes of a Morphology itself, of msoaxon's copy; one of a class
    # of the caller's keeps 2.0's range, which is not read here
    plain = type(morph) is multi.Morphology
    last = multi._last_node(n, *dendrites) if plain else None
    # rounded down: a rise just short of the criterion does not show as it
    own = math.floor(above_soma[during, node].max() * 100) / 100
    raise error(
        f"the search found no spike at the cell's node, compartment "
        f"{node + 1}, but the axon met the spike criterion at another "
        f"compartment: at {largest_amp:g} {unit}, the largest amplitude that "
        f"ran, {_compartments(np.flatnonzero(met) + 1)} rose {factor:g} mV or "
        f"more above the soma, while compartment {node + 1} rose {own:g} mV",
        *_give(np.flatnonzero(met) + 1, last),
    )


def _heights(v: np.ndarray) -> np.ndarray:
    """Each voltage [mV] above the soma's, and above its own start."""
    return np.stack([v - v[:, :1], v - v[0]])


def _stands(v: np.ndarray, during: np.ndarray, factor: float) -> np.ndarray:
    """Which compartments stand high once the input has started.

    `factor` or more above the soma and above their own start, at one
    moment. A soma that falls below an axon at rest is no spike. Whether
    the input raised them is for _by_input to say, and not for the height
    they had when it started: a drift can stand high then and end before
    the spike (#476).

    Args:
        v: The voltages (n_times, n_compartments) from t = 0 [mV].
        during: Which samples are at or after the input's start.
        factor: The spike criterion [mV].
    """
    return (_heights(v)[:, during] >= factor).all(axis=0).any(axis=0)


def _by_input(
    t: np.ndarray,
    v: np.ndarray,
    alone: np.ndarray,
    v_alone: np.ndarray,
    onset: float,
    factor: float,
) -> np.ndarray:
    """Which compartments rise because of the input (#476).

    The run is compared with one of the same cell without the input, by a
    compartment's height: above the soma or above its own start, whichever
    is less. It counts if

    - at one moment it stands `factor` or more on both, and `factor` or
      more higher on both than without the input at that same time (read
      between the solver's steps by a straight line), and
    - that is no response that only came at another time (_new_peak).

    Args:
        t: The times of the run with the input [ms].
        v: Its voltages (n_times, n_compartments) [mV].
        alone: The times of the run without the input [ms].
        v_alone: Its voltages [mV].
        onset: When the input starts [ms].
        factor: The spike criterion [mV].
    """
    during = t >= onset
    same = np.column_stack([np.interp(t, alone, one) for one in v_alone.T])
    high, base = _heights(v)[:, during], _heights(same)[:, during]
    apart = ((high >= factor) & (high - base >= factor)).all(axis=0).any(axis=0)
    # each on its own steps: a spike's top is not read between two
    ours, theirs = _heights(v).min(axis=0), _heights(v_alone).min(axis=0)
    for k in np.flatnonzero(apart):
        one = alone, v_alone[:, [k]].T
        spikes = _solve.start_up_spike(one, 1) is not None
        apart[k] = _new_peak(ours[:, k], theirs[:, k], spikes, factor)
    return apart


def _new_peak(
    ours: np.ndarray, theirs: np.ndarray, spikes: bool, factor: float
) -> bool:
    """Whether a height has a peak that the run without the input has not.

    The peaks of the two runs are matched by rank, the highest with the
    highest and so on, and not by time: a peak that the input only moves is
    not its own. One is if it is `factor` or more above its match (above 0
    where none is left). A spike without the input matches any one peak,
    however high. Our peaks are those that stand out by `factor`, so that
    ripples on one are not counted; theirs are all.

    Args:
        ours: The height at each step of the run with the input [mV].
        theirs: The same without the input.
        spikes: Whether the compartment spikes without the input
            (_solve.start_up_spike).
        factor: The spike criterion [mV].
    """
    mine = _peaks(ours, factor)
    match = _peaks(theirs, 0.0)[: len(mine)]
    match = np.pad(match, (0, len(mine) - len(match)))
    own = mine - match >= factor
    if spikes:
        own &= match < _bisect.START_UP_RISE
    return bool(own.any())


def _peaks(height: np.ndarray, least: float) -> np.ndarray:
    """The peaks of a height [mV] that stand out by `least`, highest first.

    A peak stands out if the height rises to it and falls from it by that
    much before it goes higher. A run may start or end in a peak.
    """
    low = min(0.0, height.min()) - 2 * least - 1
    h = np.concatenate(
        [[low], height[np.diff(height, prepend=low) != 0], [low]]
    )
    up = np.diff(h) > 0
    turns = h[1:-1][up[:-1] != up[1:]]  # a top, a dip, ..., a top
    found, top, dip = [], low, low
    for turn in [*turns.tolist(), low]:
        if top - dip >= least and top - turn >= least:
            found.append(top)
            top = dip = turn
        elif turn > top:
            top = turn
        elif top - dip < least and turn < dip:
            top = dip = turn
    return np.sort(found)[::-1]


def _silenced(syn: synaptic.SynParams) -> synaptic.SynParams:
    """A run's settings with no conductance in any event.

    Each event keeps its onset, so both runs have the same breakpoints.
    They are plain Events, whatever class the caller's are of: one with a
    constructor of its own cannot be copied with another conductance.
    """
    read = synaptic.event_arrays(tuple(syn.events))
    silent = tuple(
        synaptic.Event(t, k + 1, 0.0, (rise, decay), e_rev)
        for t, k, rise, decay, e_rev in zip(
            *(read[c].tolist() for c in ("t", "k", "rise", "decay", "e_rev")),
            strict=True,
        )
    )
    return dataclasses.replace(syn, events=silent)


def _first_event(syn: synaptic.SynParams) -> float:
    """When a run's first event with a conductance starts [ms]."""
    return synaptic.first_input(synaptic.event_arrays(tuple(syn.events)), T_END)


def _has_sodium(cell: models._Resolved) -> bool:
    """Whether a resolved Multi has a sodium current, so that it can fire.

    By its model_type, and by the densities of the membrane that the runs
    use. Those are msoaxon's own, built for this call, or a Morphology
    itself. An object of a class of the caller's is not read for this:
    such a cell is taken to have one.
    """
    kw = cell.kw or {}
    gates = multi.ACTIVE_GATES.get(kw.get("model_type"), multi.ALL_GATES)
    if not gates[0]:  # the Na activation stands still
        return False
    held = kw.get("morph") if kw.get("mem") is None else kw["mem"]
    held = multi.LUMPED if held is None else multi._read_once(held)
    if type(held) is not multi.Membrane and type(held) is not multi.Morphology:
        return True
    return bool(np.any(held.g_na > 0))


def _compartments(numbers: np.ndarray) -> str:
    """Returns rising compartment numbers as text: "compartments 3, 5 to 45"."""
    runs = np.split(numbers, np.flatnonzero(np.diff(numbers) > 1) + 1)
    text = ", ".join(
        f"{r[0]} to {r[-1]}" if len(r) > 1 else f"{r[0]}" for r in runs
    )
    return f"compartment{'s' if len(numbers) > 1 else ''} {text}"


def _respond(
    model: str,
    I: float,
    delay: float,
    node: int,
    v0: float,
    epsg_tau: tuple[float, float],
    site: tuple[str, int, int | None],
    model_kw: dict[str, Any],
    start: float = START,
    *,
    factor: float = _common.FACTOR,
    source: synaptic.Source | None = None,
    search: bool | str = False,
    check_quiet: bool | _dispatch.Stretch = False,
    own: _bisect.Own | None = None,
    largest: _Largest | None = None,
) -> tuple[bool, float] | _solve.Search | None:
    """Runs one EPSG pair, `delay` apart, or one run of an event source.

    Returns (spiked, peak axon - soma); site = (stim, input_node,
    input_node2); factor is the resolved spike criterion [mV]. A source
    replaces the pair (site and start are then unused) and is run with
    I = 1 and the amplitude passed to it. With search, a pair's runs as
    one native search (_dispatch.search), or None; a PairSource's too,
    its pre-pulses and IPSG held at their peaks; search may also be
    "pairs", _dispatch.search's `decide` for trials. check_quiet as in
    _dispatch.response: the probes of a search whose first onset may move
    with the delay or the amplitude set it; a _dispatch.Stretch for the
    probes of a search over a source's amplitude, which all check the
    protocol's stretch. own: the search this run is
    a probe of, which ends at its own solver failure (_dispatch.unbounded):
    handed down to the call of the solver (_bisect.Own). largest: told
    what this run is given.
    """
    stretch = check_quiet if type(check_quiet) is _dispatch.Stretch else None
    run, extra = _dispatch.response, {"check_quiet": bool(check_quiet)}
    if search:
        decide = "search" if search is True else search
        run, extra = _dispatch.search, {"decide": decide}
    if own is not None:
        extra["_own"] = own
    cell = models._Resolved(model, v0, node, model_kw)
    if source is not None:
        # a general source is a Python callable: no search. Nor for a
        # PairSource subclass, which may not put the pair last (see hold)
        if search and type(source) is not synaptic.PairSource:
            return None
        syn = synaptic.event_syn(source, delay, 1.0 if search else I, T_END)
        if stretch is not None and not search:
            extra["check_quiet"] = stretch.of(syn.events, I, T_END)
        _check_onsets(syn.events, delay)  # last: what the run would refuse
        if largest is not None:
            largest.given = (cell, "Events", 0.0, 0.0, 1.0, 1, syn)
        out = run(
            cell,
            "Events",
            0.0,
            0.0,
            1.0,
            T_END,
            input_node=1,
            syn=syn,
            factor=factor,
            **extra,
        )
        if search and out is not None:
            # the probes scale the pair, the last two events, alone
            out = out.hold(len(syn.events) - 2)
        return out
    stim, input_node, input_node2 = site
    syn = synaptic.SynParams(t_end=T_END, epsg_tau=tuple(epsg_tau))
    if input_node2 is not None:  # the site's, over one in model_kw
        cell = cell._replace(kw={**model_kw, "input_node2": input_node2})
    if largest is not None:
        stop = start + delay
        largest.given = (cell, stim, start, stop, I, input_node, syn)
    return run(
        cell,
        stim,
        start,
        start + delay,
        I,
        T_END,
        input_node=input_node,
        syn=syn,
        factor=factor,
        **extra,
    )


def _spikes(
    model: str,
    I: float,
    delay: float,
    node: int,
    v0: float,
    epsg_tau: tuple[float, float],
    site: tuple[str, int, int | None],
    model_kw: dict[str, Any],
    start: float = START,
    *,
    factor: float = _common.FACTOR,
    source: synaptic.Source | None = None,
) -> bool:
    return _respond(
        model,
        I,
        delay,
        node,
        v0,
        epsg_tau,
        site,
        model_kw,
        start,
        factor=factor,
        source=source,
    )[0]


def _source(
    events: synaptic.EventsLike | None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
    *,
    tau: tuple[float, float] = synaptic.EPSG_TAU,
    node: int = 1,
    node2: int | None = None,
) -> synaptic.Source | None:
    """Returns the event source a call's events / dt_inh / inh stand for.

    Args:
        events: An event tuple, an event source, or None.
        dt_inh: The IPSG onset relative to the pair's first EPSG [ms], or
            None for no inhibition axis.
        inh: The IPSG's settings; its own dt is used when dt_inh is None.
        tau: The EPSG kinetics of the pair that dt_inh builds.
        node: Where the pair's first EPSG enters.
        node2: Where the second enters, or None for node.

    Returns:
        None for an EPSG-pair call (all three None); the source of
        events; or a PairSource with an Inhibition.

    Raises:
        ValueError: If events is given together with dt_inh or inh, or
            a value of the IPSG is not finite or a compartment not a
            whole number (here, before a Relative criterion's runs).
    """
    if dt_inh is None and inh is None:
        source = None if events is None else synaptic.as_source(events)
        if type(source) is synaptic.PairSource:
            # A PairSource itself: read once, into msoaxon's own copy
            # (its Inhibition too, if that is one itself), and checked as
            # read. The search reads the copy
            source = _checks.own_copy(source)
            if type(source.inh) is synaptic.Inhibition:
                source.__dict__["inh"] = _checks.own_copy(source.inh)
            _checks.held("events", source, "")
        return source
    if events is not None:
        raise ValueError("give events or dt_inh / inh, not both")
    if inh is None:  # None alone is the default: "", 0 and {} are no inh
        inh = synaptic.Inhibition()
    elif type(inh) is synaptic.Inhibition:
        # read once, checked, and kept as read in msoaxon's own
        dt, g, inh_tau, e_rev, inh_node = synaptic._inhibition_read(inh, "")
        inh = synaptic.Inhibition(dt, g, inh_tau, e_rev, inh_node)
    elif _checks.callers_own(inh):
        inh = inh or synaptic.Inhibition()  # as in 1.x
    else:  # a number, text, a list; an Event: what is no inh
        raise _checks.fault(
            TypeError,
            f"inh must be an Inhibition, got {_checks.shown(inh)}. Pass "
            "synaptic.Inhibition(...)",
            "inh",
            "",
        )
    if dt_inh is not None:
        _checks.check_finite(dt_inh=dt_inh)
        inh = dataclasses.replace(inh, dt=dt_inh)
    if type(inh) is synaptic.Inhibition:
        _checks.check_finite(
            **{f"inh.{k}": getattr(inh, k) for k in ("dt", "g", "e_rev")}
        )
        _checks.check_all_finite("inh.tau", inh.tau)
        _checks.whole("inh.node", inh.node)
    else:  # of a class of the caller's: 1.x's checks, as in 1.x
        _checks.finite_1x(
            **{f"inh.{k}": getattr(inh, k) for k in ("dt", "g", "e_rev")}
        )
        _checks.all_finite_1x("inh.tau", inh.tau)
        _checks.whole_1x("inh.node", inh.node)
    node = _checks.whole("input_node", node)
    if node2 is not None:
        node2 = _checks.whole("input_node2", node2)
    return synaptic.PairSource(tau=tuple(tau), node=node, node2=node2, inh=inh)


def _check_source(source: synaptic.Source | None, t_end: float = T_END) -> None:
    """Rejects a source whose every run the models would refuse.

    For the searches, before a Relative criterion measures its spike. A
    source of the caller's own is not called here: it may count or draw.

    Raises:
        ValueError: See synaptic.check_events (but for the number of
            compartments, which the runs check).
    """
    if type(source) is synaptic.Fixed or type(source) is synaptic.PairSource:
        synaptic.check_events(source(0.0, 1.0), None, t_end)


def _check_site(
    stim: str,
    input_node2: int | None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
    *,
    events: synaptic.EventsLike | None = None,
    criterion: Criterion = _common.FACTOR,
    input_node: int = 1,
) -> None:
    """Rejects a stimulus no delay applies to, or a site it ignores (#281).

    dt_inh and inh build their own pair of EPSGs, at input_node and
    input_node2, in place of `stim`. An explicit "EPSGpair" cannot be told
    from the default, and it names what is run, so it passes. events bring
    their own compartments; the site is then only that of the spike a
    Relative criterion is measured against.

    Public calls can reach only the two site checks for events with a
    non-relative criterion. The three checks involving an incompatible
    stimulus guard the private implementations (#439).

    Args:
        stim: The call's.
        input_node2: The call's.
        dt_inh: The call's.
        inh: The call's.
        events: The call's.
        criterion: The call's, if it measures a Relative one's spike at
            this site.
        input_node: The call's. With events it is refused as input_node2
            is, but for the default 1, which cannot be told from it
            (#323).

    Raises:
        ValueError: If stim is given with dt_inh or inh, is not a pair
            of EPSGs where it is run, or input_node2 is given where
            nothing uses it.
    """
    if dt_inh is not None or inh is not None:
        if stim != "EPSGpair":
            raise ValueError(
                f"stim={stim!r} does not apply with dt_inh or inh, which run "
                "their own pair of EPSGs: leave stim out (input_node2 puts "
                "the second EPSG at another site)"
            )
    elif events is not None and not isinstance(criterion, Relative):
        if input_node2 is not None:
            raise ValueError(
                f"input_node2={input_node2} does not apply with events, which "
                "bring their own compartments"
            )
        if input_node != 1:
            raise ValueError(
                f"input_node={input_node} does not apply with events, which "
                "bring their own compartments"
            )
    elif stim not in ("EPSGpair", "EPSGbilateral"):
        raise ValueError(
            f'stim must be "EPSGpair" or "EPSGbilateral", got {stim!r}'
        )
    elif input_node2 is not None and stim != "EPSGbilateral":
        raise ValueError(
            'input_node2 is only used by stim "EPSGbilateral" (or with dt_inh '
            f"or inh), got input_node2={input_node2} with {stim!r}"
        )


def _check_delay(source: synaptic.Source | None, delay: float) -> None:
    """Rejects a delay for an event list that has none."""
    if isinstance(source, synaptic.Fixed) and delay != 0.0:
        raise ValueError(
            f"a fixed event tuple has no delay (got {delay}); pass an event "
            "source such as synaptic.PairSource to vary it"
        )


def _outside_run(i: int, t_ms: float, delay_ms: float) -> str:
    """The refusal of event i, which this delay puts outside the run.

    Its first half is synaptic.check_events' own. The delay is named
    because a search tries delays that nobody gave (#505).
    """
    return (
        f"events[{i}].t must be in [0, t_end={T_END}), got {t_ms} at "
        f"delay={delay_ms!r} ms: every event must be inside the run at "
        "each delay that is given or that a search tries (a search "
        "tries negative delays too), so place the events with room "
        f"for them (the default onset is {START:g} ms)"
    )


def _check_onsets(events: Sequence[Any], delay: float) -> None:
    """Rejects events of a source that `delay` puts outside the run (#505).

    The models refuse such an onset too, with the first half of this
    message. A search over the delay tries delays of its own, negative
    ones too, so the delay belongs in the message: a source whose first
    event is at 0 ms has no room for a negative one.

    It stands in for the run's own refusal and for nothing else, so it
    runs nothing of the caller's and comes after every read that the
    search makes before the run. Only a list of Events themselves is
    looked at: with one event of a class of the caller's in it, reading
    that event can change what a later one holds, and the run reads them
    in its own order (first review of #529); such a list is left to the
    run, as is an Event whose numbers are not plain.

    Raises:
        ValueError: If an Event's onset is not in [0, T_END).
    """
    first = None  # the first onset outside the run, with its index
    for i, e in enumerate(events):  # once: the holder may be read once
        if type(e) is not synaptic.Event:
            return
        if first is None:
            try:
                t = synaptic._event_read(e, f"events[{i}]", "")[0]
            except (TypeError, ValueError):
                _checks.let_handlers_pass()
                return  # not plain: the run says so, in its own words
            if not _checks.starts_in_run(t, T_END):
                first = (i, t)
    if first is not None:
        raise ValueError(_outside_run(*first, delay))


def _check_pair_delay(delay: float, name: str = "delay") -> None:
    """Rejects a plain pair's delay that starts an EPSG before the run (#442).

    The first EPSG is at START and the second at START + delay, so a delay
    below -START is before 0 ms: the run would start with that EPSG under
    way, or past. A synaptic.PairSource refuses such an onset
    (synaptic.check_events); the plain pair took it in silence.

    Raises:
        ValueError: If delay is below -START.
    """
    if delay < -START:
        raise ValueError(
            f"{name} must be >= {-START:g} ms, got {delay!r}: the first EPSG "
            f"starts at {START:g} ms, so the second would start before the "
            f"run, at {START + delay:g} ms"
        )
    if delay > 0 and not _checks.starts_in_run(START + delay, T_END):
        raise ValueError(
            f"{name} must be < {T_END - START:g} ms, got {delay!r}: the first "
            f"EPSG starts at {START:g} ms and the run ends at {T_END:g} ms, "
            f"so the second would start at {START + delay:g} ms, not within "
            "the run"
        )


def _check_in_run(
    source: synaptic.Source | None,
    delays: Sequence[float] | np.ndarray,
    finite_only: bool = False,
) -> None:
    """Rejects a delay at which a PairSource's event is outside the run.

    Before any run (#459): a search refused such a delay only when it
    reached it, and spike_probability clipped the onset to 0 ms. As
    _check_source does at delay 0: a PairSource itself is called, with an
    amplitude of 1, and its events are checked. A source of the caller's
    own is not called here. Nor is an Inhibition of a class of the
    caller's read, which would be one time more than in 1.x (its onset
    needs its dt): the source is called without it, for its pre-pulses
    and its pair, and that IPSG's onset is left to _check_onsets and the
    run.

    finite_only is for spike_probability, whose trials refuse an onset
    that is not finite by 1.x's own check and message: events with such
    an onset are left to it.

    Raises:
        ValueError: If an onset is outside the run; see also
            synaptic.check_events.
    """
    if type(source) is synaptic.PairSource:
        inh = source.inh
        theirs = inh is not None and type(inh) is not synaptic.Inhibition
        if theirs:
            source = dataclasses.replace(source, inh=None)
        for d in delays:
            events = source(float(d), 1.0)
            onsets = [
                synaptic._event_read(e, f"events[{i}]", "")[0]
                for i, e in enumerate(events)
            ]
            if finite_only and not all(map(math.isfinite, onsets)):
                continue
            for i, t in enumerate(onsets):
                if not _checks.starts_in_run(t, T_END):
                    # the IPSG left out comes before the pair, the last two
                    left_out = theirs and i >= len(events) - 2
                    raise ValueError(_outside_run(i + left_out, t, float(d)))
            synaptic.check_events(events, None, T_END)


# what a message calls the search: the public function and its settings
Named = tuple[str, dict[str, Any]]
# what a public function takes for the run itself (models._enter): a
# message shows them as the call's keywords, not as the cell's
_RUN_OPTIONS = ("max_step",)


def _given(fn: str, always: tuple[str, ...] = (), **values: object) -> Named:
    """A public call as the message of a cell that fires alone shows it.

    That message gives the call as code to paste, which must raise the
    same error (#446). The rule: every argument of the call that can
    change a result is shown, unless it has the function's own default.
    So there is no stim (2.0 has none), an input_node2 only where one was
    given, and the kinetics, tolerances, limits and criterion that are
    not the defaults. Only workers and executor are left out: they change
    no result. A function's body passes all the others here.

    Args:
        fn: The public function's name in this module.
        always: Arguments to show whatever their value: those without a
            default, and the delay.
        **values: The call's arguments, by the public function's names.
    """
    defaults = inspect.signature(globals()[fn]).parameters
    shown = {
        name: value
        for name, value in values.items()
        if name in always or not _is_default(value, defaults[name].default)
    }
    return fn, shown


def _is_default(value: object, default: object) -> bool:
    """Whether an argument is its function's default.

    By type first: only one of Python's own numbers, texts, tuples and
    lists, or a NumPy scalar that computes as Python's, can be a default.
    An array, or a value of a class of the caller's, never is: no method
    of such a class (==, bool(), iteration, len()) is called here, so
    none can fail or decide what a message shows (#460).
    """
    if value is default:
        return True
    if value is None or default is None or default is _common.FACTOR:
        return False  # a criterion that was given: the cell says (_own_height)
    if type(default) is tuple:  # time constants, as a tuple or a list
        if type(value) is not tuple and type(value) is not list:
            return False
        pairs = zip(value, default, strict=False)
        return len(value) == len(default) and all(
            _is_default(v, d) for v, d in pairs
        )
    try:
        return _plain(value) and bool(value == default)
    except Exception:  # noqa: BLE001  (then it is no default)
        _checks.let_handlers_pass()
        return False


def _own_height(cell: models.AnyCell, criterion: object) -> bool:
    """Whether a criterion is the height that the cell has without one.

    10 mV for a Multi and a Two, 23.5 mV for a Cell. A message's call
    leaves such a one out, as it leaves out a default: it is the same
    call. A 10.0 that a Cell was given is shown.
    """
    return _is_default(criterion, float(models._height(cell, _common.FACTOR)))


def _plain(value: object) -> bool:
    """Whether a number computes as Python's own of the same value.

    np.float16(0.1) == 0.1 is True to NumPy, which compares in the
    narrower type, and a run with it is still another run. An array is no
    number (np.array([0]) == 0 holds for every element, and
    np.array(1e-4, dtype=np.float32) is 9.99999975e-05), nor is a value of
    a class of the caller's, whose == is its own.
    """
    kind = type(value)
    # by the class itself: one of the caller's that says it equals float
    # (a metaclass can) is not asked for its ==
    if kind is bool or kind is int or kind is float or kind is str:
        return True
    # of NumPy's scalars, the numbers only: a record (np.void) cannot be
    # compared with a number, and a text, a date or a time span is none
    return (
        kind is np.bool_ or kind is np.float64 or _checks.is_numpy_integer(kind)
    )


# for _threshold's `named`: leave the error of a cell that fires alone as it
# is, for a caller that names the call itself
_UNNAMED: Named = ("", {})
# a setting of a Named that is no argument: words to end the message with
_NOTE = "_note"
# what a call's result does not depend on, which no message shows
_NO_RESULT = ("workers", "executor")
# the public call that is running, where the arguments of its body do not
# carry it (_names_call)
_CALL: contextvars.ContextVar[Callable[[], Named] | None] = (
    contextvars.ContextVar("_CALL", default=None)
)
_F = TypeVar("_F", bound=Callable[..., Any])


class _Yours:
    """An argument that a message shows as <your ...>: it has no short form."""

    def __init__(self, what: str) -> None:
        self.what = what


def _names_call(fn: _F) -> _F:
    """Lets an error of fn's body name fn's own call (#460).

    For the public functions whose body is not handed the call (it takes
    the old function's arguments, no more): the body's search for a
    Relative criterion's spike (_source_height) reads the call here, and
    builds it only when it fails.
    """
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _CALL.set(
            lambda: _call_of(fn.__name__, signature, args, kwargs)
        )
        try:
            return fn(*args, **kwargs)
        finally:
            _CALL.reset(token)

    return wrapper  # type: ignore[return-value]


def _call_of(
    fn: str,
    signature: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Named:
    """A public call as _given shows it, read from the call itself.

    Every argument that was given and is not the default, but the cell and
    its run options (the message's cell holds them) and what changes no
    result. An array of numbers (np.ndarray itself, not a class of the
    caller's, whose tolist() is its own) is shown as their list, and the
    trials' event lists, which have no short form, as a part to replace.
    """
    given = dict(signature.bind(*args, **kwargs).arguments)
    for name, p in signature.parameters.items():
        if p.kind is p.VAR_KEYWORD:
            given |= given.pop(name, {})
    shown: dict[str, Any] = {}
    for name, value in given.items():
        if name in ("cell", *_RUN_OPTIONS, *_NO_RESULT):
            continue
        p = signature.parameters.get(name)
        if p is not None and p.default is not p.empty:
            try:
                if _is_default(value, p.default):
                    continue
            except Exception:  # noqa: BLE001, S110  (then it is no default)
                _checks.let_handlers_pass()
                pass
        shown[name] = value
        if name == "event_lists":
            shown[name] = _Yours("event lists")
        elif (
            type(value) is np.ndarray
            and value.ndim == 1
            and value.dtype in (np.float64, np.int64, np.int32)
        ):
            shown[name] = value.tolist()
    return fn, shown


def _own_call(named: Named | None, source: synaptic.PairSource) -> Named:
    """The call that _source_height's error names."""
    if named:
        return named
    running = _CALL.get()
    if running is not None:
        return running()
    return _given(
        "coincident_threshold",
        ("delay",),
        delay=0.0,
        rel_tol=HEIGHT_REL_TOL,
        events=source,
    )


def _fires_alone(
    named: Named,
    cell: models._Resolved,
    error: object,
    kind: type[ValueError] = _bisect.FiresWithoutInputError,
) -> ValueError:
    """The error of a cell that fires with no input, with its call (#446).

    The call is code to paste. Its run options stand after the cell, not
    in it (a Two would show them among its params, which do not take
    them), and a Relative criterion is shown as its own call, not as the
    mV it came to: only with a Relative one may events come with sites.
    `kind`: another error that names its call so (#460).
    """
    fn, settings = named
    settings = dict(settings)
    note = settings.pop(_NOTE, "")
    kw = dict(cell.kw or {})
    settings |= {name: kw.pop(name) for name in _RUN_OPTIONS if name in kw}
    cell = cell._replace(kw=kw)
    criterion, more = settings.get("criterion"), ""
    if "criterion" in settings and _own_height(cell, criterion):
        del settings["criterion"]
    if isinstance(criterion, Relative):
        del settings["criterion"]
        shown = models._code(
            _fraction(criterion)
            if type(criterion) is Relative
            else criterion.fraction
        )
        more = f", criterion=coincidence.Relative({shown})"
    for name, value in list(settings.items()):
        if isinstance(value, _Yours):
            del settings[name]
            more = f", {name}=<your {value.what}>{more}"
    text = _dispatch.named(
        f"coincidence.{fn}", cell, f"{error}{note}", more=more, **settings
    )
    return kind(text)


def _threshold(
    cell: models._Resolved,
    delay: float,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    guess: float = 50.0,
    ceiling: float = 2000.0,
    *,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    named: Named | None = None,
    elsewhere: bool | Callable[[str, str, bool], ValueError] = False,
    quiet: bool = False,
) -> float:
    """coincident_threshold's body, on a resolved cell.

    `named` is the public function this search is part of and the settings
    of its call, for the message of a cell that fires with no input;
    None: coincident_threshold with this call's own.
    `elsewhere`: raise where the search gives inf although the axon met the
    criterion at another compartment (_check_elsewhere). Set by the public
    function, and by the spike height, which gives what makes its error, as
    it has no value without a spike (#550): for every other search inf is a
    value (#506).
    `quiet`: the run with no input is known not to fire, from an earlier
    search of the same call at this delay (_bisect.Own.quiet).
    """
    model, v0, node, model_kw = cell
    _bisect.check_positive("rel_tol", rel_tol)
    _bisect.check_positive("guess", guess)
    _checks.check_finite(delay=delay)
    _checks.check_finite_or_inf(ceiling=ceiling)
    _check_site(
        stim,
        input_node2,
        events=events,
        criterion=criterion,
        input_node=input_node,
    )
    source = _source(events)
    _check_source(source)
    _check_delay(source, delay)
    if source is None:
        _check_pair_delay(delay)
    _check_in_run(source, (delay,))
    first_guess, guess = guess, _bisect.start(guess, ceiling)
    site, model_kw = (stim, input_node, input_node2), model_kw or {}

    def shown() -> Named:
        # the call as 2.0 code, of the function the user called (#446)
        return named or _given(
            "coincident_threshold",
            ("delay",),
            delay=delay,
            epsg_tau=epsg_tau,
            rel_tol=rel_tol,
            guess=first_guess,
            ceiling=ceiling,
            input_node=input_node,
            input_node2=input_node2,
            criterion=criterion,
            events=source,
        )

    factor = _resolve_criterion(
        criterion,
        models._Resolved(model, v0, node, model_kw),
        epsg_tau,
        stim=stim,
        input_node=input_node,
        input_node2=input_node2,
        source=source,
        named=shown() if isinstance(criterion, Relative) else None,
    )

    # a pair's (or a PairSource's) runs differ only in I: the whole search
    # runs in Rust, from one run's setup (_dispatch.search)
    # the search ends at its own solver failure (#429, #477): its runs are
    # marked as its own, and those in Python are kept
    own = _bisect.Own()
    own.quiet = quiet
    if ceiling == math.inf:
        # what follows a failure runs the search's amplitudes again in
        # Python. Those runs get the inputs that the search is built from
        # here, read once, and not the caller's objects again: time
        # constants that are an iterator, or that read differently a
        # second time, would make them other runs (fourth review of #467).
        # Only what the runs use: with a source, epsg_tau is not theirs
        # (the source has its own kinetics) and is left as it was given
        if source is None:
            epsg_tau = tuple(epsg_tau)
        source = _held(source)

    # the stretch before the input, one for all probes of this search (#430)
    stretch = _dispatch.Stretch()

    largest = _Largest() if elsewhere else None

    def respond(I: float) -> tuple[bool, float]:
        # one run in Python
        out = _respond(
            model, I, delay, node, v0, epsg_tau, site, model_kw,
            factor=factor, source=source, own=own, largest=largest,
            # a source's events are its own at each amplitude; a pair's
            # are not, nor a PairSource's: the search in Rust has checked
            check_quiet=source is not None
            and type(source) is not synaptic.PairSource
            and stretch,
        )  # fmt: skip
        if largest is not None:
            largest.ended(I)
        return out

    def nothing() -> None:
        if largest is not None:
            unit = _amplitude_unit(source)
            error = _reads_as_silence if elsewhere is True else elsewhere
            _check_elsewhere(largest, ceiling, factor, unit, error)

    probes = _bisect.Probes(respond, own)

    def find(top: float, run: _bisect.Response | None = None) -> float:
        # top is the ceiling, or the guess after a failed search with none;
        # run: that search in Python over it (_dispatch.unbounded)
        found = _search_threshold(
            model, guess, top, rel_tol, delay, node, v0, epsg_tau, site,
            model_kw, factor, source, probes, run, own, largest,
        )  # fmt: skip
        if found == math.inf:
            # deep review B3: the reference spike's own drive fires at
            # `known`, whatever the search missed on its way
            known = _known_firing(
                criterion, cell, delay, epsg_tau, site, source
            )
            if known is not None and known <= ceiling:
                found = _search_threshold(
                    model, known, max(top, known), rel_tol, delay, node, v0,
                    epsg_tau, site, model_kw, factor, source, probes, run,
                    own, largest,
                )  # fmt: skip
        return found

    try:
        # with ceiling=inf, a cell that cannot fire is driven until the
        # solver fails: inf then, with a warning (#429)
        return _dispatch.unbounded(
            find,
            probes,
            guess,
            ceiling,
            factor,
            _amplitude_unit(source),
            nothing=nothing,
            # of the functions with a name here none takes a ceiling
            argument="ceiling" if named is None else None,
        )
    except _bisect.FiresWithoutInputError as e:
        _checks.let_handlers_pass()
        if named is _UNNAMED:
            raise  # _source_height names the call it is part of
        cell = models._Resolved(model, v0, node, model_kw)
        raise _fires_alone(shown(), cell, e) from e


def _held(source: synaptic.Source | None) -> synaptic.Source | None:
    """A PairSource with its sequences read, once, into tuples.

    For the runs of one search with no ceiling (_threshold). Only a
    synaptic.PairSource itself: its search runs in Rust from one reading,
    and the runs in Python after a failure must be of the same events.
    Any other source runs in Python throughout and is called as it is.
    """
    if type(source) is not synaptic.PairSource:
        return source
    inh = source.inh
    if type(inh) is synaptic.Inhibition:
        inh = dataclasses.replace(inh, tau=tuple(inh.tau))
    return dataclasses.replace(
        source,
        tau=tuple(source.tau),
        pre=tuple(tuple(p) for p in source.pre),
        inh=inh,
    )


def _amplitude_unit(source: synaptic.Source | None) -> str:
    """What a search's amplitude is, for SearchLimitWarning's numbers.

    The peak of each EPSG [nS] for the pair and a PairSource; for a tuple
    of events the factor on their own peaks; for a source that is a
    function of the caller's, whatever it makes of its amp.
    """
    if source is None or type(source) is synaptic.PairSource:
        return "nS"
    if type(source) is synaptic.Fixed:
        return "(a factor on the events' own peaks)"
    return "(the amp given to the event source)"


def _known_firing(
    criterion: Criterion,
    cell: models._Resolved,
    delay: float,
    epsg_tau: tuple[float, float],
    site: tuple[str, int, int | None],
    source: synaptic.Source | None = None,
) -> float | None:
    """An amplitude known to fire by a Relative criterion, or None.

    The reference spike's run (_reference): HEIGHT_AT times the reference
    pair's threshold, at delay 0. Its peak is the height, above any
    fraction of it, so a search over the same drive fires there; a source
    of the caller's own (another shape) mostly does, and the search checks
    it. None for a float criterion or another delay. The pair's threshold
    is searched again, as the height's own run is not kept: only when a
    search gave inf.
    """
    if not isinstance(criterion, Relative) or delay != 0.0:
        return None
    ref = _reference(cell.model, source, epsg_tau, *site)
    th = _reference_threshold(cell, ref)
    return HEIGHT_AT * th if math.isfinite(th) else None


def _search_threshold(
    model: str,
    guess: float,
    ceiling: float,
    rel_tol: float,
    delay: float,
    node: int,
    v0: float,
    epsg_tau: tuple[float, float],
    site: tuple[str, int, int | None],
    model_kw: dict[str, Any],
    factor: float,
    source: synaptic.Source | None,
    respond: _bisect.Response,
    run: _bisect.Response | None = None,
    own: _bisect.Own | None = None,
    largest: _Largest | None = None,
) -> float:
    """_threshold's search from `guess`, whole in Rust where it can be.

    `respond`: one run in Python, amplitude -> (spiked, peak), for a
    search that cannot run in Rust. `run`: the search in Python over it
    in any case, in place of the search's own runs (_dispatch.unbounded).
    `own`, `largest`: as for _respond, which the search in Rust is given
    too.
    """
    if run is not None:
        if own is not None:
            # after a failure: with what a search in Rust was given
            rel_tol, factor = own.rel_tol(rel_tol), own.level(factor)
        return _bisect.smallest_crossing(run, guess, ceiling, rel_tol, factor)
    search = None
    if not guess > ceiling:  # a ceiling below LEAST: no run
        search = _respond(
            model,
            guess,
            delay,
            node,
            v0,
            epsg_tau,
            site,
            model_kw,
            factor=factor,
            source=source,
            search=True,
            own=own,
            largest=largest,
        )
    if callable(search):  # not a _respond stand-in's (spiked, peak)
        return search(guess, ceiling, rel_tol)
    return _bisect.smallest_crossing(respond, guess, ceiling, rel_tol, factor)


@_checks.own
class GNa2Calibration(NamedTuple):
    """The axonal Na conductance that gives a two-compartment threshold.

    Attributes:
        gNa2: The calibrated axonal Na conductance [nS].
        threshold: coincident_threshold of the Two with this gNa2 [nS],
            within the calibration's rel_tol of the target, relative:
            calibrated_gna2 checks this and raises rather than return a
            threshold further off (where the threshold jumps across the
            target, Brent's method converges onto the jump).
    """

    gNa2: float  # noqa: N815 (two_cpt's keyword)
    threshold: float


def _calibrate_gna2(
    target: float,
    cell: models._Resolved,
    *,
    delay: float = 0.0,
    bracket: tuple[float, float] = (1.0, 1000.0),
    rel_tol: float = 1e-4,
    ceiling: float | None = None,
    samples: int = 9,
) -> GNa2Calibration:
    """calibrated_gna2's body, on a resolved cell."""
    # the cell's own model: its kind runs it, and says before
    # the first run if it has no spike test
    model, v0, node, model_kw = cell
    _bisect.check_positive("target", target)
    _bisect.check_positive("rel_tol", rel_tol)
    ceiling = 4.0 * target if ceiling is None else ceiling
    _checks.check_number(ceiling=ceiling)
    if not ceiling > target:
        raise _checks.fault(
            ValueError,
            f"ceiling {ceiling!r} must be above target {target!r}",
            "ceiling",
        )
    lo, hi = bracket
    _checks.only_plain("bracket", (lo, hi))
    if not 0 < lo < hi:
        raise ValueError(f"bracket needs 0 < low < high, got {bracket!r}")
    _checks.check_finite(bracket=hi, ceiling=ceiling, delay=delay)
    _check_pair_delay(delay)
    samples = _checks.count("samples", samples, 2)
    model_kw = dict(model_kw or {})
    if "gNa2" in model_kw:
        raise ValueError(
            "the cell's params cannot set gNa2: it is what is searched"
        )
    beyond = math.log(2.0 * ceiling / target)

    def run(g: float) -> float:
        # the threshold, or 0 for a cell that fires with no input
        try:
            return float(
                _threshold(
                    models._Resolved(model, v0, node, {**model_kw, "gNa2": g}),
                    delay,
                    rel_tol=rel_tol / 100,
                    # coincident_threshold()'s default 50 nS guess is above
                    # a ceiling below 50, which would read as inf at every
                    # sample
                    guess=min(50.0, ceiling / 2),
                    ceiling=ceiling,
                )
            )
        except _bisect.FiresWithoutInputError:
            _checks.let_handlers_pass()
            return 0.0

    found: dict[float, float] = {}

    def residual(log_g: float) -> float:
        if log_g not in found:
            found[log_g] = run(math.exp(log_g))
        th = found[log_g]
        if th == 0.0:
            return -beyond
        return math.log(th / target) if math.isfinite(th) else beyond

    log_lo, log_hi = math.log(lo), math.log(hi)
    step = (log_hi - log_lo) / (samples - 1)
    points = [log_lo + i * step for i in range(samples - 1)] + [log_hi]
    with _common.rest_warnings(None):
        if residual(log_lo) <= 0:
            raise ValueError(
                f"no gNa2 in {bracket!r} nS brings the threshold down to "
                f"{target!r} nS at node {node}, v0 {v0!r}: at the low end, "
                f"gNa2 {lo!r} nS, it is {found[log_lo]!r} nS (0: fires "
                f"with no input), already at or below the target, so a "
                f"crossing above it would be one where more gNa2 stops the "
                f"pair spiking, not g_Na^ref; lower the bracket's low end"
            )
        # the first crossing from the low end, falling since the low end
        # is above the target: its root is the smallest
        crossing = next(
            (
                (a, b)
                for a, b in zip(points, points[1:], strict=False)
                if residual(a) * residual(b) <= 0
            ),
            None,
        )
        if crossing is None:
            raise ValueError(
                f"no gNa2 in {bracket!r} nS gives threshold {target!r} nS "
                f"at node {node}, v0 {v0!r}: the threshold crosses it "
                f"between none of {samples} log-spaced samples; the "
                f"thresholds at the ends are {found[log_lo]!r} and "
                f"{found[log_hi]!r} (0: fires with no input; inf: none up "
                f"to the ceiling, {ceiling!r})"
            )
        log_g = optimize.brentq(
            residual, *crossing, xtol=rel_tol / 2, rtol=1e-15
        )
    g = math.exp(log_g)
    # a registry of its own: the last run's warning shows on every call, also
    # under the "default" filter, which shows one text once per line
    with _common.rest_warnings({}):
        th = run(g)
    # Brent's method converges onto a jump in the threshold as onto a
    # root, so the threshold it ends at is checked against the target
    miss = abs(th / target - 1.0) if 0.0 < th < math.inf else math.inf
    if not miss <= rel_tol:
        raise ValueError(
            f"no gNa2 in {bracket!r} nS gives threshold {target!r} nS at "
            f"node {node}, v0 {v0!r}: the threshold jumps across it near "
            f"gNa2 {g!r} nS (or falls there more steeply than rel_tol "
            f"resolves), where the search converged; there it is {th!r} "
            f"nS (0: fires with no input; inf: none up to the ceiling, "
            f"{ceiling!r}), {miss:.3g} off relative to the target, more "
            f"than rel_tol {rel_tol!r}"
        )
    return GNa2Calibration(g, th)


# what the error of one delay of a curve ends with (#460)
_ONE_DELAY = (
    " (of the delays of the call, the message shows the one that this "
    "error is of, alone)"
)


def _threshold_task(task: tuple[tuple[Any, ...], dict[str, Any]]) -> float:
    args, kw = task
    return _threshold(*args, **kw)


def _threshold_curve(
    cell: models._Resolved,
    delays: Sequence[float] | np.ndarray,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    *,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
) -> np.ndarray:
    """coincident_threshold_curve's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    _bisect.check_positive("rel_tol", rel_tol)
    _checks.check_all_finite("delays", delays)
    _check_site(
        stim,
        input_node2,
        events=events,
        criterion=criterion,
        input_node=input_node,
    )
    source = _source(events)
    _check_source(source)
    for d in delays:
        _check_delay(source, float(d))
        if source is None:
            _check_pair_delay(float(d), "each delay")
    _check_in_run(source, delays)
    site = {"stim": stim, "input_node": input_node, "input_node2": input_node2}
    cell = models._Resolved(model, v0, node, model_kw or {})
    shown = _given(
        "coincident_threshold_curve",
        epsg_tau=epsg_tau,
        rel_tol=rel_tol,
        input_node=input_node,
        input_node2=input_node2,
        criterion=criterion,
        events=source,
    )[1]
    site["criterion"] = _resolve_criterion(
        criterion,
        cell,
        epsg_tau,
        **site,
        source=source,
        # a reference that fires alone is no delay's: the whole call
        named=(
            "coincident_threshold_curve",
            {"delays": [float(d) for d in delays], **shown},
        ),
    )
    if source is not None:  # the site was the criterion's alone
        site = {"criterion": site["criterion"], "events": source}
    sent = cell._replace(kw=models._handed(cell.kw, executor))
    tasks = [
        (
            (sent, float(d), tuple(epsg_tau), rel_tol),
            {
                **site,
                # a message shows the curve's call with this delay alone,
                # and says so: that call fails as the whole one does
                "named": (
                    "coincident_threshold_curve",
                    {"delays": [float(d)], **shown, _NOTE: _ONE_DELAY},
                ),
            },
        )
        for d in delays
    ]
    return np.array(
        _parallel.map_tasks(_threshold_task, tasks, workers, executor)
    )


def _half_width(
    delays: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
    margin: float,
    zero_based: bool = True,
) -> float:
    """threshold_curve_width's body.

    zero_based: Whether to refuse a curve that does not start at delay 0 or
    has a finite negative threshold, as threshold_curve_width does. The width
    is twice the crossing delay of the first threshold's level, so a curve
    that starts later gives the width of another curve, and a negative
    threshold has no meaning; nan (nothing found) and inf pass. The tests
    of the Rust arithmetic against NumPy's pass False.
    """
    _checks.only_plain("margin", margin)
    if not margin >= 0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    _checks.check_all_finite("delays", delays)
    _checks.check_curve("delays", delays, "thresholds", thresholds)
    delays, thresholds = (
        _checks.whole_array(delays),
        _checks.whole_array(thresholds),
    )
    if zero_based:
        if delays.ndim == 1 and delays[0] != 0:
            raise ValueError(
                f"delays must start at 0, got {float(delays[0])!r}: the "
                "first threshold is the coincident one"
            )
        if (np.isfinite(thresholds) & (thresholds < 0)).any():
            raise ValueError("thresholds must not be negative")
    # In Rust (the same arithmetic, so the same width to the bit), but for
    # what it does not take: arrays of more dimensions, and a float32 margin,
    # for which numpy rounds 1 + margin in its own type.
    if isinstance(margin, float) and delays.ndim == thresholds.ndim == 1:
        return _fast._ext.half_width(delays, thresholds, margin)
    level = (1 + margin) * thresholds[0]
    above = np.nonzero(thresholds > level)[0]
    if len(above) == 0:
        return np.nan
    j = above[0]
    around = thresholds[j - 1 : j + 1]
    d = np.interp(level, around, delays[j - 1 : j + 1])
    # towards inf the line is flat and would give the last finite delay (#277)
    return np.nan if np.isinf(around).any() else 2 * d


def _check_margin(margin: float, rel_tol: float) -> None:
    """Raises ValueError for a margin below the tolerance of its threshold.

    The input is (1 + margin) times a threshold that the search finds to
    within rel_tol, so a smaller margin is inside that threshold's own
    error: coincidence_window(Two(), 1e-9) gave a width all the same (#431).
    Only where the threshold is searched for: a given one has no rel_tol.
    """
    if margin < rel_tol:
        raise _checks.fault(
            ValueError,
            f"margin must be at least rel_tol, got margin={margin!r} with "
            f"rel_tol={rel_tol!r}: the threshold that the margin is above is "
            "found to within rel_tol only. Lower rel_tol or raise the margin",
            "margin",
        )


def _check_max_delay(max_delay: float) -> None:
    """Raises ValueError unless max_delay is finite and >= 0.

    The searches halve from it, so from inf they never end (#278), and
    from a negative one they gave a negative width (#281).
    """
    _checks.check_finite(max_delay=max_delay)
    if max_delay < 0:
        raise ValueError(f"max_delay must be >= 0, got {max_delay!r}")


def _window(
    cell: models._Resolved,
    margin: float,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    delay_tol: float = 1e-4,
    max_delay: float = 1.0,
    threshold: float | None = None,
    *,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
) -> tuple[float, float]:
    """coincidence_window's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    # at margin <= 0 the input need not spike at delay 0, which the delay
    # search below assumes
    _bisect.check_positive("margin", margin)
    _bisect.check_positive("delay_tol", delay_tol)
    _check_max_delay(max_delay)
    _check_site(
        stim, input_node2, dt_inh, inh, events=events, input_node=input_node
    )
    source = _source(
        events, dt_inh, inh, tau=epsg_tau, node=input_node, node2=input_node2
    )
    # the call as the user made it: with events, or with dt_inh / inh
    named = _given(
        "coincidence_window",
        ("margin",),
        margin=margin,
        epsg_tau=epsg_tau,
        rel_tol=rel_tol,
        delay_tol=delay_tol,
        max_delay=max_delay,
        threshold=threshold,
        input_node=input_node,
        input_node2=input_node2,
        criterion=criterion,
        events=None if events is None else source,
        dt_inh=dt_inh,
        inh=inh,
    )
    if source is not None:
        if threshold is not None:
            raise ValueError(
                "threshold does not apply to an event source: the "
                "reference threshold is the lowest over delay"
            )
        edges = _window_edges(
            models._Resolved(model, v0, node, model_kw),
            margin,
            epsg_tau,
            rel_tol,
            delay_tol,
            max_delay,
            events=source,
            criterion=criterion,
            # a Relative criterion's spike: the pair at the sites (#323)
            site=(_pair_stim(input_node2), input_node, input_node2),
            named=named,
        )
        return edges.width, edges.threshold
    if threshold is None:
        _bisect.check_positive("rel_tol", rel_tol)
        _check_margin(margin, rel_tol)
    elif threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold!r}")
    _check_pair_delay(max_delay, "max_delay")  # the search begins at it
    site, model_kw = (stim, input_node, input_node2), model_kw or {}
    factor = _resolve_criterion(
        criterion,
        models._Resolved(model, v0, node, model_kw),
        epsg_tau,
        stim=stim,
        input_node=input_node,
        input_node2=input_node2,
        named=named,
    )
    th0 = (
        threshold
        if threshold is not None
        else _threshold(
            models._Resolved(model, v0, node, model_kw),
            0.0,
            epsg_tau,
            rel_tol,
            stim=stim,
            input_node=input_node,
            input_node2=input_node2,
            criterion=factor,
            named=named,
        )
    )
    if not np.isfinite(th0):
        return np.nan, th0  # no threshold, so no window
    amp = (1 + margin) * th0

    def respond(
        delay: float,
        search: bool = False,
        at: tuple[str, int, int | None] = site,
        check_quiet: bool = False,  # the earlier EPSG stays at START
    ) -> Any:
        return _respond(
            model,
            amp,
            delay,
            node,
            v0,
            epsg_tau,
            at,
            model_kw,
            factor=factor,
            search=search,
            check_quiet=check_quiet,
        )

    # the searches take it that delay 0 spikes. A computed th0 makes it so;
    # a given one may be below the real threshold, where they would close
    # on any delay that happens to spike (a firing range need not hold 0)
    # (with a given th0 no search has looked at the cell before its input:
    # this run does, as the searches below do for the others, #430)
    if threshold is not None and not respond(0.0, check_quiet=True)[0]:
        return np.nan, th0

    def twice_edge(at: tuple[str, int, int | None]) -> float:
        """Twice the delay after which the pair at `at` stops spiking."""
        # the whole delay search below in Rust, set up at delay 0
        search = respond(0.0, search=True, at=at)
        if callable(search):
            found = search.delay(START, epsg_tau, max_delay, delay_tol)
            if found is None:
                return np.nan
            far, near = found
        else:

            def away(delay: float) -> tuple[bool, float]:
                return respond(delay, at=at)

            spiked, peak = away(max_delay)
            if spiked:
                return np.nan
            # the peak falls smoothly through the criterion as the delay
            # grows, so the same interpolation as in coincident_threshold()
            # applies
            far, near = _bisect.crossing(
                away,
                max_delay,
                0.0,
                lambda _no, _yes: delay_tol,
                factor,
                [(max_delay, peak)],
            )
        return far + near  # twice the midpoint of the final bracket

    if stim == "EPSGbilateral" and input_node2 != input_node:
        # two sites: the window need not be symmetric about delay 0, so
        # both edges, each with the earlier EPSG at START as a plain pair
        # has it: input_node first, then input_node2 first. The width does
        # not depend on the order of the sites
        swapped = (stim, input_node2, input_node)
        return (twice_edge(site) + twice_edge(swapped)) / 2, th0
    return twice_edge(site), th0


@_checks.own
class WindowEdges(NamedTuple):
    """The two edges of a coincidence window on a signed delay.

    Attributes:
        lo: The delay below which the input stops spiking [ms].
        hi: The delay above which it stops spiking [ms].
        delay: The delay of the lowest threshold [ms].
        threshold: The lowest threshold, the reference of the margin.
    """

    lo: float
    hi: float
    delay: float
    threshold: float

    @property
    def width(self) -> float:
        """The full width, hi - lo [ms]."""
        return self.hi - self.lo

    @property
    def centre(self) -> float:
        """The window's midpoint, (hi + lo) / 2 [ms]."""
        return (self.hi + self.lo) / 2


def _best_delay(
    cell: models._Resolved,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    span: float = 0.5,
    delay_tol: float = 2e-3,
    *,
    events: synaptic.EventsLike | None = None,
    criterion: Criterion = _common.FACTOR,
    named: Named | None = None,
) -> tuple[float, float]:
    """lowest_threshold's body, on a resolved cell.

    `named`: see _threshold; None: lowest_threshold with this call's own.
    """
    model, v0, node, model_kw = cell
    _checks.check_finite(span=span)
    _checks.check_not_negative(span=span)
    _bisect.check_positive("delay_tol", delay_tol)
    if 0 < span < delay_tol:  # the search then ends where it starts
        raise ValueError(
            f"delay_tol must not be above span, got delay_tol={delay_tol!r} "
            f"and span={span!r}"
        )
    _bisect.check_positive("rel_tol", rel_tol)
    source = _source(events)
    _check_source(source)
    _check_in_run(source, (-span, span))
    if source is None and span > START:  # the delays tried go down to -span
        raise ValueError(
            f"span must be <= {START:g} ms for the EPSG pair, got {span!r}: "
            f"the first EPSG starts at {START:g} ms, so at a delay of -span "
            "the second would start before the run"
        )
    named = named or _given(
        "lowest_threshold",
        events=source,
        epsg_tau=epsg_tau,
        rel_tol=rel_tol,
        span=span,
        delay_tol=delay_tol,
        criterion=criterion,
    )
    factor = _resolve_criterion(
        criterion,
        models._Resolved(model, v0, node, model_kw),
        epsg_tau,
        source=source,
        named=named,
    )

    # the delays whose run with no input did not fire (#477), as float.hex():
    # a source can tell -5.6e-17, which the search visits, from 0, and -0.0
    quiet: set[str] = set()

    def th(d: float) -> float:
        at = float(d).hex()
        found = _threshold(
            models._Resolved(model, v0, node, model_kw),
            float(d),
            epsg_tau,
            rel_tol,
            criterion=factor,
            events=source,
            named=named,
            quiet=at in quiet,
        )
        quiet.add(at)
        return found

    def refine(lo: float, hi: float) -> tuple[float, float]:
        res = optimize.minimize_scalar(
            th, bounds=(lo, hi), method="bounded", options={"xatol": delay_tol}
        )
        return float(res.x), float(res.fun)

    th0 = th(0.0)
    best = refine(-span, span) if np.isfinite(th0) else (np.nan, np.inf)
    found = best
    if source is None or (
        type(source) is synaptic.PairSource
        and source.inh is None
        and not source.pre
    ):
        # Brent's method never tries the bounds themselves: a minimum at or
        # beyond an end converges to within delay_tol of it (deep review B2)
        for d in (-span, span):
            if abs(best[0] - d) <= 2 * delay_tol:
                best = min(best, (d, th(d)), key=lambda at: at[1])
        if not np.isfinite(th0):
            return best  # a plain pair that does not fire at delay 0
        found = best
        # one minimisation over a wide span can end in a side dip, or on
        # the flat curve between the dips, above the threshold at delay 0
        # that this search began with (#442): that one is then kept, and
        # the minimisation repeated around it below
        best = min(best, (0.0, th0), key=lambda at: at[1])

    def lower(d: float) -> bool:
        """Whether delay d fires below the best threshold so far."""
        if not np.isfinite(best[1]):
            return True  # only a search can tell
        # above 0.5 that would be negative, so take a tiny amplitude: few
        # sources fire at it, but its first onset is still checked (#280)
        less = 1 - 2 * rel_tol if rel_tol <= 0.5 else 1e-9
        amp, site = best[1] * less, ("EPSGpair", 1, None)
        if amp == 0 and d.hex() in quiet:  # a rel_tol of 0.5
            return False
        run = (model, amp, d, node, v0, epsg_tau, site, model_kw or {})
        # each delay may move the first onset, so each is checked (#280)
        kw = {"factor": factor, "source": source, "check_quiet": True}
        fired = _respond(*run, **kw)[0]
        if amp == 0 and not fired:
            quiet.add(d.hex())
        return fired

    # an odd number of delays, so that delay 0 is one of them
    n_grid = max(GRID_DELAYS, 2 * math.ceil(span / GRID_STEP) + 1)
    for d in np.linspace(-span, span, n_grid).tolist():
        if lower(d):
            best = min(best, (d, th(d)), key=lambda at: at[1])
    if best is found:
        return best
    step = 2 * span / (n_grid - 1)
    near = refine(max(best[0] - step, -span), min(best[0] + step, span))
    return min(best, near, key=lambda at: at[1])


def _window_edges(
    cell: models._Resolved,
    margin: float,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    delay_tol: float = 1e-4,
    max_delay: float = 1.0,
    reference: tuple[float, float] | None = None,
    *,
    events: synaptic.EventsLike,
    criterion: Criterion = _common.FACTOR,
    site: tuple[str, int, int | None] = ("EPSGpair", 1, None),
    named: Named | None = None,
) -> WindowEdges:
    """coincidence_window_edges's body, on a resolved cell.

    `site` is (stim, input_node, input_node2) of the call: a Relative
    criterion's reference pair is there, unless the events bring their own
    (_reference). `named`: see _threshold; None: coincidence_window_edges
    with this call's own.
    """
    model, v0, node, model_kw = cell
    _bisect.check_positive("margin", margin)
    _bisect.check_positive("delay_tol", delay_tol)
    _check_max_delay(max_delay)
    _bisect.check_positive("rel_tol", rel_tol)
    if reference is None:
        _check_margin(margin, rel_tol)
    if reference is not None:
        if reference[1] <= 0:
            raise ValueError(f"reference[1] must be > 0, got {reference[1]!r}")
        if math.isfinite(reference[1]):
            # lowest_threshold gives (nan, inf) where nothing fires
            _checks.check_finite(**{"reference[0]": reference[0]})
    source = _source(events)
    _check_source(source)
    model_kw = model_kw or {}
    stim, input_node, input_node2 = site
    named = named or _given(
        "coincidence_window_edges",
        ("margin",),
        margin=margin,
        events=source,
        epsg_tau=epsg_tau,
        rel_tol=rel_tol,
        delay_tol=delay_tol,
        max_delay=max_delay,
        reference=reference,
        criterion=criterion,
    )
    factor = _resolve_criterion(
        criterion,
        models._Resolved(model, v0, node, model_kw),
        epsg_tau,
        stim=stim,
        input_node=input_node,
        input_node2=input_node2,
        source=source,
        named=named,
    )
    # `is None`, not its truth: a NumPy array of two has none
    best, th0 = (
        reference
        if reference is not None
        else _best_delay(
            models._Resolved(model, v0, node, model_kw),
            epsg_tau,
            rel_tol,
            events=source,
            criterion=factor,
            named=named,
        )
    )
    nan = float("nan")
    if not np.isfinite(th0):
        return WindowEdges(nan, nan, nan, th0)
    amp = (1 + margin) * th0
    site = ("EPSGpair", 1, None)

    def run(delay: float) -> tuple[bool, float]:
        return _respond(
            model,
            amp,
            delay,
            node,
            v0,
            epsg_tau,
            site,
            model_kw,
            factor=factor,
            source=source,
            check_quiet=True,  # a signed delay moves the first onset
        )

    if not run(best)[0]:  # a given reference may be too low to spike at all
        return WindowEdges(nan, nan, best, th0)

    def edge(sign: float) -> float:
        def respond(away: float) -> tuple[bool, float]:
            return run(best + sign * away)

        spiked, peak = respond(max_delay)
        if spiked:
            return nan
        far, near = _bisect.crossing(
            respond,
            max_delay,
            0.0,
            lambda _no, _yes: delay_tol,
            factor,
            [(max_delay, peak)],
        )
        return best + sign * (far + near) / 2

    return WindowEdges(edge(-1.0), edge(1.0), best, th0)


def _trial_spikes(
    cell: models._Resolved,
    event_lists: Sequence[Sequence[synaptic.Event]],
    workers: int | None = None,
    executor: futures.Executor | None = None,
    *,
    criterion: Criterion = _common.FACTOR,
    site: tuple[str, int, int | None] = ("EPSGpair", 1, None),
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    source: synaptic.Source | None = None,
    named: Named | None = None,
) -> np.ndarray:
    """spiking_trials's body, on a resolved cell.

    `site` as in _window_edges; `epsg_tau` is the call's. `source` is what
    the lists were drawn from, for a Relative criterion's reference pair
    (_reference); None: the lists themselves, all their events as one
    fixed list. `named`: see _source_height.
    """
    model, v0, node, model_kw = cell
    model_kw = model_kw or {}
    stim, input_node, input_node2 = site
    lists = [tuple(ev) for ev in event_lists]
    own = source is None  # the caller's lists: a bad event is named in them
    if own and isinstance(criterion, Relative):
        source = synaptic.Fixed(tuple(e for ev in lists for e in ev))
    factor = _resolve_criterion(
        criterion,
        models._Resolved(model, v0, node, model_kw),
        epsg_tau,
        stim=stim,
        input_node=input_node,
        input_node2=input_node2,
        source=source,
        named=named,
    )
    sent = models._handed(model_kw, executor)
    tasks = [
        (model, lists[i : i + 16], node, v0, sent, factor, i if own else None)
        for i in range(0, len(lists), 16)
    ]
    hits = _parallel.map_tasks(_event_chunk, tasks, workers, executor)
    return np.array([hit for chunk in hits for hit in chunk], bool)


def _event_chunk(args: tuple[Any, ...]) -> list[bool]:
    """spiking_trials' trials of one task: one Rust call."""
    model, lists, node, v0, model_kw, factor, place = args
    cell = models._Resolved(model, v0, node, model_kw)
    run = _dispatch.event_trials(
        cell, lists[0], T_END, factor=factor, place=place
    )
    if run is not None:
        return [spiked for spiked, _ in run(lists)]
    return [_event_trial((model, ev, *args[2:6])) for ev in lists]


def _event_trial(args: tuple[Any, ...]) -> bool:
    """One trial as a run of its own, as _dispatch.event_trials runs it."""
    model, events, node, v0, model_kw, factor = args
    # checked as listed, then without the events of zero conductance
    # (#649). The run checks the nodes, of the events it still has: this
    # run, under a stand-in for _dispatch._run, misses the node of a
    # dropped event, which the call in Rust refuses
    synaptic.check_events(events, None, T_END)
    keep = synaptic._is_input(synaptic.event_arrays(events))
    events = tuple(e for e, k in zip(events, keep, strict=True) if k)
    return _dispatch.spikes(
        models._Resolved(model, v0, node, model_kw),
        "Events",
        0.0,
        0.0,
        1.0,
        T_END,
        input_node=1,
        syn=synaptic.SynParams(t_end=T_END, events=events),
        factor=factor,
    )


def _swapped(
    site: tuple[str, int, int | None],
) -> tuple[str, int, int | None] | None:
    """A pair's site with its two compartments exchanged, or None (#443).

    None where both EPSGs enter one compartment: their order is then all
    the same.
    """
    stim, input_node, input_node2 = site
    if input_node2 is None or input_node2 == input_node:
        return None
    return stim, input_node2, input_node


def _trial(args: tuple[Any, ...]) -> bool:
    """One (amp, t1, t2) trial: t1 is input_node's onset, t2 input_node2's.

    A run has its earlier EPSG at the first site. So where the second
    site's EPSG comes first (a negative delay, or jitter), the sites are
    exchanged for that trial, and each EPSG stays at its own (#443).
    """
    model, amp, t1, t2, node, v0, epsg_tau, site, model_kw, factor = args
    swapped = _swapped(site)
    if swapped is not None:
        # as doubles, which is how the run takes them: see _trial_chunk
        t1, t2 = float(t1), float(t2)
        if t2 < t1:
            site = swapped
    return _ordered_trial(
        (model, amp, t1, t2, node, v0, epsg_tau, site, model_kw, factor)
    )


def _ordered_trial(args: tuple[Any, ...]) -> bool:
    """_trial with the earlier EPSG at the site's first compartment."""
    model, amp, t1, t2, node, v0, epsg_tau, site, model_kw, factor = args
    first, second = min(t1, t2), max(t1, t2)
    return _spikes(
        model,
        amp,
        second - first,
        node,
        v0,
        epsg_tau,
        site,
        model_kw,
        start=first,
        factor=factor,
    )


def _trial_chunk(args: tuple[Any, ...]) -> list[bool]:
    """_trial over (amp, t1, t2) trials, in one Rust call, or two.

    With two sites, the trials whose second site's EPSG comes first are
    run apart, with the sites exchanged (see _trial): a second Rust call.
    """
    model, trials, *run = args
    swapped = _swapped(run[3])
    if swapped is None:
        return _ordered_trials(model, trials, run)
    # The onsets as Python floats, and these very trials go on to the run:
    # Rust takes each onset as the same double and orders the pair with
    # the same `t2 < t1`, so the two cannot disagree. A narrow NumPy onset
    # would be compared in its own type, where 5.0 is not before
    # 5.00000003. A plain bool per trial, so each trial is in the one
    # group or the other
    trials = [(amp, float(t1), float(t2)) for amp, t1, t2 in trials]
    late = [t2 < t1 for _, t1, t2 in trials]
    groups = (
        ([i for i, second_first in enumerate(late) if not second_first], run),
        (
            [i for i, second_first in enumerate(late) if second_first],
            [*run[:3], swapped, *run[4:]],
        ),
    )
    hits: list[bool | None] = [None] * len(trials)
    for chosen, group_run in groups:
        if not chosen:
            continue
        group = [trials[i] for i in chosen]
        try:
            done = _ordered_trials(model, group, group_run)
        except ValueError:
            _checks.let_handlers_pass()
            if group_run is not run and not groups[0][0]:
                # no trial has run with the sites as the caller gave them:
                # if a site is wrong, that run names the caller's argument
                _ordered_trials(model, group[:1], run)
            raise
        for i, hit in zip(chosen, done, strict=True):
            hits[i] = hit
    if None in hits:
        raise RuntimeError("spike_probability left a trial out")
    return hits  # type: ignore[return-value]


def _ordered_trials(
    model: str, trials: list[tuple[float, float, float]], run: Sequence[Any]
) -> list[bool]:
    """_ordered_trial over (amp, t1, t2) trials, in one Rust call."""
    search = _respond(
        model, trials[0][0], 0.0, *run[:-1], factor=run[-1], search="pairs"
    )
    if search is None:  # not native, or a _run stand-in
        return [_ordered_trial((model, *trial, *run)) for trial in trials]
    done = search.pair_trials(run[2], trials, _dispatch.STOP_WHEN_SETTLED)
    return [spiked for spiked, _ in done]


def _probability_trials(
    cell: models._Resolved,
    delays: Sequence[float] | np.ndarray,
    amp: float,
    n_trials: int = 200,
    amp_cv: float = 0.03,
    jitter: float = 0.015,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    *,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
    inh_jitter: float | None = None,
) -> np.ndarray:
    """spike_probability's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    _checks.check_all_finite("delays", delays)
    _checks.check_finite(
        amp=amp, amp_cv=amp_cv, jitter=jitter, inh_jitter=inh_jitter
    )
    _checks.check_not_negative(
        amp_cv=amp_cv, jitter=jitter, inh_jitter=inh_jitter
    )
    n_trials = _checks.count("n_trials", n_trials)
    _check_site(
        stim, input_node2, dt_inh, inh, events=events, input_node=input_node
    )
    source = _source(
        events, dt_inh, inh, tau=epsg_tau, node=input_node, node2=input_node2
    )
    if source is not None:
        return _probability_events(
            model,
            delays,
            source,
            amp,
            n_trials,
            amp_cv,
            jitter,
            inh_jitter,
            node,
            v0,
            model_kw,
            seed,
            workers,
            executor,
            criterion,
            (_pair_stim(input_node2), input_node, input_node2),
            epsg_tau,
            _given(
                "spike_probability",
                ("delays", "amp"),
                delays=[float(d) for d in delays],
                amp=amp,
                n_trials=n_trials,
                amp_cv=amp_cv,
                jitter=jitter,
                epsg_tau=epsg_tau,
                seed=seed,
                input_node=input_node,
                input_node2=input_node2,
                criterion=criterion,
                events=None if events is None else source,
                dt_inh=dt_inh,
                inh=inh,
                inh_jitter=inh_jitter,
            ),
        )
    for d in delays:
        _check_pair_delay(float(d), "each delay")
    site = (stim, input_node, input_node2)
    factor = _resolve_criterion(
        criterion,
        models._Resolved(model, v0, node, model_kw or {}),
        epsg_tau,
        stim=stim,
        input_node=input_node,
        input_node2=input_node2,
    )
    seed = _checks.check_seed("seed", seed)
    rng = _checks.default_rng(seed)
    draws = []
    two_sites = _swapped(site) is not None
    for given in delays:
        # two sites: a double before the onsets are made. A float32 delay
        # would round the second onset, and so could change the pair's
        # order. One site keeps its arithmetic as it was
        d = float(given) if two_sites else given
        for _ in range(n_trials):
            size = amp * rng.normal(1, amp_cv)
            t1, t2 = START, START + d
            if size != 0:  # EPSGs of 0 nS use no onset draw (_jittered)
                t1 = START + rng.normal(0, jitter)
                t2 = START + d + rng.normal(0, jitter)
            draws.append((size, t1, t2))
    sent = models._handed(model_kw or {}, executor)
    run = (node, v0, tuple(epsg_tau), site, sent, factor)
    # up to 16 trials a task, all in Rust: one pair run's setup, or two
    # for two sites, where the trials of each order run apart (#443)
    tasks = [(model, draws[i : i + 16], *run) for i in range(0, len(draws), 16)]
    done = _parallel.map_tasks(_trial_chunk, tasks, workers, executor)
    hits = [hit for chunk in done for hit in chunk]
    return np.array(hits, float).reshape(len(delays), n_trials).mean(axis=1)


def _probability_events(
    model: str,
    delays: Sequence[float] | np.ndarray,
    source: synaptic.Source,
    amp: float,
    n_trials: int,
    amp_cv: float,
    jitter: float,
    inh_jitter: float | None,
    node: int,
    v0: float,
    model_kw: dict[str, Any] | None,
    seed: int,
    workers: int | None,
    executor: futures.Executor | None,
    criterion: Criterion,
    site: tuple[str, int, int | None] = ("EPSGpair", 1, None),
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    named: Named | None = None,
) -> np.ndarray:
    """Does spike_probability for an event source.

    `site`, `epsg_tau` and `named`: see _trial_spikes. A Relative
    criterion's reference follows the source, not the trials' jittered
    events. An Event of no conductance leaves that reference unchanged
    and uses no onset draw (_jittered), so the trials' other events are
    the same with and without it (#477). The draw of the trial's amplitude
    stays, one per trial. check_events judges the event at its own
    onset. The trials then run without it (_dispatch.event_trials), so
    it adds no restart of the solver (#649).
    """
    seed = _checks.check_seed("seed", seed)
    # the source's own timing, before the jitter and its clip at 0 ms
    _check_in_run(source, delays, finite_only=True)
    rng = _checks.default_rng(seed)
    trials = []
    for d in delays:
        _check_delay(source, float(d))
        for _ in range(n_trials):
            size = amp * rng.normal(1, amp_cv)
            events = source(float(d), size)
            # The holder is gone through twice, as in 1.x: once for the
            # onsets, once for the trial. What one reading gave is never
            # paired with the other: an Event itself is read and checked
            # at each by itself (synaptic._event_read), in whatever holds
            # the events; an event of a class of the caller's is read as
            # in 1.x. Before the clip at 0, which makes an onset at -inf
            # valid (1.x's check, as in 1.x)
            _checks.all_finite_1x(
                "event onsets",
                [
                    synaptic._event_read(e, f"events[{i}]", "")[0]
                    if type(e) is synaptic.Event
                    else e.t
                    for i, e in enumerate(events)
                ],
            )
            trials.append(
                tuple(
                    _jittered(e, i, rng, jitter, inh_jitter)
                    for i, e in enumerate(events)
                )
            )
            synaptic.check_events(trials[-1], None, T_END)
    hits = _trial_spikes(
        models._Resolved(model, v0, node, model_kw),
        trials,
        workers,
        executor,
        criterion=criterion,
        site=site,
        epsg_tau=epsg_tau,
        source=source,
        named=named,
    )
    return hits.reshape(len(delays), n_trials).mean(axis=1)


def _jittered(
    e: Any, i: int, rng: Any, jitter: float, inh_jitter: float | None
) -> Any:
    """One event of a trial, with its onset drawn (_probability_events).

    An Event itself of 0 nS (or -0.0) keeps its onset, whatever the jitter,
    and uses no onset draw: the draws after it are those of a call without
    it (#477). As any onset, one before 0 ms is moved there. The conductance
    that counts is the trial's, after the source has used its amplitude. An
    event of a class of the caller's always draws its onset, as before.

    An Event itself is read here, once, and checked as read: this is
    another reading than the one of the onsets' check, so its onset is
    held to be finite again.
    """
    if type(e) is synaptic.Event:
        t, node, g, tau, e_rev = synaptic._event_read(e, f"events[{i}]", "")
        if t - t != 0.0:  # changed since the onsets were checked
            _checks.all_finite_1x("event onsets", [t])
        if g != 0:
            width = jitter if e_rev >= 0 or inh_jitter is None else inh_jitter
            t = t + rng.normal(0, width)
        return synaptic.Event(max(t, 0.0), node, g, tau, e_rev)
    # of a class of the caller's: as in 1.x, statement for statement
    return dataclasses.replace(
        e,
        t=max(
            e.t
            + rng.normal(
                0,
                jitter if e.e_rev >= 0 or inh_jitter is None else inh_jitter,
            ),
            0.0,
        ),
    )


# --- the spike height, for a relative criterion -------------------------------

# axon_spike_height() results, keyed on _height_key(); failures are not stored
_HEIGHTS: dict[tuple[Any, ...], float] = {}
_HEIGHTS_SIZE = 256  # oldest dropped first: the keys hold whole cells


def _frozen(name: str, value: object) -> object:
    """Returns a hashable stand-in for one model keyword's value.

    A morphology or membrane stands in as its contents.

    Raises:
        TypeError: If the value is neither of them nor hashable.
    """
    if isinstance(value, multi.Morphology | multi.Membrane):
        return multi._contents(value)
    try:
        hash(value)
    except TypeError:
        _checks.let_handlers_pass()
        raise TypeError(
            f"axon_spike_height can't cache on model keyword {name}="
            f"{value!r}: it is neither hashable nor a morphology or membrane"
        ) from None
    return value


def _height_key(
    model: str,
    node: int,
    v0: float,
    epsg_tau: tuple[float, float],
    model_kw: dict[str, Any],
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
) -> tuple[Any, ...]:
    """Names everything that shapes axon_spike_height()'s runs, hashably.

    Also which morphologies are of a class of the caller's: one with a
    Morphology's contents has 2.0's node range, not the cell's own, so
    a height kept for the one is not the other's (#606).
    """
    callers = sorted(
        name
        for name, value in model_kw.items()
        if isinstance(value, multi.Morphology)
        and type(value) is not multi.Morphology
    )
    return (
        model,
        int(node),
        float(v0),
        tuple(float(x) for x in epsg_tau),
        stim,
        int(input_node),
        input_node2,
        tuple(sorted((k, _frozen(k, v)) for k, v in model_kw.items())),
        tuple(callers),
        _dispatch.STOP_WHEN_SETTLED,  # it moves the threshold (#363)
        tuple(_fast._gating().items()),  # multi's and constants' own (#321)
        _watch.key(),  # every other constant: the height is of that model (C2)
    )


def _spike_height(
    cell: models._Resolved,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    *,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
) -> float:
    """axon_spike_height's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    _check_site(stim, input_node2)
    model_kw = model_kw or {}
    site = {"stim": stim, "input_node": input_node, "input_node2": input_node2}
    # whole, or Python's floats, before they enter the key: a float32 has the
    # key of its double, and in float32 the runs give another height
    _checks.only_plain("epsg_tau", epsg_tau)
    v0, epsg_tau = float(v0), tuple(float(x) for x in epsg_tau)
    # (a cell's: checked when a Multi or a Two itself was made, and as
    # in 1.x for a cell of a class of the caller's)
    node = _checks.whole_1x("node", node)
    site |= {
        name: _checks.whole(name, value)
        for name, value in site.items()
        if name != "stim" and value is not None
    }
    key = _height_key(model, node, v0, epsg_tau, model_kw, **site)
    height = _HEIGHTS.get(key)
    if height is not None:
        # the cell's tol, as the model checks it: one that only equals
        # a float has the float's key, and found a plain cell's height
        # where its own first run refuses it (#522). Only here: with
        # nothing kept the runs below refuse it, after what they refuse
        # first, and a call that those refuse keeps no height to find
        _dispatch.plain_tol(model, model_kw)
        _dispatch.warn_again(
            models._Resolved(model, v0, node, model_kw), input_node
        )
        return height

    def no_spike(why: str) -> ValueError:
        # names the call (#446)
        return _fires_alone(
            _given(
                "axon_spike_height",
                epsg_tau=epsg_tau,
                input_node=input_node,
                input_node2=input_node2,
            ),
            models._Resolved(model, v0, node, model_kw),
            why,
            ValueError,
        )

    try:
        th = _threshold(
            models._Resolved(model, v0, node, model_kw),
            0.0,
            epsg_tau,
            HEIGHT_REL_TOL,
            criterion=_common.FACTOR,
            **site,
            named=_given(
                "axon_spike_height",
                epsg_tau=epsg_tau,
                input_node=input_node,
                input_node2=input_node2,
            ),
            elsewhere=lambda found, give, _: no_spike(
                f"{found}. So there is no spike height at that node. {give}"
            ),
        )
    except _bisect.FiresWithoutInputError as e:
        _checks.let_handlers_pass()
        if str(e).startswith("coincidence.axon_spike_height("):
            raise  # _threshold has named this call
        raise _bisect.FiresWithoutInputError(
            f"coincidence.axon_spike_height: {e}"
        ) from e
    if not np.isfinite(th):
        raise no_spike(
            "no EPSG pair up to the ceiling spikes, so there is no spike height"
        )
    syn = synaptic.SynParams(t_end=T_END, epsg_tau=tuple(epsg_tau))
    kw = model_kw
    if input_node2 is not None:  # the site's, over one in model_kw
        kw = {**model_kw, "input_node2": input_node2}
    cell = models._Resolved(model, v0, node, kw)
    t, x = _dispatch._run(
        cell,
        stim,
        START,
        START,
        HEIGHT_AT * th,
        T_END,
        input_node=input_node,
        syn=syn,
    )
    read, axon = _dispatch.compared(cell, x)
    height = float((read[:, axon] - read[:, 0]).max())
    # not if another thread changed the cell or a constant during the runs
    if key == _height_key(model, node, v0, epsg_tau, model_kw, **site):
        _solve.store(_HEIGHTS, _HEIGHTS_SIZE, key, height)
    return height


@_checks.own
class _Reference(NamedTuple):
    """The pair whose spike a Relative criterion is a fraction of (#428).

    Attributes:
        tau: Its EPSGs' (rise, decay) time constants [ms].
        stim: Its stimulus: "EPSGpair", or "EPSGbilateral" at two sites.
        node: Where its (first) EPSG enters.
        node2: Where the second enters, or None for node.
        source: The pair as an event source, where it is measured through
            events: with the call's pre-pulses or IPSG, or at the axon of
            a two_cpt. Its numbers are Python's own (_as_floats). None:
            the plain pair.
    """

    tau: tuple[float, float]
    stim: str
    node: int
    node2: int | None
    source: synaptic.PairSource | None


def _events_pair(
    events: Sequence[synaptic.Event], model: str
) -> tuple[tuple[float, float], int, int | None] | None:
    """The pair an event list stands for: (tau, node, node2), or None.

    From its excitatory events, those with a reversal at or above 0 mV and
    a peak above 0: their time constants, and the one or two compartments
    they enter (the lower number first). Where they differ, the time
    constants that carry the most peak conductance, and the two
    compartments that receive the most (#428). A tie goes to the shorter
    time constants and the lower compartment. In two_cpt every compartment
    but 1 is the axon's (2). None if no event is excitatory.

    The peaks are summed as Python's floats and exactly (math.fsum), so
    neither the order of the events nor a narrow NumPy type decides a tie:
    a float16 summed in its own type loses a lead, and 6.6 + 6.6 + 0.2 +
    0.2 is not 0.2 + 6.6 + 6.6 + 0.2 in plain addition.
    """
    site = models._by_name(model).site
    by_tau: dict[tuple[float, float], list[float]] = {}
    by_node: dict[int, list[float]] = {}
    for i, e in enumerate(events):
        if type(e) is not synaptic.Event:
            # of a class of the caller's: as in 1.x, statement for
            # statement (one derived from Event counts, one that is only
            # like an Event does not)
            if not isinstance(e, synaptic.Event) or not (
                e.e_rev >= 0 and e.g > 0
            ):
                continue
            tau = tuple(float(x) for x in e.tau)
            at = site(_checks.whole_1x("an event's node", e.node))
            by_tau.setdefault(tau, []).append(float(e.g))
            by_node.setdefault(at, []).append(float(e.g))
            continue
        # an Event itself, as it is now: the events may be in a holder
        # that no check at the function's entry walks (a deque)
        e_rev, g, tau, at = _checks.fields_read(
            e, ("e_rev", "g", "tau", "node"), f"events[{i}]", "", synaptic.Event
        )
        if not (e_rev >= 0 and g > 0):
            continue
        tau = tuple(float(x) for x in tau)
        at = site(_checks.whole("an event's node", at))
        by_tau.setdefault(tau, []).append(float(g))
        by_node.setdefault(at, []).append(float(g))
    if not by_tau:
        return None
    of_tau = {k: math.fsum(v) for k, v in by_tau.items()}
    of_node = {k: math.fsum(v) for k, v in by_node.items()}
    tau = min(of_tau, key=lambda k: (-of_tau[k], k))
    most = sorted(of_node, key=lambda n: (-of_node[n], n))
    most = sorted(most[:2])
    return tau, most[0], most[1] if len(most) == 2 else None


def _as_floats(
    source: synaptic.PairSource,
    tau: tuple[float, float],
    node: int,
    node2: int | None,
) -> synaptic.PairSource:
    """A reference's source: `source` with this pair, in Python's numbers.

    Its onsets and peaks become Python's floats, once, here: the cache key
    (_source_key) and the reference's runs then hold the same numbers. A
    float16 or float32 timing is so the double of the same value in the
    reference, added to the pair's onset in double precision; a run of the
    call itself adds it in the narrow type, as it always did. So a
    reference depends on the values given and not on their types, nor on
    which call measured it first.
    """
    inh = source.inh
    if inh is not None:
        inh = dataclasses.replace(
            inh,
            dt=float(inh.dt),
            g=float(inh.g),
            tau=tuple(float(x) for x in inh.tau),
            e_rev=float(inh.e_rev),
            node=_checks.whole("inh.node", inh.node),
        )
    return dataclasses.replace(
        source,
        start=float(source.start),
        tau=tau,
        node=node,
        node2=node2,
        pre=tuple((float(dt), float(g)) for dt, g in source.pre),
        inh=inh,
    )


def _reference(
    model: str,
    source: synaptic.Source | None,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
) -> _Reference:
    """The reference pair of a call: a Relative criterion follows the call.

    The reference spike is that of the call's own pair, coincident (#428):

    - No events: the pair with the call's epsg_tau, at input_node and
      input_node2.
    - A synaptic.PairSource (also the one dt_inh and inh build): the
      source's pair, with its tau, node and node2, and with its pre-pulses
      and its IPSG at their own timing: the spike that the cell fires
      under them.
    - A fixed list of events (and spiking_trials's lists, taken together):
      the pair that _events_pair reads from its excitatory events.
    - Another source, a function of the caller's: it cannot be read, so the
      pair with the call's epsg_tau, at input_node and input_node2.

    Where the call names the pair itself, with an epsg_tau other than the
    default, or an input_node other than 1 or an input_node2, the call's
    value is taken for that setting, as before #428: a call cannot tell a
    default from a value left out. With the default time constants and
    sites and no pre-pulse or IPSG, the reference is the plain pair it
    always was.

    In two_cpt every conductance uses its own compartment's voltage.
    For reproducibility, an event source at the axon keeps an event
    reference, including both sites of a split pair in either order.
    A somatic pair alone uses the plain pair. A two_cpt accepts a second
    site through events only.

    In both models a source's two sites that are one compartment are one
    site (node2 = node is node2 = None), and a pre-pulse or an IPSG of no
    conductance is left out of the reference (_driving): neither is an
    input, so neither changes the reference.

    Raises:
        ValueError: If a site is not a whole number (before any cache is
            read), or input_node2 is given for a two_cpt.
    """
    tau = tuple(float(x) for x in epsg_tau)
    input_node = _checks.whole("input_node", input_node)
    if input_node2 is not None:
        input_node2 = _checks.whole("input_node2", input_node2)
    own = None
    if type(source) is synaptic.PairSource:
        own = (
            tuple(float(x) for x in source.tau),
            _checks.whole("the event source's node", source.node),
            None
            if source.node2 is None
            else _checks.whole("the event source's node2", source.node2),
        )
    elif type(source) is synaptic.Fixed:
        own = _events_pair(source.events, model)
    if own is None:
        return _Reference(tau, stim, input_node, input_node2, None)
    # a kind with no second site of the plain pair takes one by events
    # only, and so keeps an event reference (a Two)
    one_site = models._by_name(model).lack(models._SECOND_SITE)
    two = one_site is not None
    if two and input_node2 is not None:  # the plain pair's refusal, kept
        raise ValueError(one_site)
    if tau == tuple(float(x) for x in synaptic.EPSG_TAU):
        tau = own[0]
    node, node2 = input_node, input_node2
    if input_node == 1 and input_node2 is None:
        _, node, node2 = own
        if node2 == node:  # one site named twice is the plain pair there
            node2 = None
        stim = _pair_stim(node2)
    pair = _driving(source) if type(source) is synaptic.PairSource else None
    pulses = pair is not None and len(pair.pre) > 0
    if two and node2 is not None and not pulses:
        # a pre-pulse enters at node; without one the order is nothing
        node, node2 = sorted((node, node2))
    held = None
    if pulses or (pair is not None and pair.inh is not None):
        held = _as_floats(pair, tau, node, node2)
    elif two and (node != 1 or node2 is not None):
        held = _as_floats(pair or synaptic.PairSource(), tau, node, node2)
    return _Reference(tau, stim, node, node2, held)


def _driving(source: synaptic.PairSource) -> synaptic.PairSource:
    """`source` without its pre-pulses and IPSG of no conductance.

    For a reference (_reference): an input of 0 nS drives nothing, so it
    is no part of the spike that a Relative criterion is a fraction of.
    Left in, it is one more onset for the solver to stop at, which moves
    the measured height in its last digits (37.26 for 37.28 mV), and that
    decided trials next to the criterion. The call's own runs keep every
    event they were given.
    """
    pre = tuple(p for p in source.pre if float(p[1]) != 0)
    inh = source.inh
    if inh is not None and float(inh.g) == 0:
        inh = None
    if len(pre) == len(source.pre) and inh is source.inh:
        return source
    return dataclasses.replace(source, pre=pre, inh=inh)


def _reference_threshold(cell: models._Resolved, ref: _Reference) -> float:
    """The reference pair's coincident threshold at the 10 mV criterion."""
    if ref.source is not None:
        return _threshold(cell, 0.0, ref.tau, HEIGHT_REL_TOL, events=ref.source)
    return _threshold(
        cell,
        0.0,
        ref.tau,
        HEIGHT_REL_TOL,
        stim=ref.stim,
        input_node=ref.node,
        input_node2=ref.node2,
        criterion=_common.FACTOR,
    )


def _source_key(source: synaptic.PairSource) -> tuple[Any, ...]:
    """A PairSource's settings, hashably, for _source_height's cache."""
    inh = source.inh
    return (
        float(source.start),
        tuple(float(x) for x in source.tau),
        int(source.node),
        source.node2,
        tuple((float(dt), float(g)) for dt, g in source.pre),
        None
        if inh is None
        else (
            float(inh.dt),
            float(inh.g),
            tuple(float(x) for x in inh.tau),
            float(inh.e_rev),
            int(inh.node),
        ),
    )


def _fired_by(source: synaptic.PairSource) -> str:
    """What but the pair can fire a cell in _source_height's runs, in words."""
    parts = [f"a pre-pulse of {g:g} nS at {dt:g} ms" for dt, g in source.pre]
    if source.inh is not None:
        parts.append(f"the IPSG of {source.inh.g:g} nS at {source.inh.dt:g} ms")
    if not parts:
        return (
            "This was the run that measures the spike height for the "
            "Relative criterion: the EPSG pair at delay 0, as events."
        )
    return (
        "This was the run that measures the spike height for the Relative "
        "criterion: the EPSG pair at delay 0 with "
        + " and ".join(parts)
        + " (times against the pair's first EPSG). The amplitude that is "
        "searched is the pair's alone, and with the pair at 0 nS the cell "
        "still fires: by those inputs themselves, if the cell is at rest "
        "without them."
    )


def _source_height(
    cell: models._Resolved,
    source: synaptic.PairSource,
    named: Named | None = None,
) -> float:
    """The spike height of a pair measured through events (#428).

    `source` is a reference's (_reference), in Python's numbers. `named`
    is the call this is part of, for the message of a cell that fires with
    no pair; None: the public call that is running (_names_call) or, with
    none, a coincident_threshold of the source.

    As _spike_height, for the pair as an event source: the largest
    axon - soma of the source at delay 0 and HEIGHT_AT times its own 10 mV
    threshold there, run to T_END with no spike stop. The pre-pulses and
    the IPSG keep their peaks and their timing against the first EPSG. It
    is cached like the plain pair's.

    Raises:
        ValueError: If the source does not spike up to the ceiling, or the
            cell fires with no input.
    """
    model, v0, node, model_kw = cell
    model_kw = model_kw or {}
    v0, node = float(v0), _checks.whole_1x("node", node)
    cell = models._Resolved(model, v0, node, model_kw)

    def key() -> tuple[Any, ...]:
        return (
            "source",
            _source_key(source),
            _height_key(model, node, v0, source.tau, model_kw),
        )

    made = key()
    height = _HEIGHTS.get(made)
    if height is not None:
        _dispatch.warn_again(cell, source.node)
        return height
    try:
        th = _threshold(
            cell,
            0.0,
            source.tau,
            HEIGHT_REL_TOL,
            events=source,
            named=_UNNAMED,
        )
    except _bisect.FiresWithoutInputError as e:
        _checks.let_handlers_pass()
        named = _own_call(named, source)
        raise _fires_alone(named, cell, f"{e} {_fired_by(source)}") from e
    if not np.isfinite(th):
        raise _fires_alone(
            _own_call(named, source),
            cell,
            "no EPSG pair up to the ceiling spikes with these "
            "pre-pulses or this inhibition, so there is no spike "
            "height for a Relative criterion to be a fraction of; "
            "give the criterion in mV",
            ValueError,
        )
    t, x = _dispatch._run(
        cell,
        "Events",
        0.0,
        0.0,
        1.0,
        T_END,
        input_node=1,
        syn=synaptic.event_syn(source, 0.0, HEIGHT_AT * th, T_END),
    )
    read, axon = _dispatch.compared(cell, x)
    height = float((read[:, axon] - read[:, 0]).max())
    if made == key():  # see _spike_height
        _solve.store(_HEIGHTS, _HEIGHTS_SIZE, made, height)
    return height


def _fraction(criterion: Relative) -> float:
    """A Relative's fraction, read once and checked as Relative() checks it."""
    (fraction,) = _checks.fields_read(
        criterion, ("fraction",), "criterion", "", Relative
    )
    if not 0 < fraction < 1:
        raise _checks.fault(
            ValueError,
            f"Relative needs a fraction strictly between 0 and 1, got "
            f"{fraction!r}",
            "fraction",
            "Relative",
        )
    return fraction


def _double(fraction: Any) -> Any:
    """A NumPy number, or a 0-d array of one, as a float; else as it is.

    A float16 would round the criterion, and the search would compute with
    it in that type (#343). What an object of a caller's class holds may be
    no number, and a masked array may hide its own: they do what they did in
    1.x. Unlike _checks.double, also for a float64: the result is a float.
    """
    if _checks.is_a(fraction, np.floating) or (
        type(fraction) is np.ndarray
        and fraction.ndim == 0
        and issubclass(fraction.dtype.type, np.floating)
    ):
        return float(fraction)
    return fraction


def _resolve_criterion(
    criterion: Criterion,
    cell: models._Resolved,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    *,
    stim: str = "EPSGpair",
    input_node: int = 1,
    input_node2: int | None = None,
    source: synaptic.Source | None = None,
    named: Named | None = None,
) -> float:
    """spike_criterion's body, on a resolved cell.

    `source` is the call's event source, which a Relative criterion's
    reference pair follows (_reference); None: the plain pair. `named`:
    see _source_height.
    """
    model, v0, node, model_kw = cell
    _check_site(stim, input_node2)
    criterion = models._height(cell, criterion)
    if not isinstance(criterion, Relative):
        _bisect.check_positive("criterion", criterion)
        return criterion
    cell = models._Resolved(model, v0, node, model_kw)
    # A Relative itself is read here, once, and checked here: a source
    # that was called since the call was entered may have changed it. One
    # of a class of the caller's is read where 1.x read it
    own = type(criterion) is Relative
    fraction = _fraction(criterion) if own else None
    ref = _reference(model, source, epsg_tau, stim, input_node, input_node2)
    if ref.source is not None:
        return _double(
            fraction if own else criterion.fraction
        ) * _source_height(cell, ref.source, named)
    return _double(fraction if own else criterion.fraction) * _spike_height(
        cell,
        epsg_tau=ref.tau,
        stim=ref.stim,
        input_node=ref.node,
        input_node2=ref.node2,
    )


# --- protocols on event lists (issue #78) -------------------------------------

# Casarez et al 2026: about 125 synapses per side, release probability 0.45.
# Their unitary conductance is not in the notes this was built from;
# CASAREZ_G is this repo's choice: the smallest round peak at which the
# default sweep is tuned in two_cpt (1.1 nS: probability 1.0 at ITD 0, 0 at
# +-0.5 ms; 0.8 nS never fires, 1.4 nS fires over +-0.3 ms). It is a
# calibration to this model, not a measurement.
CASAREZ_N = 125
CASAREZ_P = 0.45
CASAREZ_G = 1.1  # [nS]


def _bilateral_probability(
    cell: models._Resolved,
    delays: Sequence[float] | np.ndarray,
    n_trials: int = 50,
    repeats: int = 1,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    *,
    criterion: Criterion = _common.FACTOR,
    **drive: Any,
) -> np.ndarray:
    """bilateral_spike_probability's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    _checks.check_all_finite("delays", delays)
    n_trials = _checks.count("n_trials", n_trials)
    repeats = _checks.count("repeats", repeats)
    drive = {"n": 4, "g": 37.0, "jitter": 0.32, **drive}
    seed = _checks.check_seed("seed", seed)
    rng = _checks.default_rng(seed)
    silent = (synaptic.Event(START, 1, 0.0),)  # a run needs one event
    trials = []
    # loops: on Python 3.11 a comprehension is a function of its own, and
    # _drive_refusal looks for this one
    for _ in range(repeats):
        for d in delays:
            for _ in range(n_trials):
                events = synaptic.bilateral_events(float(d), rng, **drive)
                trials.append(events or silent)
    hits = _trial_spikes(
        models._Resolved(model, v0, node, model_kw),
        trials,
        workers,
        executor,
        criterion=criterion,
        source=_drive_pair(drive),
    )
    return hits.reshape(repeats, len(delays), n_trials).mean(axis=2)


def _drive_pair(drive: dict[str, Any]) -> synaptic.PairSource | None:
    """The pair that the two sides of a fibre drive stand for (#428).

    One EPSG a side, with the drive's tau and at its nodes: what a Relative
    criterion's reference follows (_reference). None where nodes is not two
    compartments, which synaptic.bilateral_events refuses.
    """
    nodes = drive.get("nodes", (1, 1))
    if np.shape(nodes) != (2,):
        return None
    a, b = (_checks.whole("nodes", n) for n in nodes)
    tau = tuple(drive.get("tau", synaptic.EPSG_TAU))
    return synaptic.PairSource(tau=tau, node=a, node2=None if a == b else b)


def _drive_refusal(
    error: TypeError, name: str, given: dict[str, Any], sets: tuple[str, ...]
) -> TypeError | None:
    """The message of a public name whose ** ends in the fibres' drive.

    bilateral_spike_probability, fibre_window and itd_tuning hand their ** to
    _bilateral_probability, and from there to synaptic.bilateral_events and
    synaptic.fibre_events, whose call refuses a wrong keyword in its own name
    (#345). For that refusal of a keyword the public name was given, the
    name says it, listing its own keywords and then those it hands on, but
    not `sets`, which it gives itself. A keyword it was given that the
    drive sets itself (`sets`, a delay, the rng, itd_tuning's delays) was
    "got multiple values" in the name of a function the user did not call:
    the public name now says it in its own, as it does for the cell's.
    None for any other error, which stays as it was.
    """
    frame = error.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    # Python raises both in the frame that makes the call
    code = None if frame is None else frame.tb_frame.f_code
    twice = _keywords.twice(error)
    if twice is not None:
        ours = (_bilateral_probability, _fibre_window_trials, _itd_sweep)
        if twice[1] not in given or code not in {f.__code__ for f in ours}:
            return None
        return TypeError(
            f"{name}() got multiple values for keyword argument {twice[1]!r}"
        )
    found = _keywords.unexpected(error)
    if found is None or found[0] != "fibre_events" or found[1] not in given:
        return None
    if code is not _BILATERAL_CODE:
        return None
    valid = _drive_keywords(globals()[name], sets)
    return TypeError(
        f"{name}() got an unexpected keyword argument {found[1]!r}. "
        f"{_keywords.describe(found[1], valid)}"
    )


def _drive_keywords(fn: Callable[..., Any], sets: tuple[str, ...]) -> list[str]:
    """The keywords of a public name whose ** ends in the fibres' drive.

    Its own, then those it hands on, but not `sets`, which it gives
    itself.
    """
    own = _keywords.keywords(fn)
    # what _bilateral_probability takes beyond the cell, the delays and
    # the trials, then what the drive takes but its delay, rng and node
    sides = _keywords.keywords(synaptic.bilateral_events, ("delay", "rng"))
    handed = [
        *_keywords.keywords(
            _bilateral_probability, ("cell", "delays", "n_trials")
        ),
        *sides,
        *_keywords.keywords(
            synaptic.fibre_events, ("n", "rng", "node", *sides)
        ),
    ]
    return [*own, *(k for k in handed if k not in {*own, *sets})]


_BILATERAL_CODE = synaptic.bilateral_events.__code__


def _fibre_window_trials(
    cell: models._Resolved,
    delays: Sequence[float] | np.ndarray,
    n_fibres: int = 2,
    jitter: float = 0.32,
    n_trials: int = 50,
    repeats: int = 5,
    **kw: Any,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """fibre_window's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    _checks.check_increasing("delays", delays)
    prob = _bilateral_probability(
        cell,
        delays,
        n_trials,
        repeats,
        n=n_fibres,
        jitter=jitter,
        **kw,
    )
    return prob, [measure.tuning_summary(delays, row)._asdict() for row in prob]


def _itd_sweep(
    cell: models._Resolved,
    itds: Sequence[float] | np.ndarray | None = None,
    n_trials: int = 20,
    n_syn: int = CASAREZ_N,
    release_p: float = CASAREZ_P,
    g: float = CASAREZ_G,
    jitter: float = 0.1,
    **kw: Any,
) -> tuple[np.ndarray, dict[str, float]]:
    """itd_tuning's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    if itds is None:
        itds = np.round(np.linspace(-0.5, 0.5, 11), 4)
    _checks.check_increasing("itds", itds)
    prob = _bilateral_probability(
        cell,
        itds,
        n_trials,
        n=n_syn,
        release_p=release_p,
        g=g,
        jitter=jitter,
        **kw,
    )[0]
    return prob, measure.tuning_summary(itds, prob)._asdict()


def _prepulse_thresholds(
    cell: models._Resolved,
    pre_dts: Sequence[float] = (-1.0, -0.75, -0.5),
    g_pre: float = 37.0,
    delay: float = 0.0,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    *,
    criterion: Criterion = _common.FACTOR,
) -> tuple[float, np.ndarray]:
    """prepulse_coincident_thresholds's body, on a resolved cell."""
    model, v0, node, model_kw = cell
    _bisect.check_positive("rel_tol", rel_tol)
    _checks.check_all_finite("pre_dts", pre_dts)
    _checks.check_finite(g_pre=g_pre, delay=delay)
    if not g_pre >= 0:  # as fibre_events' g (#431)
        raise _checks.fault(
            ValueError, f"g_pre must be >= 0, got {g_pre!r}", "g_pre"
        )
    sources = [
        synaptic.PairSource(tau=tuple(epsg_tau), pre=((dt, g_pre),))
        for dt in pre_dts
    ]
    sources.insert(0, synaptic.PairSource(tau=tuple(epsg_tau)))
    for source in sources:
        _check_source(source)
        _check_in_run(source, (delay,))
    # a Relative criterion's reference is each source's own: the plain
    # pair's, then the pair's with each pre-pulse (#428). A float is itself
    named = _given(
        "prepulse_coincident_thresholds",
        ("pre_dts",),
        pre_dts=[float(dt) for dt in pre_dts],
        g_pre=g_pre,
        delay=delay,
        epsg_tau=epsg_tau,
        rel_tol=rel_tol,
        criterion=criterion,
    )
    factors = [
        _resolve_criterion(
            criterion,
            models._Resolved(model, v0, node, model_kw),
            epsg_tau,
            source=src,
            named=named,
        )
        for src in sources
    ]
    sent = models._handed(model_kw or {}, executor)
    tasks = [
        (
            (
                models._Resolved(model, v0, node, sent),
                delay,
                tuple(epsg_tau),
                rel_tol,
            ),
            {
                "events": src,
                "criterion": factor,
                "named": named,
            },
        )
        for src, factor in zip(sources, factors, strict=True)
    ]
    th = _parallel.map_tasks(_threshold_task, tasks, workers, executor)
    return th[0], np.array(th[1:])


# The public functions (plan row 15a), taking a models.Multi or models.Two:
# each resolves its cell (models._enter) and runs its body above (#323).

# fibre_window and itd_tuning handed the cell on as keywords, but its model
# by position: how a part among their ** was refused (models._enter)
_PARTS: dict[str, tuple[str, ...]] = {
    "early": ("node", "v0", "model_kw"),
    "late": ("model",),
}


def _pair_stim(
    input_node2: int | None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
) -> str:
    """The stimulus a public call's plain pair runs, from its sites (#323).

    The public names take no stim since 2.0.0: a second site makes the
    pair bilateral, as stim="EPSGbilateral" with input_node2 did, and
    every other call runs "EPSGpair", the old default. dt_inh and inh
    build their own pair (input_node2 puts its second EPSG elsewhere), so
    their stim is "EPSGpair", as before.
    """
    if input_node2 is None or dt_inh is not None or inh is not None:
        return "EPSGpair"
    return "EPSGbilateral"


@_keywords.checked
def coincident_threshold(
    cell: models.Cell,
    delay: float = 0.0,
    *,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    guess: float = 50.0,
    ceiling: float = 2000.0,
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    max_step: float | None = None,
) -> float:
    """Finds the smallest EPSG-pair amplitude that spikes at this delay.

    Bisection helped by interpolating the peak axon - soma of the runs
    that don't spike (_bisect.smallest_crossing): ~10 runs instead of
    ~15, same guarantee.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        delay: Time from the first EPSG onset to the second [ms]; negative:
            the second leads. The first starts at 5 ms and the run ends
            at 20 ms, so from -5 to below 15: the second EPSG has to
            start within the run (#459).
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        rel_tol: The relative tolerance of the threshold.
        guess: The first amplitude tried; one above `ceiling` starts the
            search there. Where nothing spikes from it up to `ceiling`,
            the search looks below it too (see Returns).
        ceiling: The largest amplitude worth trying. With inf, a search that
            finds no spike ends where the solver fails, far outside any
            real input, and returns inf with msoaxon.SearchLimitWarning,
            which gives the largest amplitude that ran and the one that
            failed, as the floats they are: inf then means "no spike at
            the amplitudes that ran" (#429). The solver does not fail
            from one amplitude up only: a finite ceiling within the range
            the warning gives mostly ends the search with inf and no
            warning, but where the solver fails at an amplitude that
            search tries inside the range, it raises (see Raises).
        input_node: Where the (first) EPSG enters, 1-indexed. A spike
            is counted at the cell's node, compared with the soma. An
            input beyond that compartment can fire the axon further down
            without meeting the criterion there, which is an error (see
            Raises). With the default cell (node 3): at delay 0 ms, with
            the other arguments at their defaults, input_node=3 gives
            3.5310 nS and input_node=4 raises. With Multi(node=10),
            input_node=4 gives 0.9897 nS. For an input in the axon, give
            the cell a node beyond the input.
        input_node2: Where the second EPSG enters, 1-indexed, for the
            multi-compartment model; given, the pair is bilateral
            (EPSGbilateral), else both EPSGs enter at input_node.
        criterion: The spike criterion [mV]: for a Multi and a Two axon -
            soma, 10 if left out; for a msoaxon.Cell its node above the
            voltage it had at the start of the run, 23.5 if left out. Or a
            Relative fraction of axon_spike_height().
        events: Drive with the "Events" stimulus instead of a pair: an
            event source (callable (delay, amp) -> tuple of
            synaptic.Event) or an event tuple whose peaks are scaled by
            the amplitude. The search then finds the smallest amp that
            spikes, a multiplier for a tuple and what the source makes
            of it for a callable (nS if it is the peak); `delay` goes to
            the source (a plain tuple has none: pass 0.0), and
            input_node, input_node2 and epsg_tau do not apply to it. A
            Relative criterion's spike height follows the events (see
            Relative): a PairSource's own pair, with its pre-pulses and
            IPSG, or the pair read from a tuple's events. An epsg_tau
            other than the default, an input_node other than 1 or an
            input_node2 names that setting of the reference pair
            instead, as it does for a source that is a function of your
            own; without a Relative criterion, an input_node other than
            1 or an input_node2 is an error. The time the events start matters:
            a default Multi is still settling early in a run, so events before
            the usual 5 ms can give another answer. membrane={"rebalance_rest":
            True} removes this (docs/events.md).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The threshold amplitude, to rel_tol, or inf if none is found: the
        search steps up from `guess` to `ceiling`, then halves down from
        `guess` (up to ten times), and with a Relative criterion
        at delay 0 starts again from the amplitude its spike-height
        reference fired at. The cell fires there and not just below.
        It can be silent again above: a few cells also fire in a range
        of less than 0.1% below the one where they fire for good, and a
        search that meets such a range gives its edge (#672). inf means
        that none of the amplitudes tried
        met the criterion at the cell's node, and that at the largest
        that ran the input made no other compartment of the axon meet it,
        or that the cell has no sodium current and cannot fire. It does
        not mean that the axon was silent: one that drifts or fires by
        itself, once or again and again, also gives inf.

    Raises:
        ValueError: If rel_tol, guess or a float criterion is not > 0
            and finite (checked before any run, a Relative criterion's
            included), delay is not finite or, for the EPSG pair, outside
            -5 to below 15 ms (the second EPSG would start outside the
            run; the events of a synaptic.PairSource are checked at
            the delay before any run too), ceiling is nan, input_node
            (other than 1) or input_node2 is given where events replace
            the pair and the criterion is not Relative, or events is a
            plain tuple and delay is not 0.
        ValueError: If the cell fires with no input.
        ValueError: If the search would return inf although another
            compartment of a Multi's axon met the criterion: in one more
            run at the largest amplitude that ran, it stood the criterion
            above the soma and above its own start at one moment, and by
            as much higher than in a run of the same cell without the
            input. A drift or a spike of the cell's own does not count
            (#476). The message names the compartments. Give the cell one of
            them as its node, or a lower criterion. (A compartment close to the
            input can meet it by the input alone, with no spike.) Only this
            function raises it: the curve, lowest_threshold(), the windows and
            the other searches return inf.
        RuntimeError: If the solver fails on a run: the message names the
            amplitude, and a ceiling below it is the way out. inf is
            never given for a range that could not be tested (#477).
            With ceiling=inf that is a warning instead (see ceiling),
            unless the run at the
            guess itself fails (no amplitude ran: give a smaller guess)
            or a run spiked. An error raised by an event source of your
            own is raised as it is.
    """
    return _threshold(
        models._enter(
            cell, fn="coincident_threshold", run={"max_step": max_step}
        ),
        delay,
        epsg_tau,
        rel_tol,
        guess,
        ceiling,
        stim=_pair_stim(input_node2),
        input_node=input_node,
        input_node2=input_node2,
        criterion=criterion,
        events=events,
        elsewhere=True,
    )


@_keywords.checked
def coincident_threshold_curve(
    cell: models.Cell,
    delays: Sequence[float] | np.ndarray,
    *,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    max_step: float | None = None,
) -> np.ndarray:
    """Computes coincident_threshold() at each delay, in parallel.

    Scripts that call this in parallel need a __main__ guard.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        delays: The delays [ms].
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        rel_tol: The relative tolerance of each threshold.
        workers: See _parallel.map_tasks.
        executor: See _parallel.map_tasks.
        input_node: Where the (first) EPSG enters, 1-indexed.
        input_node2: Where the second EPSG enters, 1-indexed, for the
            multi-compartment model; given, the pair is bilateral
            (EPSGbilateral), else both EPSGs enter at input_node.
        criterion: The spike criterion (see coincident_threshold()), resolved
            here once rather than in every worker.
        events: An event source or tuple (see coincident_threshold()); the
            delays go to the source. The time the events start matters: a
            default Multi is still settling early in a run, so events before the
            usual 5 ms can give another answer. membrane={"rebalance_rest":
            True} removes this (docs/events.md).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        An array of thresholds, one per delay. inf means that no amplitude
        tried met the criterion at the cell's node. The axon may still
        have fired at another compartment, where coincident_threshold()
        raises and this function does not.

    Raises:
        ValueError: If rel_tol is not > 0, a delay of the EPSG pair is
            outside -5 to below 15 ms, or puts an event of a
            synaptic.PairSource outside the run (see
            coincident_threshold()), input_node (other
            than 1) or
            input_node2 is given where events replace the pair and the
            criterion is not Relative, or events is a plain tuple and a
            delay is not 0.
    """
    return _threshold_curve(
        models._enter(
            cell, fn="coincident_threshold_curve", run={"max_step": max_step}
        ),
        delays,
        epsg_tau,
        rel_tol,
        workers,
        executor,
        stim=_pair_stim(input_node2),
        input_node=input_node,
        input_node2=input_node2,
        criterion=criterion,
        events=events,
    )


@_checks.numbers_first
def threshold_curve_width(
    delays: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
    margin: float,
) -> float:
    """Returns the full width at half maximum of the spike-probability curve.

    Inputs are set `margin` (fraction) above the coincident threshold;
    probability is 50% where the threshold curve crosses that level. The
    EPSGs are identical and either share one input site or sit at
    mirror-image sites (EPSGbilateral on the two identical dendrites),
    so the curve is symmetric in the delay and the width is twice the
    crossing delay. For two sites that are not mirror images it is not:
    use coincidence_window(), which measures both edges.

    Args:
        delays: The delays of the threshold curve, from 0 [ms].
        thresholds: The threshold at each delay.
        margin: How far above the coincident threshold the input is, as
            a fraction.

    Returns:
        The width [ms], or nan if the curve does not bracket the level
        with finite thresholds: the crossing lies beyond the delays
        given, or a threshold on either side of it is inf (nothing fires
        at that delay, so the crossing is somewhere before it) or nan.
        An inf after the crossing does not matter. Two samples at the
        same delay around the level give that delay, nan or not.

    Raises:
        ValueError: If margin is not >= 0 (a level below the coincident
            threshold has no crossing on the rising curve), a delay is
            not finite, delays is empty, falls anywhere or does not start
            at 0, or thresholds is not one value per delay or has a
            negative one. Thresholds and margin may be inf, and a
            threshold nan (a delay where nothing was found).
    """
    _checks.check_environment()
    return _half_width(delays, thresholds, margin)


@_checks.own
class Window(NamedTuple):
    """coincidence_window's result.

    Attributes:
        width: The window's full width [ms]; nan if the input still spikes
            at max_delay, does not spike at delay 0 (with events, dt_inh or
            inh: at the delay of the lowest threshold), or if threshold is
            not finite.
        threshold: The threshold that the margin is taken from [nS]: the one
            given, or that at delay 0, or with events, dt_inh or inh the
            lowest over delay, with events in the unit the source gives amp.
            inf if none is found.
    """

    width: float
    threshold: float


@_keywords.checked
def coincidence_window(
    cell: models.Cell,
    margin: float,
    *,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    delay_tol: float = 1e-4,
    max_delay: float = 1.0,
    threshold: float | None = None,
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
    max_step: float | None = None,
) -> Window:
    """Finds the coincidence-window width at `margin` directly.

    Myoga et al held the input size fixed and varied the delay, and this
    does the same: find the coincident threshold (one bisection, skipped
    if `threshold` is given), fix the amplitude at
    (1 + margin) * threshold, and bisect over delay, to delay_tol, for
    where that input stops spiking. The width is twice that delay. With
    input_node2 at another site than input_node, the window need not be
    symmetric about delay 0, so both edges are searched and the width is
    their sum, each edge to delay_tol and within max_delay. For each, the
    earlier EPSG stands at the fixed onset, as in a plain pair: input_node
    leads for one edge and input_node2 for the other, so the width does
    not depend on the order of the sites. A synaptic.PairSource with a
    negative delay (coincidence_window_edges) moves the first onset
    instead, so for a cell that is not at rest at its start the two can
    differ slightly (Multi() with sites 1 and 2: 0.77071 ms here, 0.77043
    from the edges of PairSource(node=2, node2=1)); for a rebalanced cell
    they agree. The threshold stays that at delay 0, which need not be the
    lowest then (see coincidence_window_edges). A given threshold is
    first checked to spike at delay 0.

    For one site or mirror-image sites it measures the same thing as
    threshold_curve_width(delays, coincident_threshold_curve(...), margin), but
    needs one threshold search and one delay search (about 20 runs in all at the
    default tolerances) instead of a threshold search per
    delay of the curve, and has no linear interpolation between grid
    points. It assumes a single boundary:
    once the threshold curve rises above (1 + margin) times the threshold
    at delay 0 it stays above. Up to a delay of 1.5 ms every saved curve
    does (their only dips there are <0.1% of the threshold at delay 0, on
    the plateau at about twice that). Beyond 1.5 ms the curve falls again:
    for Two() and Multi() it is about 1.83 times the threshold at delay 0
    at 2 ms, 1.77 at 2.25 ms and 1.90 to 1.93 at 3 ms, so about 0.23 to
    0.24 of that threshold below the plateau at its lowest (near 2.3 ms).
    With the default pair and spike criterion, a margin
    above about 0.77 but below 1 therefore gives a second range of
    spiking delays near 2 to 3 ms, which this function does not look
    for. With the default max_delay of 1 ms it cannot meet it. With a
    larger one the result depends on where max_delay falls: with
    margin=0.85, Two() and Multi() give nan for max_delay=2.25 (the
    input still spikes there) and the first boundary for max_delay=3.0
    (Two(): 0.8109 ms, as with the default).

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        margin: How far above the threshold the input is, as a fraction.
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        rel_tol: The relative tolerance of the threshold.
        delay_tol: The tolerance of the boundary delay [ms].
        max_delay: The largest delay tried [ms]. For the plain pair it is
            below 15 ms: the first EPSG starts at 5 ms and the run ends
            at 20 ms.
        threshold: The coincident threshold if already known, to skip its
            search.
        input_node: Where the (first) EPSG enters, 1-indexed.
        input_node2: Where the second EPSG enters, 1-indexed, for the
            multi-compartment model; given, the pair is bilateral
            (EPSGbilateral), else both EPSGs enter at input_node.
        criterion: The spike criterion (see coincident_threshold()). A given
            threshold must have been found with the same one. A Relative
            one's spike is the pair's at input_node and input_node2; with
            dt_inh or inh it is that pair's with the IPSG (see Relative).
        events: An event source (see coincident_threshold()) to measure instead
            of the pair, or None. With events, dt_inh or inh the window is
            measured by coincidence_window_edges (the delay is signed, and its
            reference is the lowest threshold over delay), and
            `threshold` may not be given. So a call with events, dt_inh or
            inh measures the window about the delay with the lowest
            threshold, and one with a plain pair about delay 0: the two can
            differ slightly. The time the events start matters: a default Multi
            is still settling early in a run, so events before the usual 5 ms
            can give another answer. membrane={"rebalance_rest": True} removes
            this (docs/events.md).
        dt_inh: The onset of an IPSG relative to the pair's first EPSG
            [ms]; negative leads. Builds a synaptic.PairSource from
            epsg_tau, input_node and input_node2 with the IPSG of `inh`,
            in place of the plain pair.
        inh: The IPSG's settings (synaptic.Inhibition: peak, kinetics,
            reversal, compartment); by default a 40 nS glycinergic one.
            Without dt_inh its own dt is used.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        (width, threshold): the width [ms], nan if the input still spikes at
        max_delay, if it does not spike at delay 0 (a threshold below
        the real threshold, as coincidence_window_edges gives nan edges
        then) or if the threshold is not finite (nothing fires up to the
        ceiling, or a given threshold is inf or nan), and the
        coincident threshold (with events: the lowest threshold over
        delay).

    Raises:
        ValueError: If margin or delay_tol is not > 0, or rel_tol is not
            > 0 or margin is below it when the threshold is searched for (the
            input would be inside the threshold's own tolerance), or
            max_delay is not finite
            and >= 0 or, for the plain pair, puts the second EPSG at or
            after the end of the run (checked before any run), if
            threshold is not > 0
            (inf and nan give a nan width) or is given
            with events, dt_inh or inh, or if input_node (other than 1)
            or input_node2 is given with events, which they would not
            apply to.
    """
    return Window(
        *_window(
            models._enter(
                cell, fn="coincidence_window", run={"max_step": max_step}
            ),
            margin,
            epsg_tau,
            rel_tol,
            delay_tol,
            max_delay,
            threshold,
            stim=_pair_stim(input_node2, dt_inh, inh),
            input_node=input_node,
            input_node2=input_node2,
            criterion=criterion,
            events=events,
            dt_inh=dt_inh,
            inh=inh,
        )
    )


@_checks.own
class LowestThreshold(NamedTuple):
    """lowest_threshold's result.

    Attributes:
        delay: The delay where the threshold is lowest [ms]; nan if nothing
            fires at any delay tried.
        threshold: The threshold there [nS, or the unit the source gives
            amp]; inf if nothing fires.
    """

    delay: float
    threshold: float


@_keywords.checked
def lowest_threshold(
    cell: models.Cell,
    *,
    events: synaptic.EventsLike | None = None,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    span: float = 0.5,
    delay_tol: float = 2e-3,
    criterion: Criterion = _common.FACTOR,
    max_step: float | None = None,
) -> LowestThreshold:
    """Finds the delay where an event source's threshold is lowest.

    A bounded scalar minimisation of coincident_threshold() over delay (Brent's
    method, scipy), to delay_tol. For a plain pair (no `inh` and no `pre`)
    the curve is smooth and has one minimum over the +-0.5 ms where the
    inputs overlap. Further out it is flat, with a shallow dip near
    +-2.35 ms, so over a wide span the minimisation alone can end there
    (#442). A prepulse can give a lower minimum
    elsewhere, where the second EPSG sums with it, and strong or axonal
    inhibition a second one, or delays at which nothing fires (#300). So
    the result is also checked on a grid of delays, both ends and delay 0
    included: GRID_DELAYS of them, and more for a span above 0.5 ms, so
    that they are at most GRID_STEP (0.05 ms) apart. One run each, below
    the threshold found, says whether that delay needs less: at 1 - 2 *
    rel_tol of it, so that a difference within the tolerance does not
    count, at 0 for a rel_tol of 0.5 (no run where that delay is known to
    be silent) and at 1e-9 of it above that, where no
    fraction is left. If one fires, the minimisation is repeated around the
    lowest. A minimum narrower than the grid's spacing can still be
    missed. A plain pair whose minimum lies
    within 2 * delay_tol of an end of the span is also tried at that end,
    and its result is never above its threshold at delay 0, which the
    search computes first: where that one is lower, the minimisation is
    repeated around delay 0.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        rel_tol: The relative tolerance of each threshold.
        span: The delays searched are -span to +span [ms]. Without
            events at most 5 ms: the pair's first EPSG starts at 5 ms.
        delay_tol: The tolerance of the delay [ms].
        events: The event source (see coincident_threshold()). The time the
            events start matters: a default Multi is still settling early in a
            run, so events before the usual 5 ms can give another answer.
            membrane={"rebalance_rest": True} removes this (docs/events.md).
        criterion: The spike criterion (see coincident_threshold()).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        (delay, threshold) at the minimum; (nan, inf) if nothing fires at
        any delay tried (for a plain pair: at delay 0, and no other delay
        is then tried). A delay of -span
        or +span is the lowest over the span only: the threshold may fall
        further beyond it, so widen `span` to find where it turns.

    Raises:
        ValueError: If span is not finite and >= 0, or above 5 ms without
            events, or delay_tol or rel_tol is
            not > 0 and finite (checked before any run); see also
            coincident_threshold().
    """
    return LowestThreshold(
        *_best_delay(
            models._enter(
                cell, fn="lowest_threshold", run={"max_step": max_step}
            ),
            epsg_tau,
            rel_tol,
            span,
            delay_tol,
            events=events,
            criterion=criterion,
        )
    )


@_keywords.checked
def coincidence_window_edges(
    cell: models.Cell,
    margin: float,
    *,
    events: synaptic.EventsLike,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    delay_tol: float = 1e-4,
    max_delay: float = 1.0,
    reference: tuple[float, float] | None = None,
    criterion: Criterion = _common.FACTOR,
    max_step: float | None = None,
) -> WindowEdges:
    """Finds both edges of the coincidence window of an event source.

    coincidence_window() fixes the amplitude at (1 + margin) times the
    coincident threshold and bisects over delay for where the input stops
    spiking, counting on the identical EPSGs making the curve symmetric about
    delay 0. An inhibition timed against one EPSG breaks that, so here the
    delay is signed (the second EPSG at start + delay, see PairSource), the
    reference is the lowest threshold over delay (lowest_threshold), the
    amplitude is (1 + margin) times it, and each edge is bisected outwards
    from that delay. The window's width is hi - lo and its centre their
    midpoint, which stands in for the optimum Myoga et al 2014 report
    shifting (the peak of an AP-probability curve fitted to recordings).
    It assumes a single window: the input spikes between the edges and
    not beyond.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        margin: How far above the reference threshold the input is, as
            a fraction.
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        rel_tol: The relative tolerance of the thresholds.
        delay_tol: The tolerance of each edge [ms].
        max_delay: The farthest each edge is looked for from the best
            delay [ms].
        reference: (best delay, threshold) if already known, to skip
            lowest_threshold.
        events: The event source (see coincident_threshold()), with a signed
            delay. The time the events start matters: a default Multi is still
            settling early in a run, so events before the usual 5 ms can give
            another answer. membrane={"rebalance_rest": True} removes this
            (docs/events.md).
        criterion: The spike criterion (see coincident_threshold()).
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The WindowEdges; its edges are nan where the input still spikes
        at max_delay from the best delay, both are nan if it does not
        spike at the best delay (a reference threshold too low), and
        all of lo, hi and delay are nan if nothing fires.

    Raises:
        ValueError: If margin, delay_tol or rel_tol is not > 0, margin
            is below rel_tol when the reference is searched for,
            max_delay is not finite and >= 0, the threshold of a
            reference is not > 0 (inf and nan give nan edges), or its
            delay is not finite where its threshold is. Also if a delay
            that is tried puts an event outside the run. That is seen only
            when the delay is tried: after the search for the best delay,
            or with a reference after the run at its delay.
    """
    return _window_edges(
        models._enter(
            cell, fn="coincidence_window_edges", run={"max_step": max_step}
        ),
        margin,
        epsg_tau,
        rel_tol,
        delay_tol,
        max_delay,
        reference,
        events=events,
        criterion=criterion,
    )


@_keywords.checked
def axon_spike_height(
    cell: models.Cell,
    *,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    input_node: int = 1,
    input_node2: int | None = None,
    max_step: float | None = None,
) -> float:
    """Measures the model's spike height, for a Relative criterion.

    The height is the largest axon - soma of one coincident EPSG pair at
    HEIGHT_AT (2x) the 10 mV threshold, run to T_END with no spike stop.
    It is flat there (within 5% from 1.5x to 3x threshold), so the
    10 mV threshold that seeds it doesn't bias it: 38.4 mV for the
    45-compartment model, 38.0 for TwoCpt.m, 20.2 with Goldwyn's
    calibration (model EPSG). It costs one threshold search plus one run,
    and is cached per configuration: the model, node, v0, EPSG kinetics,
    stimulus sites and every model keyword (a morphology or membrane by
    its contents, not by identity), since variants such as dendrites
    or a KLT block change the spike.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        input_node: Where the (first) EPSG enters, 1-indexed.
        input_node2: Where the second EPSG enters, 1-indexed, for the
            multi-compartment model; given, the pair is bilateral
            (EPSGbilateral), else both EPSGs enter at input_node.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The peak axon - soma [mV].

    Raises:
        ValueError: If the cell fires with no input.
        ValueError: If no EPSG pair up to coincident_threshold()'s ceiling
            spikes, so there is no spike to measure. Where other
            compartments of a Multi's axon fired, the message says which.
        TypeError: If a model keyword can't be part of the cache key.
    """
    return _spike_height(
        models._enter(cell, fn="axon_spike_height", run={"max_step": max_step}),
        epsg_tau,
        stim=_pair_stim(input_node2),
        input_node=input_node,
        input_node2=input_node2,
    )


@_keywords.checked
@_names_call
def spike_criterion(
    cell: models.Cell,
    criterion: Criterion,
    *,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    input_node: int = 1,
    input_node2: int | None = None,
    max_step: float | None = None,
) -> float:
    """Turns a spike criterion into mV for this configuration.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        criterion: The height [mV] (see coincident_threshold()), or a
            Relative fraction of axon_spike_height().
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        input_node: Where the (first) EPSG enters, 1-indexed.
        input_node2: Where the second EPSG enters, 1-indexed, for the
            multi-compartment model; given, the pair is bilateral
            (EPSGbilateral), else both EPSGs enter at input_node.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The criterion [mV]: a float unchanged, a Relative times the
        spike height.

    Raises:
        ValueError: If the cell fires with no input (see axon_spike_height()).
        ValueError: If a float criterion is not > 0 (the searches
            predict from log(peak / criterion)); see also
            axon_spike_height().
    """
    return _resolve_criterion(
        criterion,
        models._enter(cell, fn="spike_criterion", run={"max_step": max_step}),
        epsg_tau,
        stim=_pair_stim(input_node2),
        input_node=input_node,
        input_node2=input_node2,
    )


@_keywords.checked
def calibrated_gna2(
    cell: models.Two,
    target: float,
    *,
    delay: float = 0.0,
    bracket: tuple[float, float] = (1.0, 1000.0),
    rel_tol: float = 1e-4,
    ceiling: float | None = None,
    samples: int = 9,
    max_step: float | None = None,
) -> GNa2Calibration:
    """Finds the gNa2 at which the two-compartment threshold is `target`.

    TwoCpt.m calibrated its axonal Na for nodes 3 (119 nS) and 5 (25.5)
    only, apparently at -68 mV, and gives every other node 140 nS (#163).
    This finds the value for any node and v0 instead: the gNa2 at which
    coincident_threshold(cell, delay) equals `target` for a models.Two
    with gNa2 set to it, e.g. the 45-compartment model's threshold in the
    same configuration. It does not change any default; pass the result
    as Two(params={"gNa2": ...}) or two_cpt(..., gNa2=).

    The threshold need not fall monotonically as gNa2 grows: at weak
    coupling it can first rise and then fall, so the target may be
    crossed more than once, or crossed twice between two ends on the
    same side of it. Only a falling crossing, where more gNa2 brings the
    threshold down to the target, is g_Na^ref, so the threshold at the
    bracket's low end must be above the target: if it is already at or
    below it, the first crossing would be a rising one (the gNa2 above
    which the pair stops spiking at the target) and this raises instead.
    The bracket is then sampled at `samples` log-spaced points, from the
    low end up, until the threshold falls through the target between two
    neighbouring samples; that crossing is then found by Brent's method
    on log(threshold / target) against log(gNa2), each threshold to
    rel_tol / 100 so that its own tolerance does not move the root. The
    result is the smallest gNa2 at which the sampled threshold falls
    through the target, deterministically; a pair of crossings that both
    fall between two neighbouring samples is not seen. A gNa2 too small
    to spike below `ceiling`, or so large that the cell fires with no
    input, counts as a threshold of twice the ceiling, or of
    target**2 / (2 * ceiling). The threshold at the gNa2 found is run
    again and must be within rel_tol of the target, relative: Brent's
    method converges onto a jump across the target (say from "no spike up
    to the ceiling" to "fires with no input") as onto a root, and a jump
    is not a gNa2 that gives the target. rel_tol is the one tolerance the
    calibration has, and a continuous crossing meets it: Brent's step of
    rel_tol / 2 in log(gNa2) moves log(threshold) by rel_tol / 2 times
    its slope against log(gNa2), well under rel_tol unless that slope is
    steeper than about 2 (the #84 row's misses are 1.6e-5 at most, with
    rel_tol 1e-4). Up to `samples` threshold searches, then
    about 10. UnstableRestWarning is silenced while the
    bracket is searched (its samples can be far from any cell worth
    running) and raised, if it applies, by the last run, at the gNa2
    returned.

    Args:
        cell: The model: a models.Two (TwoCpt.m's axonal Na is the one
            calibrated); its params may not set gNa2.
        target: The threshold to match [nS], > 0.
        delay: The EPSG-pair delay of the threshold [ms] (0: coincident).
        bracket: The (low, high) gNa2 [nS] searched between, 0 < low <
            high.
        rel_tol: The relative tolerance of gNa2.
        ceiling: The largest amplitude each threshold search tries [nS];
            default 4 * target. Only whether the threshold is above or
            below target matters away from the root, so a low ceiling
            saves the slow runs of a cell that barely spikes.
        samples: The number of log-spaced points, the two ends
            included, at which the bracket is sampled for a crossing,
            >= 2.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        The gNa2 found and the threshold there.

    Raises:
        ValueError: If target, rel_tol or ceiling is not > 0 and finite,
            or delay or the bracket is not finite, delay is outside -5 to
            below 15 ms (see coincident_threshold()), ceiling is
            not above target, the bracket is not 0 < low < high, samples
            is not a whole number >= 2 (3.0 and np.int64(3) are whole
            numbers), the cell's params set gNa2, the threshold at the
            bracket's low end is already at or below the target, or the
            threshold does not cross the target between any two
            neighbouring samples, or the threshold at the gNa2 found
            misses the target by more than rel_tol, relative (a jump
            across it, not a root). Each refusal for want of a gNa2 that
            gives the target starts "no gNa2 in".
        TypeError: If cell is not a models.Two.
    """
    if not isinstance(cell, models.Two):
        # a cell of another kind says why, unless it has a gNa2 too
        kind = models._class_kind(cell)
        if kind is None:  # the cell's text is made here only
            raise TypeError(f"calibrated_gna2 needs a Two, got {cell!r}")
        reason = kind.lack(models._GNA2, "calibrated_gna2", cell)
        if reason is not None:
            raise TypeError(reason)
    return _calibrate_gna2(
        target,
        models._enter(
            cell,
            fn="calibrated_gna2",
            run={"max_step": max_step},
            uncalibrated=True,  # its gNa2 is what is searched here (#438)
        ),
        delay=delay,
        bracket=bracket,
        rel_tol=rel_tol,
        ceiling=ceiling,
        samples=samples,
    )


@_keywords.checked
@_names_call
def spike_probability(
    cell: models.Cell,
    delays: Sequence[float] | np.ndarray,
    amp: float,
    *,
    n_trials: int = 200,
    amp_cv: float = 0.03,
    jitter: float = 0.015,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    input_node: int = 1,
    input_node2: int | None = None,
    criterion: Criterion = _common.FACTOR,
    events: synaptic.EventsLike | None = None,
    dt_inh: float | None = None,
    inh: synaptic.Inhibition | None = None,
    inh_jitter: float | None = None,
    max_step: float | None = None,
) -> np.ndarray:
    """Measures spike probability per delay from noisy trials.

    This checks threshold_curve_width's shortcut. Noise per trial: the pair's
    amplitude scaled by N(1, amp_cv), and each EPSG's onset jittered by
    N(0, jitter) ms independently. With input_node2 each EPSG stays at
    its own site: the one at input_node2 comes `delay` after the one at
    input_node, so before it for a negative delay, and also where the
    jitter changes their order (#443). This holds for any two different
    sites. A delay of a narrower type (float32, float16) is read as that
    same number in double precision, so the onset is not rounded in the
    narrow type.

    The first onset is 5 ms before jitter, and the second is 5 ms plus the
    delay. At delay 0 the two coincide before jitter, and jitter can make
    either lead (a delay of -0.0 is 0.0). A pair with a negative delay
    therefore starts earlier in the run than its mirror with a positive
    one. So exchanging the sites and negating the delay need not give the
    same result: with one site too, the thresholds of a Multi() at -0.2
    and +0.2 ms differ by about 0.006 nS (a Two() has the same for both).

    With events, dt_inh or inh the trial is the event source's events at
    that delay (see coincidence_window()) and amplitude, with the same noise:
    every onset moves by N(0, jitter) ms, those of inhibitory events (a
    reversal below 0 mV) by N(0, inh_jitter) instead if that is given.
    An event of 0 nS is no input: it keeps its onset, whatever the jitter,
    and no onset is drawn for it, so the other events' noise is the same
    with and without it (#477; an earlier msoaxon drew one, which moved
    the draws after it). The draw of the trial's amplitude stays, one per
    trial. What counts is the conductance in the trial: it can also be
    exactly 0 because of that amplitude or of a source's own scaling. An
    event of 0 nS is checked like any event, at its own onset: at 20 ms,
    the end of the run, it is always refused, and just before it always
    accepted, where the jitter decided before. All this is for a
    synaptic.Event, and for the two EPSGs of a pair without events. An
    event of a class of your own always draws its onset, as before.
    The delays are signed. An onset before 0 ms that the jitter gives, or a
    source of your own, is moved to 0 ms (see Raises).

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        delays: The delays [ms].
        amp: The mean EPSG-pair amplitude.
        n_trials: Trials per delay.
        amp_cv: Coefficient of variation of the amplitude.
        jitter: Standard deviation of each onset [ms].
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        seed: Seed of the noise generator.
        workers: See _parallel.map_tasks.
        executor: See _parallel.map_tasks.
        input_node: Where the (first) EPSG enters, 1-indexed.
        input_node2: Where the second EPSG enters, 1-indexed, for the
            multi-compartment model; given, the pair is bilateral
            (EPSGbilateral), else both EPSGs enter at input_node.
        criterion: The spike criterion (see coincident_threshold()), resolved
            here once rather than in every worker. A Relative one's spike is
            the pair's at input_node and input_node2 with epsg_tau; with
            dt_inh or inh it is that pair's with the IPSG, and with events
            it follows the source (see Relative), not the trials' jittered
            events.
        events: An event source or tuple (see coincident_threshold()), or None.
            The time the events start matters: a default Multi is still settling
            early in a run, so events before the usual 5 ms can give another
            answer. membrane={"rebalance_rest": True} removes this
            (docs/events.md).
        dt_inh: The IPSG onset relative to the pair's first EPSG [ms]
            (see coincidence_window()).
        inh: The IPSG's settings (see coincidence_window()).
        inh_jitter: The standard deviation of the inhibitory events'
            onsets [ms], with events, dt_inh or inh; None jitters them
            like the others (by `jitter`), 0.0 holds them fixed.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        An array with the fraction of trials that spiked, per delay.

    Raises:
        ValueError: If a delay, amp, amp_cv, jitter or inh_jitter
            is not finite, one of the last three is negative, or
            n_trials is not a whole number >= 1 (checked before any
            run), if a delay of the EPSG pair (no events, dt_inh or inh)
            is outside -5 to below 15 ms (see coincident_threshold()),
            if a delay puts an event of a synaptic.PairSource, or of
            the pair that dt_inh or inh builds, outside the run
            (checked before the jitter), or if input_node
            (other than 1) or input_node2 is given
            with events, which they would not apply to. An onset before
            0 ms is not refused but moved to 0 ms where the jitter put
            it there, and where it comes from a function of your own, a
            class derived from PairSource, a tuple of events or, for
            the IPSG alone, an Inhibition of a class of your own.
    """
    return _probability_trials(
        models._enter(cell, fn="spike_probability", run={"max_step": max_step}),
        delays,
        amp,
        n_trials,
        amp_cv,
        jitter,
        epsg_tau,
        seed,
        workers,
        executor,
        stim=_pair_stim(input_node2, dt_inh, inh),
        input_node=input_node,
        input_node2=input_node2,
        criterion=criterion,
        events=events,
        dt_inh=dt_inh,
        inh=inh,
        inh_jitter=inh_jitter,
    )


@_keywords.checked
@_names_call
def spiking_trials(
    cell: models.Cell,
    event_lists: Sequence[Sequence[synaptic.Event]],
    *,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    criterion: Criterion = _common.FACTOR,
    max_step: float | None = None,
) -> np.ndarray:
    """Runs one trial per event list, in parallel, and says which spiked.

    The events are run as given (I = 1): the caller draws each trial's
    onsets, peaks and compartments (see synaptic.fibre_events and
    bilateral_events). An event of zero conductance changes no trial's
    result: a trial is run without them, unless it has no other event
    (it is then watched for a spike from the first one listed). Scripts
    that call this in parallel need a __main__ guard.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        event_lists: The trials' event tuples. The time the events start
            matters: a default Multi is still settling early in a run, so events
            before the usual 5 ms can give another answer.
            membrane={"rebalance_rest": True} removes this (docs/events.md).
        workers: See _parallel.map_tasks.
        executor: See _parallel.map_tasks.
        criterion: The spike criterion (see coincident_threshold()), resolved
            here once rather than in every worker. A Relative one's spike
            is that of the pair read from all the lists' excitatory
            events together (see Relative): the time constants that
            carry the most peak conductance, at the one or two
            compartments that receive the most. Give the criterion in mV
            (spike_criterion()) where another reference is meant.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        A boolean array, True where the trial spiked.

    Raises:
        ValueError: If an event list is empty or an event is out of
            range (see synaptic.check_events). Each list is checked just
            before it runs (with its group of 16), after
            a Relative criterion's own runs, not all beforehand.
    """
    return _trial_spikes(
        models._enter(cell, fn="spiking_trials", run={"max_step": max_step}),
        event_lists,
        workers,
        executor,
        criterion=criterion,
    )


@_keywords.checked
@_names_call
def bilateral_spike_probability(
    cell: models.Cell,
    delays: Sequence[float] | np.ndarray,
    *,
    n_trials: int = 50,
    repeats: int = 1,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    criterion: Criterion = _common.FACTOR,
    max_step: float | None = None,
    **drive: Any,
) -> np.ndarray:
    """Measures spike probability per delay for two sides of random fibres.

    Each trial draws synaptic.bilateral_events afresh (jittered onsets,
    random release and peaks) with the second side `delay` after the
    first, and runs it. The defaults are the Couchman et al 2010 input:
    4 fibres of 37 nS per side with a Gaussian jitter of standard
    deviation 0.32 ms (an assumption: Myoga et al 2014 jittered their
    events with gamma distributions, 320 us one of their half-widths,
    which is narrower). One seeded generator draws everything, so a seed
    reproduces the result whatever the worker count. A trial in which no fibre
    releases runs without input (#301). A fibre whose peak comes out at 0 nS
    has used its draws, since its peak is one of them; each fibre uses the
    same number whatever its peak, so this moves no other fibre's.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        delays: The delays of the second side [ms], signed.
        n_trials: Trials per delay and repeat.
        repeats: Independent repeats of the whole sweep, each a full set
            of n_trials per delay: the spread over repeats is the
            distribution of a width measured from n_trials trials.
        seed: Seed of the generator.
        workers: See _parallel.map_tasks.
        executor: See _parallel.map_tasks.
        criterion: The spike criterion (see coincident_threshold()). A
            Relative one's spike is that of one EPSG a side with the
            drive's tau, at its nodes (see Relative); fibre_window() and
            itd_tuning() pass theirs here.
        max_step: The solver's largest step [ms]; None: the function's default.
        **drive: Further synaptic.bilateral_events arguments: n, g,
            g_sd, jitter, release_p, nodes, tau, rate, duration. The
            defaults here are n=4, g=37, jitter=0.32.

    Returns:
        An array of spike probabilities, shape (repeats, len(delays)).

    Raises:
        ValueError: If a delay or a drive argument is not finite, or
            n_trials or repeats is not a whole number >= 1 (checked
            before any run; see synaptic.fibre_events).
    """
    resolved = models._enter(
        cell,
        drive,
        fn="bilateral_spike_probability",
        late=("model", "node", "v0", "model_kw"),
        run={"max_step": max_step},
        takes=bilateral_spike_probability,
    )
    try:
        return _bilateral_probability(
            resolved,
            delays,
            n_trials,
            repeats,
            seed,
            workers,
            executor,
            criterion=criterion,
            **drive,
        )
    except TypeError as error:
        _checks.let_handlers_pass()
        better = _drive_refusal(error, "bilateral_spike_probability", drive, ())
        if better is None:
            raise
        raise better from None


@_checks.own
class FibreWindow(NamedTuple):
    """fibre_window's result.

    Attributes:
        probability: The spike probability, 0 to 1, of shape (repeats,
            len(delays)): a row for each repeat.
        summaries: For each repeat, its curve's measure.tuning_summary() as
            a dict: the fields of measure.Tuning, in ms but for the peak,
            nan where that has nan.
    """

    probability: np.ndarray
    summaries: list[dict[str, float]]


@_keywords.checked
@_names_call
def fibre_window(
    cell: models.Cell,
    delays: Sequence[float] | np.ndarray,
    *,
    n_fibres: int = 2,
    jitter: float = 0.32,
    n_trials: int = 50,
    repeats: int = 5,
    seed: int = 0,
    max_step: float | None = None,
    **kw: Any,
) -> FibreWindow:
    """Measures the half-width of the fibre-drive window over repeats.

    The Myoga et al 2014 probability curve, built from random fibres
    (bilateral_spike_probability) instead of a threshold search: each repeat
    gives a spike-probability curve over delay and measure.tuning_summary
    its half-width, so the repeats give the distribution of the width one
    n_trials-trial experiment would report.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        delays: The delays of the second side [ms], signed and increasing.
        n_fibres: Fibres per side, 37 nS each unless g is given. The
            default 2 makes 4 fibres in all, Couchman et al 2010's
            lower bound; 3 per side already fire the cell alone.
        jitter: The standard deviation of each fibre's onset [ms].
        n_trials: Trials per delay and repeat.
        repeats: Independent repeats.
        seed: Seed of the generator.
        max_step: The solver's largest step [ms]; None: the function's default.
        **kw: Further bilateral_spike_probability arguments (g, g_sd,
            workers, executor, criterion, ...).

    Returns:
        (probability, summaries): probability of shape (repeats,
        len(delays)), and measure.tuning_summary of each repeat's curve
        against the delays.

    Raises:
        ValueError: If delays is empty or falls anywhere; see also
            bilateral_spike_probability().
    """
    resolved = models._enter(
        cell,
        kw,
        fn="fibre_window",
        run={"max_step": max_step},
        takes=fibre_window,
        **_PARTS,
    )
    try:
        return FibreWindow(
            *_fibre_window_trials(
                resolved,
                delays,
                n_fibres,
                jitter,
                n_trials,
                repeats,
                seed=seed,
                **kw,
            )
        )
    except TypeError as error:
        _checks.let_handlers_pass()
        better = _drive_refusal(error, "fibre_window", kw, ("n",))
        if better is None:
            raise
        raise better from None


@_checks.own
class ItdTuning(NamedTuple):
    """itd_tuning's result.

    Attributes:
        probability: The spike probability at each ITD, 0 to 1.
        summary: The curve's measure.tuning_summary() as a dict: the fields
            of measure.Tuning, in ms but for the peak, nan where that has
            nan.
    """

    probability: np.ndarray
    summary: dict[str, float]


@_keywords.checked
@_names_call
def itd_tuning(
    cell: models.Cell,
    itds: Sequence[float] | np.ndarray | None = None,
    *,
    n_trials: int = 20,
    n_syn: int = CASAREZ_N,
    release_p: float = CASAREZ_P,
    g: float = CASAREZ_G,
    jitter: float = 0.1,
    seed: int = 0,
    max_step: float | None = None,
    **kw: Any,
) -> ItdTuning:
    """Runs a Casarez-style trial-based ITD sweep.

    Casarez et al 2026: about 125 synapses per side, release probability
    0.45, 400 trials per ITD, ITDs of +-0.5 ms in 10 us steps. The
    defaults are a small version (11 ITDs, 20 trials) so that it runs in
    a minute; pass itds and n_trials for the real one. The sides enter
    nodes[0] and nodes[1] (both the soma by default: a model without
    dendrites has one input site, so the ITD tuning is then coincidence
    alone). Each trial is the second side's synapses `itd` after the
    first's, each synapse jittered, released with probability
    release_p, and peaking at g.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        itds: The ITDs [ms], increasing; -0.5 to 0.5 in 0.1 steps by
            default.
        n_trials: Trials per ITD.
        n_syn: Synapses per side.
        release_p: Release probability of each.
        g: The unitary peak [nS].
        jitter: The standard deviation of each onset [ms].
        seed: Seed of the generator.
        max_step: The solver's largest step [ms]; None: the function's default.
        **kw: Further bilateral_spike_probability arguments (workers,
            executor, criterion, nodes, g_sd, ...).

    Returns:
        (probability, summary): the spike probability at each ITD and
        measure.tuning_summary of the curve (its peak, half-width,
        centre and centroid).

    Raises:
        ValueError: If itds is empty or falls anywhere, or repeats is
            given and is not 1; see also bilateral_spike_probability().
    """
    if kw.get("repeats", 1) != 1:
        raise ValueError(
            f"itd_tuning gives one sweep, not repeats={kw['repeats']!r}: it "
            "would pay for them all and return the first. Use "
            "bilateral_spike_probability for separate repeats"
        )
    resolved = models._enter(
        cell,
        kw,
        fn="itd_tuning",
        run={"max_step": max_step},
        takes=itd_tuning,
        **_PARTS,
    )
    try:
        return ItdTuning(
            *_itd_sweep(
                resolved,
                itds,
                n_trials,
                n_syn,
                release_p,
                g,
                jitter,
                seed=seed,
                **kw,
            )
        )
    except TypeError as error:
        _checks.let_handlers_pass()
        better = _drive_refusal(error, "itd_tuning", kw, ("n",))
        if better is None:
            raise
        raise better from None


@_checks.own
class PrepulseThresholds(NamedTuple):
    """prepulse_coincident_thresholds' result.

    Attributes:
        baseline: The pair's threshold with no pre-pulse [nS]; inf if none
            is found.
        thresholds: The pair's threshold with the pre-pulse at each of
            pre_dts [nS]; inf where none is found. The rise is thresholds -
            baseline.
    """

    baseline: float
    thresholds: np.ndarray


@_keywords.checked
def prepulse_coincident_thresholds(
    cell: models.Cell,
    pre_dts: Sequence[float] = (-1.0, -0.75, -0.5),
    *,
    g_pre: float = 37.0,
    delay: float = 0.0,
    epsg_tau: tuple[float, float] = synaptic.EPSG_TAU,
    rel_tol: float = 1e-4,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    criterion: Criterion = _common.FACTOR,
    max_step: float | None = None,
) -> PrepulseThresholds:
    """Finds the EPSG-pair threshold after a preceding EPSG.

    Franken et al 2015: an EPSP of about 3 mV at 1.00 / 0.75 ms before the
    test raises the single EPSG that fires the cell half the time by 7.2 /
    6.6 nS, because the pre-pulse activates Kv1. This function measures a
    related quantity, not that one: the deterministic threshold of each
    EPSG of a pair. The pre-pulse is one EPSG of peak g_pre
    at each of pre_dts relative to the pair's first EPSG, with the pair's
    kinetics, at the pair's node; the search scales the pair only.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        pre_dts: The pre-pulse onsets relative to the pair [ms]
            (negative: before).
        g_pre: The pre-pulse peak [nS], not negative; the default is one
            Couchman et al 2010 fibre.
        delay: The pair's delay [ms].
        epsg_tau: The EPSGs' (rise, decay) time constants [ms].
        rel_tol: The relative tolerance of each threshold.
        workers: See _parallel.map_tasks.
        executor: See _parallel.map_tasks.
        criterion: The spike criterion (see coincident_threshold()), resolved
            here once rather than in every worker. A Relative one is a
            fraction of the spike under each pre-pulse for its threshold,
            and of the plain pair's for baseline (see Relative): the pre-pulse
            lowers the spike (by 6 to 8% in the 45-compartment model), so
            the rise then compares thresholds at different criteria in mV. Give
            the criterion in mV (spike_criterion()) for one criterion
            throughout.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        (baseline, thresholds): the pair's threshold amplitude with no
        pre-pulse, and with each pre-pulse (so the rise, in nS, is
        thresholds - baseline).

    Raises:
        ValueError: If rel_tol is not > 0 and finite, a pre_dt, g_pre or
            delay is not finite, g_pre is negative, or a pre-pulse is before
            0 ms (checked before any run).
    """
    return PrepulseThresholds(
        *_prepulse_thresholds(
            models._enter(
                cell,
                fn="prepulse_coincident_thresholds",
                run={"max_step": max_step},
            ),
            pre_dts,
            g_pre,
            delay,
            epsg_tau,
            rel_tol,
            workers,
            executor,
            criterion=criterion,
        )
    )


# what each takes through its **: so that it, and batch, can refuse any
# other keyword before a trial runs. The cell's parts, and what the drive
# sets itself, are refused in the function's own words (_drive_refusal).
_ELSEWHERE = ("model", "node", "v0", "model_kw", "n", "delay", "delays", "rng")
for _fn, _sets in (
    (bilateral_spike_probability, ()),
    (fibre_window, ("n",)),
    (itd_tuning, ("n",)),
):
    _keywords.through(_fn, _drive_keywords(_fn, _sets), _ELSEWHERE)

_namespaces.register(__name__)
