"""One entry point for both models, used by the analysis code.

Every function here takes the cell first: a models.Multi or models.Two,
or the models._Resolved that msoaxon's own functions hand on. _run is the
one run they all make (tests and scripts/benchmark_search.py put a
stand-in in its place). What differs between the kinds of cell is asked
of the cell's models._Kind, never of its class (#619).
"""

import contextlib
import contextvars
import dataclasses
import functools
import inspect
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _keywords,
    _namespaces,
    _solve,
    models,
    multi,
    synaptic,
    two,
)


class _Unset:
    """A keyword the call left out: the cell's keywords may give it (_bind)."""

    def __repr__(self) -> str:
        return "<left out>"


_UNSET: Any = _Unset()


def _bind(
    cell: models.AnyCell, fn: str, **named: Any
) -> tuple[models._Resolved, dict[str, Any]]:
    """Binds the cell's keywords to fn's named ones as `fn(..., **kw)` did.

    msoaxon's functions used to pass their model keywords on with
    `fn(..., **model_kw)`, so such a keyword (syn, decide, ...) set fn's
    own argument of that name if the call left it out, and was a
    TypeError if the call gave it too. The cell's keywords keep that
    rule: a name in both is taken out of them (#323).

    Args:
        cell: A models.Multi, models.Two or models._Resolved.
        fn: The function's name, for the error.
        **named: fn's arguments, _UNSET where the call left one out.

    Returns:
        (cell, named): the cell without the keywords taken, and the
        arguments with them, _UNSET still where neither gave one.

    Raises:
        TypeError: If the call and the cell's keywords both give one.
    """
    cell = models._resolve(cell)
    common = cell.kw.keys() & named.keys()
    if not common:
        return cell, named
    kw, named = dict(cell.kw), dict(named)
    for name in named:  # in fn's order, as Python's own error
        if name in common:
            if named[name] is not _UNSET:
                raise TypeError(
                    f"{fn}() got multiple values for argument {name!r}"
                )
            named[name] = kw.pop(name)
    return cell._replace(kw=kw), named


def _or(value: Any, default: Any) -> Any:
    return default if value is _UNSET else value


def _required(value: Any, fn: str) -> Any:
    if value is _UNSET:
        raise TypeError(f"{fn}() missing 1 required keyword argument: 'factor'")
    return value


def _warn_if_proximal_ais(
    kind: models._Kind | None,
    node: int,
    mem: multi.Membrane | None,
    morph: multi.Morphology | None,
) -> None:
    """Warns when the analyses' default site is not the distal AIS.

    The analyses default to node 3, the distal AIS of the 45-compartment chain.
    A hillock moves everything after the soma up by one, so 3 is then the
    proximal AIS, which has a much smaller spike and a higher threshold.
    """
    if kind is None or not kind.bundles or node != 3:
        return
    shape = morph or (mem.morph if mem is not None else None)
    if shape and "hillock" in shape.labels:
        _common.warn_outside(
            "node 3 is the proximal AIS on a morphology with a hillock; the "
            "distal AIS, the analyses' default site, is node 4 there",
            UserWarning,
        )


def warn_again(cell: models.AnyCell, input_node: int) -> None:
    """Issues the warnings of a run whose result comes from a cache (#317).

    A Multi's unstable rest is not among them: its membrane's builder, or
    models._resolve, has warned.
    """
    model, v0, node, model_kw = models._resolve(cell)
    kind = models._named(model)
    _warn_if_proximal_ais(
        kind, node, model_kw.get("mem"), model_kw.get("morph")
    )
    if kind is not None and kind.rest_warning is not None:
        kind.rest_warning(v0, node, input_node, model_kw)


def plain_tol(model: str, model_kw: dict[str, Any]) -> None:
    """Refuses a resolved cell's tol that is no plain number.

    The model's own check of its tol argument, with its message, for a
    result that was found by the cell's keywords and so makes no run:
    a Fraction or a Decimal that equals a float has the float's hash, and
    would find what was kept for a plain cell (#522).

    Raises:
        TypeError: As the model's first run raises it (only_plain).
    """
    if "tol" in model_kw:
        fn: Any = models._by_name(model).run
        _checks.plain_arguments(
            fn.msoaxon_numbers,
            (),
            {"tol": model_kw["tol"]},
        )


# what a run's caller cannot give as a keyword: _run's own arguments, and what
# the cell holds
_NOT_KEYWORDS = (
    "stim",
    "start",
    "stop",
    "amp",
    "node",
    "model_type",
    "t_end",
    "v0",
    "mem",
    "morph",
    "tol",
)


# the names the cell of the run in progress sets, which an error for an
# unknown keyword does not list: they cannot be given again. A variable and
# not an argument of _simulate, which a keyword of the user's would reach.
_held: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "held", default=()
)


def _unknown_keyword(error: TypeError, model: Callable[..., Any]) -> None:
    """Raises error again with the valid keywords, if the model refused one.

    The list leaves out what the cell already sets (_held) and says
    msoaxon.run: the model's own function is not what the caller used.
    """
    better = _keywords.explain(
        error, model, (*_NOT_KEYWORDS, *_held.get()), name="msoaxon.run"
    )
    if better is not None:
        raise better from None


def refuse_handed_on(kw: dict[str, Any]) -> None:
    """Raises for a keyword of model_kw that no run of a search can take.

    Before any run, and with no point to run: amp, which the search sets
    itself, and I, stim_type and mode, which were keywords before
    msoaxon 2.0 and would otherwise pass where nothing runs. Each is
    refused whatever its value, with the text of any keyword a run does
    not take.

    Raises:
        TypeError: Naming the keyword, as msoaxon.run does.
    """
    for name in kw:
        if name in ("I", "stim_type", "amp", "mode"):
            _unknown_keyword(
                TypeError(
                    f"mso_axon() got an unexpected keyword argument {name!r}"
                ),
                multi.mso_axon,
            )


def _simulate(
    model: str,
    stim: str,
    start: float,
    stop: float,
    amp: float,
    node: int,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    model_type: str = "active-full",
    mem: multi.Membrane | None = None,
    morph: multi.Morphology | None = None,
    input_node2: int | None = None,
    input_scaling: str = _common.BY_AREA,
    **kw: Any,
) -> tuple[np.ndarray, np.ndarray] | _solve.Decision:
    """Runs mso_axon (model="multi") or two_cpt (model="two"): _run's body.

    Args:
        model: "multi" or "two".
        stim: The stimulus name (see mso_axon).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        amp: Stimulus amplitude.
        node: The compared compartment, 1-indexed.
        t_end: End of the run [ms].
        v0: Initial (and default leak reversal) potential [mV].
        input_node: Where the stimulus enters, 1-indexed ("Events"
            ignore it).
        syn: Synaptic waveform settings (SynParams), or None.
        model_type: Which channels are active.
        mem: Channel overrides from multi.membrane(); multi only.
        morph: A multi-compartment morphology; multi only.
        input_node2: Second input site for "EPSGbilateral"; multi only.
        input_scaling: "area" or "none" (see mso_axon); multi only.
        **kw: Further model keywords (max_step, stop_on_spike, r1,
            tau_est, ...), passed on unchanged.

    Returns:
        The model's (t, x), or with the private _decide=True in kw its
        _solve.Decision (see mso_axon).

    Raises:
        ValueError: If model is neither "multi" nor "two", or if mem,
            morph, input_node2 or input_scaling="none" is given with
            model="two" (they exist only in the multi-compartment model,
            so they are not silently dropped).
    """
    # the cell's (_run): a Multi or a Two itself was checked when it was
    # made, and one of a class of the caller's is taken as in 1.x
    node = _checks.whole_1x("node", node)
    # a Membrane and a Morphology themselves: read once, checked (#487).
    # What is no membrane is refused by name where a Multi runs; what is
    # no morphology fails below as in 1.x, and in mso_axon by name
    kind = models._named(model)
    if kind is not None and kind.bundles:
        mem = multi._given("mem", mem)
        morph = multi._read_once(morph)
    _warn_if_proximal_ais(kind, node, mem, morph)
    if kind is None:
        raise ValueError(f'model must be "multi" or "two", got {model!r}')
    kind = kind.of(kw)  # a Cell's own kind, for its words
    more = kind.keywords(mem, morph, input_node2, input_scaling)
    if input_node2 is not None:
        # the one place that every second site of the plain pair
        # passes, before the run: after the kind's own words for
        # its keywords, so a Two's stay as they are
        reason = kind.lack(models._SECOND_SITE)
        if reason is not None:
            raise ValueError(reason)
    try:
        return kind.run(
            stim,
            start,
            stop,
            amp,
            node,
            model_type,
            t_end,
            v0,
            input_node,
            syn,
            **more,
            **kw,
        )
    except TypeError as error:
        _checks.let_handlers_pass()
        _unknown_keyword(error, kind.run)
        raise


def _run(
    cell: models.AnyCell,
    stim: str,
    start: float,
    stop: float,
    amp: float,
    t_end: float,
    _seen: dict[int, list[Any]] | None = None,
    /,
    *,
    input_node: Any = _UNSET,
    syn: Any = _UNSET,
    **kw: Any,
) -> tuple[np.ndarray, np.ndarray] | _solve.Decision | _solve.Search:
    """One run of cell, the one every function here makes.

    It takes input_node and syn from the cell's keywords where the call
    leaves them out (_bind), refuses an MSOAXON_MODE other than
    "native" (#321), then runs _simulate with the cell's model, v0, node
    and keywords.

    Args:
        cell: A models.Multi, models.Two or models._Resolved.
        stim: The stimulus name (see mso_axon).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        amp: Stimulus amplitude.
        t_end: End of the run [ms].
        input_node: Where the stimulus enters, 1-indexed; 1 if neither
            the call nor the cell gives it. "Events" ignore it.
        syn: Synaptic waveform settings (SynParams), or None, the same.
        **kw: Further model keywords (max_step, stop_on_spike,
            input_node2, the private _decide, ...); one also in the
            cell's is a TypeError.

    Returns:
        The model's (t, x), or with _decide its _solve.Decision or
        Search (see mso_axon).
    """
    # this run's copies of a Membrane and a Morphology themselves, each
    # read once and checked (#487): its own, handed on as an argument,
    # so that a call from a callback of this run finds none of them
    # (_seen: msoaxon.run's, which captured its cell before its keywords;
    # by position only, so that a keyword _seen of a caller's is the
    # model's to refuse, as any that it does not know)
    seen: dict[int, list[Any]] = {} if _seen is None else _seen
    # everything that the run is given, captured together before any of
    # it is checked or converted: first the cell, a Multi or a Two
    # itself, as the fields that it has now (the copy is what is checked
    # and resolved below); then mem=, morph= and the morphology of that
    # Multi (multi._take). What labels do when they are read, to the
    # cell too, is then not computed with
    kind = models._own_kind(cell)
    taken = kind is not None
    if taken:
        cell = _checks.own_copy(cell)
    kind = kind or models._class_kind(cell)
    if kind is None or kind.bundles:
        # (a Two takes none and says so below, whatever they hold)
        multi._take(kw.get("mem"), seen)
        multi._take(kw.get("morph"), seen)
        if taken:
            multi._take(cell.__dict__.get("morph"), seen)
        # every number of them all, before any labels are read
        multi._examine(seen)
        if "mem" in kw:
            kw["mem"] = multi._read_once(kw["mem"], seen)
    own = (
        kind is not None
        and kind.bundles
        and isinstance(kw.get("mem"), multi.Membrane)
    )
    # (with a membrane of the run's own, it warns for that one)
    cell = models._resolve(cell, kw["mem"] if own else None, seen, taken)
    cell, given = _bind(cell, "_run", input_node=input_node, syn=syn)
    _checks.check_environment()
    model, v0, node, model_kw = cell
    kind = models._named(model)
    if kind is not None and kind.bundles:
        # the cell's own, which _resolve has read if it was asked here,
        # and a morph= of the run's: the copies go on to the model
        model_kw = {
            **model_kw,
            **{
                name: multi._read_once(model_kw[name], seen)
                for name in ("mem", "morph")
                if name in model_kw
            },
        }
        if "morph" in kw:
            kw["morph"] = multi._read_once(kw["morph"], seen)
    input_node, syn = _or(given["input_node"], 1), _or(given["syn"], None)
    token = _held.set(tuple(model_kw))
    try:
        with advising(cell):
            return _simulate(
                model,
                stim,
                start,
                stop,
                amp,
                node,
                t_end,
                v0,
                input_node,
                syn,
                **model_kw,
                **kw,
            )
    finally:
        _held.reset(token)


def _keyword(kw: dict[str, Any], wanted: str) -> Any:
    """Returns the value that kw holds for the keyword `wanted`, or None.

    Without running anything of the caller's: a keyword's name can be of
    a class derived from str, whose == and hash kw.get would call, so
    each name is compared as the text that it is.
    """
    for name, value in kw.items():
        if str.__eq__(name, wanted) is True:
            return value
    return None


_RUN_NAMES = ("start", "stop", "amp", "t_end", "input_node", "input_node2")
# run's numbers; it takes further keywords, which it hands to the model
_RUN_NUMBERS = _checks.Numbers(
    "msoaxon.run",
    _RUN_NAMES,
    frozenset(_RUN_NAMES),
    frozenset(("cell", "stim", "syn", _common.INPUT_SCALING, *_RUN_NAMES)),
    open=True,
    whole=frozenset(("input_node", "input_node2")),
    single=frozenset(_RUN_NAMES),  # each is one number
)


def _cells_own(cell: object, kw: dict[str, Any]) -> tuple[str, ...]:
    """Raises for a keyword of a run that the cell sets itself (#431).

    Python's own refusal named a private function and gave no way out:
    "_simulate() got multiple values for keyword argument 'tol'". tol,
    model_type, v0 and node are always the cell's; a morph, a membrane and
    a Two's params are when the cell has them. v0 and node also for a
    cell of a class derived from Multi or Two, which is not read here:
    for its tol and model_type Python's own refusal stays, after the
    reads, as in 1.x.

    Returns:
        The names of the params that a Two holds: not a call's to give.

    Raises:
        TypeError: Naming the keyword and where the cell sets it.
    """
    kind = models._a_kind(cell)
    if kind is None:
        return ()  # _run says what a cell is
    exact = type(cell) is kind.cls
    if "model_type" in kw and not kind.typed:
        raise TypeError(
            "msoaxon.run() got an unexpected keyword argument 'model_type': "
            f"a {kind.cls.__name__} has no model_type"
        )
    own = {
        name: f"{kind.cls.__name__}({name}={models._code(kw[name])})"
        for name in (("tol", "model_type") if exact else ()) + ("v0", "node")
        if name in kw
    }
    held: tuple[str, ...] = ()
    if exact:
        held, places = kind.owned(cell)
        own.update(places)
    for name in kw:
        if name in own:
            raise TypeError(
                f"msoaxon.run() got multiple values for keyword argument "
                f"{name!r}: {name} belongs to the cell. Set it there, as in "
                f"{own[name]}, and leave it out of the call"
            )
    return held


# what a run can take by keyword, whatever the cell: the keywords of the
# two models and what _simulate gives them. Not a search's own _until
# (Stretch), which comes through response(), nor _simulate's model.
_RUN_TAKES = frozenset(
    name
    for fn in (two.two_cpt, multi.mso_axon, _simulate)
    for name, p in inspect.signature(fn).parameters.items()
    if p.kind is not p.VAR_KEYWORD
) - {"_until", "model"}


@functools.cache
def _takes(fn: Callable[..., Any]) -> frozenset[str]:
    """The names of the arguments of a kind's run, found once.

    Less a search's own _until, as _RUN_TAKES.
    """
    return frozenset(
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.kind is not p.VAR_KEYWORD
    ) - {"_until"}


def _no_run_takes(
    cell: object, kw: dict[str, Any], held: tuple[str, ...]
) -> None:
    """Raises for the first keyword of a run that neither model takes.

    Before the run: the model would refuse it at its own call, after the
    stimulus was made. For a Multi or a Two, or a cell of a class derived
    from one, with the keywords its model takes (_unknown_keyword) less
    those the cell holds (held, from _cells_own); a key that is no plain
    str ends the pass, and is Python's to refuse.

    Raises:
        TypeError: Naming the keyword.
    """
    kind = models._a_kind(cell)
    if kind is None:
        return  # the run says so
    for name in kw:
        if type(name) is not str:
            return
        if name in _RUN_TAKES or name in _takes(kind.run):
            continue
        text = f"() got an unexpected keyword argument {name!r}"
        if name[:1] != "_":
            # as in the run: the list leaves out what the cell sets
            token = _held.set(held)
            try:
                fn = kind.run
                _unknown_keyword(TypeError(f"{fn.__name__}{text}"), fn)
            finally:
                _held.reset(token)
        raise TypeError(f"msoaxon.run{text}")


def run(
    cell: models.Cell,
    stim: str,
    start: float,
    stop: float,
    amp: float,
    t_end: float,
    *,
    input_node: int = 1,
    syn: synaptic.SynParams | None = None,
    input_node2: int | None = None,
    input_scaling: str = _common.BY_AREA,
    **kw: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """One run of cell, with the cell's v0, node and options.

    The new API's msoaxon.run.

    Args:
        cell: The cell: a Multi, a Two or a msoaxon.Cell.
        stim: The stimulus name (see mso_axon).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        amp: Stimulus amplitude: pA for the currents ("step", "ramp",
            "ramp2", "sine"), nS for the EPSGs. A "sine" is half-wave
            rectified in both models: the negative half is zero, so its
            mean is amp/pi.
        t_end: End of the run [ms].
        input_node: Where the stimulus enters, 1-indexed: in a Two, the
            soma for 1 and the axon compartment for any other ("Events"
            ignore it: each has a node of its own). In a Multi
            only the EPSGs enter another compartment as their arguments
            say. A "ramp", "ramp2", "sine", "Synaptic" or "SynapticPair"
            there is that compartment's area over the soma's of what amp
            or syn says (in the default morphology 1/422 at compartment 3
            and 1/4220 at a node of Ranvier), and a "step" enters the soma
            whatever input_node is
            (msoAxon.m's behaviour, kept; such a run issues
            StimulusWarning). input_scaling="none" gives all of it.
        syn: Synaptic waveform settings (SynParams), or None. Give its
            t_end: left out, a synaptic input ends at 20 ms. The time the events
            start matters: a default Multi is still settling early in a run, so
            events before the usual 5 ms can give another answer.
            membrane={"rebalance_rest": True} removes this (docs/events.md).
        input_node2: Second input site for "EPSGbilateral"; Multi only.
            An error with any other stimulus.
        input_scaling: How a Multi takes a current, or a "Synaptic" or
            "SynapticPair" conductance, away from the soma. "area", the
            default, is msoAxon.m's: scaled by that compartment's area
            over the soma's, and a "step" enters the soma (see
            input_node). "none" puts the whole input into compartment
            input_node, a "step" too, and issues no StimulusWarning about
            the site. The two are the same at the soma, and for the EPSGs
            and "Events". "none" is an error with a Two, which does
            not scale its inputs by compartment area.
            For a msoaxon.Cell, an input goes whole into input_node
            unless input_scaling="area" is given, and an "EPSG" is not
            cut off at stop.
        **kw: Further model keywords (max_step, stop_on_spike, ...). The
            cost of a run grows about as t_end / max_step (the solver
            chooses its steps, and a stop on a spike ends it early). A
            max_step that needs more than 10 million steps for t_end is
            a ValueError, raised before the run starts. A Two
            needs a number for max_step; None is a Multi's default.
            stop_on_spike is watched from t = 0, so a cell that fires
            with no input stops before its stimulus (see mso_axon).

    Returns:
        The model's (t, x): times [ms] and the state, compartment
        voltages [mV] in the first columns.

    Raises:
        ValueError: As mso_axon and two_cpt.
        TypeError: For True or False as a number, or a keyword that the
            cell sets itself (tol, model_type, ...).
        RuntimeError: If the solver fails; the message names the stimulus
            and its amplitude.

    Warns:
        msoaxon.ShortInputWarning: If a synaptic input ends early because
            SynParams' t_end was left out.
        msoaxon.StimulusWarning: If the stimulus gives no input or another
            one than its arguments say (see mso_axon), as a current in a
            Multi at an input_node other than 1 does, unless
            input_scaling="none"; or if a "sine" is so fast that it
            forces about a million solver steps or more.
    """
    # the cell, a mem= and a morph= of the run, and the cell's morphology
    # first, as they are now: a keyword's name can be of a class of the
    # caller's, whose == runs in the checks below
    seen: dict[int, list[Any]] = {}
    cell = models._captured(
        cell, seen, _keyword(kw, "mem"), _keyword(kw, "morph")
    )
    if kw:
        _no_run_takes(cell, kw, _cells_own(cell, kw))
    # here, and not only in the model: that calls itself two_cpt
    _checks.plain_arguments(
        _RUN_NUMBERS,
        (start, stop, amp, t_end, input_node, input_node2),
        _checks.NO_KEYWORDS,
    )
    if input_scaling is not _common.BY_AREA:  # only where it is given
        kw[_common.INPUT_SCALING] = input_scaling
    try:
        return _run(
            cell,
            stim,
            start,
            stop,
            amp,
            t_end,
            seen,
            input_node=input_node,
            syn=syn,
            input_node2=input_node2,
            **kw,
        )
    except (TypeError, ValueError) as error:
        _checks.let_handlers_pass()
        # "(max_step of msoaxon.run())", not "of two_cpt()"
        _checks.name_caller(error, _RUN_NUMBERS)
        raise


# True: spikes() stops runs once the input is over and the run has settled (A1
# in the search-speed plan). That heuristic (_solve.settled_event) can stop a
# run milliseconds before the cell fires (#363), so it is off. False means
# running every non-spiking run to t_end
STOP_WHEN_SETTLED = False


def settled_stop() -> bool:
    """Returns STOP_WHEN_SETTLED as this process sees it now.

    For pool workers, which _parallel.process_pool hands the parent's
    value at start (a forkserver worker would otherwise keep the import
    default), and for tests of that hand-over. Only tests call it: a
    worker's own code reads STOP_WHEN_SETTLED itself. It stays because a
    test can only read a worker's value through a function it can send
    there (#439).
    """
    return STOP_WHEN_SETTLED


def axon_column(cell: models.AnyCell) -> int:
    """Returns the state column of the cell's compared compartment.

    Args:
        cell: A models.Multi, models.Two or models._Resolved. Its node
            is the compartment compared with the soma, 1-indexed (the
            two-compartment model has only the soma and one axon
            compartment, so there the node only sets its parameters).

    Returns:
        node - 1 in the multi-compartment model, 1 in the two-compartment
        model.
    """
    column = models._of(cell).column
    return _node(cell) - 1 if column is None else column


def _node(cell: models.AnyCell) -> int:
    """A cell's node as a Python int.

    A Multi itself is checked as it is now. The node of a cell of a class
    of the caller's, and of a _Resolved (which holds what its cell held),
    is taken as in 1.x.
    """
    node = cell.node  # read once
    if models._own_kind(cell) is not None:
        return _checks.whole("node", node)
    return _checks.whole_1x("node", node)


def compared(cell: models.AnyCell, x: np.ndarray) -> tuple[np.ndarray, int]:
    """Returns a cell's trace as the readers of a bare trace take it.

    The one place that reads a finished trace for what a criterion is
    compared with (#621). Every reader of a bare trace subtracts column 0
    from a compartment's column, the papers' rule of axon - soma.

    Args:
        cell: The cell that made the trace.
        x: Its states over time, a run's x.

    Returns:
        (trace, column): trace[:, column] - trace[:, 0] is the rise that
        the cell's criterion is compared with. For a Multi and a Two, x
        itself and the axon's column. For a kind that measures from its
        start (models._Kind.from_start), the read compartment beside its
        own voltage at the start of the run, in the soma's place.
    """
    column = axon_column(cell)
    if not models._of(cell).from_start:
        return x, column
    own = x[:, column]
    return np.column_stack([np.full_like(own, own[0]), own]), 1


def check_spike_site(cell: models.AnyCell) -> None:
    """Raises if the cell's spike test would compare the soma with itself.

    A spike is compartment `node` rising `factor` mV above the soma. In a
    Multi with node=1 that difference is 0 throughout, so no input would
    ever count as a spike and every search would return inf (#446). A
    Two with node=1 is refused by its own checks, and a plain run with
    node=1 is fine: it tests nothing.

    This is the one place that says whether a cell has a spike test;
    axon_column says where it is.

    Raises:
        ValueError: For a 45-compartment cell whose node is 1, and for a
            cell of a kind that has no compartment to compare, with the
            kind's reason.
    """
    kind = models._of(cell)
    reason = kind.lack(models._SPIKE_TEST, cell=cell)
    if reason is not None:
        raise ValueError(reason)
    if kind.column is None and _node(cell) == 1 and not kind.from_start:
        raise ValueError(
            "Multi(node=1) has no spike test: a spike is compartment `node` "
            "rising above the soma by the criterion, and node 1 is the soma "
            "itself, so no input would count as a spike and every threshold "
            "would be inf. Give the cell a node from 2 up (node=3, the "
            "default, is the distal AIS of the default morphology). "
            "msoaxon.run takes a cell with "
            "node=1."
        )


@_checks.own
class Kept(float):  # noqa: SLOT000
    """The protocol's stretch [ms] for a search's probe at zero.

    A float, the end of the stretch (Stretch.until), with what else of
    the protocol the probe's run keeps.

    Attributes:
        inert: The protocol's events, each with a conductance of zero.
    """

    inert: tuple[Any, ...] = ()


class Stretch:
    """The stretch before the input that each probe of one search checks.

    For a search over the amplitude of an event source in Python (#430,
    second and third review of #468). The stretch of a probe is the time
    before its first event with a conductance (synaptic.first_input: an
    event of none is no input, wherever it is listed, and a list with
    none at all leaves the whole run). A probe at an amplitude that is
    not zero has its own: for events at fixed times that is one stretch
    for the whole search, and a source that moves its onsets with the
    amplitude is checked up to each first input it gives (#280).

    The probe at an amplitude of zero is apart. Every search makes
    it, to ask whether the cell fires with nothing (#477); the
    scaled events have no conductance there (or the source leaves them
    out), so what is left of the list, an IPSG of fixed size, say, would
    set a later stretch than the protocol has, and the search would
    refuse a cell by the guess it was given. That probe keeps the
    protocol's stretch: that of the first probe that was not at zero (the
    guess), as a search in Rust does, whose stretch is set from the
    events at amplitude 1.

    It keeps the protocol's grid too (sixth review of #468). A run's
    events shape how it is solved by their onsets, each a breakpoint
    (the first and the last are the run's start and stop), and by their
    decays, the slowest of which sets with the last onset where a run
    may end as settled (_solve.input_end); nothing else of the list does
    (tolerances and the largest step are the call's). A source may leave
    out at zero the events it scales, and its run was then solved on
    other steps than that of the full list. So the probe at zero is run
    with every event of the protocol added at a conductance of zero
    (`inert`, through response()): such an event adds an exact zero to
    the equations, and the list's onsets and decays are those of the
    protocol whether or not the source lists its silent events. A Two's
    run is as its source lists it: with no event at all it is refused.

    Attributes:
        until: The protocol's stretch [ms], once a probe has set it.
        inert: The protocol's events, each with a conductance of zero.
    """

    def __init__(self) -> None:
        self.until: float | None = None
        self.inert: tuple[Any, ...] = ()

    def of(
        self, events: Sequence[Any], amplitude: float, t_end: float
    ) -> bool | float:
        """response()'s check_quiet for a probe with these events."""
        if amplitude == 0:
            if self.until is None:
                return True
            kept = Kept(self.until)
            kept.inert = self.inert
            return kept
        try:  # synaptic.first_input, without the arrays
            # The holder is gone through twice, as in 1.x (below). What
            # one reading gave is never paired with the other: an Event
            # itself is read and checked at each by itself, an event of
            # a class of the caller's is read as in 1.x
            real = [
                float(t)
                for t, g in (
                    self._onset(e, i)
                    if type(e) is synaptic.Event
                    else (e.t, e.g)
                    for i, e in enumerate(events)
                )
                if g != 0
            ]
            own = min(real) if real else float(t_end)
            if self.until is None:  # the first such probe: the protocol
                self.inert = tuple(
                    self._inert(e, i)
                    if type(e) is synaptic.Event
                    else self._inert_1x(e)
                    for i, e in enumerate(events)
                )
                self.until = own
        except (AttributeError, TypeError, ValueError) as error:
            _checks.let_handlers_pass()
            if isinstance(error, _checks.NotPlainError) or _checks.is_bool(
                error
            ):
                # an Event itself with a number that is not plain (any of
                # its five, synaptic._event_read): that
                # is refused, and never taken for an event that the run
                # will refuse
                raise
            return True  # the run refuses such events itself
        return own

    @staticmethod
    def _onset(e: synaptic.Event, i: int) -> tuple[Any, Any]:
        """(t, g) of an Event itself, read once and checked (all five)."""
        read = synaptic._event_read(e, f"events[{i}]", "")
        return read[0], read[2]

    @staticmethod
    def _inert(e: synaptic.Event, i: int) -> synaptic.Event:
        """An Event itself without its conductance, read once and checked."""
        t, node, _, tau, e_rev = synaptic._event_read(e, f"events[{i}]", "")
        return synaptic.Event(t, node, 0.0, tau, e_rev)

    @staticmethod
    def _inert_1x(e: Any) -> synaptic.Event:
        """The same of an event of a class of the caller's, as a plain Event.

        Its class may have a constructor of its own (#476), and its numbers
        may be any that float() takes, as in 1.x.
        """
        rise, decay = e.tau
        tau = float(rise), float(decay)
        return synaptic.Event(float(e.t), int(e.node), 0.0, tau, float(e.e_rev))


def _margin_run(
    cell: models.AnyCell,
    stim: str,
    start: float,
    stop: float,
    I: float,
    t_end: float,
    input_node: int,
    syn: synaptic.SynParams | None,
    factor: float,
    kw: dict[str, Any],
    decide: bool | str = True,
) -> tuple[bool, float]:
    """Runs spikes()'s and response()'s model run and reads it out.

    Returns:
        (spiked, peak): whether the run ended before t_end with
        axon - soma above SPIKE_TEST_FRACTION * factor, and the largest
        axon - soma of the run [mV] (_solve.spike_decision; one
        Rust call, with no trajectory back).

    Raises:
        ValueError: For a Multi with node=1 (check_spike_site).
    """
    check_spike_site(cell)
    out = _run(
        cell,
        stim,
        start,
        stop,
        I,
        t_end,
        input_node=input_node,
        syn=syn,
        stop_on_spike=factor,
        stop_when_settled=STOP_WHEN_SETTLED,
        _decide=decide,
        **kw,
    )
    if not isinstance(out, _solve.Decision):  # a stand-in's (t, x)
        t, x = out
        out = _solve.spike_decision(t, *compared(cell, x), factor, t_end)
    return out.spiked, out.peak


def response(
    cell: models.AnyCell,
    stim: str,
    start: float,
    stop: float,
    I: float,
    t_end: float,
    *,
    input_node: Any = _UNSET,
    syn: Any = _UNSET,
    factor: Any = _UNSET,
    check_quiet: Any = _UNSET,
    **kw: Any,
) -> tuple[bool, float]:
    """Runs one stimulus and reports whether it spiked and how close it came.

    For a run that didn't spike the peak says how close it came, which
    lets a search interpolate towards the threshold instead of halving
    (_bisect.crossing); for one that did, the run stopped at the
    crossing, so the peak is ~factor.

    Args:
        cell: A models.Multi, models.Two or models._Resolved; its node
            is the compartment compared with the soma, 1-indexed.
        stim: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        I: Stimulus amplitude.
        t_end: End of the run [ms].
        input_node: Where the stimulus enters, 1-indexed ("Events"
            ignore it).
        syn: Synaptic waveform settings (SynParams), or None.
        factor: The spike criterion: axon - soma [mV].
        check_quiet: For a search's probe: raise if the cell spikes before
            this run's first onset (#280, _solve.start_up_spike). The run
            has that stretch at hand, so the check costs next to nothing.
            A float (from a Stretch): the end of the stretch to check [ms],
            whatever this run's own events are (an "Events" run; else as
            True). A Kept, for the probe at zero: a Multi's run also has
            the protocol's events, at no conductance (Stretch).
        **kw: Further _run keywords. Those of the arguments above that
            the call leaves out, the cell's keywords may give (_bind).

    Returns:
        (spiked, peak): whether compartment `node` rose `factor` mV
        above the soma before t_end (as in spikes()), and the largest
        axon - soma of the run [mV].

    Raises:
        _bisect.FiresWithoutInputError: With check_quiet, if a
            compartment spikes before the first onset.
    """
    cell, a = _bind(
        cell,
        "response",
        input_node=input_node,
        syn=syn,
        factor=factor,
        check_quiet=check_quiet,
    )
    quiet = _or(a["check_quiet"], False)
    syn = _or(a["syn"], None)
    fixed = type(quiet) is float or type(quiet) is Kept
    # A stretch that is no time of the run (before 0 ms, nan) came from an
    # onset outside it: the run refuses such events itself, by their
    # index. Handed on, mso_axon would refuse the private _until by that
    # name first (#505); so it is not, and the run finds its own stretch
    held = fixed and 0 <= float(quiet) < float("inf")
    if held and stim == "Events":
        kw = {**kw, "_until": float(quiet)}
        inert = getattr(quiet, "inert", ())
        # a Two's list with no event is refused, as in 1.x
        if inert and syn is not None and models._of(cell).silent_events:
            syn = dataclasses.replace(syn, events=(*syn.events, *inert))
    return _margin_run(
        cell,
        stim,
        start,
        stop,
        I,
        t_end,
        _or(a["input_node"], 1),
        syn,
        _required(a["factor"], "response"),
        kw,
        "checked" if fixed or quiet else True,
    )


def search(
    cell: models.AnyCell,
    stim: str,
    start: float,
    stop: float,
    I: float,
    t_end: float,
    *,
    input_node: Any = _UNSET,
    syn: Any = _UNSET,
    factor: Any = _UNSET,
    decide: Any = _UNSET,
    **kw: Any,
) -> _solve.Search | None:
    """response()'s runs as one search over the amplitude, all in Rust.

    Takes response()'s arguments (I is any amplitude: each probe sets its
    own) and returns a _solve.Search, (guess, ceiling, rel_tol) ->
    _bisect.smallest_crossing over response() at `factor`, with no run
    leaving Rust. Under a _run stand-in, returns None: search with
    response() then.

    Every search whose first onset stays put calls this first, because it
    also checks the cell once: in the stretch before the
    input starts, which the probes share and no probe's spike test sees,
    no compartment may spike (#280, #476). Only that stretch is run
    here, and it is cached for the probes. A search whose first onset may
    move asks response() to check each probe instead. `decide` is
    "search", or "pairs" for the Search without the check, for trials.

    Raises:
        _bisect.FiresWithoutInputError: If the cell fires before the
            input starts.
        ValueError: For a Multi with node=1 (check_spike_site).
    """
    cell, a = _bind(
        cell,
        "search",
        input_node=input_node,
        syn=syn,
        factor=factor,
        decide=decide,
    )
    check_spike_site(cell)
    out = _run(
        cell,
        stim,
        start,
        stop,
        I,
        t_end,
        input_node=_or(a["input_node"], 1),
        syn=_or(a["syn"], None),
        stop_on_spike=_required(a["factor"], "search"),
        stop_when_settled=STOP_WHEN_SETTLED,
        _decide=_or(a["decide"], "search"),
        **kw,
    )
    return out if callable(out) else None


def spikes(
    cell: models.AnyCell,
    stim: str,
    start: float,
    stop: float,
    I: float,
    t_end: float,
    *,
    input_node: Any = _UNSET,
    syn: Any = _UNSET,
    factor: Any = _UNSET,
    **kw: Any,
) -> bool:
    """Returns whether the cell's node rises `factor` mV above the soma.

    The run stops at that first spike (stop_on_spike) or, only with
    STOP_WHEN_SETTLED, once the input is over and it has settled. Both
    end before t_end, so the final state tells them apart: a spike stop
    ends with axon - soma at `factor`, a settled stop at or below
    factor / 2 (see _solve.settled_event). The test sits at
    0.75 * factor (_solve.SPIKE_TEST_FRACTION), away from both: the
    settled event can fire exactly as axon - soma falls through
    factor / 2 (_solve.SETTLED_FRACTION), so testing at factor / 2
    itself misread three near-threshold ramp runs as spikes.

    Args:
        cell: A models.Multi, models.Two or models._Resolved; its node
            is the compartment compared with the soma, 1-indexed.
        stim: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        I: Stimulus amplitude.
        t_end: End of the run [ms].
        input_node: Where the stimulus enters, 1-indexed ("Events"
            ignore it).
        syn: Synaptic waveform settings (SynParams), or None.
        factor: The spike criterion: axon - soma [mV].
        **kw: Further _run keywords. Those of the arguments above that
            the call leaves out, the cell's keywords may give (_bind).

    Returns:
        True if the run spiked before t_end.
    """
    cell, a = _bind(
        cell, "spikes", input_node=input_node, syn=syn, factor=factor
    )
    return _margin_run(
        cell,
        stim,
        start,
        stop,
        I,
        t_end,
        _or(a["input_node"], 1),
        _or(a["syn"], None),
        _required(a["factor"], "spikes"),
        kw,
    )[0]


# synaptic.event_arrays' columns in the order of msoaxon_core's Columns
# (rust/src/lib.rs), which takes a table by position: named here, so the
# order of the dictionary does not matter (#439)
_EVENT_COLUMNS = ("t", "k", "g", "rise", "decay", "inv_peak", "e_rev")


def event_trials(
    cell: models.AnyCell,
    first: Sequence[synaptic.Event],
    t_end: float,
    *,
    factor: float,
    place: int | None = None,
    **kw: Any,
) -> Callable[[Sequence[Sequence[synaptic.Event]]], list[tuple]] | None:
    """spikes() of "Events" runs at I = 1, one per event list, in one call.

    f(event_lists): each list's (spiked, t_last) in Rust
    (_fast.Native.event_trials), every list checked first, and then run
    with its events that have a conductance (synaptic._is_input). Under a
    _run stand-in, None. `place`: the first list's place in the caller's
    event_lists, for the name of a bad event; None: "events". (An event of
    `first` itself is refused as one of "events", by the run made of it.)
    """
    cell, _ = _bind(
        cell, "event_trials", first=first, t_end=t_end, factor=factor
    )
    check_spike_site(cell)
    syn = synaptic.SynParams(t_end=t_end, events=tuple(first))
    run = _run(
        *(cell, "Events", 0.0, 0.0, 1.0, t_end),
        input_node=1,
        syn=syn,
        stop_on_spike=factor,
        stop_when_settled=STOP_WHEN_SETTLED,
        _decide="trials",
        **kw,
    )
    if not callable(run):
        return None
    # as each checks
    n_max = models._by_name(cell.model).event_nodes(lambda: {**cell.kw, **kw})

    def trials(event_lists: Sequence[Sequence[synaptic.Event]]) -> list[tuple]:
        for i, ev in enumerate(event_lists):
            name = "events" if place is None else f"event_lists[{place + i}]"
            synaptic.check_events(tuple(ev), n_max, t_end, name=name)
        # each trial without its events of zero conductance (#649)
        arrays = [
            synaptic._input_alone(synaptic.event_arrays(tuple(ev)))
            for ev in event_lists
        ]
        return run(
            STOP_WHEN_SETTLED,
            [tuple(a[name] for name in _EVENT_COLUMNS) for a in arrays],
        )

    return trials


def describe(
    cell: models.AnyCell,
    *,
    given: models.AnyCell | None = None,
    **settings: object,
) -> str:
    """Names a model configuration, for error messages, as the user wrote it.

    Args:
        cell: A models.Multi, models.Two or models._Resolved.
        given: The cell the user gave, where cell is the resolved one: its
            own fields are shown.
        **settings: Further settings to name, in order.

    Returns:
        The cell as code to paste: "Multi(v0=-68.0, node=3,
        membrane={'soma_klt_scale': 0.5})", with what the cell was given
        (for a Multi or Two, read from its own fields, so a setting at its
        default and an empty mapping stay) and v0 and node, then the
        settings. A value with no short form, a
        morphology that with_axon() built, is "<your morphology>": not
        code, which named() says. Run keywords that a cell cannot hold
        (max_step, ...) come with the settings: a Two's too, whose other
        keywords are its params, which do not take them (#460).
    """
    model, v0, node, kw = models._resolve(cell)
    kind = models._by_name(model)
    if given is not None:
        cell = given
    parts = [f"v0={models._code(v0)}", f"node={models._code(node)}"]
    more, own = kind.described(cell, dict(kw))
    text = f"{kind.cls.__name__}({', '.join(parts + more)})"
    return ", ".join(
        [
            text,
            *(f"{k}={models._code(v)}" for k, v in {**own, **settings}.items()),
        ]
    )


def unbounded(
    find: Callable[..., float],
    probes: _bisect.Probes,
    guess: float,
    ceiling: float,
    level: float,
    unit: str,
    width: float | None = None,
    nothing: Callable[[], None] | None = None,
    argument: str | None = "ceiling",
) -> float:
    """A threshold search that ends where the solver fails, if ceiling=inf.

    find(ceiling) is the search. With a finite ceiling, a failure of the
    solver on one of its runs is an error that names the amplitude
    (untested): it is never inf, which would be of a range that was not
    tested (#477). With an infinite ceiling, on a cell that cannot fire,
    it steps up until the solver fails, at about 1e15 nS for an
    EPSG pair (1e12 on some platforms: where the solver fails is their
    arithmetic's; #429). If no run failed, the way up would end at
    _bisect.MOST and the search return inf with no warning. What follows a
    failure, in this order:

    1. The way up is gone over again, amplitude by amplitude, to learn
       the last one that ran and the one that failed (_bisect.last_run).
       If a run spiked there, or the run at the guess is the one that
       failed, the solver's error is raised as before: a cell that fires
       has a threshold that the search could not reach, and with no run
       at all there is nothing to report.
    2. find(guess, run) makes the search's other runs in Python, as a
       search with the guess for its ceiling does: those below the guess
       and, for some, a further start above it. The solver does not fail
       from one amplitude up only, so a run that fails there counts as
       silent and is kept for the warning (_bisect.skipping). What the
       search returns is returned, but a threshold found with failed runs
       about raises the solver's error: none is returned that the search
       could not close in on.

    No run in Python is made twice (_bisect.Probes). Where the search
    itself ran in Python, as every search over a source of the caller's
    does, each of its runs was kept, and both steps take an amplitude it
    tried from there: the source, which need not give the same events
    twice, is called only for an amplitude that is new. Where the search
    ran in Rust (the pair, a PairSource, a train, a sine), its runs do not
    come back to Python, and none of them ran any code of a caller's:
    step 1 makes its way up once more, in Python, and from then on those
    runs are kept too. Both steps then compute with the tolerance and the
    criterion as the doubles Rust was given (_bisect.Held), so they try
    the amplitudes Rust tried, and the caller keeps for these runs the
    inputs that built the search, not the objects they were read from
    (coincidence._threshold).

    Where the result is inf, SearchLimitWarning gives the amplitudes, each
    as the float it is. A search that finds a spike on its way up never
    comes here, and is the one run of find: its value does not change.

    Only the solver's failure on a run of this search is handled: one
    claimed for it where the solver is called (_fast._solver), after every
    input is made, converted and checked (_bisect.Own). Any other
    error is raised as it is: an event source's, also where that source,
    or anything else read to make a run, ran a model or a search of its
    own whose solver failed, and one of a search that find makes besides.

    Args:
        find: (ceiling) -> the threshold, or inf; (ceiling, run) is the
            same search in Python over `run` in place of its own runs.
        probes: One run of the search, amplitude -> (spiked, peak), as
            the _bisect.Probes that find's own runs in Python go through
            too; its `own` is the search's.
        guess: The first amplitude tried.
        ceiling: The call's.
        level: The spike criterion [mV].
        unit: What the amplitudes are, for the warning: a unit, or words
            in brackets where they have none.
        width: For a search that returns the lowest firing range of at
            least this relative width (_bisect.lowest_crossing), the
            width, which the warning then names; None for the others.
        nothing: Called with no argument before inf is returned, and
            before the warning of it, so that it may raise in their
            place (coincidence.coincident_threshold's check, #506).
        argument: What the caller's function calls its ceiling, for
            untested(); None: it takes none.

    Raises:
        RuntimeError: The solver's failure, if the run at the guess
            fails or something spikes: see above. With a finite ceiling,
            untested()'s error for any failure.
    """
    try:
        found = find(ceiling)
    except RuntimeError as e:
        _checks.let_handlers_pass()
        if not probes.own.failed(e):
            raise
        if ceiling != np.inf:
            raise untested(e, ceiling, unit, argument) from e
        error = e
    else:
        if found == np.inf and nothing is not None:
            nothing()
        return found
    own = probes.own
    probes.reuse = True  # from here on, no amplitude is run a second time
    level = own.level(level)  # a search in Rust had it as a double
    ends = _bisect.last_run(probes, guess, level, own)
    if ends is None:
        raise error
    first, last, failed = ends
    skipped: list[float] = []
    ran: list[float] = []
    found = find(first, _bisect.skipping(probes, level, skipped, own, ran))
    if found != np.inf and skipped:
        raise error
    if found == np.inf:
        if nothing is not None:
            nothing()
        # each amplitude once, in the order met, and not the way up's own
        others = [x for x in dict.fromkeys(skipped) if x != failed]
        _common.warn_deferred(
            _common.search_limit(
                last,
                failed,
                unit,
                guess=first,
                skipped=others,
                largest=max([last, *ran]),
                width=width,
            ),
            _common.SearchLimitWarning,
        )
    return found


def untested(
    error: RuntimeError,
    ceiling: float,
    unit: str,
    argument: str | None = "ceiling",
) -> RuntimeError:
    """The error of a search whose solver failed inside its range (#477).

    Args:
        error: The solver's failure on a run of the search, with the
            run's amplitude on it (_bisect.Own.failed_at, lib.rs). One
            with none, of the stretch before the input, comes back as it
            is: no amplitude failed.
        ceiling: The search's finite ceiling.
        unit: What the amplitudes are (unbounded).
        argument: What the caller's function calls its ceiling; None: it
            takes none, and none is advised.

    Returns:
        The error to raise from `error`: its text, then what it means for
        the search. The amplitude is the float that failed (repr), as in
        search_limit's text. It keeps the solver's mark.
    """
    amp = getattr(error, "amplitude", None)
    if amp is None:
        return error
    if amp == 0:
        more = "The solver failed on the run with no input"
    else:
        advice = "The range of this function is fixed"
        if argument is not None:
            advice = f"Give a {argument} below {amp!r}"
        more = (
            f"The solver failed at an amplitude of {amp!r} {unit}, inside the "
            f"range of the search (up to {float(ceiling)!r}), so not all of "
            f"that range could be tested and there is no answer for it. "
            f"{advice}"
        )
    raised = RuntimeError(f"{error}. {more}")
    raised.from_solver = True  # type: ignore[attr-defined]
    return raised


def _advised(cell: models.AnyCell, text: str) -> str:
    """The text of an error, with this cell's advice in place of a Multi's."""
    if _bisect.REST_HINT not in text:
        return text
    advice = models._of(cell).rest_advice(cell)
    if advice is None:
        return text
    return text.replace(
        _bisect.REST_HINT, f"To start it at rest, give {advice}."
    )


@contextlib.contextmanager
def advising(cell: models.AnyCell) -> Iterator[None]:
    """Gives the error of a cell that fires alone the cell's own advice.

    Around every run (_run), and around a search whose error does not
    name its call: one that fires at 0 is refused by the search, not by a
    run. named() does the same for the others. The error of a Multi goes
    on as it is.
    """
    try:
        yield
    except _bisect.FiresWithoutInputError as e:
        _checks.let_handlers_pass()
        text = _advised(cell, str(e))
        if text == str(e):
            raise
        raise _bisect.FiresWithoutInputError(text) from e


def named(
    function: str,
    cell: models.AnyCell,
    error: object,
    *,
    given: models.AnyCell | None = None,
    more: str = "",
    **settings: object,
) -> str:
    """Returns "function(cell, ...): error", saying where the cell is not code.

    Args:
        function: The public function's name, as the user calls it.
        cell: The cell it was called with.
        error: The error's text.
        given: The cell as the user gave it, as describe() takes it.
        more: Code to end the call with, after the settings (", name=...").
        **settings: Further settings of the call, as describe() takes them.
    """
    config = describe(cell, given=given, **settings) + more
    note = ""
    if models.PLACEHOLDER.search(config):
        note = (
            " (the cell is shown as code to paste, except for the parts in "
            "<angle brackets>: a value with no short form, to be replaced by "
            "your own)"
        )
    return f"{function}({config}){note}: {_advised(cell, str(error))}"


# for batch: a keyword that no run takes is refused before the first row.
# One that only the other model takes is the row's error: the cell decides.
_keywords.through(
    run,
    list(
        dict.fromkeys(
            name
            for fn, skip in (
                (run, ()),
                (two.two_cpt, _NOT_KEYWORDS),
                (multi.mso_axon, _NOT_KEYWORDS),
            )
            for name in _keywords.keywords(fn, skip)
        )
    ),
    _RUN_TAKES,
    "msoaxon.run",
)

_namespaces.register(__name__)
