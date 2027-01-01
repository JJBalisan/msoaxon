"""Stimulus and argument handling shared by both models (from TwoCpt.m).

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import contextlib
import dataclasses
import decimal
import math
import sys
import threading
import types
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from msoaxon import _bisect, _checks, _solve, constants as C, synaptic


class UnstableRestWarning(UserWarning):
    """A resting state is unstable, so the cell doesn't stay at it.

    The leading eigenvalue of the right-hand side at rest has a positive
    real part, so a small disturbance can grow. multi.membrane(
    rebalance_rest=True) issues this for the rest it builds, every channel
    active (#128), every function that takes a models.Multi once a call for
    the channels of its model_type (#317), and two.two_cpt for its starting
    state, on each run.

    A msoaxon.Cell with hold="offset" gets it for the rest that the
    offset makes at its v0, once in every call that runs the cell.
    """


class NotAtRestWarning(UserWarning):
    """A cell starts away from its rest, so it drifts first.

    A 45-compartment cell (a Multi) and a msoaxon.Cell get it. A Multi:
    Without rebalance_rest, multi.membrane(v0) makes only the leak reversal
    v0, and the leak is too small to hold the cell there: started at a v0
    other than -68 mV, it goes back to about -68 mV within a few ms, and
    with the default channels from a v0 of about -62 mV up that start fires
    a spike in the far axon.
    With klt_to_leak the leak reversal is another one and the cell goes
    elsewhere; the text then names no voltage.
    The results are those of that start, as in msoAxon.m; a search refuses
    a cell whose start fires, in any compartment
    (_bisect.FiresWithoutInputError, #430). Every function
    that takes a models.Multi issues this once a call (batch once a cell;
    with worker processes, once for equal cells), and multi.mso_axon, called
    directly, once a run.

    A msoaxon.Cell gets it when, with no input, a compartment moves more
    than 0.1 mV from its start within 50 ms: its v0 is then no rest of
    its channels. It is warned once in every call that runs the cell. Give
    the cell hold="offset", or the v0 that it settles at.
    """


class StimulusWarning(UserWarning):
    """A stimulus gives no input, or another input than its arguments say.

    MATLAB's quirks, kept for the published results (docs/validation.md,
    "Quirks kept on purpose"): the 45-compartment model cuts an EPSG off at
    stop and applies a ramp only after 5 ms, two_cpt's ramp2 rises from
    5 ms whatever start is, and a sine of f = 0 is 0 throughout. A sine so
    fast that it forces about MANY_STEPS steps issues it too (#449). Each run
    that meets one issues this, its text fixed by the arguments (not the
    amplitude), so a search or sweep shows it once.
    """


class SearchLimitWarning(UserWarning):
    """A search with ceiling=inf ended where the solver failed (#429).

    A threshold search with no ceiling steps its amplitude up until
    something spikes. On a cell that cannot fire nothing does, and far
    outside any physiological input (for an EPSG pair at about 1e15 nS on
    Windows and Linux, about 1e12 nS on a Mac with an Intel processor:
    where is the platform's arithmetic, and so are the amplitudes in the
    text) the solver fails. The search then looks below its guess, as one with a
    finite ceiling does, and where that finds nothing either it returns inf
    and issues this. The text gives the amplitudes as the floats they are:
    the largest that ran and the next, where the solver failed. inf then
    means "no spike at the amplitudes that ran", not "none at any
    amplitude"; for a train's threshold, which is the lowest firing range
    at least 0.1% wide, it means that no such range was found.

    The solver does not fail from one amplitude up only: out there a run
    can fail between two that run. Where it fails at other amplitudes the
    search tries, those count as not run: they are the amplitudes below
    the guess and, for a Relative criterion, those of a further start
    above it (the reference's amplitude and the ones below that). The
    text gives the first three of them, in the order the search met
    them, and the number of the rest ("and 2 more"); where one above the
    way up's last amplitude ran, it also gives the largest that ran at
    all. No run in Python is made twice to learn all this: where the
    search ran in Python, as over a source of the caller's, what it found
    for an amplitude is what the text reports, also for a source that
    would give other events a second time. A search that ran in Rust (an
    EPSG pair, a synaptic.PairSource, a train, a sine) has its way up run
    once more in Python, from the inputs it was built from. Three cases
    still raise the solver's RuntimeError, as every search did before: the
    run at the guess itself fails (no amplitude ran, so there is nothing to
    report: give a smaller guess), something spikes but a failed run keeps
    the search from its threshold, or the ceiling is finite. A finite
    ceiling within the range that ran ends the search without this
    warning, unless the solver fails at an amplitude that search tries
    inside the range: then it raises. Only the solver's failure on a run of
    the search itself ends it this way; an error from an event source of
    the caller's, whatever it is, is raised.
    """


class ShortInputWarning(UserWarning):
    """A synaptic input ends early because SynParams' t_end was left out.

    The conductance table of "Synaptic" and "SynapticPair" is then 20 ms
    long, whatever the run's length, and there is no input after it.
    Giving t_end silences this, also when it is the same 20 ms.
    """


STIM_TYPES = (
    "step",
    "ramp",
    "ramp2",
    "sine",
    "Synaptic",
    "SynapticPair",
    "EPSG",
    "EPSGpair",
    "Events",
)
MODEL_TYPES = (
    "passive",
    "active-KLT",
    "active-H",
    "active-KLT+H",
    "active-sodium",
    "Active-sodium",
    "active-KHT",
    "active-full",
)
# those that a Multi takes (multi.ACTIVE_GATES has their gates): not
# TwoCpt.m's own spelling of 'active-sodium'
MULTI_MODEL_TYPES = tuple(
    name for name in MODEL_TYPES if name != "Active-sodium"
)
# those in which a Two has axonal Na: not 'active-sodium', as TwoCpt.m spells
# its own 'Active-sodium' (docs/validation.md, "Quirks kept on purpose")
TWO_NA_MODEL_TYPES = ("Active-sodium", "active-full")

# The analysis defaults (coincidence, threshold and somatic import them under
# the same names): the stimulus onset and run length [ms] of the EPSG sweeps,
# and the spike criterion, a compartment's rise above the soma [mV] (somatic
# keeps its own longer run). The rise is node minus soma at the same instant,
# so at a rebalanced rest other than -68 mV it includes the compartments'
# resting offset (docs/spike-criterion.md, "Spike criterion"; #135).
START = 5.0
T_END = 20.0


@_checks.own
class _PapersHeight(float):
    """FACTOR: 10.0 as the default of a criterion, and known as that.

    It is the number 10.0 in every use. A protocol tells by `is FACTOR`
    that its caller gave no criterion, and then asks the cell's kind for
    its own (models._height): a Multi and a Two have this one. A copy
    and a pickle of it are FACTOR itself, so a pool worker knows it too.
    """

    __slots__ = ()

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        """FACTOR of the process that reads the pickle."""
        return _papers_height, ()

    def __copy__(self) -> "_PapersHeight":
        """Itself."""
        return self

    def __deepcopy__(self, memo: Any) -> "_PapersHeight":
        """Itself."""
        return self


def _papers_height() -> float:
    return FACTOR


FACTOR = _PapersHeight(10.0)

# The v0 a cell or a run takes [mV], both ends included (#431). Far outside
# it no channel here was measured: a Multi ran from 60 mV or from -1e6 mV,
# and a Two failed there with a message about one gate.
V0_RANGE = (-150.0, 50.0)


def check_v0(v0: float, where: str = "") -> None:
    """Raises ValueError unless v0 is finite and within V0_RANGE.

    The range is of what is taken, not of what runs: a Two at -150 mV
    still fails get_params' check of its KHT gate.

    Args:
        v0: The potential [mV].
        where: The function or cell it is an argument of, for the message.

    Raises:
        ValueError: If v0 is None, not finite or outside the range.
        TypeError: If it is no plain number (_checks.only_plain).
    """
    low, high = V0_RANGE
    if type(v0) is float and low <= v0 <= high:  # nearly every call
        return
    try:
        _checks.check_number(v0=v0)
        _checks.check_finite(v0=v0)
    except (ValueError, TypeError) as error:
        _checks.let_handlers_pass()
        text = getattr(error, "msoaxon_fault", (str(error),))[0]
        kind = "bool" if _checks.is_bool(error) else type(error)
        raise _checks.fault(kind, text, "v0", where) from None
    try:
        number = float(v0)
    except OverflowError:  # an int past any float
        _checks.let_handlers_pass()
        number = math.inf if v0 > 0 else -math.inf
    if not low <= number <= high:
        raise _checks.fault(
            ValueError,
            f"v0 must be from {low:g} to {high:g} mV, got {v0!r}",
            "v0",
            where,
        )


def check_args(
    stim_type: str,
    model_type: str,
    node: int,
    input_node: int,
    min_node: int,
    start: float,
    stop: float,
    stim_types: tuple[str, ...] = STIM_TYPES,
    n_max: int = C.N_CPT,
    node_max: int = C.N_CPT,
    listed: tuple[str, ...] = MODEL_TYPES,
) -> tuple[int, int]:
    """Rejects inputs that numpy's negative indexing would accept silently.

    Args:
        stim_type: The stimulus name; must be one of `stim_types`.
        model_type: The channel set; must be one of MODEL_TYPES.
        node: The compared compartment, 1-indexed, min_node..node_max.
        input_node: Where the stimulus enters, 1-indexed, 1..n_max
            ("Events" ignore it).
        min_node: The smallest allowed `node` (2 in two_cpt, where node
            1 would be the soma itself).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms]; a ramp rises from start to stop, so
            "ramp" and "ramp2" need stop > start.
        stim_types: The stimulus names the calling model accepts.
        n_max: The number of compartments an input may enter.
        node_max: The last compartment `node` may name.
        listed: The model types that the calling model takes, for the
            error's text only.

    Returns:
        (node, input_node) as Python ints, whatever type they came in.

    Raises:
        ValueError: If any argument is out of range or unknown, a
            compartment is not a whole number, or a ramp doesn't end
            after it starts.
    """
    if stim_type not in stim_types:
        raise ValueError(f"unknown stim {stim_type!r}")
    node, input_node = check_cell(
        model_type, node, input_node, min_node, n_max, node_max, listed
    )
    if stim_type in ("ramp", "ramp2") and not stop > start:
        raise ValueError(
            f"ramp needs stop > start, got start={start}, stop={stop}"
        )
    return node, input_node


def check_cell(
    model_type: str,
    node: int,
    input_node: int,
    min_node: int,
    n_max: int = C.N_CPT,
    node_max: int = C.N_CPT,
    listed: tuple[str, ...] = MODEL_TYPES,
) -> tuple[int, int]:
    """check_args' checks of the cell: the model type and the compartments.

    two.get_params makes them too (deep review A4): numpy's negative
    indexing gave node 1 node 45's coupling, and an unknown model type
    switched every channel off.

    Returns:
        (node, input_node) as Python ints, whatever type they came in.

    Raises:
        ValueError: For an unknown model type, a compartment that is not
            a whole number, or one out of range (see check_args).
    """
    if model_type not in MODEL_TYPES:
        raise ValueError(
            f"unknown model type {model_type!r}; expected one of {listed}"
        )
    node = _checks.whole("node", node)
    input_node = _checks.whole("input_node", input_node)
    if not min_node <= node <= node_max:
        raise ValueError(
            f"node must be {min_node}..{node_max} (1-indexed), got {node}"
        )
    if not 1 <= input_node <= n_max:
        raise ValueError(
            f"input_node must be 1..{n_max} (1-indexed), got {input_node}"
        )
    return node, input_node


def own_syn(syn: Any, stim_type: str, t_end: float) -> synaptic.SynParams:
    """Returns the syn that a run reads.

    None is the default. A SynParams of the class itself is read once,
    into msoaxon's own copy (synaptic._own_copy), with its events in a
    tuple: the run checks the copy and computes with the copy. An object
    of a class of the caller's (derived from SynParams, or with fields of
    one) is used as in 1.x: `syn or SynParams(t_end=t_end)`, and the run
    then reads its fields where 1.x read them. What is no object with
    fields (text, a dict, a number) is no syn. A generator is refused by
    name. Other iterators follow 1.x's behaviour.

    Raises:
        TypeError: For what is no syn at all.
    """
    if syn is None:  # None alone: "", {}, 0 and False are no syn
        return synaptic.SynParams(t_end=t_end)
    if type(syn) is not synaptic.SynParams:
        if _checks.callers_own(syn):
            return syn or synaptic.SynParams(t_end=t_end)
        raise _checks.fault(
            TypeError,
            f"syn must be a SynParams, got {_checks.shown(syn)}. Pass "
            "synaptic.SynParams(...)",
            "syn",
            "",
        )
    # msoaxon's own copy, read once: the run checks the copy and
    # computes with the copy (the events in it are the caller's objects)
    syn = synaptic._own_copy(syn)
    if stim_type == "Events" and type(syn.events) is not tuple:
        syn.events = tuple(syn.events)  # a list, an iterator: read once
    return syn


def check_stimulus(
    stim_type: str,
    start: float,
    stop: float,
    I: float,
    v0: float,
    stop_on_spike: float | None,
    syn: synaptic.SynParams,
    where: str = "",
) -> None:
    """Rejects values no run could use, if the stimulus uses them.

    `where` is the model's function, for the message about v0.

    A nan time dropped the stimulus and returned a resting run; the
    others failed in the solver, with a different error in each mode
    (#281). "Events" ignores start and stop (check_events has its
    onsets), the synaptic inputs ignore I, and only they, "sine" and the
    EPSGs (epsg_tau) read syn's fields. stop may be inf, an input that
    stays on, except for the ramps, whose slope it sets. A stop before
    start gave a resting run too; for the pairs these are the two onsets,
    in either order. stop_on_spike must be above 0: at 0 a Two, whose
    compartments start equal, stopped at 0 ms and a Multi at 5.16 ms, and
    below 0 the two models stopped on different things (#431).

    Raises:
        ValueError: If a value the run uses is nan or infinite, but for
            +inf in stop and stop_on_spike, if v0 is outside V0_RANGE, if
            stop_on_spike is not above 0, if stop is before start, or see
            synaptic.check_epsg_tau.
        TypeError: For one of these numbers that is not plain.
    """
    check_v0(v0, where)
    if stop_on_spike is not None:
        _checks.check_number(stop_on_spike=stop_on_spike)
        if stop_on_spike <= 0:  # -inf too
            raise _checks.fault(
                ValueError,
                f"stop_on_spike must be > 0, got {stop_on_spike!r}: it is "
                "how far the compared compartment must rise above the soma "
                "[mV] to end the run. Give a positive criterion, such as 10",
                "stop_on_spike",
                where,
            )
        if not stop_on_spike > -math.inf:  # nan
            raise ValueError(
                f"stop_on_spike must be finite or inf, got {stop_on_spike!r}"
            )
    if stim_type != "Events":
        _checks.check_finite(start=start)
        _checks.check_finite_or_inf(stop=stop)
    if stim_type in ("ramp", "ramp2"):
        _checks.check_finite(stop=stop)
    if stim_type in ("step", "sine", "Synaptic", "SynapticPair"):
        check_span(start, stop)
    own = type(syn) is synaptic.SynParams
    if own:
        syn.only_plain(stim_type)  # a field may have been set since
    if stim_type.startswith("EPSG"):
        # it may have been set since (of a class of the caller's: as in 1.x)
        check = synaptic.check_epsg_tau if own else synaptic._epsg_tau_1x
        check(syn.epsg_tau, *(("SynParams",) if own else ()))
    fields: tuple[str, ...] = ("sine_freq",) if stim_type == "sine" else ()
    if stim_type in ("Synaptic", "SynapticPair"):
        fields = ("t_end", "syn_freq", "gE", "VsynE")
        if stim_type == "SynapticPair":
            fields += ("diff",)
    elif not (type(I) is float and math.isfinite(I)):
        try:
            _checks.check_finite(amp=I)
        except ValueError as error:
            _checks.let_handlers_pass()
            raise _checks.fault(ValueError, str(error), "amp", where) from None
    read = getattr if own else synaptic._field
    (_checks.check_finite if own else _checks.finite_1x)(
        **{f"syn.{name}": read(syn, name) for name in fields}
    )


def check_span(start: float, stop: float) -> None:
    """Raises ValueError for a stimulus that stops before it starts."""
    if stop < start:
        raise ValueError(
            f"stop must be >= start, got start={start}, stop={stop}"
        )


def _one_number(**value: Any) -> None:
    """Raises ValueError unless the one value given is a single number."""
    ((name, held),) = value.items()
    if np.ndim(held) != 0:  # an empty array has no truth value
        raise ValueError(f"{name} must be one number, got {held!r}")
    _checks.check_number(**value)


def check_times(
    t_end: float, max_step: float | None, tol: float | None
) -> None:
    """Rejects a run length, solver step or tolerance no run could have.

    Without it t_end <= 0 fails deep inside the solver or returns a
    two-point trace, and mso_axon's max_step=0 silently became its
    default. An infinite t_end allocated until memory ran out (native)
    or never returned (exact), and a negative tol gave wrong numbers in
    native mode (#278).

    Args:
        t_end: End time [ms].
        max_step: Largest solver step [ms], or None for the model's
            default; inf for no limit.
        tol: The solver's rtol = atol, or None for the model's default.

    Raises:
        ValueError: If t_end, or max_step or tol when given, is not > 0
            (nan included) or not one number, or if t_end or tol is
            infinite. None is a value only for max_step and tol.
        TypeError: For True or False as one of them.
    """
    if (
        type(t_end) is not float
        or (max_step is not None and type(max_step) is not float)
        or (tol is not None and type(tol) is not float)
    ):  # floats, as in nearly every call, are numbers
        _one_number(t_end=t_end)
        if max_step is not None:
            _one_number(max_step=max_step)
        if tol is not None:
            _one_number(tol=tol)
    if not t_end > 0:
        raise ValueError(f"t_end must be > 0, got {t_end!r}")
    if not math.isfinite(t_end):
        raise ValueError(f"t_end must be finite, got {t_end!r}")
    if max_step is not None and not max_step > 0:
        raise ValueError(f"max_step must be > 0, got {max_step!r}")
    if tol is not None:
        if not tol > 0:
            raise ValueError(f"tol must be > 0, got {tol!r}")
        if not math.isfinite(tol):
            raise ValueError(f"tol must be finite, got {tol!r}")


# The most solver steps a run may need: its t_end / max_step (#664). A run
# keeps every step, so a max_step of 1e-9 ms filled the memory. The default
# runs take some hundred to some thousand steps.
MAX_STEPS = 10_000_000


def check_steps(t_end: float, max_step: float | None) -> None:
    """Refuses a max_step that needs more than MAX_STEPS steps (#664).

    The solver takes no step longer than max_step, so a run takes at least
    t_end / max_step of them [ms / ms], and keeps each one. A run that
    stops on a spike may end before t_end; it is refused all the same,
    since where it ends is not known before it runs.

    Args:
        t_end: End of the run [ms], > 0 and finite (check_times).
        max_step: Largest solver step [ms], > 0; inf for no limit. None is
            a Multi's default, a tenth of t_end, and never refused.

    Raises:
        ValueError: If t_end / max_step is more than MAX_STEPS. Exactly
            MAX_STEPS is allowed.
    """
    if max_step is None:
        return
    steps = t_end / max_step
    if steps > MAX_STEPS:
        raise _checks.fault(
            ValueError,
            f"max_step={max_step!r} ms needs {steps:.3g} steps for a run of "
            f"t_end={t_end!r} ms, more than {MAX_STEPS // 10**6} million. "
            "Give a longer max_step or a shorter t_end",
            "max_step",
        )


def input_error(
    error: Exception,
    stim_type: str,
    I: float,
    t_end: float,
    max_step: float | None,
    syn: synaptic.SynParams,
) -> Exception | None:
    """Returns an error of the solver with the run's input in it (#431).

    The solver's own text names a time only: "Step size is too small at
    time = 5" for a step of 1e30 pA. And a run too short to step in said
    that max_step was too short, which the caller never gave. The models
    call this from an except clause, so a run that works pays nothing.

    Args:
        error: What the run raised.
        stim_type: The stimulus name.
        I: Its amplitude; the synaptic inputs have syn.gE in its place.
        t_end: End of the run [ms].
        max_step: The largest step the caller gave [ms]; None if the model
            took it from t_end.
        syn: The run's SynParams.

    Returns:
        A RuntimeError for the solver's failure, with the stimulus and its
        amplitude after it; a ValueError for a run the solver cannot step
        in, naming t_end, or max_step with its value if the caller gave it;
        None for any other error, which stays as it is.
    """
    if _bisect.raised_by_solver(error):
        if stim_type not in ("Synaptic", "SynapticPair"):
            size = f"amplitude {I!r}"
        elif type(syn) is synaptic.SynParams:
            size = f"syn.gE={syn.gE!r}"
        else:  # of a class of the caller's: not read once more
            size = "the amplitude is syn.gE"
        named = RuntimeError(f"{error} (stimulus {stim_type!r}, {size})")
        # the solver's mark and the search that claimed the failure
        # (_bisect.solver_failed, Own.claim) stay on it: a search with no
        # ceiling ends at its own failure, and knows it by them (#429). They
        # leave `error`, its cause: a caller can raise that one again
        marks = vars(error)
        for mark in ("from_solver", "search"):
            if mark in marks:
                setattr(named, mark, marks.pop(mark))
        return named
    at = _bisect.marked(error, ValueError, "too_short_at")
    if at is not None:
        del vars(error)["too_short_at"]
        if max_step is None:
            return ValueError(
                f"t_end={t_end!r} ms is too short for a run: the solver "
                f"cannot step at {at} ms. Give a longer t_end"
            )
        return ValueError(
            f"max_step={max_step!r} ms is too short: the solver cannot "
            f"step at {at} ms. Give a longer max_step"
        )
    return None


def integrate(
    given: tuple[str, float, float | None, synaptic.SynParams],
    rhs: Any,
    y0: np.ndarray,
    t_end: float,
    *args: Any,
    **kw: Any,
) -> Any:
    """_solve.integrate for a model, its errors naming the input (#431).

    Args:
        given: The run's (stim_type, I, max_step as the caller gave it,
            syn), for input_error.
        rhs: See _solve.integrate, as y0, t_end and the rest.
        y0: The initial state.
        t_end: End of the run [ms].
        *args: Passed on.
        **kw: Passed on.

    Raises:
        RuntimeError: The solver's failure, with the stimulus and its
            amplitude.
        ValueError: For a run too short to step in, naming t_end or
            max_step, and for a max_step that needs too many steps
            (check_steps), before anything is solved.
    """
    check_steps(t_end, given[2])
    try:
        return _solve.integrate(rhs, y0, t_end, *args, **kw)
    except (RuntimeError, ValueError) as error:
        _checks.let_handlers_pass()
        stim_type, amp, max_step, syn = given
        named = input_error(error, stim_type, amp, t_end, max_step, syn)
        if named is None:
            raise
        raise named from error


@dataclasses.dataclass(frozen=True)
class Prepared:
    """A cell's model, compiled for one stimulus and ready to run (#619).

    What the function of every kind of cell hands to run_prepared, which
    makes the run: the same for a Multi, a Two and any later kind.

    Attributes:
        rhs: The compiled model with its stimulus (_fast.Native).
        quiet_rhs: The same model with no stimulus.
        y0: The state that the run starts at.
        cache_key: What names the cell among the kept stretches before an
            input (_solve.integrate's quiet and lead): every number that
            such a stretch depends on.
        column: The state column of the compared compartment.
        n_volt: How many columns are voltages: the first of the state.
        rtol: The solver's relative tolerance.
        atol: Its absolute tolerance.
        max_step: Its largest step [ms].
        on_at_start: Whether this stimulus already acts at its start time.
            The stretch before it is then solved for this run alone: shared,
            its last step would end on other equations.
        from_start: Whether a spike is measured from the compared
            compartment's voltage at the start of the run, and not from
            the soma's (models._Kind.from_start).
    """

    rhs: Any
    quiet_rhs: Any
    y0: np.ndarray
    cache_key: tuple[Any, ...]
    column: int
    n_volt: int
    rtol: float
    atol: float
    max_step: float
    on_at_start: bool = False
    from_start: bool = False


def run_prepared(
    prepared: Prepared,
    given: tuple[str, float, float | None, synaptic.SynParams],
    s: "Stimulus",
    t_end: float,
    cuts: list[float],
    start: float,
    stop: float,
    until: float | None,
    stop_on_spike: float | None,
    stop_when_settled: bool,
    decide: bool | str,
    own: _bisect.Own | None,
) -> Any:
    """Runs a prepared model: the one end of mso_axon and two_cpt.

    Args:
        prepared: The model, its start state and what the solver needs.
        given: The run's (stim_type, I, max_step as the caller gave it,
            syn), as integrate takes it.
        s: The run's stimulus.
        t_end: End of the run [ms].
        cuts: The breakpoints (_solve.breakpoints).
        start: Stimulus start [ms], after the cut at the stretch.
        stop: Stimulus stop [ms].
        until: The end of the stretch without input that a search's probe
            checks [ms] (multi._first_input), or None.
        stop_on_spike: The model's argument.
        stop_when_settled: The model's argument.
        decide: The model's _decide.
        own: The model's _own.

    Returns:
        What _solve.integrate returns for `decide`.
    """
    before = _solve.pre_stimulus_is_quiet(cuts, start, stop)
    quiet, arm = None, until
    # (each of decide="trials"'s runs decides for itself)
    if decide == "trials" or (before and not prepared.on_at_start):
        quiet = prepared.cache_key, prepared.quiet_rhs
    elif until is None and before and decide in ("search", "checked"):
        # a search's check then reads a stretch solved for it alone (#476)
        until = cuts[0]
    return integrate(
        given,
        prepared.rhs,
        prepared.y0,
        t_end,
        cuts,
        rtol=prepared.rtol,
        atol=prepared.atol,
        max_step=prepared.max_step,
        quiet=quiet,
        stop_event=_stops(
            prepared.column,
            stop_on_spike,
            stop_when_settled,
            given[0],
            s,
            # the one place that gives a run its base (#621)
            float(prepared.y0[prepared.column])
            if prepared.from_start
            else None,
        ),
        decide=decide,
        n_volt=prepared.n_volt,
        own=own,
        lead=None
        if until is None
        else (prepared.cache_key, prepared.quiet_rhs, until),
        arm=None if arm is None else (prepared.quiet_rhs, arm),
    )


# set in a pool task (_parallel._Deferred): its Noted
_deferred = threading.local()


@dataclasses.dataclass
class Noted:
    """The warnings a pool task was due, for the parent to issue once each.

    A worker would issue them once per process, at a line of the pool's own
    code and out of reach of the parent's filters. One that the parent's
    filters make an error is raised in the task instead, as it would be
    in-process.

    Attributes:
        filters: The parent's filters for msoaxon's warnings
            (_parallel.warning_filters()), the first match deciding.
        module: The module of the parent's first caller outside msoaxon.
        lineno: Its line.
        due: (message, category) of each warning due, once each, in order.
    """

    filters: tuple[tuple[Any, ...], ...] = ()
    module: str = ""
    lineno: int = 0
    due: list[tuple[str, type[Warning]]] = dataclasses.field(
        default_factory=list
    )

    def note(self, message: str, category: type[Warning]) -> None:
        """Notes the warning, or raises it if the filters make it an error."""
        if _is_error(message, category, self.filters, self.module, self.lineno):
            raise category(message)
        if (message, category) not in self.due:
            self.due.append((message, category))


def _is_error(
    message: str,
    category: type[Warning],
    filters: Any,
    module: str,
    lineno: int,
) -> bool:
    """Returns whether filters make the warning an error at module:lineno.

    It reads them as warnings.warn does, the first match deciding. Nothing
    is issued: that would mark the line as warned.
    """
    for action, text, cat, where, line in filters:
        if (
            issubclass(category, cat)
            and (text is None or text.match(message))
            and (where is None or where.match(module))
            and line in (0, lineno)
        ):
            return action == "error"
    return False


def warn_deferred(message: str, category: type[Warning]) -> None:
    """Issues a warning at the first caller outside msoaxon, or notes it.

    In a pool worker's task it is only noted (Noted): _parallel.map_tasks
    issues it in the parent, once however many tasks were due it, or has it
    raised in the task if the parent's filters make it an error. Its text
    should not hold a value that changes from run to run, so that Python's
    default filter shows it once per call site in-process too.
    """
    noted = getattr(_deferred, "noted", None)
    if noted is None:
        warn_outside(message, category)
    else:
        noted.note(message, category)


# set in rest_warnings(): this thread's registry there, or None
_rest = threading.local()


@contextlib.contextmanager
def rest_warnings(registry: dict[Any, Any] | None) -> Iterator[None]:
    """Sets how this thread's two_cpt runs issue UnstableRestWarning.

    warnings.catch_warnings() would change the filters of every thread.

    Args:
        registry: Not at all if None; else with this dict in place of the
            module's record of the warnings already shown.
    """
    outer = getattr(_rest, "registry", False)
    _rest.registry = registry
    try:
        yield
    finally:
        _rest.registry = outer


def warn_rest(message: str, level: int) -> None:
    """Issues UnstableRestWarning at a frame above its caller's.

    Args:
        message: The warning's text.
        level: How many frames up from here: 1 is its caller.
    """
    registry = getattr(_rest, "registry", False)
    if registry is False:  # not in rest_warnings()
        warnings.warn(message, UnstableRestWarning, stacklevel=level + 1)
    elif registry is not None:
        frame = sys._getframe(level)
        warnings.warn_explicit(
            message,
            UnstableRestWarning,
            frame.f_code.co_filename,
            frame.f_lineno,
            frame.f_globals.get("__name__", "<string>"),
            registry,
        )


def not_at_rest(v0: float, paste: str, klt_to_leak: bool = False) -> str:
    """Returns NotAtRestWarning's text for a start at v0 [mV].

    Args:
        v0: The starting potential.
        paste: Code to paste that starts at rest at v0 instead. A part in
            <angle brackets> (models._code) is not code, and the text says so.
        klt_to_leak: Whether the membrane has klt_to_leak. Its leak
            reversal is then not v0, and the cell does not go to -68 mV
            (with "chord" from -60 mV the soma is at -81.7 mV after 5 ms and
            still moves), so the text names no voltage (#446).
    """
    note = (
        ", with your own value in place of each part in <angle brackets>"
        if "<" in paste
        else ""
    )
    if klt_to_leak:
        why = (
            "rebalance_rest it is not at rest there: its gates start near "
            "their values at -68 mV, and klt_to_leak has put the leak "
            "reversal where it replaces KLT at v0, so the cell leaves v0 "
            "within a few ms"
        )
    else:
        why = (
            "rebalance_rest only its leak reversal is v0, and the leak is too "
            "small to hold the cell there: it goes back toward about -68 mV, "
            "where its gates start, within a few ms, and with the default "
            "channels from a v0 of about -62 mV up that start fires a spike "
            "in the far axon"
        )
    return (
        f"the 45-compartment cell starts at {v0:g} mV, but without {why}. "
        "To start at "
        f"rest at {v0:g} mV, use {paste}{note} (or "
        'silence this with warnings.simplefilter("ignore", '
        "msoaxon.NotAtRestWarning))."
    )


def search_limit(
    last: float,
    failed: float,
    unit: str,
    *,
    guess: float,
    skipped: Sequence[float] = (),
    largest: float | None = None,
    width: float | None = None,
) -> str:
    """Returns SearchLimitWarning's text.

    Every amplitude is printed as the float it is (repr), so that the text
    stays true of the number it shows: the solver does not fail from one
    amplitude up only, and a rounded one may run where the exact one
    failed, or fail where it ran.

    Args:
        last: The last (largest) amplitude that ran on the way up from the
            guess; none of them spiked.
        failed: The next amplitude, where the solver failed.
        unit: What the amplitudes are: a unit, or words in brackets.
        guess: The amplitude the search started from: the call's guess
            as the search cut it to its range.
        skipped: The other amplitudes the search tried where the solver
            failed, in the order it met them: those below the guess and,
            for a Relative criterion, those of a further start above it.
            The text gives the first three and counts the rest.
        largest: The largest amplitude that ran at all, where that is
            above `last` (such a further try); None: `last`.
        width: The relative width a firing range needs for a search of the
            lowest wide range (_bisect.lowest_crossing); None for a search
            of the smallest amplitude that spikes.
    """
    last, failed, guess = float(last), float(failed), float(guess)
    if width is None:
        none = "found no spike"
        means = '"no spike at the amplitudes that ran"'
    else:
        wide = f"{100 * width:g}%"
        none = f"found no range of amplitudes at least {wide} wide that fires"
        means = (
            f'"no firing range at least {wide} wide among the amplitudes '
            'that ran" (narrower ones are left out, as with any ceiling)'
        )
    advice = (
        "Pass a finite ceiling within the range that ran, from "
        f"{guess!r} to {last!r} {unit}, for a search that ends where you "
        "choose and without this warning; where the solver fails at an "
        "amplitude inside that range too, such a search raises its error"
    )
    below = ""
    if skipped:
        some = ", ".join(repr(float(x)) for x in list(skipped)[:3])
        more = len(skipped) - 3
        some += f" and {more} more" if more > 0 else ""
        below = (
            f" The solver failed too at other amplitudes the search tried: "
            f"{some} {unit}. These count as not run."
        )
        advice = (
            "A search with a finite ceiling ends where you choose and "
            "without this warning, but it raises the solver's error where "
            "it meets an amplitude that fails, as those did"
        )
    if largest is not None and float(largest) > last:
        below += (
            f" The largest amplitude that ran at all was {float(largest)!r} "
            f"{unit}, tried after the way up; it did not spike."
        )
    return (
        f"the search with ceiling=inf {none}. On the way up from the guess, "
        f"{guess!r} {unit}, no amplitude spiked, and the largest that ran "
        f"there was {last!r} {unit}: at the next, {failed!r} {unit}, the "
        f"solver failed, which ended the way up.{below} inf here means "
        f'{means}, not "none at any amplitude". {advice} (or silence this '
        'warning with warnings.simplefilter("ignore", '
        "msoaxon.SearchLimitWarning))."
    )


# the share of an EPSG's conductance that a cut may remove before it warns
EPSG_CUT = 0.01


def epsg_after(t: float, tau: tuple[float, float]) -> float:
    """Returns the share of a unitary EPSG's conductance after time t.

    Its time integral from t on, over the whole: (decay e^(-t/decay) -
    rise e^(-t/rise)) / (decay - rise) for the difference of exponentials
    (synaptic.epsg_unitary).

    Args:
        t: Time since onset [ms], >= 0.
        tau: The (rise, decay) time constants [ms].
    """
    # math: NumPy's functions follow the caller's errstate at an underflow
    rise, decay = sorted(map(float, tau))  # the same either way round
    if synaptic._near(rise, decay):  # the same, without the cancellation
        k = (decay - rise) / rise / decay
        return math.exp(-t / decay) * (
            1 - rise * math.expm1(-t * k) / (decay - rise)
        )
    late = decay * math.exp(-t / decay) - rise * math.exp(-t / rise)
    return late / (decay - rise)


def _epsg_keeps(tau: tuple[float, float]) -> float:
    """Returns the time [ms] after which an EPSG has EPSG_CUT of it left."""
    lo, hi = 0.0, 1.0
    while epsg_after(hi, tau) > EPSG_CUT:
        lo, hi = hi, 2 * hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if epsg_after(mid, tau) > EPSG_CUT else (lo, mid)
    return hi


def _epsg_stop(tau: tuple[float, float]) -> str:
    """Returns _epsg_keeps to two digits, rounded up: a stop to recommend."""
    up = decimal.Context(prec=2, rounding=decimal.ROUND_CEILING)
    return f"{float(up.create_decimal_from_float(_epsg_keeps(tau))):g}"


# the stimuli that mso_axon divides by the soma's area, at any input_node
SOMA_SCALED = ("ramp", "ramp2", "sine", "Synaptic", "SynapticPair")


# the option of msoaxon.run and mso_axon that gives the whole input (#472):
# its name, its default (the soma's area divides, msoAxon.m's) and the other
INPUT_SCALING = "input_scaling"


class _MsoAxons(str):
    """BY_AREA: "area" as the default of input_scaling, and known as that.

    It is the text "area" in every use. given_scaling tells by it that a
    caller gave no input_scaling: a Cell then takes the whole input. A
    copy and a pickle of it are BY_AREA itself (as _PapersHeight).
    """

    __slots__ = ()

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        """BY_AREA of the process that reads the pickle."""
        return _by_area, ()

    def __copy__(self) -> "_MsoAxons":
        """Itself."""
        return self

    def __deepcopy__(self, memo: Any) -> "_MsoAxons":
        """Itself."""
        return self


def _by_area() -> str:
    return BY_AREA


BY_AREA, UNSCALED = _MsoAxons("area"), "none"


def given_scaling(input_scaling: Any) -> Any:
    """Returns the input_scaling that a call gave, None if it gave none.

    The "area" of a caller is not BY_AREA, the default. The one place
    that tells them apart, as models._height does for a criterion.
    """
    return None if input_scaling is BY_AREA else input_scaling


def whole_input(input_scaling: str) -> bool:
    """Returns whether input_scaling asks for the whole input (#472).

    Raises:
        ValueError: For anything but its two values, which it names.
    """
    if not isinstance(input_scaling, str) or (
        input_scaling not in (BY_AREA, UNSCALED)
    ):
        raise ValueError(
            f"{INPUT_SCALING} must be {BY_AREA!r} (the default: an input away "
            f"from the soma is scaled by its compartment's area over the "
            f"soma's, and a step enters the soma) or {UNSCALED!r} (the whole "
            f"input enters input_node), got {input_scaling!r}"
        )
    return input_scaling == UNSCALED


def site_quirk(
    stim_type: str, input_node: int, share: float, model: str = "multi"
) -> str | None:
    """Returns the text for a 45-compartment input away from the soma (#441).

    msoAxon.m divides a current, and the Synaptic conductance, by the
    soma's area and adds it to compartment input_node, which so gets its
    area over the soma's of it. Its step goes into the soma. The EPSGs and
    Events divide by their own compartment's area, and get all of theirs.

    Args:
        stim_type: The stimulus name.
        input_node: Where the stimulus should enter, 1-indexed.
        share: The area of that compartment over the soma's.
        model: "multi", or "cell" for a Cell whose caller asked for this
            with input_scaling="area": the text is then in its words.

    Returns:
        The text, or None for an input that enters as its arguments say.
    """
    if input_node == 1:
        return None
    if model == "cell":
        return _asked_quirk(stim_type, input_node, share)
    if stim_type == "step":
        return (
            f"the step enters the soma, not compartment {input_node}: the "
            f"45-compartment model (as msoAxon.m) puts a step into "
            f"compartment 1 whatever input_node is. Pass input_node=1 for the "
            f"run it gives (two_cpt puts a step into its axon compartment), or "
            f"{INPUT_SCALING}={UNSCALED!r} for a step into compartment "
            f"{input_node}."
        )
    if stim_type not in SOMA_SCALED or share == 1:
        return None
    why = (
        f"the 45-compartment model (as msoAxon.m) divides it by the soma's "
        f"area, so compartment {input_node} gets its own area over the "
        f"soma's of it"
    )
    if stim_type in ("Synaptic", "SynapticPair"):
        return (
            f"the {stim_type} conductance in compartment {input_node} is "
            f"{share:.4g} times the one SynParams gives (1/{1 / share:.4g} of "
            f"it): {why}. Multiply SynParams' gE by {1 / share:.4g} for the "
            f"whole conductance there, or pass {INPUT_SCALING}={UNSCALED!r}."
        )
    return (
        f"the {stim_type} puts {share:.4g} times amp into compartment "
        f"{input_node} (amp / {1 / share:.4g}): {why}. Multiply amp by "
        f"{1 / share:.4g} for amp pA there (two_cpt gives its axon "
        f"compartment the whole amp), or pass {INPUT_SCALING}={UNSCALED!r}."
    )


def _asked_quirk(stim_type: str, input_node: int, share: float) -> str | None:
    """site_quirk for a Cell: msoAxon.m's rule, which its caller asked for."""
    who = f"{INPUT_SCALING}={BY_AREA!r}, msoAxon.m's rule,"
    leave = f"Leave {INPUT_SCALING} out for"
    if stim_type == "step":
        return (
            f"the step enters the soma, not compartment {input_node}: {who} "
            f"puts a step into compartment 1 whatever input_node is. {leave} "
            f"a step into compartment {input_node}."
        )
    if stim_type not in SOMA_SCALED or share == 1:
        return None
    synaptic_ = stim_type in ("Synaptic", "SynapticPair")
    what = (
        f"the {stim_type} conductance in compartment {input_node} is "
        f"{share:.4g} times the one SynParams gives (1/{1 / share:.4g} of it)"
        if synaptic_
        else f"the {stim_type} puts {share:.4g} times amp into compartment "
        f"{input_node} (amp / {1 / share:.4g})"
    )
    return (
        f"{what}: {who} divides it by the soma's area, so compartment "
        f"{input_node} gets its own area over the soma's of it. {leave} "
        f"{'the whole conductance' if synaptic_ else 'amp pA'} there."
    )


def stimulus_quirk(
    model: str,
    stim_type: str,
    start: float,
    stop: float,
    syn: synaptic.SynParams,
    input_node: int = 1,
    share: float = 1.0,
) -> str | None:
    """Returns StimulusWarning's text for a run, or None if none is due.

    Args:
        model: "multi", "two", or "cell" for a Cell, whose EPSG is not
            cut off and whose other texts are in its words.
        stim_type: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        syn: The run's SynParams (sine_freq, epsg_tau).
        input_node: Where the stimulus enters, 1-indexed ("Events"
            ignore it).
        share: The area of that compartment over the soma's (not "two").

    Returns:
        The text of each quirk the run meets (_timing_quirk, site_quirk),
        the one of its timing first.
    """
    texts = [_timing_quirk(model, stim_type, start, stop, syn)]
    if model != "two":
        texts.append(site_quirk(stim_type, input_node, share, model))
    texts = [text for text in texts if text is not None]
    if len(texts) == 2 and "gives no input" in texts[0]:
        # the factor is of an input, and this run has none
        return " Also, once it gives an input: ".join(texts)
    return " Also: ".join(texts) if texts else None


def _timing_quirk(  # noqa: PLR0911  (one return per quirk)
    model: str,
    stim_type: str,
    start: float,
    stop: float,
    syn: synaptic.SynParams,
) -> str | None:
    """Returns the text for a stimulus whose settings give another input."""
    start, stop = float(start), float(stop)  # NumPy's unsigned ones wrap
    rise = _solve.RAMP_RISE
    if stim_type == "sine" and syn.sine_freq == 0:
        return (
            "a sine of f = 0 gives no input: its wave, sin(2 pi f (t - "
            "start) / 1000) with t in ms, is 0 throughout. Give "
            "SynParams(sine_freq=...) in Hz."
        )
    if model == "multi" and stim_type == "EPSG":
        if stop <= start:
            return (
                f"the EPSG gives no input: the 45-compartment model (as "
                f"msoAxon.m) cuts it off at stop, and stop={stop:g} is not "
                f"after start={start:g} ms. For one whole EPSG pass a stop "
                f"at least {_epsg_stop(syn.epsg_tau)} ms after start "
                f"(two_cpt ignores stop)."
            )
        cut = epsg_after(stop - start, syn.epsg_tau)
        if cut > EPSG_CUT:
            return (
                f"the EPSG is cut off {stop - start:g} ms after its onset: "
                f"the 45-compartment model (as msoAxon.m) ends it at stop, "
                f"which removes {cut:.1%} of its conductance. A stop at "
                f"least {_epsg_stop(syn.epsg_tau)} ms after start "
                f"keeps 99% (two_cpt ignores stop)."
            )
    if model != "two" and stim_type == "ramp" and start < rise:
        who = "a Cell" if model == "cell" else "the 45-compartment model"
        if stop <= rise:
            return (
                f"the ramp gives no input: {who} (as "
                f"msoAxon.m) applies a ramp only after t = {rise:g} ms, and "
                f"this one ends at stop={stop:g} ms. Start it at {rise:g} ms "
                f"or later."
            )
        return (
            f"the ramp from start={start:g} ms is off until t = {rise:g} ms "
            f"in {who} (as msoAxon.m), and there jumps "
            f"on to {(rise - start) / (stop - start):.0%} of amp. Start it "
            f"at {rise:g} ms or later for a ramp from 0."
        )
    if model == "two" and stim_type == "ramp2" and start != rise:
        return (
            f"two_cpt's ramp2 rises from t = {rise:g} ms whatever start is "
            f"(as TwoCptODE.m), at amp/(stop - start): this one, given "
            f"start={start:g} ms, reaches amp at {rise + stop - start:g} ms. "
            f"Pass start={rise:g} for the ramp it gives."
        )
    return None


def warn_stimulus(
    model: str,
    stim_type: str,
    start: float,
    stop: float,
    syn: synaptic.SynParams,
    input_node: int = 1,
    share: float = 1.0,
) -> None:
    """Issues StimulusWarning if the run's input is not what it says.

    See stimulus_quirk. Like warn_short_input: at the first caller outside
    msoaxon, its text fixed by the arguments, and from a pool task once in
    the parent (warn_deferred).
    """
    message = stimulus_quirk(
        model, stim_type, start, stop, syn, input_node, share
    )
    if message is not None:
        warn_deferred(message, StimulusWarning)


# a sine is worth a warning from about this many forced steps on (#449): the
# rows of such a run are 0.1 GB in a Two and 2.5 GB in a Multi
MANY_STEPS = 1_000_000
# while a sine is on, a solver step is held to its period over this, up to the
# rounding of the times (consts.rs's SINE_STEPS, which only Rust has;
# test_fast_sine_warning.py counts the rows)
_STEPS_A_PERIOD = 4


def fast_sine(
    f: float, start: float, stop: float, t_end: float, n_states: int
) -> str | None:
    """Returns the text for a sine of about MANY_STEPS or more, or None.

    Args:
        f: The sine's frequency [Hz].
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        t_end: End of the run [ms].
        n_states: The model's states: a row is these and the time.
    """
    end = min(float(stop), float(t_end))
    on = end - max(float(start), 0.0)
    # 5.1 - 5 is a little under 0.1: the times' rounding, at most an ulp of
    # the later one, and that of the products (1e-15 each) must not hide a
    # sine that is at the limit by the numbers as written
    steps = _STEPS_A_PERIOD * abs(float(f)) * (on + math.ulp(end)) / 1000.0
    steps *= 1 + 1e-14
    if not steps >= MANY_STEPS:
        return None
    # rounded down, and "about": where a step is close to the times' own
    # rounding the solver's steps can be a little longer (999,649 for 1e6)
    down = decimal.Context(prec=3, rounding=decimal.ROUND_FLOOR)
    least = float(down.create_decimal_from_float(steps))
    size = steps * (n_states + 1) * 8 / 1e6
    memory = f"{size:.3g} MB" if size < 1000 else f"{size / 1000:.3g} GB"
    return (
        f"a sine of {float(f):g} Hz holds every solver step to about a quarter "
        f"of its period, so the {on:g} ms that it is on take about "
        f"{least:,.0f} steps or more. The run keeps a row for each: "
        f"about {memory}, and up to about three times that while it runs. "
        f"If this is not meant, check SynParams(sine_freq=...), which is in "
        f"Hz, or make the sine shorter."
    )


def warn_fast_sine(
    stim_type: str,
    start: float,
    stop: float,
    amp: float,
    t_end: float,
    f: float,
    n_states: int,
) -> None:
    """Issues StimulusWarning if a sine forces very many steps (#449).

    See fast_sine; as warn_stimulus. An amplitude of 0 forces none.
    """
    if stim_type != "sine" or amp == 0:
        return
    message = fast_sine(f, start, stop, t_end, n_states)
    if message is not None:
        warn_deferred(message, StimulusWarning)


def warn_short_input(
    stim_type: str, stop: float, t_end: float, syn: synaptic.SynParams
) -> None:
    """Issues ShortInputWarning if a default table cuts the input short.

    That is, if SynParams' t_end was left out and its table ends before
    both the stimulus and the run. The warning names the first caller
    outside msoaxon; its text is fixed, so that Python's default filter
    shows it once per call site. In a pool worker's task it is only noted:
    _parallel.map_tasks issues it in the parent, or has it raised here if
    the parent's filters make it an error.

    Args:
        stim_type: The stimulus name.
        stop: Stimulus stop [ms].
        t_end: End of the run [ms].
        syn: The run's SynParams.
    """
    if (
        stim_type not in ("Synaptic", "SynapticPair")
        or not isinstance(syn.t_end, synaptic.DefaultTEnd)
        or not syn.t_end < min(stop, t_end)
    ):
        return
    warn_deferred(_SHORT_INPUT, ShortInputWarning)


_SHORT_INPUT = (
    "the synaptic input ends before the stimulus and the run do: "
    f"SynParams was given no t_end, so its conductance table is "
    f"{synaptic.SynParams.t_end:g} ms long, and there is no input after "
    "it. Pass SynParams(t_end=...) with the run's length to cover the "
    "run, or with the length you mean to silence this (or use "
    'warnings.filterwarnings("ignore", '
    "category=msoaxon.ShortInputWarning))."
)


def _outside() -> tuple[int, types.FrameType]:
    """Returns the first caller outside msoaxon: (depth, frame).

    The depth is 1 for this function's own caller, as warnings.warn's
    stacklevel counts there.
    """
    level, frame = 0, sys._getframe()
    while frame.f_back is not None and _checks.internal(
        frame.f_globals.get("__name__", "")
    ):
        level, frame = level + 1, frame.f_back
    return level, frame


def warn_outside(message: str, category: type[Warning]) -> None:
    """Issues a warning at the first caller outside msoaxon."""
    level, _ = _outside()
    warnings.warn(message, category, stacklevel=level)


def issue_short_input() -> None:
    """Issues ShortInputWarning at the first caller outside msoaxon."""
    warn_outside(_SHORT_INPUT, ShortInputWarning)


def active_filters() -> list[tuple[Any, ...]]:
    """Returns the warning filters in force here, the first match deciding.

    Python 3.14 can keep those of a catch_warnings() block in a context
    of its own (-X context_aware_warnings, the default without the GIL);
    warnings.filters then holds only the global ones, which
    warnings.warn doesn't read inside the block. The function that reads
    the right list is private, so without it this is warnings.filters.
    """
    read = getattr(warnings, "_get_filters", None)
    return warnings.filters if read is None else read()


def short_input_is_error() -> bool:
    """Returns whether issue_short_input() would raise, called from here.

    It reads the filters as warnings.warn does, the first match deciding,
    for the line that would be named. Nothing is issued: that would mark
    the line as warned.
    """
    _, frame = _outside()
    module = frame.f_globals.get("__name__", "<string>")
    return _is_error(
        _SHORT_INPUT,
        ShortInputWarning,
        active_filters(),
        module,
        frame.f_lineno,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class Stimulus:
    """The stimulus settings of one run (what TwoCpt.m stored on P).

    eq=False keeps identity equality and hashing, so the ndarray fields
    never reach a generated __eq__.

    A pickle of an older msoaxon may hold one attribute more, t_end_local.
    It loads, and the attribute stays on the object: nothing reads it.

    Attributes:
        start: Stimulus start [ms].
        stop: Stimulus stop [ms]; its meaning depends on the stimulus.
        I: Stimulus amplitude (pA or nS, depending on the stimulus).
        t_end: End of the run [ms].
        epsg_tau: The EPSG (rise, decay) time constants [ms].
        f: Sine frequency [Hz]; "sine" only.
        t_syn: Times of the synaptic conductance table [ms]; the
            synaptic inputs only.
        g_syn: The conductance table [nS]; the synaptic inputs only.
        VsynE: Synaptic reversal potential [mV]; the synaptic inputs
            only.
        diff: Delay of the second input of SynapticPair [ms]; the
            synaptic inputs only.
        inv_peak: The factor that makes the unitary EPSG's peak 1
            (synaptic.epsg_inv_peak(epsg_tau)); none of the other
            fields below depend on it.
        slope: Slope of the ramp [1/ms], 1 / (stop - start); "ramp" and
            "ramp2" only.
        t_top: When the "ramp" reaches its peak [ms], start + 1 / slope;
            "ramp" only.
        two_pi_f: Angular frequency of the sine [rad/s], 2 * pi * f;
            "sine" only.
        events: synaptic.event_arrays of the event list; "Events" only.
            For it, start and stop are the first and last onset, and I
            scales every event's peak.

    The last five are derived once here instead of on every right-hand
    side call, and are named after the Rust port's fields. Each is the
    value the models' inline expressions produced, with the same operand
    order.
    """

    start: float
    stop: float
    I: float
    t_end: float
    epsg_tau: tuple[float, float]
    f: float | None = None
    t_syn: np.ndarray | None = None
    g_syn: np.ndarray | None = None
    VsynE: float | None = None
    diff: float | None = None
    inv_peak: float | None = None
    slope: float | None = None
    t_top: float | None = None
    _: dataclasses.KW_ONLY  # the two below are given by name
    two_pi_f: float | None = None
    events: dict[str, np.ndarray] | None = None


def stimulus(
    stim_type: str,
    start: float,
    stop: float,
    I: float,
    t_end: float,
    syn: synaptic.SynParams,
) -> Stimulus:
    """Bundles the stimulus settings (what TwoCpt.m stored on P).

    Args:
        stim_type: The stimulus name; "sine" and the synaptic inputs
            take extra settings from `syn`.
        start: Stimulus start [ms]; "Events" replaces it with the first
            onset.
        stop: Stimulus stop [ms] (its meaning depends on stim_type);
            "Events" replaces it with the last onset.
        I: Stimulus amplitude (pA or nS, depending on stim_type); the
            scale of every event's peak for "Events".
        t_end: End of the run [ms].
        syn: A SynParams with the waveform settings.

    Returns:
        A Stimulus with start, stop, I, t_end, epsg_tau and inv_peak,
        plus f and two_pi_f for "sine", slope for "ramp" and "ramp2"
        with t_top for "ramp", t_syn, g_syn, VsynE and
        diff for the synaptic inputs, and events for "Events" (None for
        the other stimuli).

    Raises:
        ValueError: For "Events" with no event (see synaptic.check_events
            for the full check the models run).
    """
    events = None
    if stim_type == "Events":
        if not syn.events:
            raise ValueError('"Events" needs at least one Event in syn.events')
        events = synaptic.event_arrays(tuple(syn.events))
        start, stop = float(events["t"].min()), float(events["t"].max())
    f = syn.sine_freq if stim_type == "sine" else None
    two_pi_f = 2 * np.pi * f if f is not None else None
    slope = t_top = None
    if stim_type in ("ramp", "ramp2"):
        slope = 1 / (stop - start)
    if stim_type == "ramp":
        t_top = start + 1 / slope
    t_syn = g_syn = v_syn = diff = None
    if stim_type in ("Synaptic", "SynapticPair"):
        t_syn, g_syn = synaptic.synaptic(syn)
        v_syn, diff = syn.VsynE, syn.diff
    return Stimulus(
        start=start,
        stop=stop,
        I=I,
        t_end=t_end,
        epsg_tau=tuple(syn.epsg_tau),
        f=f,
        t_syn=t_syn,
        g_syn=g_syn,
        VsynE=v_syn,
        diff=diff,
        inv_peak=synaptic._inv_peak(tuple(syn.epsg_tau)),
        slope=slope,
        t_top=t_top,
        two_pi_f=two_pi_f,
        events=events,
    )


def _stops(
    axon_col: int,
    stop_on_spike: float | None,
    stop_when_settled: bool,
    stim_type: str,
    s: Stimulus,
    base: float | None = None,
) -> list[_solve.Event] | None:
    """Returns what stops a run: nothing, the spike stop, or both stops.

    `base`: the voltage a spike is measured from [mV]; None: the soma's.
    """
    if stop_on_spike is None:
        if stop_when_settled:
            raise ValueError("stop_when_settled needs stop_on_spike")
        return None
    events = [_solve.spike_event(axon_col, stop_on_spike, base)]
    if stop_when_settled and base is not None:
        raise ValueError(
            "stop_when_settled compares the axon with the soma: it is not "
            "for a cell whose spikes are measured from its start voltage"
        )
    if stop_when_settled:
        t_off = _solve.input_end(
            stim_type,
            s.start,
            s.stop,
            s.t_end,
            s.epsg_tau,
            ev_decay=None if s.events is None else s.events["decay"],
        )
        if t_off < s.t_end:
            events.append(_solve.settled_event(t_off, axon_col, stop_on_spike))
    return events
