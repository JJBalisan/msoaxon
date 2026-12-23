"""Unusual inputs that were accepted, or refused with an unclear message (#431).

A v0 far from any cell, a stop_on_spike at or below 0, a negative pre-pulse,
True or False for a number, a margin inside its threshold's tolerance, a grid
too coarse for the time constant, and a state that is no run on the given
morphology are refused. Four errors name what the caller gave. The default
calls run as before.
"""

import collections
import collections.abc
import dataclasses
import decimal
import enum
import inspect
import pathlib
import re
import types
import typing
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _checks,
    _common,
    _solve,
    coincidence,
    constants,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)

RUN = ("step", 5.0, 10.0, 100.0, 12.0)
CELLS = pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])


class RunReachedError(Exception):
    """A run was reached: every check before it passed."""


@pytest.fixture
def no_run(monkeypatch):
    """Ends a call at its first run, after every check of its arguments."""

    def stop(*args, **kwargs):
        raise RunReachedError

    monkeypatch.setattr(_solve, "integrate", stop)


# --- v0: from -150 to 50 mV ---------------------------------------------------


@pytest.mark.parametrize("cls", [Multi, Two])
@pytest.mark.parametrize("v0", [60.0, 50.001, -150.001, -1e6, 1e6])
def test_a_cell_refuses_a_v0_outside_the_range(cls, v0):
    with pytest.raises(ValueError, match="v0 must be from -150 to 50 mV") as e:
        cls(v0=v0)
    assert repr(v0) in str(e.value)


@pytest.mark.parametrize("cls", [Multi, Two])
@pytest.mark.parametrize("v0", [float("nan"), float("inf"), float("-inf")])
def test_a_cell_refuses_a_v0_that_is_not_finite(cls, v0):
    with pytest.raises(ValueError, match="v0 must be finite"):
        cls(v0=v0)


@pytest.mark.parametrize("cls", [Multi, Two])
@pytest.mark.parametrize(
    "v0", [-150.0, -68.0, -58.0, 0.0, 50.0, np.float64(-60)]
)
def test_a_cell_takes_a_v0_in_the_range_both_ends_included(cls, v0):
    assert cls(v0=v0).v0 == v0


@pytest.mark.parametrize("model", [msoaxon.mso_axon, msoaxon.two_cpt])
def test_the_models_refuse_the_same_v0(model, no_run):
    args = ("step", 5.0, 10.0, 100.0, 3, "active-full", 12.0)
    with pytest.raises(ValueError, match="v0 must be from -150 to 50 mV"):
        model(*args, 60.0, 1)
    with pytest.raises(RunReachedError), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model(*args, -60.0, 1)


def test_soma_voltage_keeps_any_baseline():
    # its v0 is a level to subtract, not a cell's
    t = np.linspace(0.0, 1.0, 5)
    got = measure.soma_voltage(t, np.zeros((5, 2)), v0=1000.0, t0=0.0, t1=1.0)
    assert got.v.max() == -1000.0


# --- stop_on_spike: not below 0 -----------------------------------------------


@CELLS
@pytest.mark.parametrize("level", [-5.0, -1e-9, float("nan"), -float("inf")])
def test_a_run_refuses_a_stop_on_spike_below_0(cell, level, no_run):
    with pytest.raises(ValueError, match="stop_on_spike must be") as e:
        msoaxon.run(cell, *RUN, stop_on_spike=level)
    if level == level:  # -inf too: it is below 0, not only "not finite"
        assert "must be >= 0" in str(e.value)
        assert "rise above the soma" in str(e.value)
        assert str(e.value).endswith(" (stop_on_spike of msoaxon.run())")


@CELLS
@pytest.mark.parametrize("level", [0.0, -0.0, 1e-9, 10.0, float("inf"), None])
def test_a_run_takes_a_stop_on_spike_of_0_or_more(cell, level, no_run):
    with pytest.raises(RunReachedError):
        msoaxon.run(cell, *RUN, stop_on_spike=level)


@CELLS
def test_a_stop_just_above_0_stops_after_the_step_in_both_models(cell):
    # at 0 a Two stops at 0 ms, before its input: tests/test_spike_edges.py
    t, _ = msoaxon.run(
        cell, "step", 5.0, 30.0, 8000.0, 30.0, stop_on_spike=1e-9
    )
    assert 5.0 < t[-1] < 6.0


# --- a negative pre-pulse -----------------------------------------------------


@CELLS
def test_a_negative_pre_pulse_is_refused_as_a_negative_fibre_is(cell, no_run):
    with pytest.raises(ValueError) as e:
        coincidence.prepulse_coincident_thresholds(cell, g_pre=-37.0)
    assert str(e.value) == (
        "g_pre must be >= 0, got -37.0 "
        "(g_pre of prepulse_coincident_thresholds())"
    )
    with pytest.raises(ValueError) as fibre:
        synaptic.fibre_events(2, np.random.default_rng(0), g=-37.0)
    assert str(fibre.value) == "g must be >= 0, got -37.0 (g of fibre_events())"


@pytest.mark.parametrize("g_pre", [0.0, 37.0])
def test_a_pre_pulse_of_0_or_more_is_taken(g_pre, no_run):
    with pytest.raises(RunReachedError):
        coincidence.prepulse_coincident_thresholds(
            Two(), g_pre=g_pre, workers=1
        )


# --- True and False are not numbers -------------------------------------------

T = np.linspace(0.0, 1.0, 10)
T2 = np.array([0.0, 1.0])
X2 = np.zeros((2, 45))
NAN, INF = float("nan"), float("inf")
# what a required argument is given while another one is tried
BASE = {
    "cell": Two(),
    "amp": 100.0,
    "f": 300.0,
    "margin": 0.1,
    "delays": [0.0, 0.1],
    "thresholds": [1.0, 2.0],
    "target": 50.0,
    "amplitude": 50.0,
    "event_lists": [[Event(5.0)]],
    "rate": 300.0,
    "fn": resonance.soma_impedance,
    "freqs": (100.0, 200.0, 300.0),
    "maximum": True,
    "t": T,
    "x": np.zeros((10, 45)),
    "v0": -68.0,
    "t0": 0.0,
    "t1": 1.0,
    "criterion": 10.0,
    "stim_type": "EPSG",
    "stim": "EPSG",
    "n_points": 2,
    "node": 3,
    "factor": 10.0,
    "max_I": 100.0,
    "p": [0.1, 0.5, 0.1],
    "start": 5.0,
    "stop": 10.0,
    "I": 100.0,
    "model_type": "active-full",
    "t_end": 12.0,
    "input_node": 1,
    "quantity": measure.passive_response,
    "cells": [Two()],
    "spikes": [],
    "fraction": 0.5,
    "events": synaptic.PairSource(),
    "n": 2,
    "rng": 1,
    "delay": 0.1,
    "source": synaptic.PairSource(),
    "model": "two",
    "soma": [0.0, 1.0],
    "axon": [0.0, 1.0],
    "i": 1,
    "t_syn": T,
    "g_syn": T,
    "v": np.zeros(1),
    "ev": synaptic.event_arrays((Event(5.0),)),
    "scale": 1.0,
    "mem": multi.membrane(-68.0),
    "morph": multi.LUMPED,
    "epsg_tau": (0.1, 0.18),
}
OWN = {
    "tuning_summary": {"x": [0.0, 1.0, 2.0]},
    "initiation_fractions": {"cell": Multi()},
    "Event": {"t": 5.0},
    "ipsg": {"t": 5.0},
    "current_event": {"t": 5.0},
    "matlab_round": {"x": 0.25},
    "event_currents": {"t": 6.0},
    "interp_g": {"t": 0.5},
    "epsg_unitary": {"t": 0.5},
    "Fixed.__call__": {"self": synaptic.Fixed((Event(5.0),))},
    "PairSource.__call__": {"self": synaptic.PairSource()},
}
# keywords that these take through **kw: no pool, whose runs would be real
EXTRA = {
    "fibre_window": {"workers": 1},
    "itd_tuning": {"workers": 1},
    # one number for each internode and for each node, as with_axon takes
    "with_axon": {"internode_scale": (1.0,) * 21, "node_scale": (1.0,) * 21},
}
# The modules whose public functions and classes take the inputs of a run
# or read its result. constants (the gates' formulas) and plotting (the
# figures' helpers) take what msoaxon made, and are not looked at.
SCOPE = (
    somatic,
    measure,
    coincidence,
    resonance,
    initiation,
    synaptic,
    spiking,
    threshold,
    multi,
    two,
)
# Public names of those modules that have numbers and are left out, each
# with the reason. A new public function is tried unless it is added here.
OUTSIDE = {
    "Spike": "a result of spike_sites",
    "Fractions": "a result of site_fractions",
    "Morphology": "made by with_dendrites and with_axon, which check",
    "Membrane": "made by membrane, which checks",
    "TwoCptParams": "made by get_params, which checks",
    "TwoGateParams": "made by get_params, which checks",
    "applied_current": "the model's own input term, at the solver's t and V",
    "warn_rest": "the model's own warning, after its checks",
    "check_events": "a run's own check of its events, after its t_end",
    "event_arrays": "a run's layout of its events, after check_events",
    "count_rising_edges": "takes markers, and a marker may be a bool",
    "DefaultTEnd": "a float that marks SynParams' default t_end",
    "map_tasks": "tried below: it needs a pool",
    "process_pool": "tried below: it needs a pool",
}


def public_callables():
    """Every public function and input class, as (name, callable).

    Also the __call__ of a class that has one: an event source is called
    with numbers too.
    """
    found = {name: getattr(msoaxon, name) for name in msoaxon.__all__}
    for module in SCOPE:
        short = module.__name__.split(".")[-1]
        for name, obj in vars(module).items():
            if name[0] == "_" or getattr(obj, "__module__", "") != (
                module.__name__
            ):
                continue
            # two modules may have the name
            key = name if found.get(name, obj) is obj else f"{short}.{name}"
            found[key] = obj
            if inspect.isclass(obj) and "__call__" in vars(obj):
                found[f"{key}.__call__"] = vars(obj)["__call__"]
    return [
        (name, obj)
        for name, obj in found.items()
        if callable(obj)
        and name not in OUTSIDE
        and not (
            inspect.isclass(obj)
            and issubclass(obj, tuple | BaseException | Warning)
        )
    ]


# What says "a number" in an annotation, written here by hand. The cases
# below are found with this list and not with msoaxon's own reading of the
# annotations (_checks._is_number), so that a kind of input which that
# reading misses is still tried: the two named tuples are settings of the
# models that are made of numbers, and it used to miss them.
NUMBER_TYPES = (float, int, np.ndarray)
NUMBER_TUPLES = (constants.TwoGateH, constants.HTau)
SEQUENCE_TYPES = (tuple, list, collections.abc.Sequence)


def says_numbers(hint):
    """Whether an annotation is of a number, or of a sequence of numbers."""
    if hint in NUMBER_TYPES or hint in NUMBER_TUPLES:
        return True
    members = typing.get_args(hint)
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        return bool not in members and any(map(says_numbers, members))
    return origin in SEQUENCE_TYPES and says_numbers(members[0])


def test_the_named_tuples_of_numbers_are_the_ones_listed():
    # a new named tuple of numbers in constants is a setting to try too
    found = {
        obj
        for obj in vars(constants).values()
        if inspect.isclass(obj)
        and issubclass(obj, tuple)
        and hasattr(obj, "_fields")
        and all(
            hint in NUMBER_TYPES or hint in NUMBER_TUPLES
            for hint in typing.get_type_hints(obj).values()
        )
    }
    assert found == set(NUMBER_TUPLES)


def numeric_cases():
    """(function name, function, its other arguments, a number of its)."""
    cases = []
    for name, fn in public_callables():
        parameters = inspect.signature(fn).parameters
        hints = typing.get_type_hints(fn)
        base = {
            p.name: OWN.get(name, {}).get(p.name, BASE.get(p.name))
            for p in parameters.values()
            if p.default is p.empty
            and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        }
        base.update(EXTRA.get(name, {}))
        for arg, p in parameters.items():
            hint = hints.get(arg, p.annotation)
            if arg[0] != "_" and arg != "self" and says_numbers(hint):
                cases.append(
                    pytest.param(fn, base, arg, hint, id=f"{name}-{arg}")
                )
    return [case for case in cases if case.id not in NOT_TRIED]


# soma_voltage's t0 alone takes False (tried below): a stored test gives it
NOT_TRIED = ("soma_voltage-t0",)
NUMERIC = numeric_cases()


def test_the_names_left_out_are_public_and_have_numbers():
    names = {name for module in SCOPE for name in vars(module)}
    names |= set(msoaxon.__all__)
    assert set(OUTSIDE) <= names
    assert not {case.id.split("-")[0] for case in NUMERIC} & set(OUTSIDE)


def test_the_numbers_of_the_public_functions_are_found():
    ids = {case.id for case in NUMERIC}
    assert len(ids) > 300
    assert {
        "Multi-v0",
        "Multi-node",
        "Two-tol",
        "run-amp",
        "run-t_end",
        "mso_axon-max_step",
        "two_cpt-r1",
        "membrane-v0",
        "membrane-soma_klt_scale",
        "get_params-tau_est",
        "with_dendrites-n_seg",
        "step_fires-amp",
        "passive_response-n_grid",
        "soma_impedance-amp",
        "coincidence_window-margin",
        "coincidence_window-epsg_tau",
        "coincident_threshold_curve-delays",
        "spike_sites-reference",
        "spike_sites-t",
        "spike_sites-x",
        "soma_voltage-x",
        "initiation_fractions-random_in",
        "batch-workers",
        "Event-g",
        "SynParams-gE",
        "Inhibition-g",
        "Relative-fraction",
        "PairSource-pre",
        "PairSource.__call__-delay",
        "PairSource.__call__-amp",
        "Fixed.__call__-amp",
        "current_event-amp",
        "epsc_train-amp",
        "ipsg-g",
        "fibre_events-g",
        "bilateral_events-delay",
        "event_syn-amp",
        "epsg_inv_peak-tau",
        "spike_indices-soma",
        "starts_at_rest-v0",
        "initial_state-v0",
        "sweep_x-epsg_pair_dt",
        "membrane-ih_two_gate",
        "get_params-ih_two_gate",
        "two_cpt-ih_two_gate",
    } <= ids
    # a flag is no number: these stay as they are
    assert (
        not {
            "membrane-rebalance_rest",
            "get_params-klt_to_m",
            "ap_amplitude-with_trace",
            "best_frequency-maximum",
            "with_dendrites-conserve_totals",
        }
        & ids
    )


def is_one_number(hint):
    """Whether an annotation is of one number, and of no sequence or array."""
    union = typing.get_origin(hint) in (types.UnionType, typing.Union)
    members = set(typing.get_args(hint)) if union else {hint}
    return members <= {float, int, types.NoneType, np.random.Generator}


class Items:
    """A sequence class of the caller's: items and a length, no more."""

    def __init__(self, items):
        self.items = list(items)

    def __getitem__(self, at):
        return self.items[at]

    def __len__(self):
        return len(self.items)


class Held:
    """Something NumPy can make an array of, and that cannot be iterated."""

    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)

    def __iter__(self):
        raise TypeError("no iteration")


class Once:
    """Numbers that can be read once: every reading uses the same iterator."""

    def __init__(self, items):
        self.left = iter(items)

    def __iter__(self):
        return self.left


class OwnList(list):
    """A list of the caller's own kind."""


class OwnTuple(tuple):
    """A tuple of the caller's own kind."""

    __slots__ = ()


# The holders in which a bool is refused for certain: a list, a tuple, an
# array, and what is made of these (a named tuple, a plain subclass), at
# any depth. Python's own set and deque are looked into as well.
HOLDERS = {
    "list": list,
    "tuple": tuple,
    "list subclass": OwnList,
    "tuple subclass": OwnTuple,
    "named tuple": lambda items: collections.namedtuple(
        "Held", [f"item{at}" for at in range(len(items))]
    )(*items),
    "deque": collections.deque,
    "array of objects": lambda items: np.array(list(items), dtype=object),
    "array of bools": lambda items: np.array([bool(i) for i in items]),
    "masked objects": lambda items: np.ma.array(
        list(items), mask=[type(i) is bool for i in items], dtype=object
    ),
    "record array": lambda items: np.array(
        [(bool(i),) for i in items], dtype=[("value", "?")]
    ),
}
# Any other holder (a UserList, a memoryview, an array.array, a sequence
# class or an iterator of the caller's) is converted by the function as it
# always was, and a bool in it is refused only where the function can see
# it in what it converted, without a second reading. The refusal is
# promised for numbers, lists, tuples and arrays; that every such holder
# still gives the values it gave is tests/test_holder_values.py.
OTHER_HOLDERS = {
    "UserList": collections.UserList,
    "sequence class": Items,
    "memoryview": lambda items: memoryview(np.array([float(i) for i in items])),
    "array giver": lambda items: Held([float(i) for i in items]),
    "iterator": iter,
    "one reading": Once,
}


def like(fn, base, arg):
    """Returns a valid sequence for fn's arg, to put a bool into."""
    default = inspect.signature(fn).parameters[arg].default
    if isinstance(default, tuple) and default:
        return default
    given = base.get(arg)
    if given is None or np.ndim(given) != 1:
        return (0.1, 0.18)  # (rise, decay) and the like
    return tuple(given)


BOOL_MESSAGE = r"{} must be (a number, not a bool|numbers, not bools), got "


@pytest.mark.parametrize(("fn", "base", "arg", "hint"), NUMERIC)
@pytest.mark.parametrize("flag", [True, np.False_], ids=["True", "np.False_"])
def test_a_bool_is_refused_where_a_number_is_expected(
    fn, base, arg, hint, flag, no_run
):
    given = flag
    if not is_one_number(hint) and hint is not np.ndarray:
        given = (flag, *like(fn, base, arg)[1:])
    with pytest.raises(TypeError, match="^" + BOOL_MESSAGE.format(arg)) as e:
        fn(**{**base, arg: given})
    assert repr(flag) in str(e.value)


SEQUENCES = [case for case in NUMERIC if not is_one_number(case.values[3])]


@pytest.mark.parametrize(("fn", "base", "arg", "hint"), SEQUENCES)
@pytest.mark.parametrize("holder", HOLDERS)
@pytest.mark.parametrize("at", [0, -1], ids=["first", "last"])
def test_a_bool_is_refused_in_whatever_holds_the_numbers(
    fn, base, arg, hint, holder, at, no_run
):
    items = list(like(fn, base, arg))
    items[at] = True
    with pytest.raises(TypeError, match="^" + BOOL_MESSAGE.format(arg)):
        fn(**{**base, arg: HOLDERS[holder](items)})


def outcome(call):
    """What a call does: "run", "returned", or the error it raises."""
    try:
        call()
    except RunReachedError:
        return "run"
    except Exception as error:  # noqa: BLE001  (any refusal is an outcome)
        return error
    return "returned"


FUNCTIONS = [case for case in SEQUENCES if not inspect.isclass(case.values[0])]


class Watched:
    """Numbers whose every reading is counted."""

    def __init__(self, items):
        self.items = list(items)
        self.readings = 0

    def __iter__(self):
        self.readings += 1
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, at):
        return self.items[at]


@pytest.mark.parametrize(("fn", "base", "arg", "hint"), SEQUENCES)
@pytest.mark.parametrize("holder", OTHER_HOLDERS)
def test_another_holder_is_left_to_the_function(
    fn, base, arg, hint, holder, monkeypatch
):
    # the check of the arguments, on its own: it gives the function every
    # other holder as it is, unread (what the function then makes of it is
    # the function's, as before: tests/test_holder_values.py)
    given = OTHER_HOLDERS[holder](like(fn, base, arg))
    watched = Watched(like(fn, base, arg))
    seen = {}

    def body(*args, **kw):
        seen.update(inspect.signature(fn).bind(*args, **kw).arguments)
        raise RunReachedError

    numbers = getattr(fn, "msoaxon_numbers", None)
    if numbers is None or inspect.isclass(fn):
        # a class, or a function that checks in its own body: the look alone
        _checks.refuse_bool(arg, given)
        _checks.refuse_bool(arg, watched)
    else:
        _checks.refuse_bools(numbers, (), {arg: given, "other": watched})
        _checks.refuse_bools(numbers, (), {arg: watched})
    assert watched.readings == 0
    if holder in ("iterator", "one reading"):
        assert list(given) == list(like(fn, base, arg))  # still whole


def test_there_are_sequences_among_the_numbers():
    ids = {case.id for case in SEQUENCES}
    assert len(ids) > 40
    assert {
        "coincident_threshold_curve-delays",
        "PairSource-pre",
        "PairSource-tau",
        "Event-tau",
        "ipsg-tau",
        "spike_sites-x",
        "soma_voltage-t",
        "best_frequency-freqs",
        "threshold_curve_width-thresholds",
        "bilateral_events-nodes",
    } <= ids


# These are written by hand, call by call: (the call, the argument, its
# function).
X45 = np.full((10, 45), -68.0)
BY_HAND = [
    (lambda: Multi(v0=True), "v0", "Multi"),
    (lambda: Multi(node=np.True_), "node", "Multi"),
    (lambda: Multi(tol=False), "tol", "Multi"),
    (lambda: Two(v0=np.False_), "v0", "Two"),
    (lambda: Two(node=True), "node", "Two"),
    (lambda: Two(tol=True), "tol", "Two"),
    (
        lambda: msoaxon.run(Two(), "step", True, 10.0, 100.0, 12.0),
        "start",
        "msoaxon.run",
    ),
    (
        lambda: msoaxon.run(Two(), "step", 5.0, True, 100.0, 12.0),
        "stop",
        "msoaxon.run",
    ),
    (
        lambda: msoaxon.run(Multi(), "step", 5.0, 10.0, True, 12.0),
        "amp",
        "msoaxon.run",
    ),
    (
        lambda: msoaxon.run(Multi(), "step", 5.0, 10.0, 100.0, True),
        "t_end",
        "msoaxon.run",
    ),
    (
        lambda: msoaxon.run(Multi(), *RUN, input_node=True),
        "input_node",
        "msoaxon.run",
    ),
    # a keyword that run hands to the model is run's, as the caller sees it
    (
        lambda: msoaxon.run(Two(), *RUN, max_step=True),
        "max_step",
        "msoaxon.run",
    ),
    (
        lambda: msoaxon.run(Multi(), *RUN, stop_on_spike=True),
        "stop_on_spike",
        "msoaxon.run",
    ),
    (
        lambda: msoaxon.two_cpt(
            "step",
            5.0,
            10.0,
            100.0,
            3,
            "active-full",
            12.0,
            -68.0,
            1,
            max_step=True,
        ),  # fmt: skip
        "max_step",
        "two_cpt",
    ),
    (lambda: synaptic.current_event(5.0, True), "amp", "current_event"),
    (lambda: synaptic.current_event(True, 1.0), "t", "current_event"),
    (lambda: synaptic.epsc_train(2, 100, True), "amp", "epsc_train"),
    (lambda: synaptic.epsc_train(2, True, 1.0), "rate", "epsc_train"),
    (lambda: synaptic.epsc_train(2, 100, 1.0, t0=True), "t0", "epsc_train"),
    (
        lambda: synaptic.PairSource()(True, 1.0),
        "delay",
        "PairSource.__call__",
    ),
    (
        lambda: synaptic.PairSource()(0.1, np.True_),
        "amp",
        "PairSource.__call__",
    ),
    (
        lambda: synaptic.Fixed((Event(5.0),))(0.0, True),
        "amp",
        "Fixed.__call__",
    ),
    (lambda: synaptic.ipsg(True), "t", "ipsg"),
    # an iterator is read by ipsg, and the Event checks what it read
    (lambda: synaptic.ipsg(5.0, tau=(v for v in (True, 1.5))), "tau", "ipsg"),
    (
        lambda: synaptic.event_syn(synaptic.PairSource(), True, 1.0, 20.0),
        "delay",
        "event_syn",
    ),
    (lambda: synaptic.fibre_events(2, 1, g=True), "g", "fibre_events"),
    (
        lambda: synaptic.bilateral_events(True, 1),
        "delay",
        "bilateral_events",
    ),
    (
        lambda: synaptic.bilateral_events(0.1, 1, jitter=True),
        "jitter",
        "fibre_events",
    ),
    (lambda: synaptic.epsg_inv_peak((True, 0.18)), "tau", "epsg_inv_peak"),
    (lambda: spiking.matlab_round(True), "x", "matlab_round"),
    (lambda: multi.starts_at_rest(True, None), "v0", "starts_at_rest"),
    (lambda: Two(params={"r1": True}), "r1", "Two"),
    (
        lambda: Multi(membrane={"soma_klt_scale": np.True_}),
        "soma_klt_scale",
        "Multi",
    ),
    (
        lambda: coincidence.coincident_threshold(Two(), max_step=True),
        "max_step",
        "coincident_threshold",
    ),
    (
        lambda: msoaxon.mso_axon(
            "step", 5.0, 10.0, True, 3, "active-full", 12.0, -68.0, 1
        ),
        "I",
        "mso_axon",
    ),
    (
        lambda: msoaxon.two_cpt(
            "step", 5.0, 10.0, 100.0, 3, "active-full", 12.0, True, 1
        ),
        "v0",
        "two_cpt",
    ),
    (lambda: multi.membrane(True), "v0", "membrane"),
    (
        lambda: multi.membrane(-68.0, soma_klt_scale=True),
        "soma_klt_scale",
        "membrane",
    ),
    (lambda: multi.with_dendrites(n_seg=True), "n_seg", "with_dendrites"),
    (lambda: Event(True), "t", "Event"),
    (lambda: Event(5.0, g=np.True_), "g", "Event"),
    (lambda: msoaxon.SynParams(gE=True), "gE", "SynParams"),
    (lambda: synaptic.Inhibition(g=True), "g", "Inhibition"),
    (lambda: synaptic.PairSource(start=True), "start", "PairSource"),
    (lambda: synaptic.PairSource(tau=(True, 0.18)), "tau", "PairSource"),
    (lambda: synaptic.PairSource(pre=((True, 1.0),)), "pre", "PairSource"),
    (
        lambda: synaptic.PairSource(pre=[[0.5, 1.0], [1.0, np.True_]]),
        "pre",
        "PairSource",
    ),
    (lambda: coincidence.Relative(True), "fraction", "Relative"),
    (lambda: somatic.step_fires(Two(), True), "amp", "step_fires"),
    (
        lambda: measure.passive_response(Two(), amp=True),
        "amp",
        "passive_response",
    ),
    (
        lambda: measure.passive_response(Two(), n_grid=True),
        "n_grid",
        "passive_response",
    ),
    (lambda: resonance.soma_impedance(Two(), True), "f", "soma_impedance"),
    (
        lambda: resonance.soma_impedance(Two(), 300.0, amp=True),
        "amp",
        "soma_impedance",
    ),
    (
        lambda: coincidence.coincidence_window(Two(), True),
        "margin",
        "coincidence_window",
    ),
    (
        lambda: coincidence.coincidence_window(
            Two(), 0.1, epsg_tau=[0.1, True]
        ),
        "epsg_tau",
        "coincidence_window",
    ),
    (
        lambda: coincidence.coincident_threshold_curve(Two(), [0.0, True]),
        "delays",
        "coincident_threshold_curve",
    ),
    (
        lambda: coincidence.coincident_threshold_curve(
            Two(), np.array([True], dtype=object), workers=1
        ),
        "delays",
        "coincident_threshold_curve",
    ),
    (
        lambda: coincidence.coincident_threshold_curve(
            Two(), np.array([0.0, 0.1, np.False_], dtype=object), workers=1
        ),
        "delays",
        "coincident_threshold_curve",
    ),
    (
        lambda: initiation.spike_sites(T, X45, reference=True),
        "reference",
        "spike_sites",
    ),
    (lambda: initiation.spike_sites(T, X45, rise=True), "rise", "spike_sites"),
    (
        lambda: measure.soma_voltage(T, X45, True, 0.0, 1.0, 0.1),
        "v0",
        "soma_voltage",
    ),
    (
        lambda: measure.soma_voltage(T, X45, -68.0, True, 1.0, 0.1),
        "t0",
        "soma_voltage",
    ),
    (
        lambda: measure.soma_voltage(T, X45, -68.0, 0.0, True, 0.1),
        "t1",
        "soma_voltage",
    ),
    (
        lambda: measure.soma_voltage(T, X45, -68.0, 0.0, 1.0, True),
        "dt",
        "soma_voltage",
    ),
]


@pytest.mark.parametrize(
    ("call", "arg", "where"),
    BY_HAND,
    ids=[f"{where}-{arg}-{at}" for at, (_, arg, where) in enumerate(BY_HAND)],
)
def test_a_bool_is_refused_in_the_calls_written_by_hand(
    call, arg, where, no_run
):
    with pytest.raises(TypeError) as e:
        call()
    text = str(e.value)
    assert text.startswith(f"{arg} must be a number, not a bool, got "), text
    assert text.endswith(f" ({arg} of {where}())"), text


class Millivolts(float):
    """A float of the caller's own kind."""


class Site(enum.IntEnum):
    NODE = 3


def test_a_number_of_another_kind_is_still_a_number():
    assert Multi(v0=Millivolts(-60.0)).v0 == -60.0
    assert Two(v0=np.float64(-60.0)).v0 == -60.0
    assert Two(v0=np.float32(-60.0)).v0 == -60.0
    assert Multi(node=np.int64(3)).node == 3
    assert Multi(node=Site.NODE).node == 3
    assert Event(Millivolts(5.0), g=np.float64(2.0)).g == 2.0
    assert synaptic.PairSource(pre=((0.5, 1.0), (1.0, np.float64(2.0)))).pre


def test_a_0_d_array_of_a_number_is_a_number(no_run):
    assert Multi(node=np.array(3)).node == 3
    assert Two(v0=np.array(-60.0)).v0 == -60.0
    with pytest.raises(RunReachedError):
        msoaxon.run(Two(), "step", 5.0, 10.0, np.array(100.0), 12.0)
    with pytest.raises(RunReachedError):
        somatic.step_fires(Two(), np.array(100.0))


def test_numbers_in_an_array_of_objects_or_nested_are_taken(no_run):
    with pytest.raises(RunReachedError):
        coincidence.coincident_threshold_curve(
            Two(), np.array([0.0, 0.1], dtype=object), workers=1
        )
    with pytest.raises(RunReachedError):
        coincidence.coincident_threshold_curve(
            Two(), [0.0, np.float64(0.1)], workers=1
        )
    source = synaptic.PairSource(pre=[[0.5, 1.0], [1.0, 2]])
    assert len(source(0.1, 10.0)) == 4


def test_none_is_still_taken_where_it_is_the_default(no_run):
    assert Multi(morph=None).morph is None
    assert synaptic.PairSource(node2=None, inh=None).node2 is None
    assert initiation.spike_sites(T, X45, None, reference=None) == []
    with pytest.raises(RunReachedError):
        msoaxon.run(Multi(), *RUN, max_step=None)
    with pytest.raises(RunReachedError):
        msoaxon.run(Multi(), *RUN, input_node2=None)
    for model in (msoaxon.mso_axon, msoaxon.two_cpt):
        with pytest.raises(RunReachedError):
            model(
                "step", 5.0, 10.0, 100.0, 3, "active-full", 12.0, -68.0, 1,
                tol=None,
            )  # fmt: skip
    with pytest.raises(RunReachedError):
        coincidence.coincidence_window(Two(), 0.1, threshold0=None)


def test_a_two_needs_a_number_for_max_step(no_run):
    with pytest.raises(ValueError) as e:
        msoaxon.run(Two(), "step", 0, 1, 100, 0.1, max_step=None)
    text = (
        "max_step must be a number, got None: a Two has no default step "
        "taken from t_end. Leave it out for 0.1 ms"
    )
    # the function the caller used, not the one that found it
    assert str(e.value) == f"{text} (max_step of msoaxon.run())"
    with pytest.raises(ValueError) as e:
        msoaxon.two_cpt(
            "step", 0, 1, 100, 3, "active-full", 0.1, -68.0, 1, max_step=None
        )
    assert str(e.value) == f"{text} (max_step of two_cpt())"


# --- which annotations are read ----------------------------------------------


def test_the_annotation_forms_that_are_read():
    def fn(  # noqa: PLR0913
        a: "float",
        b: "int | None" = None,
        c: tuple[tuple[float, float], ...] = (),
        d: "typing.Sequence[float]" = (),
        e: typing.Optional[int] = None,  # noqa: UP045
        f: np.ndarray | float | None = None,
        *,
        g: float = 0.0,
        h: bool = False,
        i: "bool | float" = 0.0,
        j: typing.Any = None,
        k=None,
        m: np.ndarray | None = None,
        n: tuple = (),
        o: str = "",
        _p: float = 0.0,
    ):
        return a

    numbers = _checks.numeric_arguments(fn, "here")
    assert numbers.where == "here"
    assert numbers.names == ("a", "b", "c", "d", "e", "f")
    assert numbers.numeric == {"a", "b", "c", "d", "e", "f", "g", "m"}
    assert numbers.takes >= {"a", "h", "k", "_p"} and not numbers.open
    with pytest.raises(TypeError, match=r"c must be .* \(c of here\(\)\)"):
        _checks.refuse_bools(numbers, (1.0, None, ((0.0, True),)), {})
    with pytest.raises(TypeError, match=r"g must be .* \(g of here\(\)\)"):
        _checks.refuse_bools(numbers, (1.0,), {"g": np.True_})
    with pytest.raises(TypeError, match=r"m must be numbers, not bools"):
        _checks.refuse_bools(numbers, (1.0,), {"m": np.array([True])})
    # Any, no annotation, a bare tuple: not said to be numbers
    _checks.refuse_bools(
        numbers, (1.0,), {"h": True, "i": True, "j": True, "k": True}
    )
    # it only looks: an iterator is left whole for the function
    left = iter([(0.0, True)])
    assert _checks.refuse_bools(numbers, (1.0, None, left), {}) is None
    assert list(left) == [(0.0, True)]


class Labelled(typing.NamedTuple):
    """A named tuple with a field that is no number."""

    name: str
    value: float


def test_a_named_tuple_of_numbers_is_read_as_numbers():
    def fn(
        gate: constants.TwoGateH | None = None,
        tau: constants.HTau | None = None,
        other: Labelled | None = None,
        flags: tuple[bool, ...] = (),
    ):
        return gate

    # one field that is no number, and nothing says that the rest are
    assert _checks.numeric_arguments(fn).numeric == {"gate", "tau"}


def test_an_annotation_that_cannot_be_resolved_reads_as_no_number():
    def fn(a: "NoSuchName", b: float = 0.0):  # noqa: F821
        return a

    assert _checks.numeric_arguments(fn).numeric == {"b"}


def test_every_public_annotation_is_one_of_the_forms_read():
    unread = set()
    for name, fn in public_callables():
        hints = typing.get_type_hints(fn)  # every one resolves
        for arg, p in inspect.signature(fn).parameters.items():
            if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL) or arg == "self":
                continue
            assert arg in hints, f"{name}({arg}) has no annotation"
            if hints[arg] in (typing.Any, tuple, list):
                unread.add(f"{name}-{arg}")
    # these say nothing of numbers, and each has a check of its own
    assert unread == {
        "Multi-membrane",
        "Two-params",
        "SynParams-epsg_tau",
        "epsg_near-rise",
        "epsg_near-decay",
        "epsg_floor-rise",
        "epsg_floor-decay",
    }


@pytest.mark.parametrize(
    ("call", "arg"),
    [
        # a cell keeps its keywords for the builder, which a run calls
        (
            lambda: msoaxon.run(Multi(membrane={"soma_klt_scale": True}), *RUN),
            "soma_klt_scale",
        ),
        (lambda: msoaxon.run(Two(params={"r1": np.True_}), *RUN), "r1"),
        (lambda: msoaxon.SynParams(epsg_tau=(True, 0.18)), "epsg_tau"),
        (lambda: msoaxon.SynParams(epsg_tau=(0.1, np.False_)), "epsg_tau"),
    ],
    ids=["membrane", "params", "rise", "decay"],
)
def test_the_arguments_that_no_annotation_covers_have_their_own_check(
    call, arg, no_run
):
    with pytest.raises(TypeError, match=f"{arg} must be a number, not a bool"):
        call()


# --- by hand: every holder of numbers, and arrays of bools as a run ----------

Pre = collections.namedtuple("Pre", ["dt", "g"])
CURVE = coincidence.coincident_threshold_curve


@pytest.mark.parametrize(
    "delays",
    [
        collections.deque([True]),
        collections.deque([0.0, False]),
        OwnList([True]),
        OwnTuple([0.0, True]),
        Pre(0.0, True),
        {True},
        frozenset({0.5, True}),
        [[0.0, True]],
        [collections.deque([True])],
        np.array([True]),
        np.array([[0.0, True]], dtype=object),
        np.ma.array([True, False]),
    ],
    ids=lambda d: type(d).__name__,
)
def test_delays_with_a_bool_never_reach_a_run(delays, no_run):
    # UserList([True]) gave the threshold at a delay of 1 ms: [95.515]
    with pytest.raises(TypeError, match=BOOL_MESSAGE.format("delays")) as e:
        CURVE(Two(), delays, workers=1)
    assert str(e.value).endswith(" (delays of coincident_threshold_curve())")


@pytest.mark.parametrize(
    "delays",
    [
        collections.UserList([0.0, 0.1]),
        collections.deque([0.0, 0.1]),
        OwnList([0.0, 0.1]),
        OwnTuple([0.0, 0.1]),
        Pre(0.0, 0.1),
        range(2),
        np.array([0, 1]),
        np.array([0.0, 0.1], dtype=np.float32),
    ],
    ids=lambda d: type(d).__name__,
)
def test_delays_without_a_bool_reach_the_runs(delays, no_run):
    with pytest.raises(RunReachedError):
        CURVE(Two(), delays, workers=1)


@pytest.mark.parametrize(
    "pre",
    [
        (Pre(True, 1.0),),
        [Pre(0.5, np.True_)],
        collections.deque([(0.5, True)]),
        (OwnList([0.5, 1.0]), OwnList([1.0, True])),
        np.array([[0.5, True]], dtype=object),
    ],
    ids=["named", "named in list", "deque", "lists", "objects"],
)
def test_a_pre_pulse_with_a_bool_is_refused_whatever_holds_it(pre):
    with pytest.raises(TypeError) as e:
        synaptic.PairSource(pre=pre)
    assert str(e.value).startswith("pre must be a number, not a bool, got ")
    assert str(e.value).endswith(" (pre of PairSource())")


def test_a_pre_pulse_in_a_named_tuple_is_taken():
    source = synaptic.PairSource(pre=(Pre(0.5, 1.0), Pre(1.0, 2.0)))
    assert [e.g for e in source(0.1, 10.0)] == [1.0, 2.0, 10.0, 10.0]


class Untouchable:
    """One number that fails if anything but float() is asked of it."""

    value = 2.0

    @classmethod
    def of(cls, value):
        number = cls()
        number.value = value
        return number

    def __float__(self):
        return self.value

    def __iter__(self):
        raise AssertionError("a number was iterated")

    def __len__(self):
        raise AssertionError("a number was measured")

    def __getitem__(self, at):
        raise AssertionError("a number was indexed")

    def __bool__(self):
        raise AssertionError("a number was asked for its truth")


def test_looking_for_a_bool_reads_nothing():
    # the look runs no code of the caller's: an iterator is left whole, one
    # number is not iterated, and a class of the caller's is not read
    for value in ("True", b"\x01", range(2), {"a": True}, iter([True])):
        _checks.refuse_bool("value", value)
    left = iter([True, 2.0])
    _checks.refuse_bool("value", left)
    _checks.all_finite("value", left)
    assert list(left) == [True, 2.0]
    for value in (
        Untouchable(),
        Once([True]),
        Held([True]),
        Items([True]),
        collections.UserList([True]),
        memoryview(np.array([True])),
    ):
        _checks.refuse_bool("value", value)
        _checks.all_finite("value", value)


def test_a_number_with_only_float_runs_as_before():
    # this gave "scalar has no components": the check iterated the amp
    t, x = msoaxon.run(Two(), "step", 0.0, 1.0, Untouchable(), 0.1)
    same = msoaxon.run(Two(), "step", 0.0, 1.0, 2.0, 0.1)
    assert np.array_equal(t, same[0]) and np.array_equal(x, same[1])


def test_what_is_not_finite_is_looked_for_as_a_bool_is():
    # all_finite: one number, an array (under a mask too), and Python's
    # own containers at any depth; nothing else is read
    for fine in (
        1.0,
        3,
        None,
        "nan",
        np.float32(2.0),
        [1.0, (2.0, [3])],
        np.array([[1.0, 2.0]]),
        np.array([1, 2]),
        np.array([1.0, "a"], dtype=object),
        10**400,
    ):
        _checks.all_finite("value", fine)
    for bad in (
        NAN,
        INF,
        -INF,
        np.float32("nan"),
        np.array(INF),
        [1.0, (2.0, [NAN])],
        collections.deque([INF]),
        np.array([[1.0, NAN]]),
        np.array([1.0, NAN], dtype=np.float32),
        np.array([1.0, INF], dtype=object),
        np.ma.array([1.0, NAN], mask=[False, True]),
        np.array([complex(NAN, 0.0)]),
    ):
        with pytest.raises(ValueError, match="^value must be finite, got "):
            _checks.all_finite("value", bad)
    with pytest.raises(ValueError, match=r"got nan \(value of fn\(\)\)$"):
        _checks.all_finite("value", [NAN], "fn")


def test_a_container_that_contains_itself_is_refused_by_name():
    # these gave RecursionError
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="soma must not contain itself") as e:
        spiking.spike_indices(cyclic, [0], 1)
    assert str(e.value).endswith(" (soma of spike_indices())")
    array = np.empty(1, object)
    array[0] = array
    with pytest.raises(ValueError, match="pre must not contain itself") as e:
        synaptic.PairSource(pre=array)
    assert str(e.value).endswith(" (pre of PairSource())")
    with pytest.raises(ValueError, match="ih_tau_fit") as e:
        Two(params={"ih_tau_fit": cyclic})
    assert "must not contain itself" in str(e.value)
    deep = [1.0]
    for _ in range(100):
        deep = [deep]
    with pytest.raises(ValueError, match="nested more than 64 deep"):
        _checks.refuse_bool("value", deep)


# --- the third review: valid calls that the check had changed ---------------


def test_pre_pulses_that_can_be_read_once_are_still_given():
    # the check read them first, and the source then had none
    source = synaptic.PairSource(pre=Once([(-0.5, 37.0)]))
    assert [(e.t, e.g) for e in source(0.1, 10.0)] == [
        (4.5, 37.0),
        (5.0, 10.0),
        (5.1, 10.0),
    ]


def test_time_constants_that_can_be_read_once_are_still_given():
    assert synaptic.ipsg(1.0, tau=Once([0.2, 1.5])).tau == (0.2, 1.5)
    assert synaptic.current_event(1.0, 2.0, tau=iter([0.2, 1.5])).tau == (
        0.2,
        1.5,
    )
    train = synaptic.epsc_train(3, 100.0, 2.0, tau=Once([0.2, 1.5]))
    assert [e.tau for e in train] == [(0.2, 1.5)] * 3
    assert synaptic.epsg_inv_peak(iter([0.2, 1.5])) == synaptic.epsg_inv_peak(
        (0.2, 1.5)
    )
    # an array's numbers stay NumPy's, as they were
    tau = synaptic.ipsg(1.0, tau=(x for x in np.array([1.0, 2.0]))).tau
    assert [type(x) for x in tau] == [np.float64, np.float64]


def test_what_gives_its_own_array_is_not_iterated():
    # a data frame iterates over its column names; np.asarray is its values
    class Frame(Held):
        def __iter__(self):
            return iter(("soma", "axon"))

    marks = spiking.spiking(Frame([[0.0, 1.0], [1.0, 1.0]]), 0.5, "two")
    assert marks.tolist() == [[0.0, 1.0], [0.0, 0.0]]
    with pytest.raises(TypeError, match="x must be numbers, not bools"):
        spiking.spiking(Frame([[False, True], [True, True]]), 0.5, "two")


# --- the third review: bools that still reached a calculation ---------------

GATE = constants.IH_TWO_GATE_KHURANA_2011
BOOL_GATES = [
    GATE._replace(fast_share=True),
    GATE._replace(fast_share=np.True_),
    GATE._replace(fast=GATE.fast._replace(a=True)),
    GATE._replace(slow=GATE.slow._replace(k_b=np.False_)),
    (True, tuple(GATE.fast), tuple(GATE.slow)),
    [0.5, list(GATE.fast), [*GATE.slow[:-1], True]],
]


@pytest.mark.parametrize("gate", BOOL_GATES, ids=range(len(BOOL_GATES)))
@pytest.mark.parametrize(
    ("call", "where"),
    [
        (lambda g: multi.membrane(-68.0, ih_two_gate=g), "membrane"),
        (
            lambda g: two.get_params(-68.0, 3, 1, "active-full", ih_two_gate=g),
            "get_params",
        ),
        (lambda g: Two(params={"ih_two_gate": g}), "Two"),
        (lambda g: Multi(membrane={"ih_two_gate": g}), "Multi"),
        (lambda g: msoaxon.two_cpt(*RUN[:4], ih_two_gate=g), "two_cpt"),
        (
            lambda g: constants.two_gate_h(
                g, constants.IH_TAU_DORSAL_BAUMANN_2013
            ),
            "",
        ),
    ],
    ids=["membrane", "get_params", "Two", "Multi", "two_cpt", "constants"],
)
def test_a_bool_in_the_two_gate_setting_is_refused(gate, call, where, no_run):
    # fast_share=True was a share of 1.0, in both models
    with pytest.raises(TypeError) as e:
        call(gate)
    text = str(e.value)
    assert text.startswith("ih_two_gate must be a number, not a bool, got ")
    if where:
        assert text.endswith(f" (ih_two_gate of {where}())"), text


def test_the_two_gate_setting_itself_is_taken(no_run):
    assert multi.membrane(-68.0, ih_two_gate=GATE) is not None
    plain = (GATE.fast_share, tuple(GATE.fast), list(GATE.slow))
    assert (
        constants.two_gate_h(plain, constants.IH_TAU_DORSAL_BAUMANN_2013)
        == GATE
    )
    with pytest.raises(RunReachedError):
        msoaxon.run(Two(params={"ih_two_gate": GATE}), *RUN)


@pytest.mark.parametrize(
    "call",
    [
        lambda fit: Two(params={"ih_tau_fit": fit}),
        lambda fit: Multi(membrane={"ih_tau_fit": fit}),
        lambda fit: multi.membrane(-68.0, ih_tau_fit=fit),
        lambda fit: two.get_params(-68.0, 3, 1, "active-full", ih_tau_fit=fit),
        lambda fit: constants.gate_fits(4.0, fit),
    ],
    ids=["Two", "Multi", "membrane", "get_params", "constants"],
)
@pytest.mark.parametrize("holder", ["iterator", "generator", "list"])
def test_a_bool_in_a_fit_that_is_read_once_is_refused(call, holder):
    # a generator with True gave the coefficient 1.0
    make = {
        "iterator": iter,
        "generator": lambda items: (item for item in items),
        "list": list,
    }[holder]
    with pytest.raises(TypeError, match="ih_tau_fit must be a number, not a"):
        call(make([True, 2.0, 3.0, 4.0]))
    call(make(list(constants.IH_TAU_DORSAL_BAUMANN_2013)))


def test_a_curve_of_the_axon_with_a_bool_is_refused():
    with pytest.raises(TypeError, match="ih_axon_curve must be a number"):
        constants.h_axon_curve(iter([True, 8.0]))
    assert constants.h_axon_curve(iter([-80.0, 8.0])) == (-80.0, 8.0)


@pytest.mark.parametrize(
    "pre",
    [
        iter([(True, 2.0)]),
        ((dt, 2.0) for dt in [True]),
        Once([(0.5, np.True_)]),
        {(True, 2.0): 0},
        [iter([True, 2.0])],
    ],
    ids=["iterator", "generator", "one reading", "dict", "inner iterator"],
)
def test_a_pre_pulse_read_at_the_call_is_checked_at_the_call(pre):
    # nothing reads these when the source is made; the event was at 6 ms
    source = synaptic.PairSource(pre=pre)
    with pytest.raises(TypeError) as e:
        source(0.0, 1.0)
    assert str(e.value).startswith("pre must be a number, not a bool, got ")
    assert str(e.value).endswith(" (pre of PairSource())")


def test_a_pre_pulse_changed_after_the_source_was_made_is_checked():
    pre = [[0.0, 2.0]]
    source = synaptic.PairSource(pre=pre)
    assert len(source(0.0, 1.0)) == 3
    pre[0][0] = True
    with pytest.raises(TypeError, match="pre must be a number, not a bool"):
        source(0.0, 1.0)


def test_time_constants_changed_after_the_source_was_made_are_checked():
    tau = [0.1, 0.18]
    source = synaptic.PairSource(tau=tau)
    assert len(source(0.0, 1.0)) == 2
    tau[0] = True
    with pytest.raises(TypeError, match="tau must be a number, not a bool"):
        source(0.0, 1.0)


@pytest.mark.parametrize(
    "event",
    [
        Event(5.0, tau=[0.1, 0.18]),
        Event(5.0, tau=Items([0.1, 0.18])),
    ],
    ids=["list", "sequence class"],
)
@CELLS
def test_an_events_numbers_are_checked_as_the_run_reads_them(
    cell, event, no_run
):
    syn = msoaxon.SynParams(t_end=12.0, events=(event,))
    with pytest.raises(RunReachedError):
        msoaxon.run(cell, "Events", 0.0, 10.0, 1.0, 12.0, syn=syn)
    holder = event.tau.items if isinstance(event.tau, Items) else event.tau
    holder[0] = True
    try:
        with pytest.raises(TypeError, match=r"events\[0\]\.tau must be a num"):
            msoaxon.run(cell, "Events", 0.0, 10.0, 1.0, 12.0, syn=syn)
    finally:
        holder[0] = 0.1


def test_the_arrays_of_event_currents_are_checked():
    ev = dict(synaptic.event_arrays((Event(5.0),)))
    v = np.array([-68.0])
    assert synaptic.event_currents(5.2, v, ev, 1.0).shape == (1,)
    for key in ("t", "g", "rise", "decay", "inv_peak", "e_rev"):
        with pytest.raises(TypeError) as e:
            synaptic.event_currents(5.2, v, {**ev, key: np.array([True])}, 1.0)
        assert str(e.value).startswith(f"ev[{key!r}] must be numbers, not b")
        assert str(e.value).endswith(f" (ev[{key!r}] of event_currents())")
    with pytest.raises(TypeError, match="v must be numbers, not bools"):
        synaptic.event_currents(5.2, np.array([True]), ev, 1.0)
    for key in ("t", "g", "rise", "decay", "inv_peak", "e_rev"):
        for bad in (NAN, INF):
            with pytest.raises(ValueError, match="must be finite, got") as e:
                synaptic.event_currents(
                    5.2, v, {**ev, key: np.array([bad])}, 1.0
                )
            assert str(e.value).endswith(f" (ev[{key!r}] of event_currents())")
    with pytest.raises(ValueError, match="^v must be finite, got nan") as e:
        synaptic.event_currents(5.2, np.array([NAN]), ev, 1.0)
    assert str(e.value).endswith(" (v of event_currents())")


class OneLook(dict):
    """event_arrays' dict, each entry of which can be read once."""

    def __init__(self, entries, then=None):
        super().__init__(entries)
        self.read = set()
        self.then = then or {}

    def __getitem__(self, key):
        if key in self.read:
            if key in self.then:
                return self.then[key]
            raise AssertionError(f"{key} was read twice")
        self.read.add(key)
        return super().__getitem__(key)


def test_event_currents_reads_each_array_once_and_computes_from_it():
    # it read g to check it and again to compute: a dict that gave another
    # g the second time was checked on one and computed with the other
    ev = synaptic.event_arrays((Event(5.0, g=5.0),))
    v = np.array([-68.0])
    plain = synaptic.event_currents(5.2, v, ev, 1.0)
    assert synaptic.event_currents(5.2, v, OneLook(ev), 1.0) == plain
    other = OneLook(ev, {"g": np.array([True]), "t": np.array([NAN])})
    assert synaptic.event_currents(5.2, v, other, 1.0) == plain


@pytest.mark.parametrize("fn", [synaptic.epsg_near, synaptic.epsg_floor])
def test_the_two_helpers_of_the_waveform_refuse_a_bool(fn):
    # epsg_near(True, 0.18) was False, epsg_floor(True, 0.18) -0.18
    for given in ((True, 0.18), (0.1, np.True_), (np.array([True]), 0.18)):
        with pytest.raises(TypeError, match="(rise|decay) must be ") as e:
            fn(*given)
        assert str(e.value).endswith(f" of {fn.__name__}())")
    assert fn(0.1, 0.18) == fn(np.array([0.1]), np.array([0.18]))[0]


@pytest.mark.parametrize(
    ("call", "arg"),
    [
        (
            # not looked into, but refused in the array NumPy makes of it
            lambda: spiking.spiking(
                memoryview(np.zeros((2, 45), bool)), 1, "multi"
            ),
            "x",
        ),
        (
            lambda: spiking.spiking([Held([False, True])], 0.5, "two"),
            "x",
        ),
        (
            lambda: spiking.spike_indices(
                np.array([(True,), (False,)], dtype=[("b", "?")]), [1, 3], 1
            ),
            "soma",
        ),
        (
            lambda: spiking.spike_indices(
                np.ma.array([True, 0.0], mask=[True, False], dtype=object),
                [1.0, 2.0],
                0.5,
            ),
            "soma",
        ),
    ],
    ids=["memoryview", "array giver in a list", "record array", "masked"],
)
def test_bools_that_numpy_reads_without_a_loop_are_no_run(call, arg):
    with pytest.raises(TypeError, match="^" + BOOL_MESSAGE.format(arg)) as e:
        call()
    assert f" ({arg} of " in str(e.value)


def test_a_record_array_of_numbers_is_not_looked_into_further():
    # only its bools are refused: what NumPy then makes of it is NumPy's
    record = np.array([(1.0,), (2.0,)], dtype=[("v", "f8")])
    _checks.refuse_bool("value", record)
    nested = np.array([((True,),)], dtype=[("a", [("b", "?")])])
    with pytest.raises(TypeError, match="value must be numbers, not bools"):
        _checks.refuse_bool("value", nested)
    sub = np.zeros(1, dtype=[("a", "?", (2,))])
    with pytest.raises(TypeError, match="value must be numbers, not bools"):
        _checks.refuse_bool("value", sub)


@pytest.mark.parametrize(
    ("call", "arg", "where"),
    [
        # these two gave [] and a trace of 1 mV
        (
            lambda: initiation.spike_sites(T2, np.ones((2, 45), bool)),
            "x",
            "spike_sites",
        ),
        (
            lambda: measure.soma_voltage(
                T2, np.ones((2, 45), bool), -68, False, 1
            ),
            "x",
            "soma_voltage",
        ),
        (
            lambda: initiation.spike_sites(
                np.array([False, True]), np.zeros((2, 45))
            ),
            "t",
            "spike_sites",
        ),
        (
            lambda: measure.soma_voltage(
                np.array([False, True]), np.zeros((2, 45)), -68, 0, 1
            ),
            "t",
            "soma_voltage",
        ),
        (
            lambda: initiation.spike_sites(
                T2, np.broadcast_to(np.ones((2, 1), bool), (2, 1000))
            ),
            "x",
            "spike_sites",
        ),
        (
            lambda: initiation.spike_sites(
                T2, np.zeros((2, 45)).astype(object) > 1
            ),
            "x",
            "spike_sites",
        ),
        (
            lambda: initiation.spike_sites(T2, [[True] * 45, [False] * 45]),
            "x",
            "spike_sites",
        ),
        (
            lambda: spiking.spiking(np.ones((2, 2), bool), 10.0, "two"),
            "x",
            "spiking",
        ),
        (
            lambda: spiking.spike_indices([0.0, 1.0], [True, False], 10.0),
            "axon",
            "spike_indices",
        ),
        (
            lambda: spiking.count_spikes(
                np.zeros(2), np.array([True, False]), 10.0
            ),
            "axon",
            "count_spikes",
        ),
    ],
    ids=[
        "sites x",
        "soma x",
        "sites t",
        "soma t",
        "broadcast",
        "from objects",
        "lists",
        "spiking",
        "indices",
        "count",
    ],
)
def test_an_array_of_bools_is_no_run(call, arg, where):
    with pytest.raises(TypeError) as e:
        call()
    text = str(e.value)
    assert text.startswith(f"{arg} must be numbers, not bools, got ") or (
        text.startswith(f"{arg} must be a number, not a bool, got ")
    )
    assert text.endswith(f" ({arg} of {where}())")


def test_a_run_of_whole_numbers_or_of_floats_is_still_read():
    for kind in (float, np.float32, int, np.int16):
        x = np.full((10, 45), -68, dtype=kind)
        assert initiation.spike_sites(T, x) == []
        assert len(measure.soma_voltage(T, x, -68, 0, 1, 0.1).t) == 10
    assert initiation.spike_sites(T.tolist(), np.full((10, 45), -68.0)) == []
    assert spiking.count_rising_edges(np.array([False, True, False])) == 1


@pytest.mark.parametrize(
    "amp",
    [
        np.float32(np.inf),
        np.float16(-np.inf),
        np.float64(np.nan),
        np.longdouble(np.inf),
        np.array(np.nan),
        np.array(np.inf, dtype=np.float32),
        Millivolts(np.inf),
        float("nan"),
        -np.inf,
    ],
    ids=repr,
)
def test_an_amp_that_is_not_finite_is_named_for_every_kind_of_number(
    amp, no_run
):
    # np.float32(inf) and a 0-d array said "I must be finite" and no more
    with pytest.raises(ValueError) as e:
        measure.passive_response(Two(), amp=amp)
    assert str(e.value) == (
        f"I must be finite, got {amp!r} (amp of passive_response())"
    )


@pytest.mark.parametrize(
    "amp", [np.float32(10.0), np.array(-10.0), np.int64(10), Millivolts(10.0)]
)
def test_a_finite_amp_of_any_kind_reaches_the_runs(amp, no_run):
    with pytest.raises(RunReachedError):
        measure.passive_response(Two(), amp=amp)


# --- the message names the function that the caller used ---------------------


@pytest.mark.parametrize(
    ("call", "end"),
    [
        (
            lambda: msoaxon.run(Two(), *RUN, stop_on_spike=-1.0),
            "(stop_on_spike of msoaxon.run())",
        ),
        (
            lambda: msoaxon.run(Multi(), *RUN, stop_on_spike=-1.0),
            "(stop_on_spike of msoaxon.run())",
        ),
        (
            lambda: msoaxon.two_cpt(
                "step",
                5.0,
                10.0,
                100.0,
                3,
                "active-full",
                12.0,
                -68.0,
                1,
                stop_on_spike=-1.0,
            ),  # fmt: skip
            "(stop_on_spike of two_cpt())",
        ),
        (
            lambda: coincidence.prepulse_coincident_thresholds(
                Two(), g_pre=-37.0, workers=1
            ),
            "(g_pre of prepulse_coincident_thresholds())",
        ),
        (
            lambda: coincidence.coincidence_window(Two(), 1e-9),
            "(margin of coincidence_window())",
        ),
        (
            lambda: measure.passive_response(Two(), n_grid=399),
            "(n_grid of passive_response())",
        ),
        (
            lambda: msoaxon.run(Two(), "step", 0, 1, 100, 0.1, max_step=None),
            "(max_step of msoaxon.run())",
        ),
        (
            lambda: coincidence.coincident_threshold(Two(params={"r1": True})),
            "(r1 of Two())",
        ),
        (
            lambda: msoaxon.run(Two(), *RUN, r1=True),
            "(r1 of msoaxon.run())",
        ),
        (
            lambda: coincidence.coincident_threshold(Two(), max_step=True),
            "(max_step of coincident_threshold())",
        ),
    ],
    ids=[
        "stop two",
        "stop multi",
        "stop model",
        "g_pre",
        "margin",
        "n_grid",
        "max_step None",
        "params",
        "r1",
        "max_step",
    ],
)
def test_a_refusal_names_the_function_that_the_caller_used(call, end, no_run):
    with pytest.raises((TypeError, ValueError)) as e:
        call()
    assert str(e.value).endswith(" " + end), str(e.value)
    assert "two_cpt" not in end or "two_cpt" in str(e.value)
    assert str(e.value).count("(") == str(e.value).count(")")


def later(**fields):
    """A SynParams with fields set after it was made."""
    syn = msoaxon.SynParams(t_end=12.0)
    for name, value in fields.items():
        setattr(syn, name, value)
    return syn


@CELLS
@pytest.mark.parametrize(
    ("stim", "field"),
    [
        ("Synaptic", "gE"),
        ("Synaptic", "freq"),
        ("Synaptic", "t_end"),
        ("Synaptic", "random_in"),
        ("EPSG", "VsynE"),
        ("EPSGpair", "diff"),
        ("sine", "f"),
        ("step", "gE"),
    ],
)
def test_a_bool_set_on_a_synparams_later_is_refused_by_the_run(
    cell, stim, field, no_run
):
    # VsynE with an EPSG and diff with a pair ran: a run looked only at
    # the fields that it thought its stimulus read
    with pytest.raises(TypeError) as e:
        msoaxon.run(
            cell, stim, 5.0, 10.0, 1.0, 12.0, syn=later(**{field: True})
        )
    # t_end of SynParams, and not the t_end that run takes itself
    assert str(e.value) == (
        f"{field} must be a number, not a bool, got True "
        f"({field} of SynParams())"
    )


def test_an_error_about_another_name_keeps_its_function():
    # name_caller changes the function only where the name is its own
    error = _checks.fault(ValueError, "g must be >= 0, got -1", "g", "Event")
    numbers = _checks.numeric_arguments(lambda a, b=1.0: a, "outer")
    _checks.name_caller(error, numbers)
    assert str(error) == "g must be >= 0, got -1 (g of Event())"
    error = _checks.fault(ValueError, "b must be >= 0, got -1", "b", "inner")
    _checks.name_caller(error, numbers)
    assert str(error) == "b must be >= 0, got -1 (b of outer())"
    # an error that no fault() made is named by its first word
    plain = ValueError("b must be >= 0")
    _checks.name_caller(plain, numbers)
    assert str(plain) == "b must be >= 0 (b of outer())"
    _checks.name_caller(plain, _checks.numeric_arguments(lambda b: b, "top"))
    assert str(plain) == "b must be >= 0 (b of top())"
    needs = ValueError("b needs a number")
    _checks.name_caller(needs, numbers)
    assert str(needs) == "b needs a number (b of outer())"
    for text in ("c must be >= 0", "b has no number", "b"):
        other = ValueError(text)
        _checks.name_caller(other, numbers)
        assert str(other) == text
    field = ValueError("b.t must be finite, got nan")
    _checks.name_caller(field, numbers)
    assert str(field) == "b.t must be finite, got nan (b.t of outer())"
    # an input class's error keeps the class
    own = _checks.fault(ValueError, "b must be >= 0", "b", "Inner")
    _checks.settle(own)
    _checks.name_caller(own, numbers)
    assert str(own) == "b must be >= 0 (b of Inner())"
    # the models call the amplitude I
    amp = _checks.numeric_arguments(lambda cell, amp: amp, "outer")
    current = ValueError("I must be finite, got nan")
    _checks.name_caller(current, amp)
    assert str(current) == "I must be finite, got nan (amp of outer())"


def test_an_array_of_bools_is_refused():
    with pytest.raises(TypeError, match="delays must be numbers, not bools"):
        coincidence.coincident_threshold_curve(Two(), np.array([True, False]))


def test_a_0_d_array_of_a_bool_is_a_bool():
    with pytest.raises(TypeError, match="node must be a number, not a bool"):
        Multi(node=np.array(True))


def test_the_pool_helpers_refuse_a_bool_too():
    with pytest.raises(TypeError, match="workers must be a number, not a bool"):
        msoaxon.map_tasks(abs, [1, 2], workers=True)
    with pytest.raises(TypeError, match="max_workers must be a number"):
        msoaxon.process_pool(True)


@pytest.mark.parametrize(
    ("call", "end"),
    [
        (lambda: Event(5.0, node=True), "(node of Event())"),
        (lambda: Event(5.0, node=np.True_), "(node of Event())"),
        (
            lambda: msoaxon.batch(measure.passive_response, [Two()], seed=True),
            "(seed of batch())",
        ),
        (
            lambda: msoaxon.batch(
                measure.passive_response, [Two()], workers=True
            ),
            "(workers of batch())",
        ),
        (
            lambda: synaptic.check_epsg_tau((True, 2.0)),
            "(epsg_tau of check_epsg_tau())",
        ),
        (
            lambda: msoaxon.SynParams(epsg_tau=(True, 2.0)),
            "(epsg_tau of SynParams())",
        ),
        (lambda: msoaxon.process_pool(True), "(max_workers of process_pool())"),
        (
            lambda: msoaxon.map_tasks(abs, [1], chunksize=True),
            "(chunksize of map_tasks())",
        ),
        (
            lambda: msoaxon.map_tasks(abs, [1], workers=True),
            "(workers of map_tasks())",
        ),
    ],
    ids=[
        "Event node",
        "Event node numpy",
        "batch seed",
        "batch workers",
        "check_epsg_tau",
        "SynParams epsg_tau",
        "process_pool",
        "chunksize",
        "map_tasks workers",
    ],
)
def test_the_bool_refusals_that_lacked_their_function_have_it(call, end):
    with pytest.raises(TypeError, match="must be a number, not a bool") as e:
        call()
    assert str(e.value).endswith(end), str(e.value)


@pytest.mark.parametrize("amp", [float("nan"), float("inf"), np.float32("nan")])
def test_a_run_names_its_amp_and_not_the_models_i(amp, no_run):
    # the caller of run gave amp; the model calls it I
    for cell in (Two(), Multi()):
        with pytest.raises(ValueError, match="^I must be finite, got ") as e:
            msoaxon.run(cell, "step", 0.0, 1.0, amp, 0.1)
        assert str(e.value).endswith(" (amp of msoaxon.run())")
    with pytest.raises(ValueError, match="^I must be finite, got ") as e:
        msoaxon.two_cpt("step", 0.0, 1.0, amp, 3, "active-full", 0.1, -68.0, 1)
    assert str(e.value).endswith(" (I of two_cpt())")
    with pytest.raises(ValueError, match="^I must be finite, got ") as e:
        msoaxon.mso_axon("step", 0.0, 1.0, amp, 3, "active-full", 0.1, -68.0, 1)
    assert str(e.value).endswith(" (I of mso_axon())")


@pytest.mark.parametrize("workers", [float("inf"), -float("inf"), NAN])
def test_a_number_of_workers_is_finite(workers):
    # inf ran a worker for each task, -inf none
    with pytest.raises(ValueError, match="workers must be finite, got ") as e:
        msoaxon.map_tasks(abs, [1, 2], workers=workers)
    assert str(e.value).endswith(" (workers of map_tasks())")
    with pytest.raises(ValueError, match="workers must be finite, got "):
        msoaxon.batch(measure.passive_response, [Two()], workers=workers)
    assert msoaxon.map_tasks(abs, [-1, 2], workers=1.0) == [1, 2]


def test_a_number_of_the_callers_own_kind_is_taken_as_before():
    # float() is all that these give; a comparison with one raised
    assert Two(v0=Untouchable.of(-60.0)).v0 is not None
    assert Multi(v0=Untouchable.of(-60.0)).v0 is not None
    # nothing read such a number when a cell was made: the run reads it
    assert Two(v0=Untouchable.of(60.0)).node == 3
    with pytest.raises(ValueError, match="v0 must be from -150 to 50 mV"):
        msoaxon.run(Two(v0=Untouchable.of(60.0)), *RUN)
    masked = np.ma.array([0.5], mask=False)  # one masked number ran, too
    assert msoaxon.run(Two(), "step", 0.0, 1.0, 100.0, masked)[0][-1] == 0.5


# --- nan and inf that came out as a result (third review) --------------------

NOT_FINITE = [
    (lambda: synaptic.current_event(5.0, INF), "amp", "current_event"),
    (lambda: synaptic.current_event(NAN, 1.0), "t", "current_event"),
    (lambda: synaptic.current_event(5.0, 1.0, tau=(0.1, INF)), "tau", "curr"),
    (lambda: synaptic.epsc_train(2, 100, NAN), "amp", "epsc_train"),
    (lambda: synaptic.epsc_train(2, 100, 1.0, t0=-INF), "t0", "epsc_train"),
    (lambda: synaptic.epsc_train(2, 100, 1.0, tau=(NAN, 1.0)), "tau", "epsc"),
    (lambda: synaptic.ipsg(INF), "t", "ipsg"),
    (lambda: synaptic.ipsg(1.0, g=NAN), "g", "ipsg"),
    (lambda: synaptic.ipsg(1.0, e_rev=INF), "e_rev", "ipsg"),
    (lambda: synaptic.ipsg(1.0, tau=iter([0.2, NAN])), "tau", "ipsg"),
    (lambda: synaptic.PairSource()(INF, 1.0), "delay", "PairSource.__call__"),
    (lambda: synaptic.PairSource()(0.1, NAN), "amp", "PairSource.__call__"),
    (
        lambda: synaptic.Fixed((Event(5.0),))(0.0, INF),
        "amp",
        "Fixed.__call__",
    ),
    (
        lambda: synaptic.event_syn(synaptic.PairSource(), NAN, 1.0, 12.0),
        "delay",
        "event_syn",
    ),
    (
        lambda: synaptic.event_syn(synaptic.PairSource(), 0.1, -INF, 12.0),
        "amp",
        "event_syn",
    ),
    (lambda: synaptic.epsg_inv_peak((0.1, INF)), "tau", "epsg_inv_peak"),
    (lambda: synaptic.epsg_inv_peak(iter([NAN, 1.0])), "tau", "epsg_inv_peak"),
    (lambda: synaptic.epsg_unitary(0.3, (0.1, INF)), "tau", "epsg_"),
    (
        lambda: synaptic.epsg_unitary(0.3, (0.1, 0.18), inv_peak=NAN),
        "inv_peak",
        "epsg_unitary",
    ),
    (lambda: synaptic.interp_g(T, T, NAN), "t", "interp_g"),
    (
        lambda: synaptic.event_currents(NAN, np.zeros(1), EV, 1.0),
        "t",
        "event_currents",
    ),
    (
        lambda: synaptic.event_currents(5.2, np.zeros(1), EV, INF),
        "scale",
        "event_currents",
    ),
    (lambda: threshold.sweep_x("EPSGpair", 2, NAN), "epsg_pair_dt", "sweep_x"),
    (
        lambda: threshold.sweep_setting("EPSGpair", 2, INF),
        "epsg_pair_dt",
        "sweep_setting",
    ),
    (lambda: threshold.sweep_setting("ramp", NAN), "i", "sweep_setting"),
    (
        lambda: multi.initial_state(multi.LUMPED, multi.membrane(-68.0), NAN),
        "v0",
        "initial_state",
    ),
    (lambda: multi.starts_at_rest(INF, None), "v0", "starts_at_rest"),
    (lambda: spiking.matlab_round(INF), "x", "matlab_round"),
    (lambda: spiking.matlab_round(1.234, -INF), "digits", "matlab_round"),
]
EV = synaptic.event_arrays((Event(5.0),))


@pytest.mark.parametrize(
    ("call", "arg", "where"),
    NOT_FINITE,
    ids=[
        f"{where}-{arg}-{at}" for at, (_, arg, where) in enumerate(NOT_FINITE)
    ],
)
def test_a_number_that_is_not_finite_does_not_come_out_as_a_result(
    call, arg, where
):
    # current_event(5, inf) was an event of g=inf, sweep_x(..., nan) nan
    with pytest.raises(ValueError, match=f"^{arg} must be finite, got ") as e:
        call()
    assert f" ({arg} of {where}" in str(e.value), str(e.value)


def test_a_table_of_the_noise_needs_finite_settings():
    for field in ("gE", "freq"):
        syn = msoaxon.SynParams(t_end=0.1)
        setattr(syn, field, NAN)
        with pytest.raises(ValueError, match=f"syn.{field} must be finite"):
            synaptic.synaptic(syn)


def test_a_soma_voltage_that_is_not_finite_is_no_run():
    x = np.zeros((2, 45))
    x[1, 0] = NAN
    with pytest.raises(ValueError, match="x must be finite in column 0"):
        measure.soma_voltage(T2, x, 0.0, 0.0, 1.0, 0.5)
    x[1, 0], x[1, 1] = 0.0, NAN  # the other columns are not read
    assert measure.soma_voltage(T2, x, 0.0, 0.0, 1.0, 0.5).v.tolist() == [0, 0]


# Where nan or an infinity is taken on purpose: (function-argument, value)
# and why. Every other number of every public function refuses all three
# (the test below), so a new argument is tried unless it is added here.
ANY_MAX_STEP = "+inf: no limit on the solver's step (documented)"
STORED = "an input class holds what it is given; the run that reads it refuses"
UNUSED = "not read in this call (events or a criterion in mV are given)"
NOT_READ = "no slope is read from a run that does not rise (documented)"
KEPT = {
    ("max_step", "+inf"): ANY_MAX_STEP,
    ("run-stop", "+inf"): "an input that stays on (documented)",
    ("mso_axon-stop", "+inf"): "an input that stays on (documented)",
    ("two_cpt-stop", "+inf"): "an input that stays on (documented)",
    ("mso_axon-stop_on_spike", "+inf"): "never stops on a spike (documented)",
    ("two_cpt-stop_on_spike", "+inf"): "never stops on a spike (documented)",
    ("ceiling", "+inf"): "no ceiling on the search (documented)",
    ("spike_sites-lead", "+inf"): "no limit on the lead (documented)",
    ("spike_sites-rise", "+inf"): "no site ever rises: no spikes (documented)",
    (
        "with_dendrites-klt_lambda",
        "+inf",
    ): "a flat KLT gradient (a stored test)",
    ("coincidence_window-threshold0", "nan"): (
        "a threshold that was not found: a nan width (documented, stored tests)"
    ),
    ("coincidence_window-threshold0", "+inf"): (
        "a threshold that was not found: a nan width (documented, stored tests)"
    ),
    ("coincidence_window_edges-reference", "nan"): (
        "lowest_threshold's (nan, inf) where nothing fires: nan edges"
    ),
    ("coincidence_window_edges-reference", "+inf"): (
        "lowest_threshold's (nan, inf) where nothing fires: nan edges"
    ),
    ("threshold_curve_width-margin", "+inf"): (
        "no threshold is above an infinite level: nan (a stored test)"
    ),
    ("threshold_curve_width-thresholds", "nan"): "nothing found there (docs)",
    ("threshold_curve_width-thresholds", "+inf"): "nothing fires there (docs)",
    ("threshold_curve_width-thresholds", "-inf"): "as nan and inf: not < 0",
    ("event_syn-t_end", "+inf"): STORED,
    ("coincidence_window_edges-epsg_tau", "nan"): UNUSED,
    ("coincidence_window_edges-epsg_tau", "+inf"): UNUSED,
    ("coincidence_window_edges-epsg_tau", "-inf"): UNUSED,
    ("spike_sites-x", "nan"): NOT_READ,
    ("spike_sites-x", "-inf"): NOT_READ,
    **{
        (f"spike_criterion-{arg}", value): UNUSED
        for arg in ("epsg_tau", "input_node", "input_node2", "max_step")
        for value in ("nan", "+inf", "-inf")
    },
}
INPUT_CLASSES = (
    Event,
    synaptic.Inhibition,
    synaptic.PairSource,
    msoaxon.SynParams,
)
KEPT_FIELDS = {"Multi-tol": STORED, "Two-tol": STORED}


def kept(case_id, fn, arg, label):
    """Why a value that is not finite is taken here, or None."""
    if fn in INPUT_CLASSES or case_id in KEPT_FIELDS:
        return STORED
    return KEPT.get((case_id, label)) or KEPT.get((arg, label))


# What a refusal may say where it does not begin with the argument's name.
# Each is the text of the check that refuses, which names what it read.
CURRENT = r"^I must be finite, got .* \(amp of "
WHOLE = "^n must be a whole number, got "
RELEASE = "^fibre_events needs n >= 0 and 0 <= release_p <= 1, got "
T_END = r"^t_end must be finite, got inf \((settle|dur) of "
SAYS = {
    **{
        f"{name}-amp": CURRENT
        for name in (
            "run",
            "step_fires",
            "step_response",
            "ap_amplitude",
            "passive_response",
        )
    },
    "Relative-fraction": "^Relative needs a fraction strictly between 0 and 1",
    "fibre_window-n_fibres": WHOLE,
    "itd_tuning-n_syn": WHOLE,
    "itd_tuning-itds": "^delays must be finite, got ",
    "itd_tuning-release_p": RELEASE,
    "fibre_events-release_p": RELEASE,
    "prepulse_coincident_thresholds-epsg_tau": "^tau must be finite, got ",
    "soma_impedance-settle": T_END,
    "sine_threshold_current-dur": T_END,
    "initiation_fractions-freq": "^syn.freq must be finite, got ",
    "initiation_fractions-g_e": "^syn.gE must be finite, got ",
    "initiation_fractions-random_in": "^syn.random_in must be a whole number",
    # SciPy's own words, where a slope is read from the voltage
    "spike_sites-x": "^y must contain only finite values$",
}


def not_finite(fn, base, arg, hint, bad):
    """A valid value of fn's arg, of its own shape, with bad in it.

    An array of voltages has bad in its whole last row, so that the
    column that the function reads has it.
    """
    if is_one_number(hint):
        return bad
    if hint is np.ndarray:
        given = np.array(base[arg], dtype=float)
        given[-1] = bad
        return given
    return (*like(fn, base, arg)[:-1], bad)


@pytest.mark.parametrize(
    ("fn", "base", "arg", "hint", "case_id"),
    [pytest.param(*case.values, case.id, id=case.id) for case in NUMERIC],
)
@pytest.mark.parametrize(
    ("label", "bad"),
    [("nan", NAN), ("+inf", INF), ("-inf", -INF)],
    ids=["nan", "+inf", "-inf"],
)
def test_every_number_refuses_nan_and_inf_but_for_the_ones_listed(
    fn, base, arg, hint, case_id, label, bad, no_run
):
    given = not_finite(fn, base, arg, hint, bad)
    if "workers" in inspect.signature(fn).parameters and arg != "workers":
        base = {**base, "workers": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = outcome(lambda: fn(**{**base, arg: given}))
    if kept(case_id, fn, arg, label):
        return
    assert isinstance(out, ValueError | TypeError), (
        f"{case_id} takes {label}: {out!r}"
    )
    # the text begins with the argument's name, or is the one listed
    own = re.match(rf"{re.escape(arg)}\b", str(out))
    listed = case_id in SAYS and re.search(SAYS[case_id], str(out))
    assert own or listed, f"{case_id}, {label}: {out}"


def test_what_a_refusal_says_is_listed_only_where_it_is_said():
    # so that the list above does not keep a text that is said no more
    assert set(SAYS) <= {case.id for case in NUMERIC}


def test_the_listed_exceptions_are_still_taken(no_run):
    # so that the list above does not keep what is refused by now
    cases = {case.id: case.values for case in NUMERIC}
    values = {"nan": NAN, "+inf": INF, "-inf": -INF}
    for (name, label), why in KEPT.items():
        ids = (
            [name] if name in cases else [i for i in cases if i.endswith(name)]
        )
        assert ids, name
        taken = False
        for case_id in ids:
            fn, base, arg, hint = cases[case_id]
            bad = values[label]
            given = not_finite(fn, base, arg, hint, bad)
            if "workers" in inspect.signature(fn).parameters:
                base = {**base, "workers": 1}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = outcome(lambda: fn(**{**base, arg: given}))  # noqa: B023
            taken = taken or not isinstance(out, Exception)
        assert taken, (name, label, why)


def test_a_flag_is_still_a_bool():
    mem = multi.membrane(-68.0, rebalance_rest=np.True_)
    assert ("rebalance_rest", True) in mem.settings
    assert multi.with_dendrites(conserve_totals=False).n > multi.LUMPED.n
    assert Two(params={"klt_to_m": True}).params == (("klt_to_m", True),)
    assert Multi(membrane={"rebalance_rest": True}).membrane == (
        ("rebalance_rest", True),
    )


def test_one_and_zero_are_still_numbers():
    assert Multi(node=1).node == 1
    assert Two(v0=0).v0 == 0
    assert Event(0, 1, 1).g == 1
    assert _checks.whole("node", np.int64(1)) == 1


# --- a margin inside the tolerance of its threshold ---------------------------


def test_a_window_refuses_a_margin_below_rel_tol(no_run):
    with pytest.raises(ValueError) as e:
        coincidence.coincidence_window(Two(), 1e-9)
    assert str(e.value) == (
        "margin must be at least rel_tol, got margin=1e-09 with "
        "rel_tol=0.0001: the threshold that the margin is above is found to "
        "within rel_tol only. Lower rel_tol or raise the margin "
        "(margin of coincidence_window())"
    )
    with pytest.raises(ValueError) as e:
        coincidence.coincidence_window_edges(
            Two(), 1e-9, events=synaptic.PairSource()
        )
    assert str(e.value).endswith(" (margin of coincidence_window_edges())")


@pytest.mark.parametrize(
    "call",
    [
        lambda: coincidence.coincidence_window(Two(), 0.01, rel_tol=0.02),
        lambda: coincidence.coincidence_window(Two(), 1e-9, dt_inh=-0.2),
        lambda: coincidence.coincidence_window(
            Two(), 1e-9, events=synaptic.PairSource()
        ),
        lambda: coincidence.coincidence_window_edges(
            Two(), 1e-9, events=synaptic.PairSource()
        ),
    ],
    ids=["rel_tol given", "inhibition", "events", "edges"],
)
def test_every_window_search_refuses_it(call, no_run):
    with pytest.raises(ValueError, match="margin must be at least rel_tol"):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: coincidence.coincidence_window(Two(), 0.1),
        lambda: coincidence.coincidence_window(Two(), 1e-4),  # equal to it
        lambda: coincidence.coincidence_window(Two(), 1e-9, rel_tol=1e-10),
        # a given threshold has no tolerance to compare with
        lambda: coincidence.coincidence_window(Two(), 1e-9, threshold0=40.0),
        lambda: coincidence.coincidence_window_edges(
            Two(), 1e-9, events=synaptic.PairSource(), reference=(0.0, 40.0)
        ),
        lambda: coincidence.coincidence_window_edges(
            Two(), 0.1, events=synaptic.PairSource()
        ),
    ],
    ids=["default", "equal", "both small", "threshold0", "reference", "edges"],
)
def test_a_margin_of_at_least_rel_tol_reaches_the_runs(call, no_run):
    with pytest.raises(RunReachedError):
        call()


def test_the_width_of_a_given_curve_keeps_any_margin():
    # no search, so no tolerance
    width = coincidence.threshold_curve_width([0.0, 1.0], [1.0, 3.0], 1e-9)
    assert width == pytest.approx(1e-9)


# --- amp and n_grid of the passive measures -----------------------------------


@pytest.mark.parametrize("amp", [float("nan"), float("inf"), -float("inf")])
def test_passive_response_refuses_an_amp_that_is_not_finite(amp, no_run):
    # by the model, which calls it I (tests/test_search_validation.py)
    with pytest.raises(ValueError, match="I must be finite"):
        measure.passive_response(Two(), amp=amp)


@pytest.mark.parametrize("n_grid", [0, -5, 2, 10, measure.MIN_GRID - 1])
def test_passive_response_refuses_a_grid_too_coarse_for_tau(n_grid, no_run):
    with pytest.raises(ValueError) as e:
        measure.passive_response(Two(), n_grid=n_grid)
    assert str(e.value) == (
        f"n_grid must be >= 400, got {n_grid} (n_grid of passive_response())"
    )


def test_the_smallest_grid_has_a_step_of_a_tenth_of_a_millisecond():
    assert measure.MIN_GRID == 400
    assert pytest.approx(0.1) == 39.9 / (measure.MIN_GRID - 1)
    got = measure.passive_response(Two(), n_grid=measure.MIN_GRID)
    fine = measure.passive_response(Two(), n_grid=20001)
    assert got.rin_steady == pytest.approx(fine.rin_steady, rel=1e-12)
    assert fine.tau < got.tau <= fine.tau + 0.1  # at most one step too long


@pytest.mark.parametrize("amp", [-2.0, 2.0, 1e5])
def test_passive_response_takes_either_sign_and_any_size(amp, no_run):
    with pytest.raises(RunReachedError):
        measure.passive_response(Two(), amp=amp)


@pytest.mark.parametrize("amp", [0.0, -20.0, float("nan"), float("inf")])
def test_soma_impedance_refuses_an_amp_that_is_not_positive_and_finite(
    amp, no_run
):
    with pytest.raises(ValueError, match="amp must be"):
        resonance.soma_impedance(Two(), 300.0, amp=amp)


def test_soma_impedance_takes_a_large_amp(no_run):
    with pytest.raises(RunReachedError):
        resonance.soma_impedance(Two(), 300.0, amp=1e5)


@pytest.mark.parametrize(
    "fn", [measure.passive_response, resonance.soma_impedance]
)
def test_the_docstrings_say_the_result_holds_for_small_amplitudes(fn):
    text = " ".join(fn.__doc__.split())
    assert "The result holds for small amplitudes only" in text
    assert "no upper limit is checked" in text


# --- no limit on the cost of a run, and the docstring says so -----------------


@pytest.mark.parametrize("fn", [msoaxon.run, msoaxon.mso_axon, msoaxon.two_cpt])
def test_the_docstring_says_what_a_run_costs(fn):
    assert "grows about as t_end / max_step" in " ".join(fn.__doc__.split())


@pytest.mark.repository("docs/")
def test_the_usage_docs_say_what_a_run_costs():
    docs = pathlib.Path(__file__).parents[1] / "docs"
    port = " ".join((docs / "port.md").read_text(encoding="utf-8").split())
    assert "grows about as `t_end / max_step`" in port
    migration = (docs / "migration-2.0.md").read_text(encoding="utf-8")
    assert "t_end / max_step" not in migration


@CELLS
def test_a_tiny_max_step_is_not_refused(cell, no_run):
    with pytest.raises(RunReachedError):
        msoaxon.run(cell, *RUN, max_step=1e-7)


# --- spike_sites: the state must be a run on the morphology -------------------

DENDRITES = multi.with_dendrites()


def test_a_state_of_a_smaller_morphology_is_refused():
    n = DENDRITES.n
    assert multi.LUMPED.n * 7 > n  # so the old check let it through
    x = np.full((10, multi.LUMPED.n * 7), -68.0)
    with pytest.raises(ValueError) as e:
        initiation.spike_sites(T, x, DENDRITES)
    assert str(e.value) == (
        f"x has 315 columns, which is no run on a morphology of {n} "
        f"compartments: that has {7 * n}, {8 * n} or {9 * n} columns, or {n} "
        "for the voltages alone. Pass the morph that the run used"
    )


def test_a_run_with_an_m_gate_is_no_run_on_a_larger_morphology():
    # 8 blocks of 45 are 360 columns: more than 7 * 47, and no run on 47
    cell = Multi(membrane={"ais_m_density": 0.0001})
    t, x = msoaxon.run(cell, "step", 5.0, 10.0, 8000.0, 12.0)
    assert x.shape[1] == 8 * 45
    one = multi.with_dendrites(n_seg=1)
    assert one.n == 47
    with pytest.raises(ValueError) as e:
        initiation.spike_sites(t, x, one)
    assert str(e.value) == (
        "x has 360 columns, which is no run on a morphology of 47 "
        "compartments: that has 329, 376 or 423 columns, or 47 for the "
        "voltages alone. Pass the morph that the run used"
    )
    assert len(initiation.spike_sites(t, x)) == 1


def test_a_run_with_dendrites_is_no_run_on_the_default_morphology():
    t, x = msoaxon.run(Multi(morph=DENDRITES), "step", 5.0, 10.0, 8000.0, 12.0)
    assert x.shape[1] == 7 * 55
    with pytest.raises(ValueError, match="x has 385 columns, which is no run"):
        initiation.spike_sites(t, x)
    assert len(initiation.spike_sites(t, x, DENDRITES)) == 1


@pytest.mark.parametrize("morph", [multi.LUMPED, DENDRITES], ids=["45", "55"])
@pytest.mark.parametrize("blocks", [2, 6, 10, 20])
def test_a_width_that_no_run_has_is_refused(morph, blocks):
    x = np.full((10, blocks * morph.n), -68.0)
    with pytest.raises(ValueError, match="which is no run on a morphology"):
        initiation.spike_sites(T, x, morph)
    with pytest.raises(ValueError, match="which is no run on a morphology"):
        initiation.spike_sites(T, x[:, :-1], morph)


def test_one_column_broadcast_to_any_width_is_read_as_given():
    # tests/test_array_layouts.py has one of 2**55 columns
    x = np.broadcast_to(np.full((10, 1), -68.0), (10, 1000))
    assert initiation.spike_sites(T, x) == []
    with pytest.raises(ValueError, match="x has 1000 columns"):
        initiation.spike_sites(T, np.array(x))


def test_two_morphologies_of_one_width_cannot_be_told_apart():
    # 9 * 49 = 7 * 63: the docstring says that the caller has to know
    text = " ".join(initiation._check_columns.__doc__.split())
    assert "cannot be told apart" in text
    public = " ".join(initiation.spike_sites.__doc__.split())
    assert "The width is all that is checked" in public
    assert "so give the morph that the run used" in public


def test_soma_voltage_takes_false_for_t0_and_no_other_bool():
    # tests/test_wrong_input_numbers.py gives t0=False: that one case stays
    t = np.array([0.0, 0.99])
    grid = measure.soma_voltage(t, np.zeros((2, 1)), 0.0, False, 1, 0.01)
    assert len(grid.t) == 100
    for bad in (True, np.False_, np.True_):
        with pytest.raises(TypeError, match=r"t0 must be a number, not a bool"):
            measure.soma_voltage(t, np.zeros((2, 1)), 0.0, bad, 1, 0.01)


# --- a message names the function and the argument ---------------------------


@pytest.mark.parametrize(
    ("call", "text"),
    [
        (
            lambda: Multi(node=True),
            "node must be a number, not a bool, got True (node of Multi())",
        ),
        (
            lambda: Multi(v0=51),
            "v0 must be from -150 to 50 mV, got 51 (v0 of Multi())",
        ),
        (
            lambda: Two(v0=-151.0),
            "v0 must be from -150 to 50 mV, got -151.0 (v0 of Two())",
        ),
        (
            lambda: Multi(v0=None),
            "v0 must be a number, got None (v0 of Multi())",
        ),
        (
            lambda: Two(v0=None),
            "v0 must be a number, got None (v0 of Two())",
        ),
        (
            lambda: msoaxon.mso_axon(
                "step", 0, 1, 100, 3, "active-full", 0.1, 60.0, 1
            ),
            "v0 must be from -150 to 50 mV, got 60.0 (v0 of mso_axon())",
        ),
        (
            lambda: measure.passive_response(Two(), amp=np.inf),
            "I must be finite, got inf (amp of passive_response())",
        ),
    ],
    ids=["node", "v0 high", "v0 low", "multi none", "two none", "model", "amp"],
)
def test_a_message_names_the_function_and_the_argument(call, text, no_run):
    with pytest.raises((TypeError, ValueError)) as e:
        call()
    assert str(e.value) == text


def test_the_two_docstring_says_that_the_range_is_no_promise():
    text = " ".join(Two.__doc__.split())
    assert "-150" in text and "KHT" in text


def test_a_two_compartment_state_is_refused_as_before():
    with pytest.raises(ValueError, match="at least 45 columns"):
        initiation.spike_sites(T, np.zeros((10, 11)))


@pytest.mark.parametrize("morph", [multi.LUMPED, DENDRITES], ids=["45", "55"])
@pytest.mark.parametrize("blocks", [1, 7, 8, 9])
def test_the_voltages_or_a_whole_state_are_taken(morph, blocks):
    x = np.full((10, blocks * morph.n), -68.0)
    assert initiation.spike_sites(T, x, morph) == []


def test_a_real_run_is_read_as_before():
    cell = Multi()
    t, x = msoaxon.run(cell, "step", 5.0, 10.0, 6000.0, 12.0)
    whole = initiation.spike_sites(t, x)
    alone = initiation.spike_sites(t, x[:, :45])
    assert whole and len(whole) == len(alone)
    for a, b in zip(whole, alone, strict=True):
        assert (a.compartment, a.time) == (b.compartment, b.time)
        assert np.array_equal(a.times, b.times)


def test_a_label_for_a_compartment_the_cell_lacks_is_refused():
    more = dataclasses.replace(
        multi.LUMPED, labels=(*multi.LUMPED.labels, "node")
    )
    x = np.full((10, 45), -68.0)
    with pytest.raises(ValueError) as e:
        initiation.spike_sites(T, x, more)
    assert str(e.value) == (
        "morph has 46 labels for its 45 compartments: each compartment has one"
    )


# --- messages that name what the caller gave ----------------------------------


@pytest.mark.parametrize(
    ("cell", "kw", "where"),
    [
        (Multi(), {"tol": 1e-6}, "Multi(tol=1e-06)"),
        (Two(), {"tol": 1e-6}, "Two(tol=1e-06)"),
        (Two(), {"model_type": "passive"}, "Two(model_type='passive')"),
        (Two(params={"r1": 9.0}), {"r1": 8.0}, "Two(params={'r1': ...})"),
        (Multi(morph=DENDRITES), {"morph": DENDRITES}, "Multi(morph=...)"),
        (
            Multi(membrane={"soma_klt_scale": 0.5}),
            {"mem": multi.membrane(-68.0)},
            "Multi(membrane={...})",
        ),
    ],
    ids=["multi tol", "two tol", "model_type", "params", "morph", "mem"],
)
def test_run_says_that_a_keyword_belongs_to_the_cell(cell, kw, where, no_run):
    (name,) = kw
    with pytest.raises(TypeError) as e:
        msoaxon.run(cell, *RUN, **kw)
    assert str(e.value) == (
        f"msoaxon.run() got multiple values for keyword argument {name!r}: "
        f"{name} belongs to the cell. Set it there, as in {where}, and leave "
        "it out of the call"
    )
    assert "_simulate" not in str(e.value)


def test_run_still_takes_what_the_cell_does_not_set(no_run):
    with pytest.raises(RunReachedError):
        msoaxon.run(Two(), *RUN, r1=9.0)
    with pytest.raises(RunReachedError):
        msoaxon.run(Multi(), *RUN, morph=DENDRITES)
    with pytest.raises(RunReachedError):
        msoaxon.run(Multi(), *RUN, mem=multi.membrane(-68.0))


@pytest.mark.parametrize(
    "morph", ["lumped", 45, {"n": 45}, multi.membrane(-68.0)]
)
def test_a_multi_refuses_a_morph_that_is_none_when_it_is_made(morph):
    with pytest.raises(TypeError) as e:
        Multi(morph=morph)
    text = str(e.value)
    assert text.startswith("morph must be a morphology: multi.LUMPED, or one")
    assert "multi.with_dendrites() or multi.with_axon()" in text
    assert text.endswith(f"Got {morph!r}")
    assert "labels" not in text.split("Got", maxsplit=1)[0]


@pytest.mark.parametrize("morph", [None, multi.LUMPED, DENDRITES])
def test_a_multi_takes_a_morphology_or_none(morph):
    assert Multi(morph=morph).morph is morph


@CELLS
def test_a_solver_failure_names_the_stimulus_and_its_amplitude(cell):
    with pytest.raises(RuntimeError) as e:
        msoaxon.run(cell, "step", 5.0, 10.0, 1e30, 12.0)
    text = str(e.value)
    assert text.startswith("integration failed on [5.0, 10.0]: diffsol: ")
    assert text.endswith(" (stimulus 'step', amplitude 1e+30)")


def test_a_synaptic_inputs_failure_names_its_conductance():
    syn = msoaxon.SynParams(t_end=20.0, gE=3e9)
    error = RuntimeError("integration failed on [5.0, 20.0]: diffsol: x")
    named = _common.input_error(error, "Synaptic", 0.0, 20.0, None, syn)
    assert type(named) is RuntimeError
    assert str(named).endswith(" (stimulus 'Synaptic', syn.gE=3000000000.0)")


def test_any_other_error_of_a_run_is_left_alone(monkeypatch):
    syn = msoaxon.SynParams()
    for error in (RuntimeError("no memory"), ValueError("t must be finite")):
        assert _common.input_error(error, "step", 1.0, 20.0, None, syn) is None

        def fail(*args, error=error, **kw):
            raise error

        monkeypatch.setattr(_solve, "integrate", fail)
        with pytest.raises(type(error)) as e:
            _common.integrate(
                ("step", 1.0, None, syn), fail, None, 20.0, [],
                rtol=1e-8, atol=1e-8, max_step=0.1,
            )  # fmt: skip
        assert e.value is error


def test_a_run_too_short_to_step_in_names_t_end():
    # mso_axon's largest step is a tenth of t_end: the caller gave none
    with pytest.raises(ValueError) as e:
        msoaxon.run(Multi(), "step", 0.0, 10.0, 100.0, 1e-20)
    assert str(e.value) == (
        "t_end=1e-20 ms is too short for a run: the solver cannot step at 0 "
        "ms. Give a longer t_end"
    )


def test_a_max_step_too_short_to_step_with_is_named_with_its_value():
    with pytest.raises(ValueError) as e:
        msoaxon.run(Two(), "step", 0.0, 10.0, 100.0, 1.0, max_step=1e-300)
    assert str(e.value) == (
        "max_step=1e-300 ms is too short: the solver cannot step at 0 ms. "
        "Give a longer max_step"
    )


@CELLS
@pytest.mark.parametrize("t_end", [[], (), np.array([]), [1.0, 2.0]])
def test_an_empty_t_end_is_named(cell, t_end, no_run):
    with pytest.raises(ValueError, match="t_end must be one number, got"):
        msoaxon.run(cell, "step", 5.0, 10.0, 100.0, t_end)


@CELLS
@pytest.mark.parametrize("t_end", [None, ""])
def test_a_t_end_that_is_no_number_is_named(cell, t_end, no_run):
    with pytest.raises(ValueError, match="t_end must be a number, got"):
        msoaxon.run(cell, "step", 5.0, 10.0, 100.0, t_end)


# --- the default calls run as before ------------------------------------------


def test_the_default_cells_are_as_they_were():
    assert Multi() == Multi(v0=-68.0, node=3, tol=1e-8)
    assert Two() == Two(v0=-68.0, node=3, tol=1e-8)
    goldwyn = dict(two.GOLDWYN_2019)
    assert Two(v0=goldwyn.pop("v0"), params=goldwyn).v0 == -58.0


@CELLS
def test_a_default_run_is_the_models_own(cell):
    t, x = msoaxon.run(cell, *RUN)
    model = msoaxon.two_cpt if isinstance(cell, Two) else msoaxon.mso_axon
    tm, xm = model("step", 5.0, 10.0, 100.0, 3, "active-full", 12.0, -68.0, 1)
    assert np.array_equal(t, tm)
    assert np.array_equal(x, xm)


def test_the_default_calls_of_the_changed_functions_run():
    cell = Two()
    assert measure.passive_response(cell).tau == pytest.approx(0.1187, abs=1e-3)
    assert abs(resonance.soma_impedance(cell, 300.0)) > 0
    window = coincidence.coincidence_window(cell, 0.1)
    assert window.width > 0 and window.th0 > 0
    pre = coincidence.prepulse_coincident_thresholds(cell, workers=1)
    assert pre.th0 == pytest.approx(window.th0, rel=1e-3)
    assert len(pre.thresholds) == 3
    assert somatic.step_fires(cell, 3000.0) in (True, False)


def test_a_negative_seed_names_batch():
    with pytest.raises(ValueError, match=r"seed must be >= 0, got -1") as info:
        msoaxon.batch(measure.passive_response, [Two()], seed=-1)
    assert str(info.value).endswith("(seed of batch())")


# The fifth review: a check adds no reading of an argument, and it looks at
# every number that Python and NumPy have.


class ReadSoOften:
    """A number of the caller's own class, with a float for each reading."""

    def __init__(self, *values):
        self.values = iter(values)

    def __float__(self):
        return next(self.values)


class NoArray:
    """A number that compares and has a float, and that is no array."""

    def __init__(self, value):
        self.value = value

    def __float__(self):
        return self.value

    def __lt__(self, other):
        return self.value < other

    def __le__(self, other):
        return self.value <= other

    def __gt__(self, other):
        return self.value > other

    def __ge__(self, other):
        return self.value >= other

    def __array__(self, dtype=None, copy=None):
        raise AssertionError("made an array of one number")


def test_a_cell_does_not_read_a_number_of_the_callers_own_class():
    # nothing read v0 when a cell was made, so nothing does now: the run
    # converts it, and checks what it converted
    assert Two(v0=ReadSoOften()).node == 3
    assert Multi(v0=ReadSoOften()).node == 3
    with pytest.raises(ValueError, match=r"^v0 must be finite, got nan"):
        msoaxon.run(Two(v0=ReadSoOften(NAN, NAN, NAN)), *RUN)
    with pytest.raises(ValueError, match=r"^v0 must be from -150 to 50 mV"):
        msoaxon.run(Two(v0=ReadSoOften(60.0, 60.0, 60.0)), *RUN)


def test_a_number_read_once_is_read_once():
    mem = multi.membrane(-68.0)
    assert synaptic.interp_g(
        [-70.0, -64.0], [1.0, 2.0], ReadSoOften(-68.0)
    ) == (pytest.approx(4 / 3))
    assert multi.starts_at_rest(ReadSoOften(-68.0, -68.0), mem) is True
    assert (
        multi.initial_state(multi.LUMPED, mem, ReadSoOften(-68.0))[0] == -68.0
    )
    held = ReadSoOften()  # an event keeps the number and reads nothing
    assert synaptic.current_event(held, 1.0).t is held
    assert synaptic.ipsg(held).t is held


@pytest.mark.parametrize("name", ["t_end", "max_step"])
def test_no_array_is_made_of_one_number(name, no_run):
    kw = {"t_end": 0.1, name: NoArray(0.1)}
    with pytest.raises(RunReachedError):
        msoaxon.run(Two(), "step", 0.0, 1.0, 10.0, **kw)


def test_soma_voltage_makes_one_array_of_the_column():
    class Column:
        def __init__(self):
            self.left = 1

        def __array__(self, dtype=None, copy=None):
            self.left -= 1
            assert self.left >= 0, "the column was read again"
            return np.asarray([-68.0, -68.0], dtype=dtype)

    class State:
        shape = (2, 1)

        def __getitem__(self, key):
            return Column()

    got = measure.soma_voltage(np.arange(2.0), State(), 0.0, 0.0, 1.0, 0.5)
    assert np.array_equal(got.v, [-68.0, -68.0])


def test_spike_sites_reads_the_shape_of_a_run_once():
    class Run:
        def __init__(self):
            self.left = 1

        @property
        def shape(self):
            self.left -= 1
            assert self.left >= 0, "the shape was read again"
            return (2, 45)

        def __array__(self, dtype=None, copy=None):
            return np.zeros((2, 45), dtype=dtype)

    assert initiation.spike_sites([0.0, 1.0], Run()) == []


ODD_NUMBERS = [
    decimal.Decimal("NaN"),
    decimal.Decimal("Infinity"),
    np.array(decimal.Decimal("NaN")),
    complex(INF),
    np.complex128(NAN),
    np.array([(0.1,), (INF,)], dtype=[("field", "f8")])[1],
]


@pytest.mark.parametrize("bad", ODD_NUMBERS, ids=repr)
def test_every_kind_of_number_that_is_not_finite_is_refused(bad):
    for holder in (tuple, list):
        tau = holder((0.1, bad))
        with pytest.raises(ValueError, match=r"^tau must be finite, got "):
            synaptic.ipsg(1.0, tau=tau)
        with pytest.raises(ValueError, match=r"^tau must be finite, got "):
            synaptic.epsg_unitary(0.3, tau=tau)


def test_what_is_not_finite_is_refused_in_a_record_and_as_a_complex_time():
    record = np.array([(0.1,), (INF,)], dtype=[("field", "f8")])
    with pytest.raises(ValueError, match=r"^tau must be finite, got inf"):
        synaptic.ipsg(1.0, tau=record)
    flags = np.array([(True,), (False,)], dtype=[("field", "?")])
    with pytest.raises(TypeError, match=r"^tau must be a number, not a bool"):
        synaptic.ipsg(1.0, tau=tuple(flags))
    with pytest.raises(ValueError, match=r"^t must be finite, got "):
        synaptic.epsg_unitary(np.complex128(NAN))
    with pytest.raises(ValueError, match=r"^g_syn must be finite, got "):
        synaptic.interp_g([0.0, 1.0], [1, decimal.Decimal("NaN")], 0.5)
    # a time under a mask is the number that it was, as before
    masked = np.ma.array(0.5, mask=True)
    assert synaptic.interp_g([0.0, 1.0], [1.0, 2.0], masked) == 1.5
    # and a finite complex time gives what it gave
    assert synaptic.epsg_unitary(np.complex128(0.3)) == pytest.approx(
        synaptic.epsg_unitary(0.3)
    )


def test_a_seed_that_is_a_float_is_named(no_run):
    said = r"^{} must be an integer >= 0, a sequence of integers.*got nan"
    with pytest.raises(TypeError, match=said.format("seed")) as info:
        msoaxon.batch(measure.passive_response, [Two()], seed=NAN, workers=1)
    assert str(info.value).endswith("(seed of batch())")
    with pytest.raises(TypeError, match=said.format("rng")) as info:
        synaptic.fibre_events(1, NAN)
    assert str(info.value).endswith("(rng of fibre_events())")
    with pytest.raises(TypeError, match=said.format("seed")) as info:
        coincidence.itd_tuning(Two(), [0.0, 0.1], seed=NAN, workers=1)
    assert str(info.value).endswith("(seed of itd_tuning())")


def test_a_seed_message_says_what_the_function_takes():
    with pytest.raises(TypeError) as info:
        msoaxon.batch(measure.passive_response, [Two()], seed=1.0, workers=1)
    assert str(info.value) == (
        "seed must be an integer >= 0, a sequence of integers or None, "
        "got 1.0: a float is not an integer (seed of batch())"
    )
    # what the message offers is taken, and nothing else is offered
    for seed in (None, 3, [0, 1]):
        rows = msoaxon.batch(
            measure.passive_response, [Two()], seed=seed, workers=1
        )
        assert rows[0]["error"] is None
    with pytest.raises(TypeError, match="a Generator, a SeedSequence or None"):
        synaptic.fibre_events(1, 1.0)
    assert len(synaptic.fibre_events(1, np.random.default_rng(1))) == 1


class OnlyAbove:
    """A number with a float and ">", and no other comparison."""

    def __float__(self):
        return 10.0

    def __gt__(self, other):
        return other < 10.0


def test_a_stop_level_needs_no_other_comparison_than_it_did():
    plain = msoaxon.run(Two(), "step", 0.0, 1.0, 2.0, 0.1, stop_on_spike=10.0)
    own = msoaxon.run(
        Two(), "step", 0.0, 1.0, 2.0, 0.1, stop_on_spike=OnlyAbove()
    )
    assert np.array_equal(plain[1], own[1])


class OneReading(float):
    """A float of the caller's own that can be converted once."""

    def __float__(self):
        assert not hasattr(self, "seen"), "converted again"
        self.seen = True
        return super().__float__()


def test_a_float_of_the_callers_own_is_converted_as_often_as_before():
    plain = msoaxon.run(Two(), "step", 0.0, 1.0, 2.0, 0.1, max_step=0.1)
    own = msoaxon.run(
        Two(), "step", 0.0, 1.0, 2.0, 0.1, max_step=OneReading(0.1)
    )
    assert np.array_equal(plain[1], own[1])
    assert Two(v0=OneReading(-68.0)).node == 3  # a cell reads nothing
    assert _checks.own(OneReading(1.0))
    assert not _checks.own(1.0)
    assert not _checks.own(np.float64(1.0))
    assert not _checks.own(OwnedFloat(1.0))  # no conversion of its own


class OwnedFloat(float):
    """A float of another name, converted as a float is."""


IMAGINARY = [
    np.complex128(complex(2.0, INF)),
    np.complex64(complex(2.0, NAN)),
    np.clongdouble(complex(2.0, NAN)),
    np.array(complex(2.0, INF)),
    complex(2.0, INF),
]


@pytest.mark.parametrize("bad", IMAGINARY, ids=repr)
def test_an_imaginary_part_that_is_not_finite_is_refused(bad, no_run):
    calls = {
        "amp": lambda: msoaxon.run(Two(), "step", 0.0, 1.0, bad, 0.1),
        "t_end": lambda: msoaxon.run(Two(), "step", 0.0, 0.05, 1.0, bad),
        "gE": lambda: synaptic.synaptic(msoaxon.SynParams(t_end=0.1, gE=bad)),
        "t": lambda: synaptic.interp_g([0.0, 3.0], [0.0, 1.0], bad),
        "tau": lambda: synaptic.epsg_inv_peak((0.1, bad)),
        "v0": lambda: measure.soma_voltage(
            [0.0, 1.0], np.array([[0.0], [2.0]]), bad, 0.0, 1.0, 0.5
        ),
        "x": lambda: spiking.spiking([[0.1, bad], [0.1, bad]], 1.0, "two"),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match=rf"^{name} must be finite, got "):
            call()
    with pytest.raises(ValueError, match=r"^v0 must be finite, got "):
        Two(v0=bad)
    with pytest.raises(ValueError, match=r"^v0 must be finite, got "):
        multi.membrane(bad)


def test_a_finite_complex_number_is_taken_as_before():
    plain = msoaxon.run(Two(), "step", 0.0, 1.0, 2.0, 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NumPy says that it drops the part
        own = msoaxon.run(Two(), "step", 0.0, 1.0, np.complex128(2.0), 0.1)
    assert np.array_equal(plain[1], own[1])


@pytest.mark.parametrize("row", [np.void, np.record], ids=["void", "record"])
def test_a_row_of_a_record_array_is_looked_into(row):
    def records(values, kind):
        made = np.array([(v,) for v in values], dtype=[("f", kind)])
        return made.view(np.recarray) if row is np.record else made

    for holder in (lambda made: made, tuple):
        with pytest.raises(ValueError, match=r"^tau must be finite, got nan"):
            synaptic.ipsg(1.0, tau=holder(records([0.1, NAN], "f8")))
        with pytest.raises(TypeError, match=r"^tau must be .*not a? ?bools?"):
            synaptic.ipsg(1.0, tau=holder(records([True, False], "?")))
        assert (
            len(synaptic.ipsg(1.0, tau=holder(records([0.1, 1.5], "f8"))).tau)
            == 2
        )
    assert isinstance(tuple(records([0.1, 1.5], "f8"))[0], row)


def test_a_time_constant_under_a_mask_is_looked_at():
    masked = np.ma.array([0.1, NAN], mask=[False, True])
    with pytest.raises(ValueError, match=r"^tau must be finite, got nan"):
        synaptic.ipsg(1.0, tau=masked)


def test_a_chunksize_that_is_not_finite_is_named():
    said = r"^chunksize must be finite, got nan \(chunksize of map_tasks\(\)\)$"
    with pytest.raises(ValueError, match=said):
        msoaxon.map_tasks(abs, [-1], workers=1, chunksize=NAN)
    assert msoaxon.map_tasks(abs, [-1], workers=1, chunksize=5) == [1]


NAMED = [
    (
        lambda: Two(node=NAN),
        "node must be a whole number, got nan (node of Two())",
    ),
    (
        lambda: Multi(node=INF),
        "node must be a whole number, got inf (node of Multi())",
    ),
    (
        lambda: two.two_cpt(
            "step", NAN, 1.0, 1.0, 3, "active-full", 0.1, -68.0, 1
        ),
        "start must be finite, got nan (start of two_cpt())",
    ),
    (
        lambda: coincidence.itd_tuning(Two(), [0.0, NAN], workers=1),
        "delays must be finite, got nan (itds of itd_tuning())",
    ),
    (
        lambda: coincidence.itd_tuning(Two(), [0.0, 0.1], n_syn=NAN, workers=1),
        "n must be a whole number, got nan (n_syn of itd_tuning())",
    ),
    (
        lambda: resonance.soma_impedance(Two(), 200.0, settle=INF),
        "t_end must be finite, got inf (settle of soma_impedance())",
    ),
    (
        lambda: resonance.sine_threshold_current(Two(), 200.0, dur=INF),
        "t_end must be finite, got inf (dur of sine_threshold_current())",
    ),
    (
        lambda: synaptic.fibre_events(1, 1, g=NAN),
        "g must be finite, got nan (g of fibre_events())",
    ),
    (
        lambda: synaptic.bilateral_events(NAN, 1),
        "delay must be finite, got nan (delay of bilateral_events())",
    ),
    (
        lambda: multi.membrane(NAN),
        "v0 must be finite, got nan (v0 of membrane())",
    ),
    (
        lambda: multi.with_dendrites(length=NAN),
        "length must be > 0, got nan (length of with_dendrites())",
    ),
    (
        lambda: two.get_params(-68.0, 3, 1, "active-full", gC=NAN),
        "gC must be > 0, got nan (gC of get_params())",
    ),
    (
        lambda: measure.soma_voltage(T, np.zeros((10, 1)), NAN, 0.0, 1.0, 0.5),
        "v0 must be finite, got nan (v0 of soma_voltage())",
    ),
    (
        lambda: coincidence.Relative(NAN),
        "Relative needs a fraction strictly between 0 and 1, got nan "
        "(fraction of Relative())",
    ),
]


@pytest.mark.parametrize(("call", "says"), NAMED, ids=[n[1] for n in NAMED])
def test_a_refusal_names_the_argument_and_the_function(call, says, no_run):
    with pytest.raises(ValueError) as info:  # noqa: PT011  (the text is below)
        call()
    assert str(info.value) == says


def test_the_texts_that_stored_tests_hold_whole_stay_whole(no_run):
    # tests/test_input_validation.py, test_get_params_checks.py and
    # test_batch.py compare these to their last letter, so the models and
    # get_params add no name to them; msoaxon.run, above them, does
    for model in (msoaxon.mso_axon, msoaxon.two_cpt):
        with pytest.raises(
            ValueError, match=r"^t_end must be finite, got inf$"
        ):
            model("step", 5.0, 10.0, 100.0, 3, "active-full", INF, -68.0, 1)
    with pytest.raises(ValueError, match=r"got 1$"):
        two.get_params(-68.0, 1, 1, "active-full")
    with pytest.raises(ValueError, match=r"\(t_end of msoaxon.run\(\)\)$"):
        msoaxon.run(Two(), "step", 5.0, 10.0, 100.0, INF)


# --- an imaginary part that is not finite, in every number --------------------


def real_part(fn, base, arg):
    """A valid real number for fn's arg: what the part beside it is."""
    for given in (base.get(arg), inspect.signature(fn).parameters[arg].default):
        if type(given) in (float, int):
            return float(given)
    return 1.0


def with_imaginary(fn, base, arg, hint, kind, holder, part):
    """fn's arg with a complex number of this kind, alone or in a tuple."""
    bad = kind(complex(real_part(fn, base, arg), part))
    if holder == "alone":
        return bad
    if is_one_number(hint):
        return (bad,)
    return (*like(fn, base, arg)[:-1], bad)


EVERY_NUMBER = pytest.mark.parametrize(
    ("fn", "base", "arg", "hint", "case_id"),
    [pytest.param(*case.values, case.id, id=case.id) for case in NUMERIC],
)
EVERY_COMPLEX = [
    pytest.mark.parametrize("part", [INF, NAN], ids=["inf", "nan"]),
    pytest.mark.parametrize(
        "kind", [np.complex128, complex], ids=["numpy", "python"]
    ),
    pytest.mark.parametrize("holder", ["alone", "tuple"]),
]


def every_complex(test):
    """Gives a test both parts, both kinds and both holders."""
    for mark in EVERY_COMPLEX:
        test = mark(test)
    return test


@EVERY_NUMBER
@every_complex
def test_every_number_refuses_an_imaginary_part_that_is_not_finite(
    fn, base, arg, hint, case_id, part, kind, holder, no_run
):
    # also where +inf is a real value with a meaning (KEPT), in an input
    # class and in an argument that the call does not use: nothing takes
    # such a number
    given = with_imaginary(fn, base, arg, hint, kind, holder, part)
    if "workers" in inspect.signature(fn).parameters and arg != "workers":
        base = {**base, "workers": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # NumPy warns when it drops the part
        out = outcome(lambda: fn(**{**base, arg: given}))
    assert isinstance(out, ValueError | TypeError), (
        f"{case_id} takes {given!r}: {out!r}"
    )
    own = re.match(rf"{re.escape(arg)}\b", str(out))
    listed = case_id in SAYS and re.search(SAYS[case_id], str(out))
    assert own or listed, f"{case_id}, {given!r}: {out}"


EVENT_FIELDS = ("t", "node", "g", "e_rev", "rise", "decay")


def event_with(field, bad):
    """An Event with bad as one of the numbers that a run reads from it."""
    event = Event(5.0)
    value = {"rise": (bad, 0.18), "decay": (0.1, bad)}.get(field, bad)
    object.__setattr__(event, "tau" if value is not bad else field, value)
    return event


@CELLS
@pytest.mark.parametrize("field", EVENT_FIELDS)
@every_complex
def test_a_run_refuses_such_a_part_in_an_event_changed_later(
    cell, field, part, kind, holder, no_run
):
    # an Event checks itself when it is made; the run checks what it reads
    bad = kind(complex(0.1, part))
    event = event_with(field, bad if holder == "alone" else (bad,))
    syn = msoaxon.SynParams(t_end=12.0, events=(event,))
    name = "tau" if field in ("rise", "decay") else field
    with pytest.raises((ValueError, TypeError), match=rf"^events\[0\]\.{name}"):
        msoaxon.run(cell, "Events", 0.0, 10.0, 1.0, 12.0, syn=syn)


SYN_FIELDS = ("t_end", "freq", "gE", "VsynE", "random_in", "diff", "f")


@CELLS
@pytest.mark.parametrize("field", [*SYN_FIELDS, "epsg_tau"])
@pytest.mark.parametrize("stim", ["step", "Synaptic", "EPSG", "sine"])
@every_complex
def test_a_run_refuses_such_a_part_in_a_synparams_changed_later(
    cell, field, stim, part, kind, holder, no_run
):
    bad = kind(complex(0.1, part))
    if field == "epsg_tau":
        bad = (0.1, bad)
    syn = later(**{field: bad if holder == "alone" else (bad,)})
    with pytest.raises((ValueError, TypeError), match=rf"^{field} must be "):
        msoaxon.run(cell, stim, 5.0, 10.0, 1.0, 12.0, syn=syn)


def test_the_fields_tried_are_the_fields_of_numbers():
    numbers = {
        f.name
        for f in dataclasses.fields(msoaxon.SynParams)
        if says_numbers(typing.get_type_hints(msoaxon.SynParams)[f.name])
    }
    # epsg_tau is a bare tuple to the annotations; its own check reads it
    assert numbers == set(SYN_FIELDS)
    assert {
        f.name
        for f in dataclasses.fields(Event)
        if says_numbers(typing.get_type_hints(Event)[f.name])
    } == {"t", "node", "g", "tau", "e_rev"}


BESIDE_THE_TABLE = {
    # what no annotation says is a number, and the pool's helpers
    "r1": lambda bad: Two(params={"r1": bad}),
    "soma_klt_scale": lambda bad: Multi(membrane={"soma_klt_scale": bad}),
    "rise": lambda bad: synaptic.epsg_near(bad, 0.18),
    "decay": lambda bad: synaptic.epsg_floor(0.1, bad),
    "pre": lambda bad: synaptic.PairSource(pre=((0.1, bad),))(0.5, 1.0),
    "tau": lambda bad: synaptic.PairSource(
        inh=synaptic.Inhibition(tau=(0.1, bad))
    )(0.5, 1.0),
    "ev['g']": lambda bad: synaptic.event_currents(
        6.0, np.zeros(1), {**EV, "g": np.array([bad])}, 1.0
    ),
    "workers": lambda bad: msoaxon.batch(
        measure.passive_response, [Two()], workers=bad
    ),
    "seed": lambda bad: msoaxon.batch(
        measure.passive_response, [Two()], workers=1, seed=bad
    ),
    "chunksize": lambda bad: msoaxon.map_tasks(
        abs, [1.0], workers=1, chunksize=bad
    ),
    "max_workers": msoaxon.process_pool,
    "epsg_tau": lambda bad: synaptic.check_epsg_tau((bad, 0.18)),
}


@pytest.mark.parametrize("name", BESIDE_THE_TABLE)
@pytest.mark.parametrize("part", [INF, NAN], ids=["inf", "nan"])
@pytest.mark.parametrize(
    "kind", [np.complex128, complex], ids=["numpy", "python"]
)
def test_such_a_part_is_refused_beside_the_table_too(name, part, kind, no_run):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=rf"^{re.escape(name)} must be "):
            BESIDE_THE_TABLE[name](kind(complex(1.0, part)))


# --- the last points of the eighth check --------------------------------------


@CELLS
@pytest.mark.parametrize("flag", [True, np.True_], ids=["True", "np.True_"])
def test_a_run_refuses_a_bool_as_the_node_of_an_event_changed_later(
    cell, flag, no_run
):
    syn = msoaxon.SynParams(t_end=12.0, events=(event_with("node", flag),))
    with pytest.raises(TypeError, match=r"^events\[0\]\.node must be a number"):
        msoaxon.run(cell, "Events", 0.0, 10.0, 1.0, 12.0, syn=syn)


@pytest.mark.parametrize("holder", [list, np.asarray])
@pytest.mark.parametrize("part", [INF, NAN], ids=["inf", "nan"])
@pytest.mark.parametrize("low", [0.0, False], ids=["floats", "bools"])
def test_markers_with_such_an_imaginary_part_are_refused(holder, part, low):
    col = holder([low, complex(1.0, part), low])
    with warnings.catch_warnings():
        # NumPy warns when it drops the part: the refusal comes first
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"^col must be finite, got "):
            spiking.count_rising_edges(col)


def test_markers_that_are_bools_are_still_counted():
    assert spiking.count_rising_edges([False, True, False, True]) == 2
    assert spiking.count_rising_edges(np.array([0.0, 1.0, 0.0])) == 1


def test_a_row_of_a_record_that_holds_itself_is_refused_by_name():
    row = np.zeros(1, dtype=[("v", "O")])[0]
    row["v"] = row
    try:
        with pytest.raises(ValueError, match=r"^tau must not contain itself"):
            synaptic.ipsg(1.0, tau=(0.1, row))
    finally:
        row["v"] = None


NOT_A_TIME = [np.datetime64("NaT", "ms"), np.timedelta64("NaT", "ms")]


@pytest.mark.parametrize("bad", NOT_A_TIME, ids=["datetime", "timedelta"])
def test_not_a_time_is_refused_where_a_date_was_taken(bad):
    # NaT is what is not finite among NumPy's dates and time spans
    calls = {
        "t": lambda: synaptic.interp_g([0.0, 3.0], [0.0, 1.0], bad),
        "t ": lambda: synaptic.current_event(bad, 1.0),
        "tau": lambda: synaptic.ipsg(1.0, tau=(bad, bad)),
        "tau ": lambda: synaptic.ipsg(1.0, tau=np.array([bad, bad])),
        "x": lambda: spiking.spiking([[bad, bad], [bad, bad]], 1.0, "two"),
        "x ": lambda: spiking.spiking(np.array([[bad, bad]] * 2), 1.0, "two"),
    }
    for name, call in calls.items():
        with pytest.raises(
            ValueError, match=rf"^{name.strip()} must be finite, got "
        ) as info:
            call()
        # NumPy's own value, and not the None that its item() gives
        assert "('NaT'" in str(info.value), name


def test_a_date_or_a_time_span_that_is_one_is_taken_as_before():
    # as on main: these two functions never asked for a number here
    span = np.timedelta64(2, "ms")
    assert synaptic.interp_g([0.0, 3.0], [0.0, 1.0], span) == 2 / 3
    assert synaptic.current_event(span, 1.0).t == span
    with pytest.raises(ValueError, match=r"^v0 must be a number, got "):
        Two(v0=span)
