"""Writing the error for a refused value runs none of the caller's code (#486).

The checks of a cell, a morphology, an option name and a flag showed the value
with its own repr(). _checks.quoted shows it now: the repr() of a plain value,
as before, and only the class of anything else.
"""

import collections
import enum
import fractions

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _checks,
    coincidence,
    initiation,
    measure,
    models,
    multi,
    plotting,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)

RAN = []  # the caller's methods that ran


def _noted(name):
    def method(self, *args):
        RAN.append(name)
        return "the caller's text"

    return method


TEXT = {n: _noted(n) for n in ("__repr__", "__str__", "__format__")}


class Own:
    locals().update(TEXT)


class OwnText(str):
    locals().update(TEXT)


class OwnList(list):
    locals().update(TEXT)


class OwnTwo(Two):
    locals().update(TEXT)


OWN = {
    "object": (Own, "a test_refusal_text.Own object"),
    "text": (lambda: OwnText("no"), "a test_refusal_text.OwnText object"),
    "list": (lambda: OwnList([1]), "a test_refusal_text.OwnList object"),
    "in a list": (lambda: [Own()], "a list object"),
    "in a dict": (lambda: {"a": (Own(),)}, "a dict object"),
    "in an array": (
        lambda: np.array([Own()], dtype=object),
        "array(..., dtype=object) of shape (1,)",
    ),
}


def args(stim="step", model_type="active-full"):
    """The arguments of a model's own function, by position."""
    return stim, 5.0, 10.0, 100.0, 3, model_type, 12.0, -68.0, 1


def run(cell, stim="step", **kw):
    return msoaxon.run(cell, stim, 5.0, 10.0, 100.0, 12.0, **kw)


def params(model_type="active-full", **kw):
    return two.get_params(-68.0, 3, 1, model_type, **kw)


def halving(stim):
    return threshold.halving_threshold(stim, 1, 1, 10.0, 100.0, workers=1)


def pair(stim, input_node2=None, dt_inh=None):
    """The check of a pair's stimulus, which only private callers name."""
    return coincidence._check_site(stim, input_node2, dt_inh)


X = np.zeros((5, 2))
WHERE = {
    "a search's cell": lambda v: coincidence.coincident_threshold(
        v, events=(synaptic.Event(5.0),)
    ),
    "a run's cell": run,
    "batch's cell": lambda v: msoaxon.batch(
        somatic.rheobase_current, [v], workers=1
    ),
    "calibrated_gna2's cell": lambda v: coincidence.calibrated_gna2(v, 40.0),
    "morph": lambda v: Multi(morph=v),
    "a cell's model type": lambda v: run(Two(model_type=v)),
    "mso_axon's model type": lambda v: multi.mso_axon(*args(model_type=v)),
    "two_cpt's model type": lambda v: two.two_cpt(*args(model_type=v)),
    "halving_threshold's stim": halving,
    "run's stim": lambda v: run(Multi(), v),
    "two_cpt's stim": lambda v: two.two_cpt(*args(v)),
    "a pair's stim": pair,
    "stim beside dt_inh": lambda v: pair(v, dt_inh=0.1),
    "membrane's klt_to_leak": lambda v: multi.membrane(-68.0, klt_to_leak=v),
    "get_params' klt_to_leak": lambda v: params(klt_to_leak=v),
    "input_scaling": lambda v: run(Multi(), input_scaling=v),
    "a flag of membrane": lambda v: multi.membrane(-68.0, rebalance_rest=v),
    "a flag of get_params": lambda v: params(klt_to_m=v),
    "a graph's type": lambda v: plotting.graphing(
        {"node": 3, "Type": v}, *[X[:, 0]] * 6
    ),
}


@pytest.mark.parametrize("own", OWN)
@pytest.mark.parametrize("where", WHERE)
def test_a_refusal_shows_the_class_and_runs_nothing(where, own):
    make, text = OWN[own]
    value = make()
    RAN.clear()
    with pytest.raises((TypeError, ValueError)) as error:
        WHERE[where](value)
    message = str(error.value)
    assert not RAN
    # a setting that is an array is read into a tuple first
    assert text in message or (
        own == "in an array" and "a tuple obj" in message
    )


# a class of the caller's that holds a name which another check then refuses
KNOWN_NAMES = {
    "scaling of a Two": lambda: run(Two(), input_scaling=OwnText("none")),
    "input_node2": lambda: pair(OwnText("EPSGpair"), input_node2=3),
    "input_node2 of a run": lambda: multi.mso_axon(
        *args(OwnText("EPSG")), input_node2=3
    ),
    "a Two's model type": lambda: multi.mso_axon(
        *args(model_type=OwnText("Active-sodium"))
    ),
    "gh": lambda: params(OwnText("passive"), gh=1.0),
    "gKHT2": lambda: params(OwnText("passive"), gKHT2=1.0),
    "gM1": lambda: params(OwnText("passive"), gM1=1.0),
    "no axis": lambda: threshold.sweep_x(OwnText("step"), 1),
    "columns": lambda: spiking.spiking(X[:, :1], 20.0, OwnText("two")),
    "model": lambda: spiking.spiking(X, 20.0, OwnText("no")),
}


@pytest.mark.parametrize("case", KNOWN_NAMES)
def test_a_known_name_of_the_callers_class_is_shown_the_same_way(case):
    RAN.clear()
    with pytest.raises(ValueError, match=r"a test_refusal_text\.OwnText obj"):
        KNOWN_NAMES[case]()
    assert not RAN


def test_a_cell_of_the_callers_class_and_a_setting():
    RAN.clear()
    with pytest.raises(TypeError, match=r"got a test_refusal_text\.OwnTwo obj"):
        initiation.initiation_fractions(OwnTwo())
    with pytest.raises(ValueError, match=r"got a test_refusal_text\.Own obj"):
        Multi(membrane={"klt_to_leak": Own()})
    assert not RAN


def test_the_description_asks_nothing_of_the_object_or_its_class():
    """Not one method: each of these raises, and so does the metaclass."""

    def raises(self, *args, **kw):
        raise AssertionError("the caller's code ran")

    both = "repr str format eq hash getattribute getattr"
    of_object = f"{both} bool len iter getitem contains float index array"
    of_class = f"{both} instancecheck subclasscheck"
    trap, meta_trap = (
        {"__module__": "app", **{f"__{n}__": raises for n in names.split()}}
        for names in (of_object, of_class)
    )
    meta = type("Meta", (type,), meta_trap)
    for base in (object, str, list, dict, float):
        kind = type.__call__(meta, "Hostile", (base,), dict(trap))
        value = base.__new__(kind)
        assert _checks.quoted(value) == "an app.Hostile object"
        assert _checks.quoted([value]) == "a list object"
        assert _checks.quoted({"a": value}) == "a dict object"
        # a class with a metaclass: that decides its repr
        assert _checks.quoted(kind) == "an app.Meta object"


CELL = "cell must be a Multi or a Two, got "
TYPES = (
    "('passive', 'active-KLT', 'active-H', 'active-KLT+H', 'active-sodium', "
    "'Active-sodium', 'active-KHT', 'active-full')"
)


# word for word as in 2.0: this test passes without the change too
@pytest.mark.parametrize(
    "value",
    [
        "nope",
        "x" * 90,
        np.str_("nope"),
        b"no",
        None,
        3,
        2.5,
        True,
        1j,
        np.float64(2.5),
        fractions.Fraction(1, 2),
        range(3),
        [1, 2],
        list(range(9)),
        (1, "a"),
        [[1.0], (2, None)],
        {"a": [1]},
        {},
        {1},
        frozenset({1}),
        np.arange(50.0),
        np.array(["a"]),
        synaptic.Event(1.0),
        coincidence.Relative(0.5),
        synaptic.SynParams(),
        Two,
        run,
        len,
    ],
    ids=lambda v: type(v).__name__,
)
def test_a_plain_value_is_shown_as_before(value):
    with pytest.raises(TypeError) as error:
        models._kind(value)
    assert str(error.value) == f"{CELL}{value!r}"


# the same: whole texts of ordinary mistakes
@pytest.mark.parametrize(
    ("call", "text"),
    [
        (lambda: models._kind("active-full"), f"{CELL}'active-full'"),
        (
            lambda: params("active"),
            f"unknown model type 'active'; expected one of {TYPES}",
        ),
        (
            lambda: multi.mso_axon(*args(model_type="Active-sodium")),
            "unknown model type 'Active-sodium'; did you mean 'active-sodium'?",
        ),
        (lambda: two.two_cpt(*args("steps")), "unknown stim 'steps'"),
        (
            lambda: params(klt_to_leak="cord"),
            "klt_to_leak must be None, \"chord\" or \"slope\", got 'cord' "
            "(klt_to_leak of get_params())",
        ),
        (
            lambda: params(klt_to_m="no"),
            "klt_to_m must be True or False, got 'no' "
            "(klt_to_m of get_params())",
        ),
        (
            lambda: initiation.initiation_fractions(Two()),
            "initiation_fractions needs a Multi, got Two(v0=-68.0, node=3, "
            "model_type='active-full', params=None, tol=1e-08)",
        ),
        (
            lambda: coincidence.calibrated_gna2([1, "a"], 40.0),
            "calibrated_gna2 needs a Two, got [1, 'a']",
        ),
    ],
)
def test_the_text_of_an_ordinary_mistake_is_as_before(call, text):
    with pytest.raises((TypeError, ValueError)) as error:
        call()
    assert str(error.value) == text


class Equal:
    """Not a str, but it says it equals one."""

    def __eq__(self, other):
        return other == "active-full"

    def __hash__(self):
        return hash("active-full")


@pytest.mark.parametrize(
    "name",
    [
        np.str_("active-full"),
        enum.StrEnum("Types", {"FULL": "active-full"}).FULL,
        OwnText("active-full"),
        Equal(),
    ],
    ids=lambda v: type(v).__name__,
)
def test_what_equals_an_option_name_is_still_taken(name):
    want = two.two_cpt(*args())
    for got, exact in zip(
        two.two_cpt(*args(model_type=name)), want, strict=True
    ):
        np.testing.assert_array_equal(got, exact)


class Trap(str):
    """Text of the caller's for a print option: NumPy asks its length."""

    def _raises(self, *args):
        raise AssertionError("the caller's print option ran")

    __len__ = __str__ = __repr__ = __format__ = __add__ = __radd__ = _raises


def _trapped(*args, **kw):
    raise AssertionError("the caller's print option ran")


TRAPS = {
    "nanstr": {"nanstr": Trap("nan")},
    "infstr": {"infstr": Trap("inf")},
    "formatter": {"formatter": {"all": _trapped}},
    "override_repr": {"override_repr": _trapped},
}
NAN = np.array([np.nan])
NAN_0D = np.array(np.nan)
TRAIN = np.array([np.nan, np.inf])
T = np.linspace(0.0, 10.0, 5)

# where an array of the caller's is shown in an error
ARRAYS = {
    "morph": lambda: Multi(morph=TRAIN),
    "morph in a list": lambda: Multi(morph=[TRAIN]),
    "morph of a dtype": lambda: Multi(morph=np.array([1j * np.nan])),
    "a cell": lambda: models._kind(TRAIN),
    "a bool array": lambda: Two(v0=np.array([True])),
    "nodes": lambda: synaptic.bilateral_events(0, 1, nodes=NAN),
    "v0": lambda: Two(v0=NAN_0D),
    "tol": lambda: Two(tol=NAN),
    "t_end": lambda: msoaxon.run(Two(), "step", 5.0, 10.0, 100.0, NAN),
    "start": lambda: msoaxon.run(Two(), "ramp", NAN, 10.0, 100.0, 12.0),
    "gM1": lambda: params(gM1=NAN),
    "a scale of membrane": lambda: multi.membrane(-68.0, soma_klt_scale=NAN_0D),
    "internode_scale": lambda: multi.with_axon(internode_scale=NAN),
    "epsg_tau": lambda: synaptic.SynParams(epsg_tau=TRAIN),
    "ih_axon_curve": lambda: params(ih_axon_curve=TRAIN),
    "delay": lambda: coincidence.coincident_threshold(Two(), delay=NAN_0D),
    "rel_tol": lambda: coincidence.coincident_threshold(Two(), rel_tol=NAN),
    "p": lambda: measure.tuning_summary(T, np.full(5, -1.0)),
    "a changed epsg_tau": lambda: run(
        Two(), syn=_changed(synaptic.SynParams(), epsg_tau=(TRAIN, 1.0))
    ),
}


def _changed(value, **fields):
    """An input object whose fields were set after it was made."""
    for name, field in fields.items():
        object.__setattr__(value, name, field)
    return value


def _refusal(call):
    with pytest.raises((TypeError, ValueError)) as error:
        call()
    return type(error.value), str(error.value)


@pytest.mark.parametrize("option", TRAPS)
@pytest.mark.parametrize("where", ARRAYS)
def test_the_callers_print_options_do_not_apply(where, option):
    if option not in np.get_printoptions():
        pytest.skip(f"this NumPy has no {option}")
    want = _refusal(ARRAYS[where])
    with np.printoptions(**TRAPS[option]):
        assert _refusal(ARRAYS[where]) == want


ODD = {
    "edgeitems": 1,
    "floatmode": "fixed",
    "formatter": {"all": _trapped},
    "infstr": "INF",
    "legacy": "1.25",
    "linewidth": 20,
    "nanstr": "NAN",
    "override_repr": _trapped,
    "precision": 2,
    "sign": "+",
    "suppress": True,
    "threshold": 4,
}


def test_every_print_option_is_numpys_own_and_the_callers_come_back():
    default = np.get_printoptions()
    odd = {k: v for k, v in ODD.items() if k in default}
    assert set(odd) == set(default)  # an option NumPy adds is missed here

    def fails(_):
        raise ZeroDivisionError

    with np.printoptions(**odd):
        before = np.get_printoptions()
        assert _checks._printed(0, lambda _: np.get_printoptions()) == default
        assert np.get_printoptions() == before
        with pytest.raises(ZeroDivisionError):
            _checks._printed(0, fails)
        assert np.get_printoptions() == before
        assert before["formatter"] is odd["formatter"]
    assert np.get_printoptions() == default


# with NumPy's default options, word for word as before the change
@pytest.mark.parametrize(
    "value",
    [
        np.array([np.nan, 1.0, -np.inf]),
        np.arange(2000.0) / 3,
        np.ones((2, 3), np.float32),
        np.array([True, False]),
        np.array([1j]),
        np.array(3.0),
        [np.array([1.5]), "a"],
    ],
    ids=["nan", "long", "float32", "bool", "complex", "0-d", "in a list"],
)
def test_an_ordinary_array_is_shown_as_numpy_writes_it(value):
    assert _refusal(lambda: models._kind(value))[1] == f"{CELL}{value!r}"


def test_a_text_that_was_str_of_a_value_still_is():
    # not repr: that of a NumPy number is np.float64(-1.0)
    for value in (np.float64(-1.0), np.array(-1.0), -1.0):
        text = _refusal(lambda v=value: multi.membrane(-68.0, q10=v))[1]
        assert text == f"q10 must be > 0, got {value} (q10 of membrane())"


# one case for each kind of array that docs/port.md names
@pytest.mark.parametrize(
    ("value", "text"),
    [
        (np.array([1.0, 2.0]), "array([1., 2.])"),
        (np.array([Own()]), "array(..., dtype=object) of shape (1,)"),
        (
            np.zeros(2, [("a", float)]),
            f"array(..., dtype={_checks._class_name(type(np.dtype('V8')))}) "
            "of shape (2,)",
        ),
        (np.ma.array([1.0]), "a numpy.ma.MaskedArray object"),
        (np.ones(1).view(type("Mine", (np.ndarray,), {})), "a "),
    ],
    ids=["ordinary", "object", "structured", "masked", "own class"],
)
def test_each_kind_of_array_is_shown_as_the_docs_say(value, text):
    message = _refusal(lambda: Multi(morph=value))[1]
    assert f"Got {text}" in message


# --- what a run finds in an object that was changed after it was made -------


@pytest.mark.parametrize("nested", [[[[1.0]]], [[0.2, 0.3], [1.0, 2.0]]])
@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
@pytest.mark.parametrize(
    ("stim", "field", "what"),
    [
        ("step", "epsg_tau", "two numbers (rise, decay)"),
        ("Synaptic", "epsg_tau", "two numbers (rise, decay)"),
        ("Synaptic", "diff", "one number"),
    ],
)
def test_a_nested_number_is_refused_by_name(cell, stim, field, what, nested):
    syn = _changed(synaptic.SynParams(), **{field: nested})
    kind, text = _refusal(lambda: run(cell, stim, syn=syn))
    assert kind is TypeError
    # a run reads the time constants as a tuple
    got = tuple(nested) if field == "epsg_tau" else nested
    assert text == (
        f"syn.{field} must be {what}, got {got} (syn.{field} of msoaxon.run())"
    )


def test_a_number_nested_very_deep_is_named_too():
    deep = 1.0
    for _ in range(100):
        deep = [deep]
    for stim, field, shown in (
        ("step", "epsg_tau", "a tuple object"),
        ("Synaptic", "diff", "a list object"),
    ):
        syn = _changed(synaptic.SynParams(), **{field: deep})
        kind, text = _refusal(
            lambda stim=stim, syn=syn: run(Two(), stim, syn=syn)
        )
        assert kind is TypeError
        assert text.startswith(f"syn.{field} must be ")
        assert text.endswith(f"got {shown} (syn.{field} of msoaxon.run())")


@pytest.mark.parametrize(
    ("tau", "kind"),
    [
        ([[0.2, 0.3], [1.0, 2.0]], TypeError),
        ([1.0, [2.0]], TypeError),
        ([[[1.0]]], ValueError),
        (2.0, TypeError),
    ],
)
def test_time_constants_that_are_no_pair_are_named(tau, kind):
    assert _refusal(lambda: synaptic.check_epsg_tau(tau)) == (
        kind,
        f"epsg_tau must be two numbers (rise, decay), got {tau}",
    )


GOOD = synaptic.Event(5.0, 1, 40.0)


@pytest.mark.parametrize("holder", [tuple, list, collections.deque])
@pytest.mark.parametrize(
    "more", [{}, {"criterion": coincidence.Relative(0.5)}], ids=["", "relative"]
)
@pytest.mark.parametrize(
    ("field", "value", "kind", "says"),
    [
        (
            "g",
            "x",
            _checks.NotPlainError,
            "a number, got 'x': text is not taken",
        ),
        ("g", True, TypeError, "a number, not a bool, got True"),
        ("t", 25.0, ValueError, "in [0, t_end=20.0), got 25.0"),
        ("node", 99, ValueError, "1..45 (1-indexed), got 99"),
    ],
)
def test_a_bad_event_of_event_lists_is_named_with_the_function(
    holder, more, field, value, kind, says
):
    bad = _changed(synaptic.Event(5.0, 1, 40.0), **{field: value})
    lists = [(GOOD,), holder([GOOD, bad])]
    name = f"event_lists[1][1].{field}"
    assert _refusal(
        lambda: coincidence.spiking_trials(Two(), lists, workers=1, **more)
    ) == (kind, f"{name} must be {says} ({name} of spiking_trials())")


def test_another_error_of_the_trials_stays_as_it_is(monkeypatch):
    error = ValueError("events[0] of the caller's own")

    def fail(*args, **kw):
        raise error

    monkeypatch.setattr(coincidence, "_resolve_criterion", fail)
    with pytest.raises(ValueError, match="the caller's own") as e:
        coincidence.spiking_trials(Two(), [(GOOD,)], workers=1)
    assert e.value is error


def test_an_event_of_the_callers_class_is_not_read_again():
    class Mine(synaptic.Event):
        pass

    late = Mine(25.0, 1, 40.0)
    kind, text = _refusal(
        lambda: coincidence.spiking_trials(Two(), [(late,)], workers=1)
    )
    assert (kind, text) == (
        ValueError,
        "events[0].t must be in [0, t_end=20.0), got 25.0",
    )
