"""The four gaps of the fourth review of #465 (#431).

1. A changed event in a holder that is no plain list or tuple (a named
   tuple, a deque), or an object that is only like an Event or an
   Inhibition, reached the arithmetic of an event source.
2. The text of a refusal could still run code of the caller's: a record
   dtype's title, a StringDType's na_object, a class name of a text class,
   a formatter in NumPy's print options.
3. Keywords handed on in an OrderedDict or a UserDict, or under a
   numpy.str_ name, were not checked at the entry.
4. Advice that was then not taken, or that lost the number.
"""

import collections
import decimal
import fractions
import types

import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _checks, resonance, synaptic, threshold


class Recorder:
    """Counts every use of it as a number; none must happen."""

    calls = 0

    def _used(self, *_):
        Recorder.calls += 1
        return 1.0

    __mul__ = __rmul__ = __add__ = __radd__ = __float__ = _used

    def __repr__(self):
        Recorder.calls += 1
        raise RuntimeError("called repr")


@pytest.fixture
def unused():
    Recorder.calls = 0
    yield
    assert Recorder.calls == 0


def _holders(event):
    class OwnList(list):
        pass

    return {
        "named tuple": collections.namedtuple("Pack", "a")(event),
        "deque": collections.deque([event]),
        "list class": OwnList([event]),
        "tuple": (event,),
        "list": [event],
    }


@pytest.mark.parametrize(
    "holder", ["named tuple", "deque", "list class", "tuple", "list"]
)
@pytest.mark.parametrize("g", [fractions.Fraction(1, 2), True, Recorder()])
def test_a_changed_event_is_refused_in_any_holder(holder, g, unused):
    event = Event(5.0)
    events = _holders(event)[holder]
    source = synaptic.Fixed(events)
    object.__setattr__(event, "g", g)
    with pytest.raises(TypeError, match=r"\.g must be a number"):
        source(0.0, 2.0)
    with pytest.raises(TypeError, match=r"\.g must be a number"):
        synaptic.event_arrays(events)


@pytest.mark.parametrize("holder", ["named tuple", "deque", "list class"])
def test_events_in_any_holder_are_still_taken(holder):
    events = _holders(Event(5.0, g=2.0))[holder]
    assert synaptic.Fixed(events)(0.0, 3.0) == (Event(5.0, g=6.0),)
    assert synaptic.event_arrays(events)["g"].tolist() == [2.0]
    assert synaptic.event_arrays(iter(events))["g"].tolist() == [2.0]


@pytest.mark.parametrize("g", [fractions.Fraction(1, 2), Recorder()])
def test_what_is_only_like_an_event_is_read_before_its_product(g, unused):
    like = types.SimpleNamespace(t=5.0, node=1, g=g, tau=(0.1, 0.18), e_rev=0.0)
    with pytest.raises(_checks.NotPlainError, match=r"events\[0\]\.g"):
        synaptic.Fixed((like,))(0.0, 2.0)


@pytest.mark.parametrize("field", ["dt", "node", "g", "e_rev"])
@pytest.mark.parametrize("value", [fractions.Fraction(1, 2), Recorder()])
def test_what_is_only_like_an_inhibition_is_read(field, value, unused):
    like = types.SimpleNamespace(
        dt=0.0, node=1, g=1.0, tau=(0.1, 1.0), e_rev=-90.0
    )
    setattr(like, field, value)
    source = synaptic.PairSource()
    object.__setattr__(source, "inh", like)
    with pytest.raises(_checks.NotPlainError, match=rf"inh\.{field} must be"):
        source(0.1, 1.0)


def _titled():
    return np.empty(1, dtype=[((Recorder(), "value"), "f8")])


def _object_field():
    return np.empty(1, dtype=[("value", "O")])


def _string_dtype():
    if not hasattr(np.dtypes, "StringDType"):
        pytest.skip("this NumPy has no StringDType")

    class Quiet(Recorder):
        armed = False

        def __repr__(self):
            if Quiet.armed:
                return Recorder.__repr__(self)
            return "Quiet()"

    array = np.array(["a"], dtype=np.dtypes.StringDType(na_object=Quiet()))
    Quiet.armed = True
    return array


@pytest.mark.parametrize("make", [_titled, _object_field, _string_dtype])
def test_the_text_of_a_refused_array_asks_nothing_of_its_dtype(make, unused):
    array = make()
    with pytest.raises(_checks.NotPlainError, match="v0 must be a plain array"):
        Two(v0=array)


def test_the_text_of_a_refusal_asks_nothing_of_a_class_name(unused):
    class Name(str):
        def __format__(self, spec):
            raise RuntimeError("called format")

        def __str__(self):
            raise RuntimeError("called str")

    kind = type("Kind", (), {})
    kind.__name__ = Name("Odd")
    with pytest.raises(_checks.NotPlainError, match=r"Odd object"):
        Two(v0=kind())


@pytest.mark.parametrize(
    "array", [np.array([True]), np.array([1j]), np.array(["a"])]
)
def test_the_text_of_a_refused_array_runs_no_formatter(array):
    def formatter(_):
        raise RuntimeError("called formatter")

    with (
        np.printoptions(formatter={"all": formatter}),
        pytest.raises(TypeError, match="^v0 must be") as e,
    ):
        Two(v0=array)
    assert "array(..., dtype=" in str(e.value)
    with pytest.raises(TypeError, match="^v0 must be") as e:
        Two(v0=array)  # without one, the array is shown as before
    assert repr(array)[:8] in str(e.value)


@pytest.mark.parametrize(
    "model_kw",
    [
        collections.OrderedDict(max_step="0.5"),
        collections.UserDict(max_step="0.5"),
        {np.str_("max_step"): "0.5"},
        {"max_step": "0.5"},
    ],
    ids=["OrderedDict", "UserDict", "numpy.str_ name", "dict"],
)
def test_keywords_handed_on_are_checked_in_every_form(model_kw):
    # no point, so nothing runs: the check is at the entry
    with pytest.raises(_checks.NotPlainError) as e:
        threshold.halving_threshold(
            "EPSGpair", 0, 3, 10.0, 100.0, workers=1, model_kw=model_kw
        )
    assert "model_kw['max_step'] of halving_threshold()" in str(e.value)


def test_plain_keywords_in_another_form_are_taken():
    model_kw = collections.OrderedDict(max_step=0.5)
    assert threshold.halving_threshold(
        "EPSGpair", 0, 3, 10.0, 100.0, workers=1, model_kw=model_kw
    ) == ([], [])


def test_a_keyword_under_a_numpy_name_is_best_frequency_s_own():
    with pytest.raises(_checks.NotPlainError) as e:
        resonance.best_frequency(
            resonance.soma_impedance,
            Two(),
            [100.0, 200.0],
            maximum=True,
            workers=1,
            kw={np.str_("amp"): "1"},
        )
    assert "kw['amp'] of best_frequency()" in str(e.value)


def test_text_for_workers_is_told_int():
    with pytest.raises(_checks.NotPlainError, match=r"Pass int\(\.\.\.\)"):
        msoaxon.map_tasks(abs, [-1, -2], workers="2")
    assert msoaxon.map_tasks(abs, [-1, -2], workers=int("2")) == [1, 2]


def test_a_membrane_number_is_not_told_to_pass_a_list():
    with pytest.raises(_checks.NotPlainError) as e:
        Multi(membrane={"soma_klt_scale": range(1, 2)})
    assert "Pass " not in str(e.value)
    assert Multi(membrane={"soma_klt_scale": 1.0}).membrane == (
        ("soma_klt_scale", 1.0),
    )


@pytest.mark.parametrize(
    "value",
    [
        fractions.Fraction(2**1024 - 1),
        -fractions.Fraction(2**1024 - 1),
        fractions.Fraction(1, 10**999),
        decimal.Decimal("1e500"),
        decimal.Decimal("-1e500"),
        decimal.Decimal("1e-999"),
    ],
)
def test_no_float_is_advised_where_it_would_lose_the_number(value):
    with pytest.raises(_checks.NotPlainError) as e:
        Two(v0=value)
    assert "Pass " not in str(e.value)


@pytest.mark.parametrize(
    "value",
    [
        fractions.Fraction(-65),
        fractions.Fraction(-131, 2),
        decimal.Decimal("-65"),
        decimal.Decimal("-65.5"),
        decimal.Decimal("0"),
        fractions.Fraction(0),
    ],
)
def test_float_is_advised_where_it_keeps_the_number(value):
    with pytest.raises(_checks.NotPlainError, match=r"Pass float\(\.\.\.\)"):
        Two(v0=value)
    assert Two(v0=float(value)).v0 == float(value)
