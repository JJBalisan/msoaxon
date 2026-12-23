"""The fifth review of #431: the fields that are used are the fields checked.

An object of an input class (an Event, an Inhibition) holds numbers that a
caller can change after it was made, and a class derived from one can add
fields of its own. So what reads a field checks that field, by name, when
it reads it: being of a registered class says nothing about the value.
Here are that rule for every reader and every field, the reproductions of
the review, and its smaller findings: the classes of #479's helpers asked
by identity, keywords read once in any form, and the advice for numbers
that a float cannot hold.
"""

import collections
import dataclasses
import decimal
import fractions
import time

import numpy as np
import pytest

from msoaxon import (
    Event,
    Two,
    _checks,
    coincidence,
    models,
    resonance,
    synaptic,
    threshold,
)
from msoaxon.synaptic import Fixed, Inhibition, PairSource


class Recorder:
    """Counts every use of it as a number; none must happen."""

    calls = 0

    def _used(self, *_):
        Recorder.calls += 1
        return 1.0

    __mul__ = __rmul__ = __add__ = __radd__ = __sub__ = __rsub__ = _used
    __float__ = __index__ = __int__ = __neg__ = _used
    __gt__ = __lt__ = __ge__ = __le__ = __eq__ = __ne__ = _used
    __hash__ = None

    def __repr__(self):
        Recorder.calls += 1
        raise RuntimeError("called repr")


@pytest.fixture
def unused():
    Recorder.calls = 0
    yield
    assert Recorder.calls == 0


VALUES = {
    "Fraction": lambda: fractions.Fraction(1, 2),
    "bool": lambda: True,
    "object": Recorder,
}


def _event(field, value):
    event = Event(5.0, 1, 30.0)
    object.__setattr__(event, field, value)  # after the checks of Event()
    return event


READERS = {
    "event_arrays": lambda e: synaptic.event_arrays([e]),
    "Fixed()": lambda e: Fixed([e])(0.0, 1.0),
    "a list as events": lambda e: coincidence.coincident_threshold(
        Two(), events=[e]
    ),
    "a function as events": lambda e: coincidence.coincident_threshold(
        Two(), events=lambda delay, amp: [e]
    ),
    "spiking_trials": lambda e: coincidence.spiking_trials(
        Two(), [[e]], workers=1
    ),
    "spiking_trials, Relative": lambda e: coincidence.spiking_trials(
        Two(), [[e]], workers=1, criterion=coincidence.Relative(0.5)
    ),
    "spiking_trials, a deque": lambda e: coincidence.spiking_trials(
        Two(),
        [collections.deque([e])],
        workers=1,
        criterion=coincidence.Relative(0.5),
    ),
}


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("field", ["t", "node", "g", "tau", "e_rev"])
@pytest.mark.parametrize("value", VALUES)
def test_every_reader_checks_the_fields_of_an_event(
    reader, field, value, unused
):
    with pytest.raises(TypeError, match=rf"\.{field} must be"):
        READERS[reader](_event(field, VALUES[value]()))


@pytest.mark.parametrize("field", ["dt", "node", "g", "e_rev", "tau"])
@pytest.mark.parametrize("value", VALUES)
def test_every_reader_checks_the_fields_of_an_inhibition(field, value, unused):
    changed = Inhibition()
    object.__setattr__(changed, field, VALUES[value]())
    with pytest.raises(TypeError, match=rf"inh\.{field} must be"):
        PairSource(inh=changed)
    inh = Inhibition()
    source = PairSource(inh=inh)
    object.__setattr__(inh, field, VALUES[value]())  # after PairSource()
    with pytest.raises(TypeError, match=rf"inh\.{field} must be"):
        source(0.0, 1.0)
    with pytest.raises(TypeError, match=rf"inh\.{field} must be"):
        coincidence.coincident_threshold(Two(), events=source)


@pytest.mark.parametrize(
    "field, around",
    [
        ("start", lambda v: v),
        ("node", lambda v: v),
        ("node2", lambda v: v),
        ("tau", lambda v: (v, 0.18)),
        ("pre", lambda v: ((v, 1.0),)),
        ("pre", lambda v: ((1.0, v),)),
    ],
    ids=["start", "node", "node2", "tau", "pre, a time", "pre, a peak"],
)
@pytest.mark.parametrize("value", VALUES)
def test_a_source_checks_its_own_fields_at_every_call(
    field, around, value, unused
):
    source = PairSource()
    object.__setattr__(source, field, around(VALUES[value]()))
    with pytest.raises(TypeError, match=rf"{field}\S* must "):
        source(0.0, 1.0)
    with pytest.raises(TypeError, match=rf"{field}\S* must "):
        coincidence.coincident_threshold(Two(), events=source)


@pytest.mark.parametrize("value", VALUES)
def test_a_source_checks_what_it_is_called_with(value, unused):
    for source in (PairSource(), Fixed([Event(5.0, 1, 30.0)])):
        with pytest.raises(TypeError, match="^amp must be"):
            source(0.0, VALUES[value]())
    with pytest.raises(TypeError, match="^delay must be"):
        PairSource()(VALUES[value](), 1.0)


@dataclasses.dataclass(frozen=True)
class Pulse(Event):
    """An Event with a field that Event does not declare."""

    dt: float = 0.0


@pytest.mark.parametrize("value", VALUES)
def test_a_field_that_the_given_class_adds_is_checked_where_read(value, unused):
    # PairSource reads inh.dt: a Pulse is an Event, and Event has no dt
    # an object of a class of the caller's is not read when the source is
    # made (as on main): the call that reads its dt refuses it
    made = PairSource(inh=Pulse(5.0, dt=VALUES[value]()))
    with pytest.raises(TypeError, match=r"inh\.dt must be"):
        made(0.0, 1.0)
    pulse = Pulse(5.0)
    source = PairSource(inh=pulse)
    object.__setattr__(pulse, "dt", VALUES[value]())
    with pytest.raises(TypeError, match=r"inh\.dt must be"):
        source(0.0, 1.0)
    with pytest.raises(TypeError, match=r"inh\.dt must be"):
        coincidence.coincident_threshold(Two(), events=source)


def test_a_plain_field_that_the_given_class_adds_is_taken():
    source = PairSource(inh=Pulse(5.0, dt=0.5))
    assert source(0.0, 1.0)[0].t == source.start + 0.5


@pytest.mark.parametrize("value", VALUES)
def test_a_field_added_to_an_inhibition_is_checked_where_read(value, unused):
    @dataclasses.dataclass(frozen=True)
    class Timed(Inhibition):
        t: float = 0.0

    with pytest.raises(TypeError, match=r"events\[0\]\.t must be"):
        synaptic.event_arrays([Timed(t=VALUES[value]())])
    assert synaptic.event_arrays([Timed(t=0.5)])["t"].tolist() == [0.5]


class SaysFloat(type):
    """A class of this metaclass says it equals float."""

    def __eq__(cls, other):
        return other is float or other is cls

    def __hash__(cls):
        return hash(float)


class Pretender(metaclass=SaysFloat):
    def __float__(self):
        Recorder.calls += 1
        return 7.0

    def __eq__(self, other):
        Recorder.calls += 1
        return True

    __hash__ = None


def test_a_class_that_says_it_is_float_is_none_to_the_pasted_call(unused):
    # the helpers that came with #479 asked `type(value) in (...)`
    value = Pretender()
    assert models._code(value) != "7.0"
    assert coincidence._is_default(value, 1.0) is False
    assert coincidence._plain(value) is False
    assert models._code(7.0) == "7.0"
    assert coincidence._is_default(1.0, 1.0) is True


class ReadOnce(collections.UserDict):
    """A mapping that may be asked for its keys once."""

    asked = 0

    def keys(self):
        ReadOnce.asked += 1
        assert ReadOnce.asked == 1
        return super().keys()


def test_keywords_handed_on_are_read_once():
    ReadOnce.asked = 0
    assert threshold.halving_threshold(
        "EPSGpair", 0, 3, 10.0, 100.0, workers=1, model_kw=ReadOnce(tend=30.0)
    ) == ([], [])
    assert ReadOnce.asked == 1


@pytest.mark.parametrize(
    "make",
    [
        lambda value: [("max_step", value)],
        lambda value: iter([("max_step", value)]),
        lambda value: (pair for pair in [("max_step", value)]),
    ],
    ids=["list of pairs", "iterator of pairs", "generator of pairs"],
)
def test_keywords_given_as_pairs_are_the_ones_checked(make):
    # dict() takes pairs, so the search is given them: with no point, too
    with pytest.raises(_checks.NotPlainError) as e:
        threshold.halving_threshold(
            "EPSGpair", 0, 3, 10.0, 100.0, workers=1, model_kw=make("0.5")
        )
    assert "model_kw['max_step'] of halving_threshold()" in str(e.value)
    assert threshold.halving_threshold(
        "EPSGpair", 0, 3, 10.0, 100.0, workers=1, model_kw=make(0.5)
    ) == ([], [])


def test_keywords_of_best_frequency_given_as_pairs_are_checked():
    with pytest.raises(_checks.NotPlainError) as e:
        resonance.best_frequency(
            resonance.soma_impedance,
            Two(),
            [100.0, 200.0],
            maximum=True,
            workers=1,
            kw=[("amp", "1")],
        )
    assert "kw['amp'] of best_frequency()" in str(e.value)


@pytest.mark.skipif(
    "override_repr" not in np.get_printoptions(),
    reason="this NumPy has no override_repr",
)
@pytest.mark.parametrize(
    "array", [np.array([True]), np.array([1j]), np.array(["a"])]
)
def test_the_text_of_a_refused_array_runs_no_repr_of_the_caller_s(array):
    def override(_):
        raise RuntimeError("called override_repr")

    with (
        np.printoptions(override_repr=override),
        pytest.raises(TypeError, match="^v0 must be") as e,
    ):
        Two(v0=array)
    assert "array(..., dtype=" in str(e.value)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize(
    "text", ["1e500000000", "-1e500000000", "1e-500000000"]
)
def test_the_advice_for_a_decimal_builds_no_huge_number(text, whole):
    # its exact ratio has half a thousand million digits: the exponent says
    # at once that no float holds it
    start = time.perf_counter()
    with pytest.raises(_checks.NotPlainError) as e:
        _checks.only_plain("x", decimal.Decimal(text), "f", whole=whole)
    assert time.perf_counter() - start < 1.0
    assert "Pass " not in str(e.value)


@pytest.mark.parametrize("text", ["1e500", "-1e500", "1e-999", "-1e-999"])
def test_no_float_is_advised_for_text_that_it_would_lose(text):
    assert float(text) in (float("inf"), float("-inf"), 0.0)
    with pytest.raises(_checks.NotPlainError) as e:
        Two(v0=text)
    assert "Pass " not in str(e.value)


@pytest.mark.parametrize("text", ["-65", "-65.5", "0", "0.0", "-0e5", "1e300"])
def test_float_is_advised_for_text_that_it_keeps(text):
    with pytest.raises(_checks.NotPlainError, match=r"Pass float\(\.\.\.\)"):
        Two(v0=text)
