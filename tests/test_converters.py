"""X.of(obj): one of msoaxon's own objects from one of the caller's (#493).

Every class that has `of`, from every kind of object that a caller may
have: one of a derived class, one that only has the fields, a named tuple
and a plain namespace. What is not converted is used as before
(tests/test_field_read_counts.py).
"""

import collections
import copy
import dataclasses
import fractions
import functools
import types

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, coincidence, initiation, multi, synaptic
from msoaxon.coincidence import Relative
from msoaxon.initiation import Spike
from msoaxon.synaptic import Event, Fixed, Inhibition, PairSource, SynParams

SLOW = (0.3, 1.0)
TIMES = np.arange(45.0)

# for each class, every field at a value that is not its default
FULL = {
    Event: {"t": 5.0, "node": 2, "g": 30.0, "tau": SLOW, "e_rev": -10.0},
    Inhibition: {
        "dt": -0.3,
        "g": 20.0,
        "tau": SLOW,
        "e_rev": -70.0,
        "node": 2,
    },
    PairSource: {
        "start": 4.0,
        "tau": SLOW,
        "node": 1,
        "node2": 2,
        "pre": ((-2.0, 5.0),),
        "inh": Inhibition(0.1),
    },
    Fixed: {"events": (Event(5.0), Event(5.5, 2))},
    SynParams: {
        "t_end": 3.0,
        "syn_freq": 300.0,
        "gE": 2e7,
        "VsynE": 1.0,
        "random_in": 7,
        "diff": 0.5,
        "sine_freq": 100.0,
        "epsg_tau": SLOW,
        "events": (Event(1.0),),
    },
    Relative: {"fraction": 0.4},
    Spike: {"compartment": 3, "time": 5.5, "times": TIMES},
    Multi: {
        "v0": -60.0,
        "node": 5,
        "model_type": "passive",
        "morph": multi.LUMPED,
        "membrane": {"rebalance_rest": True},
        "tol": 1e-5,
    },
    Two: {
        "v0": -60.0,
        "node": 5,
        "model_type": "passive",
        "params": {"r1": 9.0},
        "tol": 1e-5,
    },
}
CLASSES = pytest.mark.parametrize("cls", FULL, ids=lambda c: c.__name__)


def derived(cls, values):
    return type("Mine", (cls,), {})(**values)


def look_alike(cls, values):
    del cls
    return type("Duck", (), values)()


def named_tuple(cls, values):
    return collections.namedtuple(cls.__name__, values)(**values)


def namespace(cls, values):
    del cls
    return types.SimpleNamespace(**values)


KINDS = pytest.mark.parametrize(
    "kind", [derived, look_alike, named_tuple, namespace]
)


def values(obj):
    return [getattr(obj, f.name) for f in dataclasses.fields(obj)]


def assert_same(got, want):
    assert type(got) is type(want)
    for g, w in zip(values(got), values(want), strict=True):
        assert type(g) is type(w)
        np.testing.assert_equal(g, w)


@KINDS
@CLASSES
def test_of_gives_the_object_made_by_hand(cls, kind):
    assert_same(cls.of(kind(cls, FULL[cls])), cls(**FULL[cls]))


@CLASSES
def test_an_object_of_the_class_itself_comes_back(cls):
    obj = cls(**FULL[cls])
    assert cls.of(obj) is obj


@CLASSES
def test_of_a_derived_class_gives_msoaxon_s_own_class(cls):
    mine = type("Mine", (cls,), {})
    assert type(mine.of(look_alike(cls, FULL[cls]))) is cls
    assert type(mine.of(mine(**FULL[cls]))) is cls


@CLASSES
def test_each_field_is_read_once(cls):
    seen = collections.Counter()

    class Counts:
        def __getattr__(self, name):
            seen[name] += 1
            return FULL[cls][name]

    cls.of(Counts())
    assert seen == dict.fromkeys(FULL[cls], 1)


def test_a_property_that_changes_gives_one_value():
    class Turns(Event):
        seen = 0

        @property
        def g(self):
            type(self).seen += 1
            return 10.0 * type(self).seen

        @g.setter
        def g(self, value):
            pass

    event = Event.of(Turns(5.0, 1, 0.0))
    assert Turns.seen == 1
    assert event == Event(5.0, 1, 10.0)
    coincidence.coincident_threshold(Two(), events=[event])
    assert Turns.seen == 1


@CLASSES
def test_a_field_that_is_missing_is_named_or_has_its_default(cls):
    for f in dataclasses.fields(cls):
        rest = {k: v for k, v in FULL[cls].items() if k != f.name}
        if not rest:
            continue  # the only field: see the next test
        obj = types.SimpleNamespace(**rest)
        if f.default is dataclasses.MISSING:
            with pytest.raises(TypeError, match=rf"no field {f.name}\b"):
                cls.of(obj)
        else:
            assert_same(cls.of(obj), cls(**rest))


@CLASSES
@pytest.mark.parametrize("obj", [None, 5, "text", {"t": 1.0}, object()])
def test_what_has_none_of_the_fields_is_no_default_object(cls, obj):
    with pytest.raises(TypeError, match=rf"{cls.__name__}\.of\(\) needs"):
        cls.of(obj)


@pytest.mark.parametrize(
    ("cls", "obj"),
    [
        (Multi, Two(params={"r1": 9.0})),
        (Inhibition, Event(5.0)),
        (Inhibition, derived(Event, {"t": 5.0})),
        (Fixed, SynParams()),
    ],
)
def test_an_object_of_another_of_the_classes_is_refused(cls, obj):
    # they share field names: the rest would be lost without a word
    with pytest.raises(TypeError, match=rf"^{cls.__name__}\.of\(\) takes"):
        cls.of(obj)


def test_an_error_in_a_property_is_not_a_missing_field():
    class Broken:
        t = 5.0

        @property
        def g(self):
            return self.nothing

    with pytest.raises(AttributeError, match="nothing"):
        Event.of(Broken())


@pytest.mark.parametrize(
    ("cls", "field"),
    [
        (Event, "g"),
        (Inhibition, "dt"),
        (PairSource, "start"),
        (SynParams, "t_end"),
        (Relative, "fraction"),
        (Multi, "v0"),
        (Two, "tol"),
    ],
)
@pytest.mark.parametrize("bad", [fractions.Fraction(1, 2), True, "1"])
def test_a_field_is_checked_as_the_constructor_does(cls, field, bad):
    fields = FULL[cls] | {field: bad}
    with pytest.raises(TypeError) as by_hand:
        cls(**fields)
    with pytest.raises(TypeError) as converted:
        cls.of(types.SimpleNamespace(**fields))
    assert str(converted.value) == str(by_hand.value)


def test_events_and_the_inhibition_inside_are_converted_too():
    duck = look_alike(Event, FULL[Event])
    mine = derived(Event, FULL[Event])
    own = Event(1.0)
    want = (Event(**FULL[Event]), Event(**FULL[Event]), own)
    for cls in (Fixed, SynParams):
        for holder in (list, tuple, iter, collections.deque):
            obj = types.SimpleNamespace(events=holder([duck, mine, own]))
            events = cls.of(obj).events
            assert type(events) is tuple
            assert [type(e) for e in events] == [Event] * 3
            assert events == want
            assert events[2] is own
    inh = look_alike(Inhibition, FULL[Inhibition])
    source = PairSource.of(types.SimpleNamespace(inh=inh))
    assert_same(source.inh, Inhibition(**FULL[Inhibition]))


def test_an_event_given_twice_is_read_once():
    class Turns:
        t = 5.0
        seen = 0

        @property
        def g(self):
            type(self).seen += 1
            return float(type(self).seen)

    e = Turns()
    a, b = Fixed.of(types.SimpleNamespace(events=[e, e])).events
    assert Turns.seen == 1
    assert a is b


def test_an_error_in_an_event_says_which():
    obj = types.SimpleNamespace(events=[Event(1.0), look_alike(Event, {})])
    with pytest.raises(TypeError) as error:
        SynParams.of(obj)
    assert error.value.__notes__ == ["(events[1] of SynParams.of())"]
    with pytest.raises(TypeError, match="^events must be"):
        Fixed.of(types.SimpleNamespace(events=Event(1.0)))


def test_a_later_change_of_the_caller_s_containers_changes_nothing():
    tau, times, pre = [0.3, 1.0], np.arange(3.0), [[-2.0, 5.0]]
    event = Event.of(types.SimpleNamespace(t=1.0, tau=tau))
    source = PairSource.of(types.SimpleNamespace(tau=tau, pre=pre))
    spike = Spike.of(
        types.SimpleNamespace(compartment=1, time=1.0, times=times)
    )
    tau[0] = 0.5
    pre[0][1] = 9.0
    times[0] = 7.0
    assert event.tau == [0.3, 1.0]
    assert source.tau == [0.3, 1.0]
    assert source.pre == [[-2.0, 5.0]]
    assert spike.times[0] == 0.0


def test_a_default_t_end_is_still_known_as_one():
    syn = SynParams.of(derived(SynParams, {}))
    assert type(syn.t_end) is synaptic.DefaultTEnd


def test_a_converted_object_can_be_copied_and_hashed():
    event = Event.of(look_alike(Event, FULL[Event]))
    assert copy.deepcopy(event) == event
    assert hash(event) == hash(Event(**FULL[Event]))


# --- results, to the bit --------------------------------------------------


@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_run_from_converted_objects_is_the_run_made_by_hand(cell):
    fields = FULL[Event] | {"t": 0.5}
    mine = types.SimpleNamespace(
        t_end=2.0, events=[look_alike(Event, fields), derived(Event, fields)]
    )

    def run(model, syn):
        return msoaxon.run(model, "Events", 0.0, 0.0, 1.0, 2.0, syn=syn)

    got = run(cell.of(derived(cell, {"tol": 1e-5})), SynParams.of(mine))
    by_hand = SynParams(t_end=2.0, events=(Event(**fields),) * 2)
    want = run(cell(tol=1e-5), by_hand)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, w)


def test_a_search_from_converted_objects_is_the_one_made_by_hand():
    def threshold(events, criterion, delay=0.0):
        return coincidence.coincident_threshold(
            Two(), delay, events=events, criterion=criterion
        )

    # a look-alike gives a Relative criterion no reference pair (the
    # issue's first case); a converted one does
    fields = {"t": 0.0, "g": 1.0, "tau": SLOW}
    kind = dataclasses.make_dataclass("Duck", [*FULL[Event]])
    duck = kind(**(FULL[Event] | fields | {"node": 1, "e_rev": 0.0}))
    half = Relative.of(look_alike(Relative, {"fraction": 0.5}))
    by_hand = threshold([Event(**fields)], Relative(0.5))
    assert threshold([Event.of(duck)], half) == by_hand
    assert threshold([duck], half) != by_hand

    source = {"tau": SLOW, "pre": ((-1.0, 5.0),)}
    inh = {"dt": 0.1, "g": 10.0}
    converted = PairSource.of(
        look_alike(PairSource, source | {"inh": look_alike(Inhibition, inh)})
    )
    made = PairSource(**source, inh=Inhibition(**inh))
    assert threshold(converted, half, 0.1) == threshold(made, half, 0.1)


def test_site_fractions_from_converted_spikes():
    spikes = [
        {"compartment": c, "time": 1.0, "times": TIMES} for c in (3, 5, 5)
    ]
    got = initiation.site_fractions(
        [Spike.of(look_alike(Spike, s)) for s in spikes]
    )
    assert got == initiation.site_fractions([Spike(**s) for s in spikes])


# --- unset slots, and a class for an object (the review of #568) ------------


class Slots:
    """Fields in slots; what is not given is not set."""

    __slots__ = ("g", "t")

    def __init__(self, **given):
        for name, value in given.items():
            setattr(self, name, value)


class Inherits(Slots):
    """Its slots are those of its base class."""

    __slots__ = ()


class SlotOverProperty(type("HasProperty", (), {"g": property(id)})):
    """A slot in the place of the base class's property."""

    __slots__ = ("g", "t")
    __init__ = Slots.__init__


@dataclasses.dataclass(slots=True)
class Later:
    """A dataclass with slots, whose g is set later."""

    t: float
    g: float = dataclasses.field(init=False)


@pytest.mark.parametrize("kind", [Slots, Inherits, SlotOverProperty, Later])
def test_a_slot_that_is_not_set_is_a_missing_field(kind):
    obj = kind(t=5.0)
    assert Event.of(obj) == Event(5.0)
    obj.g = 3.0
    assert Event.of(obj) == Event(5.0, g=3.0)
    del obj.t
    with pytest.raises(TypeError, match=r"found no field t\b"):
        Event.of(obj)


def test_an_unset_slot_of_a_derived_class_has_the_default():
    mine = type("Mine", (Event,), {"__slots__": ("g",)})
    obj = object.__new__(mine)
    object.__setattr__(obj, "t", 5.0)
    assert_same(Event.of(obj), Event(5.0))


@pytest.mark.parametrize("wrapper", [property, functools.cached_property])
def test_an_error_of_a_property_over_a_slot_is_passed_on(wrapper):
    class Shadows(Slots):  # with a __dict__, for cached_property
        def read(self):
            return Slots.g.__get__(self)

        g = wrapper(read)

    obj = Shadows(t=5.0)
    with pytest.raises(AttributeError, match="g"):
        Event.of(obj)


@CLASSES
@pytest.mark.parametrize("given", [*FULL, Later, type("Mine", (Event,), {})])
def test_a_class_is_no_object(cls, given):
    with pytest.raises(TypeError, match=r"\.of\(\) needs an object, got the"):
        cls.of(given)


def test_a_class_among_the_events_is_refused():
    with pytest.raises(TypeError, match=r"^Event\.of\(\) needs an object"):
        Fixed.of(types.SimpleNamespace(events=[Event(1.0), Later]))
