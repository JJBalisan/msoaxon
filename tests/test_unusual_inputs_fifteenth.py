"""The fifteenth review of #465: no look at a caller's object before 1.x's.

A run or search refuses `syn` or `inh` by name when its class is one of
the listed built-in kinds (whose objects can hold no attribute: a number,
text, a list) or one of msoaxon's six input classes given in the wrong
role. A generator is refused by name. Other iterators follow 1.x's
behaviour (the sixteenth review). The decision uses the class itself and
asks nothing of the object, so no code of the caller's runs. All
else goes down 1.x's code as it is: a function, a partial, a module or a
class that was given the fields, a proxy whose __getattr__ supplies them,
an object whose __dict__ is a property.

Also here: every field of a Multi itself is checked before the cache of
membranes is asked, whose key hashes them.
"""

import array
import collections
import decimal
import fractions
import functools
import types

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _checks, coincidence
from msoaxon.synaptic import Inhibition, SynParams


def sine(syn):
    return msoaxon.run(Two(), "sine", 0.2, 0.6, 50.0, 1.0, syn=syn)


def step(syn):
    return msoaxon.run(Two(), "step", 0.2, 0.6, 50.0, 1.0, syn=syn)


def same(got, want):
    return len(got[0]) == len(want[0]) and np.array_equal(got[1], want[1])


# --- an object whose __dict__ is a property ----------------------------------


class Plain:
    epsg_tau = (0.1, 0.18)
    sine_freq = 200.0

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration


def test_a_property_named_dict_is_not_run_before_the_fields_are_read():
    class Mine(Plain):
        asked = 0

        @property
        def __dict__(self):
            type(self).asked += 1
            self.sine_freq = 300.0
            return {}

    assert same(sine(Mine()), sine(Plain()))
    assert Mine.asked == 0


def test_a_property_named_dict_that_raises_does_not_stop_the_run():
    class Mine(Plain):
        @property
        def __dict__(self):
            raise RuntimeError("asked")

    assert same(sine(Mine()), sine(Plain()))


# --- what supplies the fields in a way that cannot be seen from outside ------


class Proxy:
    def __init__(self, to):
        object.__setattr__(self, "_to", to)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_to"), name)

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration


def test_a_proxy_of_a_synparams_that_is_an_iterator_runs_as_in_1x():
    assert same(step(Proxy(SynParams())), step(None))


def test_a_proxy_of_an_inhibition_that_is_an_iterator_runs_as_in_1x():
    def probability(inh):
        return coincidence.spike_probability(
            Two(), [0.0], 60.0, n_trials=1, seed=1, workers=1, inh=inh
        )

    got = probability(Proxy(Inhibition()))
    assert got.tolist() == probability(Inhibition()).tolist()


def with_fields(holder):
    for name, value in vars(SynParams()).items():
        setattr(holder, name, value)
    return holder


def a_function():
    def holder():
        return None

    return holder


def a_class():
    class Holder:
        pass

    return Holder


@pytest.mark.parametrize(
    "make",
    [
        a_function,
        lambda: functools.partial(a_function()),
        lambda: types.ModuleType("holder"),
        a_class,
    ],
    ids=["a function", "a partial", "a module", "a class"],
)
def test_what_was_given_the_fields_runs_as_in_1x(make):
    assert same(step(with_fields(make())), step(None))


# --- the list: built-in kinds whose objects can hold no attribute ------------

SAMPLES = [
    *(True, 1, 1.0, 1j, decimal.Decimal(1), fractions.Fraction(1)),
    *("a", b"a", bytearray(b"a"), memoryview(b"a")),
    *([1.0], (1.0,), {"sine_freq": 1.0}, {1.0}, frozenset({1.0})),
    *(collections.deque([1.0]), array.array("d", [1.0])),
    *(range(2), slice(2), {}.keys(), {}.values(), {}.items()),
    *(len, [].append, object(), np.ones(2), (x for x in [1.0])),
    np.zeros(1, [("sine_freq", float), ("g", float)]),  # with fields of its own
]
FIELDS = sorted({**vars(SynParams()), **vars(Inhibition())})


def numpy_scalar(kind):
    """One scalar of the kind, made in a way no NumPy deprecates."""
    if kind is np.void:
        return kind(b"a")
    if kind in (np.datetime64, np.timedelta64):
        # with no unit they are of the "generic" one, which NumPy
        # deprecates (a DeprecationWarning from 2.5)
        return kind(0, "s")
    return kind()


def numpy_scalars():
    kinds = {k for k in np.sctypeDict.values() if k is not np.object_}
    made = [numpy_scalar(k) for k in sorted(kinds, key=str)]
    return [*made, np.zeros(1, [("sine_freq", float), ("g", float)])[0]]


def test_the_samples_are_the_whole_list():
    kinds = {type(s) for s in SAMPLES + numpy_scalars()}
    assert kinds == set(_checks._NO_OBJECT)


@pytest.mark.parametrize(
    "sample", SAMPLES + numpy_scalars(), ids=lambda s: type(s).__name__
)
def test_an_object_of_a_kind_on_the_list_can_hold_no_attribute(sample):
    with pytest.raises((AttributeError, TypeError)):
        sample.sine_freq = 100.0
    # and none of the fields can be read through it (the sixteenth review)
    for name in FIELDS:
        with pytest.raises(AttributeError):
            getattr(sample, name)
    assert not _checks.callers_own(sample)


@pytest.mark.parametrize(
    "value",
    [np.ones(2), (x for x in [1.0]), 0, "", collections.deque()],
    ids=["an array", "a generator", "0", "no text", "a deque"],
)
def test_a_kind_on_the_list_is_still_refused_by_name(value):
    with pytest.raises(TypeError, match="syn must be a SynParams"):
        step(value)


def test_nothing_of_a_caller_s_object_is_asked_to_tell_its_kind():
    asked = []

    class Mine:
        def __getattribute__(self, name):
            asked.append(name)
            return object.__getattribute__(self, name)

    assert _checks.callers_own(Mine())
    assert asked == []


# --- a Multi's own fields, before the cache of membranes ---------------------


class Told(float):
    """Equal to the float, and says when it is hashed or compared."""

    asked = []

    def __hash__(self):
        Told.asked.append("hash")
        return float.__hash__(self)

    def __eq__(self, other):
        Told.asked.append("eq")
        return float.__eq__(self, other)


class NoHash:
    def __hash__(self):
        raise RuntimeError("hashed")


def run_multi(cell):
    return msoaxon.run(cell, "step", 0.2, 0.6, 50.0, 1.0)


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize("name", ["v0", "tol"])
def test_a_multi_s_number_changed_later_is_refused_before_the_cache(name, warm):
    if warm:
        run_multi(Multi(membrane={"ais_cap_scale": 1.0}))
    cell = Multi(membrane={"ais_cap_scale": 1.0})
    Told.asked.clear()
    object.__setattr__(cell, name, Told(getattr(cell, name)))
    with pytest.raises(_checks.NotPlainError, match=name):
        run_multi(cell)
    assert Told.asked == []


@pytest.mark.parametrize("name", ["v0", "tol", "node"])
def test_a_multi_s_field_that_cannot_be_hashed_is_refused_by_name(name):
    cell = Multi(membrane={"ais_cap_scale": 1.0})
    object.__setattr__(cell, name, NoHash())
    with pytest.raises(TypeError, match=name):
        run_multi(cell)


def test_a_multi_s_morph_changed_later_is_refused_before_the_cache():
    cell = Multi(membrane={"ais_cap_scale": 1.0})
    object.__setattr__(cell, "morph", NoHash())
    with pytest.raises(TypeError, match="morph must be a morphology"):
        run_multi(cell)
