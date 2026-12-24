"""The fourteenth review of #465: one reading is never paired with another.

A holder of the caller's (a tuple class with an __iter__ of its own, a
property) may give something else each time it is read. 1.x read some of
them twice. 2.0 reads them where and as often as 1.x did, so the numbers
are 1.x's, and it never pairs what one reading gave with a check made on
another: an Event itself is read and checked at each reading by itself.

Also here: the settings of a Multi itself are checked before the cache of
membranes is asked; a class derived from an input class, or with its
fields, is a class of the caller's whatever else it is; a derived event's
node is taken as in 1.x for a Relative criterion.
"""

import fractions

import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _checks, _dispatch, coincidence
from msoaxon.coincidence import Relative
from msoaxon.synaptic import Inhibition, PairSource, SynParams

QUIET = Event(5.0, 1, 0.0)
LOUD = Event(5.0, 1, 200.0)


def changing(*passes):
    """A tuple class whose __iter__ gives the next of `passes` each time."""

    class Events(tuple):
        __slots__ = ()
        left = [list(p) for p in passes]

        def __iter__(self):
            return iter(type(self).left.pop(0) if type(self).left else ())

    return Events(passes[0])


def probability(holder):
    return coincidence.spike_probability(
        Two(),
        [0.0],
        50.0,
        n_trials=1,
        workers=1,
        seed=1,
        jitter=0.0,
        events=lambda delay, amp: holder,
    )


@pytest.mark.parametrize(
    ("passes", "want"),
    [
        (([QUIET], [LOUD]), 1.0),
        (([LOUD], [QUIET]), 0.0),
        (([QUIET], [QUIET, LOUD]), 1.0),
    ],
    ids=["quiet then loud", "loud then quiet", "one then two"],
)
def test_the_trial_is_what_the_second_reading_gave_as_in_1x(passes, want):
    # 1.x read the holder once for the onsets and once for the trial;
    # the trial is the second reading. (40be939e paired the second with
    # the checks of the first and gave the other number)
    assert probability(changing(*passes)).tolist() == [want]


def test_an_event_itself_is_checked_at_the_reading_that_uses_it():
    used = []

    class Onset(float):
        def __add__(self, other):
            used.append(other)
            return 5.0

    class Mine(Event):
        pass

    own = Event(5.0, 1, 200.0)
    object.__setattr__(own, "t", Onset(5.0))
    # the first reading gives an event of the caller's, the second the
    # Event itself, changed: it is refused there, and never added to
    with pytest.raises(_checks.NotPlainError, match=r"events\[0\]\.t"):
        probability(changing([Mine(5.0, 1, 200.0)], [own]))
    assert used == []


def test_the_stretch_keeps_what_its_second_reading_gave_as_in_1x():
    stretch = _dispatch.Stretch()
    holder = changing([Event(5.0, 1, 30.0)], [Event(6.0, 1, 30.0)])
    assert stretch.of(holder, 1.0, 20.0) == 5.0
    assert [e.t for e in stretch.inert] == [6.0]
    assert [e.g for e in stretch.inert] == [0.0]


# --- the settings of a Multi itself, before the cache of membranes ----------


class Same:
    """Equal to 1.0 and with its hash: the cache would take it for 1.0."""

    def __eq__(self, other):
        return other == 1.0

    def __hash__(self):
        return hash(1.0)

    def __float__(self):
        return 1.0


@pytest.mark.parametrize(
    "value", [True, fractions.Fraction(1), Same()], ids=["True", "F", "Same"]
)
@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_a_membrane_setting_changed_later_is_refused_before_the_cache(
    value, warm
):
    def run(cell):
        return msoaxon.run(cell, "step", 0.2, 0.6, 50.0, 1.0)

    if warm:  # the membrane of the plain setting is in the cache
        run(Multi(membrane={"ais_cap_scale": 1.0}))
    cell = Multi(membrane={"ais_cap_scale": 1.0})
    object.__setattr__(cell, "membrane", (("ais_cap_scale", value),))
    with pytest.raises(TypeError, match="ais_cap_scale"):
        run(cell)


def test_a_params_setting_of_a_two_changed_later_is_refused():
    cell = Two(params={"r1": 1.0})
    object.__setattr__(cell, "params", (("r1", True),))
    with pytest.raises(TypeError, match="r1"):
        msoaxon.run(cell, "step", 0.2, 0.6, 50.0, 1.0)


# --- a class of the caller's, whatever else it is ---------------------------


def step(syn):
    return msoaxon.run(Two(), "step", 0.2, 0.6, 50.0, 1.0, syn=syn)


class NoNext(SynParams):
    __next__ = None


class Iterating(SynParams):
    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration


class ArraySyn(np.ndarray):
    """An array class of the caller's that has a SynParams' fields."""

    def __array_finalize__(self, obj):
        vars(self).update(vars(SynParams()))


class ClassSyn(np.ndarray):
    """The same, with the fields on the class."""


for _name, _value in vars(SynParams()).items():
    setattr(ClassSyn, _name, _value)


@pytest.mark.parametrize(
    "syn",
    [
        NoNext,
        Iterating,
        lambda: np.ones(1).view(ArraySyn),
        lambda: np.ones(1).view(ClassSyn),
    ],
    ids=["__next__ = None", "an iterator", "an array", "an array class"],
)
def test_a_syn_of_a_class_of_the_caller_s_runs_whatever_else_it_is(syn):
    want = step(None)
    got = step(syn())
    assert len(got[0]) == len(want[0])
    assert np.array_equal(got[1], want[1])


def test_an_inhibition_of_a_class_of_the_caller_s_that_is_an_iterator():
    class Mine(Inhibition):
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

    def probability(inh):
        return coincidence.spike_probability(
            Two(), [0.0], 60.0, n_trials=1, seed=1, workers=1, inh=inh
        )

    assert probability(Mine()).tolist() == probability(Inhibition()).tolist()


@pytest.mark.parametrize(
    "value",
    [np.ones(2), iter([1.0]), (x for x in [1.0])],
    ids=["an array", "an iterator", "a generator"],
)
def test_what_has_none_of_the_fields_is_still_refused_by_name(value):
    with pytest.raises(TypeError, match="syn must be a SynParams"):
        step(value)


# --- a derived event's node, for a Relative criterion -----------------------


def test_a_derived_event_s_node_is_taken_as_in_1x_for_a_relative():
    class Mine(Event):
        pass

    def threshold(node):
        e = Mine(5.0, 1, 30.0)
        object.__setattr__(e, "node", node)
        return coincidence.coincident_threshold(
            Two(), 0.0, events=(e,), criterion=Relative(0.3)
        )

    assert threshold(fractions.Fraction(1)) == threshold(1)


# --- a property of a derived source that gives another value each time ------


def test_a_source_s_inh_is_read_as_often_as_in_1x():
    class Mine(PairSource):
        gave = 0

        def __init__(self):
            pass  # the other fields are the class's defaults

        @property
        def inh(self):
            type(self).gave += 1
            return Inhibition() if type(self).gave % 2 else None

    # 1.x: `if self.inh is not None: i = self.inh`, then i.dt of None
    with pytest.raises(AttributeError, match="dt"):
        Mine()(0.0, 1.0)
