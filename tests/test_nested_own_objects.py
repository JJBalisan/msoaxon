"""An object of msoaxon's own is checked inside an object of the caller's.

2.0 checks objects of msoaxon's own classes and uses an object of a class
of the caller's as 1.x did (#431). The two meet where a caller's object
holds one of msoaxon's own: a source derived from PairSource with an
Inhibition itself, a syn of the caller's with Events themselves, a list
class of the caller's with Spikes. The thirteenth review of #465: such an
Inhibition reached the arithmetic unchecked. The rule: whenever a value
read from the caller's object IS an object of msoaxon's own class, it is
read once and checked at that read.

Generated: every class of msoaxon's own that a caller's object can hold,
in every such holder (derived and look-alike), every field, four values
that are not plain. An input class that no other object holds as a field
(a SynParams, a Relative, a Two, a Multi) has no case: it only comes in
as an argument, where it is checked (tests/test_unusual_inputs*.py).

Also here: an Event itself that is changed between its check and its use
by a property of another event in the same list is computed with as it
was read, or refused; the changed value is never computed with.
"""

import collections
import dataclasses

import numpy as np
import pytest
import test_event_holders as holders

import msoaxon
from msoaxon import Event, Two, _checks, initiation, synaptic
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

VALUES = holders.VALUES
Mine = holders.Mine


def refused(call):
    """Asserts that call refuses a number not plain, having used none."""
    Mine.used = 0
    with pytest.raises((TypeError, ValueError)) as caught:
        call()
    error = caught.value
    assert isinstance(error, _checks.NotPlainError) or _checks.is_bool(error)
    assert Mine.used == 0, "the value was computed with before the refusal"


# --- an Inhibition itself in a source of the caller's -----------------------


class DerivedPair(PairSource):
    pass


@dataclasses.dataclass(frozen=True)
class FrozenPair(PairSource):
    label: str = "mine"


PAIRS = {"a derived source": DerivedPair, "a derived dataclass": FrozenPair}
INHIBITION_FIELDS = ("dt", "g", "tau", "e_rev", "node")
PAIR_WAYS = {
    "its call": lambda source: source(0.0, 1.0),
    **{k: v for k, v in holders.SEARCHES.items() if k != "as_source()"},
    **holders.SOURCES,
}


def pair(kind, field=None, value=None):
    inh = Inhibition()
    source = PAIRS[kind](inh=inh)
    if field is not None:
        object.__setattr__(inh, field, VALUES[value](getattr(inh, field)))
    return source


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("field", INHIBITION_FIELDS)
@pytest.mark.parametrize("way", PAIR_WAYS)
@pytest.mark.parametrize("kind", PAIRS)
def test_an_inhibition_itself_in_a_source_of_the_caller_s(
    kind, way, field, value
):
    PAIR_WAYS[way](pair(kind))  # with plain numbers it is taken
    refused(lambda: PAIR_WAYS[way](pair(kind, field, value)))


def test_the_reviewer_s_inhibition_in_a_derived_source():
    inh = Inhibition()
    source = DerivedPair(inh=inh)
    object.__setattr__(inh, "dt", True)
    with pytest.raises(TypeError, match="inh.dt"):
        source(0.0, 1.0)
    with pytest.raises(TypeError, match="inh.dt"):
        msoaxon.coincidence.coincident_threshold(Two(), 0.0, events=source)


# --- an Event itself in a syn, a source or a list of the caller's -----------


class DerivedSyn(SynParams):
    pass


class LikeSyn:
    """Only like a SynParams: the same fields, no class of msoaxon's."""

    def __init__(self, events):
        vars(self).update(vars(SynParams(t_end=8.0)))
        self.events = events


class DerivedFixed(Fixed):
    pass


class ListOfMine(list):
    pass


class TupleOfMine(tuple):
    __slots__ = ()


def _later(events):
    syn = DerivedSyn(t_end=8.0)
    syn.events = events
    return syn


EVENT_WAYS = {
    "a run of a derived syn": lambda e: holders._run(
        DerivedSyn(t_end=8.0, events=e)
    ),
    "a run of a derived syn, events set later": lambda e: holders._run(
        _later(e)
    ),
    "a run of a syn-like": lambda e: holders._run(LikeSyn(e)),
    "a derived Fixed, called": lambda e: DerivedFixed(e)(0.0, 2.0),
    **{
        f"a derived Fixed in {name}": (
            lambda e, call=call: call(DerivedFixed(e))
        )
        for name, call in (holders.SEARCHES | holders.SOURCES).items()
        if name != "as_source()"
    },
    **{
        f"a list class of the caller's in {name}": (
            lambda e, call=call: call(ListOfMine(e))
        )
        for name, call in (holders.SEARCHES | holders.DIRECT).items()
    },
    **{
        f"a tuple class of the caller's in {name}": (
            lambda e, call=call: call(TupleOfMine(e))
        )
        for name, call in (holders.SEARCHES | holders.DIRECT).items()
    },
}


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("field", holders.FIELDS)
@pytest.mark.parametrize("way", EVENT_WAYS)
def test_an_event_itself_in_an_object_of_the_caller_s(way, field, value):
    EVENT_WAYS[way]((holders.event(),))  # with plain numbers it is taken
    refused(lambda: EVENT_WAYS[way]((holders.event(field, value),)))


# --- a Spike itself in a list of the caller's -------------------------------

SPIKE_FIELDS = ("compartment", "time", "times")
SPIKE_HOLDERS = {
    "a list": list,
    "a list class of the caller's": ListOfMine,
    "a tuple class of the caller's": TupleOfMine,
    "a deque": collections.deque,
}


def spike(field=None, value=None):
    # one time for each compartment of the default cell (#648)
    made = initiation.Spike(2, 5.0, np.r_[5.2, np.full(44, 5.0)])
    if field is not None:
        was = getattr(made, field)
        if field == "times":
            was = tuple(float(x) for x in was)
        object.__setattr__(made, field, VALUES[value](was))
    return made


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("field", SPIKE_FIELDS)
@pytest.mark.parametrize("holder", SPIKE_HOLDERS)
def test_a_spike_itself_in_a_list_of_the_caller_s(holder, field, value):
    held = SPIKE_HOLDERS[holder]
    initiation.site_fractions(held([spike()]))
    refused(lambda: initiation.site_fractions(held([spike(field, value)])))


# --- an Event itself that is changed between its check and its use ----------


class Trap:
    """What a changed field holds: any use of it as a number is counted."""

    used = 0

    def _use(self, *args):
        type(self).used += 1
        return 0

    __sub__ = __rsub__ = __add__ = __radd__ = __mul__ = __rmul__ = _use
    __le__ = __lt__ = __ge__ = __gt__ = __index__ = __int__ = __float__ = _use


class Changing:
    """Only like an Event; reading its `t` changes an Event itself."""

    node, g, tau, e_rev = 1, 30.0, synaptic.EPSG_TAU, 0.0

    def __init__(self, other):
        self.other = other

    @property
    def t(self):
        object.__setattr__(self.other, "node", Trap())
        return 5.0


@pytest.mark.parametrize("first", ["the Event itself", "the one like it"])
def test_event_arrays_computes_with_an_event_as_it_was_read(first):
    # the reviewer's reproduction: k was [0 0], with Trap.__sub__ called
    own = Event(6.0, 2, 30.0)
    like = Changing(own)
    events = (own, like) if first == "the Event itself" else (like, own)
    Trap.used = 0
    laid = synaptic.event_arrays(events)
    assert Trap.used == 0
    at = 0 if first == "the Event itself" else 1
    assert laid["k"][at] == 1  # the node that the Event had when it was read
    assert type(own.node) is Trap  # and the caller's code did run


@pytest.mark.parametrize("first", ["the Event itself", "the one like it"])
def test_a_run_never_computes_with_what_an_event_was_changed_to(first):
    # main ran this (122 samples) with the Trap as the node. Here the
    # Event is refused where it is read after the change
    own = Event(6.0, 2, 30.0)
    like = Changing(own)
    events = (own, like) if first == "the Event itself" else (like, own)
    Trap.used = 0
    with pytest.raises(_checks.NotPlainError, match=r"events\[\d\]\.node"):
        holders._run(SynParams(t_end=8.0, events=events))
    assert Trap.used == 0
