"""An Event itself is checked wherever it is read, in any holder (#431).

2.0 checks objects of msoaxon's own classes. An Event that was changed
after it was made (a Fraction, True, a masked array or an object of the
caller's in a field) must be refused by every function that computes with
it, whatever holds it: a list, a tuple, a deque, a named tuple, a
generator, the values of a dict, an array of objects, and each of these as
what a source of the caller's returns (the twelfth review of #465: a
deque returned by a source went past the check).

Generated: every way in that takes events, times every holder, times
every field of an Event, times every kind of value. A holder that a way
in does not take at all (with plain events too) is left out: there is
nothing to compute with.
"""

import collections
import fractions
import functools

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Two,
    _checks,
    _dispatch,
    coincidence,
    somatic,
    synaptic,
)
from msoaxon.synaptic import Fixed, SynParams

Held = collections.namedtuple("Held", "first")


def _array(events):
    held = np.empty(len(events), dtype=object)
    held[:] = events
    return held


HOLDERS = {
    "list": list,
    "tuple": tuple,
    "deque": collections.deque,
    "named tuple": lambda events: Held(*events),
    "generator": lambda events: (e for e in events),
    "dict values": lambda events: dict(enumerate(events)).values(),
    "object array": _array,
}


def _syn(events):
    return SynParams(t_end=8.0, events=events)


def _syn_later(events):
    syn = SynParams(t_end=8.0)
    syn.events = events
    return syn


def _run(syn):
    return msoaxon.run(Two(), "Events", 0.0, 0.0, 0.0, 8.0, syn=syn)


# each way in: a function of what stands for `events`
SEARCHES = {
    "step_fires": lambda e: somatic.step_fires(Two(), 100.0, events=e),
    "step_response": lambda e: somatic.step_response(Two(), 100.0, events=e),
    "rheobase_current": lambda e: somatic.rheobase_current(
        Two(), events=e, guess=150.0
    ),
    "coincident_threshold": lambda e: coincidence.coincident_threshold(
        Two(), events=e, guess=150.0
    ),
    "coincident_threshold_curve": lambda e: (
        coincidence.coincident_threshold_curve(
            Two(), [0.0], events=e, workers=1
        )
    ),
    "spike_probability": lambda e: coincidence.spike_probability(
        Two(), [0.0], 60.0, n_trials=1, seed=1, workers=1, events=e
    ),
    "as_source()": lambda e: synaptic.as_source(e)(0.0, 2.0),
}
# what takes only a source
SOURCES = {
    "event_syn": lambda e: synaptic.event_syn(e, 0.0, 30.0, 8.0),
}
DIRECT = {
    "spiking_trials": lambda e: coincidence.spiking_trials(
        Two(), [e], workers=1
    ),
    "run": lambda e: _run(_syn(e)),
    "run, events set later": lambda e: _run(_syn_later(e)),
    "event_arrays": synaptic.event_arrays,
    "check_events": lambda e: synaptic.check_events(e, 2, 8.0),
    "Fixed()": lambda e: Fixed(e)(0.0, 2.0),
}
# (the way in, whether the caller's own source hands out the holder)
WAYS = {
    **{(name, False): call for name, call in SEARCHES.items()},
    **{
        (name, True): (lambda make, call=call: call(lambda delay, amp: make()))
        for name, call in (SEARCHES | SOURCES).items()
        if name != "as_source()"
    },
    **{(name, False): call for name, call in DIRECT.items()},
}


class Mine:
    """A value of the caller's that would compare and add as a number."""

    used = 0

    def _use(self, *args):
        type(self).used += 1
        return 1.0

    __ge__ = __gt__ = __le__ = __lt__ = __eq__ = __ne__ = _use
    __add__ = __radd__ = __mul__ = __rmul__ = __sub__ = __rsub__ = _use
    __float__ = __index__ = __int__ = _use
    __hash__ = object.__hash__


VALUES = {
    "a Fraction": lambda value: (
        tuple(fractions.Fraction(x) for x in value)
        if isinstance(value, tuple)
        else fractions.Fraction(value)
    ),
    "True": lambda value: True,
    "a masked array": lambda value: np.ma.masked_array(
        np.atleast_1d(np.asarray(value, dtype=float)),
        mask=[True] + [False] * (np.size(value) - 1),
    ),
    "an object": lambda value: Mine(),
}
FIELDS = ("t", "node", "g", "tau", "e_rev")


def event(field=None, value=None):
    made = Event(5.0, 1, 30.0)
    if field is not None:
        changed = VALUES[value](getattr(made, field))
        object.__setattr__(made, field, changed)
    return made


def given(way, holder, field=None, value=None):
    """Calls one way in with one event in one holder."""
    name, from_source = way

    def make():
        return HOLDERS[holder]([event(field, value)])

    if from_source:
        return WAYS[way](make)
    return WAYS[way](make())


@functools.cache
def taken(way, holder):
    """Whether a way in takes this holder at all, with a plain Event."""
    try:
        given(way, holder)
    except (TypeError, ValueError, AttributeError):
        return False
    return True


CASES = [
    (way, holder, field, value)
    for way in WAYS
    for holder in HOLDERS
    for field in FIELDS
    for value in VALUES
]


def _id(case):
    (name, from_source), holder, field, value = case
    source = "a source's " if from_source else ""
    return f"{name}-{source}{holder}-{field}-{value}"


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_an_event_that_is_not_plain_is_refused_in_any_holder(case):
    way, holder, field, value = case
    if not taken(way, holder):
        pytest.skip("this way in does not take this holder")
    Mine.used = 0
    with pytest.raises((TypeError, ValueError)) as caught:
        given(way, holder, field, value)
    error = caught.value
    # the refusal of a number that is not plain, and no other error: not
    # one from computing with the value
    assert isinstance(error, _checks.NotPlainError) or _checks.is_bool(error)
    assert f"{field}" in str(error)
    # and nothing was computed with it
    assert Mine.used == 0


def test_every_way_in_takes_a_list_and_a_tuple():
    for way in WAYS:
        assert taken(way, "list"), way
        assert taken(way, "tuple"), way


def test_the_ways_in_that_take_another_holder():
    # what the generated test covers: not a claim about what should be
    # taken, only that nothing here is skipped unseen
    covered = {
        holder: sum(taken(way, holder) for way in WAYS) for holder in HOLDERS
    }
    assert covered["list"] == covered["tuple"] == len(WAYS)
    assert all(count > 0 for count in covered.values()), covered


@pytest.mark.parametrize("holder", [list, tuple])
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("made", [_syn, Fixed])
def test_what_is_made_of_events_in_a_list_or_tuple_checks_them(
    made, holder, field, value
):
    # A SynParams and a Fixed look at their events when they are made, if
    # a list or a tuple holds them. Another holder may be an iterator,
    # which a look would use up: its events are checked where a run or a
    # call reads them (above)
    with pytest.raises((TypeError, ValueError)) as caught:
        made(holder([event(field, value)]))
    error = caught.value
    assert isinstance(error, _checks.NotPlainError) or _checks.is_bool(error)
    made(holder([event()]))


def test_the_reviewer_s_deque_from_a_source():
    seen = []

    class Probe:
        def __ge__(self, other):
            seen.append(other)
            return True

    made = Event(5.0, 1, 200.0)
    object.__setattr__(made, "e_rev", Probe())
    with pytest.raises(_checks.NotPlainError, match=r"events\[0\]\.e_rev"):
        coincidence.spike_probability(
            Two(),
            [0.0],
            50.0,
            n_trials=1,
            workers=1,
            events=lambda delay, amp: collections.deque([made]),
        )
    assert seen == []


@pytest.mark.parametrize("holder", list(HOLDERS))
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", VALUES)
def test_the_stretch_before_the_input_never_takes_a_refusal_for_a_guess(
    holder, field, value
):
    # The twelfth review, 5. Stretch.of leaves what it cannot read to the
    # run (it answers True). A refusal of any of an Event's five fields is
    # no such case: it must come out, not be caught there
    stretch = _dispatch.Stretch()
    with pytest.raises((TypeError, ValueError)) as caught:
        stretch.of(HOLDERS[holder]([event(field, value)]), 1.0, 20.0)
    error = caught.value
    assert isinstance(error, _checks.NotPlainError) or _checks.is_bool(error)
    assert stretch.until is None
    assert _dispatch.Stretch().of(HOLDERS[holder]([event()]), 1.0, 20.0) == 5.0
