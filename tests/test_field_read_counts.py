"""An object of a class of the caller's own is used as on `main` (#431).

2.0 checks plain arguments and objects of msoaxon's own classes (an
Event, an Inhibition, a PairSource, a Fixed, a SynParams, a Relative, a
Spike, a Multi, a Two: the class itself). An object of a class of the
caller's, derived from one of these or only like one, is outside that
promise (the eleventh review of #465): it is used as in 1.x. Its fields
are not checked as plain, and a call may read one more than once.

The table is tests/field_read_counts.py. tests/field_read_counts_main.json
is what that script found on `main`, reduced to what is the same on every
machine (field_read_counts.pinned): whether the call ran, the class of
its error, its result to six digits, the fields that it read, and, for a
call that makes no search, how often it read each. Each case is held
against it here, in four passes. The full comparison, with every result
to the last bit, every error's text and every count, is the script run on
both checkouts on one machine.
"""

import collections
import fractions
import json
import math
import pathlib

import field_read_counts as table
import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _checks, _dispatch, coincidence, synaptic
from msoaxon.coincidence import Relative
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

MAIN = json.loads(
    pathlib.Path(__file__)
    .with_name("field_read_counts_main.json")
    .read_text(encoding="utf-8")
)
COUNT = MAIN["count"]
# Where a number or a Relative is expected (criterion), an object that is
# neither is refused when the call is entered, as any argument that is no
# plain number: also one that is only like a Relative. `main` refused it
# too, with a ValueError and after it had asked for the object's repr;
# NotPlainError is a ValueError as well, and reads nothing of the object.
REFUSED_AT_ENTRY = {
    f"{fn} | a {kind}"
    for fn in ("step_fires", "coincident_threshold", "spike_probability")
    for kind in ("DuckRelative", "FrozenDuckRelative")
}


def test_the_table_is_the_one_that_was_run_on_main():
    assert sorted(COUNT) == sorted(table.CASES)
    for mode in table.MODES[1:]:
        assert sorted(MAIN[mode]) == sorted(
            name for name in table.CASES if mode in table.passes(name)
        )


def test_what_main_did_in_the_table():
    # what the comparison is against: not a claim about this version
    assert len(COUNT) == 416
    assert {mode: len(MAIN[mode]) for mode in table.MODES[1:]} == {
        "raise": 409,
        "effect": 409,
        "dunder": 409,
    }
    failed = collections.Counter(
        mode for mode in MAIN for c in MAIN[mode].values() if "error" in c
    )
    assert failed == {"count": 104, "raise": 103, "effect": 103, "dunder": 150}
    assert set(COUNT) >= REFUSED_AT_ENTRY
    assert all(
        COUNT[name]["error"] == "ValueError" for name in REFUSED_AT_ENTRY
    )
    assert issubclass(_checks.NotPlainError, ValueError)


def close(got, want):
    """Whether two rounded results are one, on any machine.

    A run's last bits are not the same on every processor, and a search
    ends within its rel_tol (1e-4) of the threshold: where one run's
    decision falls the other way, the result moves by up to that. So a
    number is compared to 5e-4 here. The comparison to the bit is the
    table's own, made on one machine (tests/field_read_counts.py).
    """
    if isinstance(want, list) and isinstance(got, list):
        if want[:1] == ["float"] and got[:1] == ["float"] and len(want) == 2:
            a, b = float(got[1]), float(want[1])
            return (a != a and b != b) or math.isclose(
                a, b, rel_tol=5e-4, abs_tol=1e-9
            )
        return len(got) == len(want) and all(
            close(g, w) for g, w in zip(got, want, strict=True)
        )
    if isinstance(want, dict) and isinstance(got, dict):
        return sorted(got) == sorted(want) and all(
            close(got[key], want[key]) for key in want
        )
    return got == want


@pytest.mark.parametrize(
    ("mode", "name"),
    [(mode, name) for mode in table.MODES for name in sorted(MAIN[mode])],
)
def test_a_call_does_with_a_caller_s_object_what_main_does(mode, name):
    # count: as given. raise: a field that main does not read, and a
    # property that the caller's class adds, raise when read. effect: such
    # a field changes the object's numbers when read. dunder: the caller's
    # class has its own __iter__, __len__, __bool__, __eq__ and __hash__,
    # which raise. In each, the call does what it does on main, also
    # where it fails there
    unused = table.unused_in(COUNT[name])
    found = table.pinned(table.outcome(name, mode, unused), name)
    main = MAIN[mode][name]
    if name in REFUSED_AT_ENTRY:
        assert found == {"error": "NotPlainError", "fields": []}
        return
    assert found.get("error") == main.get("error")
    assert found["fields"] == main["fields"]
    assert found.get("reads") == main.get("reads")
    assert close(found.get("result"), main.get("result"))


# --- what "as in 1.x" means, case by case -----------------------------------
# (each is in the table too; here they can be read)


def run(cell, stim, syn):
    return msoaxon.run(cell(), stim, 0.2, 0.6, 50.0, 1.0, syn=syn)


def same(got, want):
    return all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))


class Tagged(Event):
    """An Event of a class of the caller's, with something of its own."""

    @property
    def extra(self):
        return "mine"


def test_a_fixed_hands_back_events_of_the_class_that_it_was_given():
    out = Fixed((Tagged(0.3, 1, 3.0), Event(0.5, 1, 1.0)))(0.0, 2.0)
    assert type(out[0]) is Tagged
    assert out[0].extra == "mine"
    assert type(out[1]) is Event
    assert [e.g for e in out] == [6.0, 2.0]


def test_what_is_only_like_an_event_and_no_dataclass_fails_as_in_1x():
    # Fixed scales with dataclasses.replace, as it always did
    with pytest.raises(TypeError, match="dataclass instances"):
        Fixed((table.C.LikeEvent(5.0, 1, 30.0),))(0.0, 2.0)
    duck = table.Duck(g=30.0)
    (out,) = Fixed((duck,))(0.0, 2.0)
    assert type(out) is table.Duck
    assert out.g == 60.0
    assert duck.g == 30.0  # the caller's object is as it was


def test_the_numbers_of_a_caller_s_object_are_not_checked_as_plain():
    half = fractions.Fraction(61, 2)
    (out,) = Fixed((Tagged(0.3, 1, half),))(0.0, 2.0)
    assert out.g == 61.0
    with pytest.raises(TypeError, match=r"^g must be .* of Event"):
        Event(0.3, 1, half)


@pytest.mark.parametrize("cell", [Two, Multi])
def test_what_is_only_like_an_event_is_no_reference_pair(cell):
    # A Relative criterion is a fraction of the spike of a reference
    # pair, which the Events among the events give (isinstance, as in
    # 1.x). What is only like an Event gives none: the default pair is
    # the reference, as if the criterion had been resolved without events
    def threshold(events, criterion):
        return coincidence.coincident_threshold(
            cell(), events=events, criterion=criterion
        )

    like = [table.Duck(g=1.0, tau=table.SLOW)]
    own = [Event(5.0, 1, 1.0, table.SLOW)]
    default = coincidence.spike_criterion(cell(), Relative(0.5))
    assert threshold(like, Relative(0.5)) == threshold(own, default)
    assert threshold(own, Relative(0.5)) != threshold(own, default)


class FalseSyn(SynParams):
    """A SynParams of a class of the caller's that is false to Python."""

    def __bool__(self):
        return False


def test_a_caller_s_syn_that_is_false_is_the_default_as_in_1x():
    # `syn or SynParams(...)`, as 1.x has it. Of msoaxon's own classes and
    # of plain values only None is the default
    assert same(run(Two, "sine", FalseSyn(f=3.0)), run(Two, "sine", None))
    assert not same(run(Two, "sine", SynParams(f=3.0)), run(Two, "sine", None))
    with pytest.raises(TypeError, match="^syn must be a SynParams"):
        run(Two, "sine", {})


class FalseInhibition(Inhibition):
    """An Inhibition of a class of the caller's that is false to Python."""

    def __bool__(self):
        return False


def test_a_caller_s_inhibition_that_is_false_is_the_default_as_in_1x():
    def fires(inh):
        return coincidence.spike_probability(
            Two(), [0.0], 60.0, n_trials=4, seed=1, inh=inh, workers=1
        )[0]

    assert fires(None) == fires(Inhibition()) == 1.0
    assert fires(Inhibition(g=2000.0)) == 0.0
    assert fires(FalseInhibition(g=2000.0)) == 1.0  # `inh or Inhibition()`


class Twice(SynParams):
    """A SynParams whose f counts its readings."""

    reads = 0

    @property
    def f(self):
        type(self).reads += 1
        return 200.0

    @f.setter
    def f(self, value):
        pass


def test_a_field_of_a_caller_s_object_may_be_read_more_than_once():
    # as in 1.x: the checks of a run read f, and the run reads it again
    syn = Twice(t_end=1.0)
    Twice.reads = 0
    got = run(Two, "sine", syn)
    assert Twice.reads == COUNT["run Two sine | a syn"]["reads"]["SynParams.f"]
    assert Twice.reads > 1
    assert same(got, run(Two, "sine", SynParams(t_end=1.0)))


# --- an object of msoaxon's own class: checked, and never passed over --------


def changed(event, field, value):
    object.__setattr__(event, field, value)  # after the checks of Event()
    return event


@pytest.mark.parametrize("field", ["t", "g"])
@pytest.mark.parametrize("holder", [list, tuple])
def test_a_refusal_is_never_taken_for_an_event_that_the_run_refuses(
    field, holder
):
    # The eleventh review, 3. The stretch before the input is read off the
    # events, and what cannot be read there is left to the run, which
    # refuses it in its own words. A number of an Event itself that is
    # not plain is no such case: it is refused there and then
    bad = changed(Event(5.0, 1, 30.0), field, fractions.Fraction(5))
    stretch = _dispatch.Stretch()
    with pytest.raises(_checks.NotPlainError, match=rf"events\[0\]\.{field}"):
        stretch.of(holder([bad]), 1.0, 20.0)
    assert stretch.until is None
    # what is only like an Event is read as in 1.x: a Fraction is a number
    like = table.Duck(t=fractions.Fraction(5), g=30.0)
    assert _dispatch.Stretch().of(holder([like]), 1.0, 20.0) == 5.0
    # and what cannot be read at all is the run's to refuse
    assert _dispatch.Stretch().of(holder([object()]), 1.0, 20.0) is True


def test_an_event_of_msoaxon_s_own_class_keeps_its_identity():
    # nothing is copied: what a source hands out is what the run is given
    events = (Event(0.3, 1, 3.0), Tagged(0.5, 1, 1.0))
    assert synaptic.as_source(events).events == events
    assert all(
        a is b
        for a, b in zip(synaptic.as_source(events).events, events, strict=True)
    )
    source = PairSource(inh=Inhibition(g=20.0))
    assert synaptic.as_source(source) is source
    syn = synaptic.event_syn(lambda delay, amp: events, 0.1, 1.0, 8.0)
    assert all(a is b for a, b in zip(syn.events, events, strict=True))
