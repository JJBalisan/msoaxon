"""A call reads of a caller's object what `main` reads, each field once (#431).

The table is tests/field_read_counts.py: every public function that takes
a SynParams, events, an Inhibition, a PairSource, a Fixed or a Relative,
given objects of classes of the caller's whose fields count their
readings. tests/field_read_counts_main.json is what that script wrote on
`main` (1f04d8a9), for the comparison.

The rule, from the tenth review of #465: of an object of a class of the
caller's a call reads exactly the fields that `main` reads in that call,
each once for each object, and nothing else of the object. So what runs
on `main` runs here with the same result, whatever an unused field or a
method of the caller's class would do.
"""

import json
import pathlib

import field_read_counts as table
import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, coincidence, synaptic
from msoaxon.synaptic import Fixed, PairSource, SynParams

MAIN = json.loads(
    pathlib.Path(__file__)
    .with_name("field_read_counts_main.json")
    .read_text(encoding="utf-8")
)
COUNT = MAIN["count"]
# an object that is only like an Event, where `main` needed a dataclass:
# the call runs here, or says what the search itself refuses
NO_DATACLASS = "replace() should be called on dataclass instances"


def test_the_table_is_the_one_that_was_run_on_main():
    assert sorted(COUNT) == sorted(table.CASES)
    ran = [name for name in COUNT if "error" not in COUNT[name]]
    for mode in table.MODES[1:]:
        assert sorted(MAIN[mode]) == sorted(ran)


def test_what_main_did_in_the_table():
    # what the comparison is against: not a claim about this version
    assert len(COUNT) == 198
    failed = [c["error"][1] for c in COUNT.values() if "error" in c]
    assert len(failed) == 53
    assert failed.count(NO_DATACLASS) == 11
    # the other 42: "a fixed event tuple has no delay", here as well
    assert sum(c["most"] > 1 for c in COUNT.values()) == 133
    ran = {
        mode: sum("error" not in c for c in MAIN[mode].values())
        for mode in table.MODES[1:]
    }
    assert ran == {"raise": 145, "effect": 145, "dunder": 123}


@pytest.mark.parametrize("name", sorted(table.CASES))
def test_a_call_reads_the_fields_that_main_reads_each_once(name):
    found = table.outcome(name)
    main = COUNT[name]
    # no field of any object more than once (nothing at all is 0)
    assert found["most"] <= 1
    if "error" in main:
        if main["error"][1] != NO_DATACLASS:
            assert found["error"] == main["error"]
        return
    assert "error" not in found, found.get("error")
    assert found["fields"] == main["fields"]
    assert found["result"] == main["result"]


@pytest.mark.parametrize(
    ("mode", "name"),
    [
        (mode, name)
        for mode in table.MODES[1:]
        for name in sorted(MAIN[mode])
        if "error" not in MAIN[mode][name]
    ],
)
def test_what_runs_on_main_runs_the_same(mode, name):
    # raise: a field that main does not read, and a property that the
    # caller's class adds, raise when read. effect: such a field changes
    # the object's numbers when read. dunder: the caller's class has its
    # own __iter__, __len__, __bool__, __eq__ and __hash__, which raise
    found = table.outcome(name, mode, table.unused_in(COUNT[name]))
    assert "error" not in found, found.get("error")
    assert found["result"] == MAIN[mode][name]["result"]
    assert found["most"] <= 1


def run(cell, stim, syn):
    return msoaxon.run(cell(), stim, 0.2, 0.6, 50.0, 1.0, syn=syn)


def same(got, want):
    return all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))


class Changing(SynParams):
    """A SynParams whose freq is 200 at the first reading, then 350."""

    reads = 0

    @property
    def freq(self):
        type(self).reads += 1
        return 200.0 if type(self).reads == 1 else 350.0

    @freq.setter
    def freq(self, value):
        pass


def test_synaptic_computes_with_its_one_reading_of_a_derived_syn():
    # the ninth review
    syn = Changing(t_end=2.0)
    Changing.reads = 0
    got = synaptic.synaptic(syn)
    assert Changing.reads == 1
    assert same(got, synaptic.synaptic(SynParams(t_end=2.0, freq=200.0)))
    other = synaptic.synaptic(SynParams(t_end=2.0, freq=350.0))
    assert not np.array_equal(got[1], other[1])


class Growing:
    """Like an Event; its g is 3 nS at the first reading, then 200 nS."""

    t, node, e_rev = 0.3, 1, 0.0
    tau = Event(0.3, 1, 3.0).tau

    def __init__(self):
        self.reads = 0

    @property
    def g(self):
        self.reads += 1
        return 3.0 if self.reads == 1 else 200.0


def events_syn(*events):
    syn = SynParams()
    syn.events = list(events)
    return syn


@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_run_computes_with_its_one_reading_of_events_set_later(cell):
    # the ninth review
    event = Growing()
    got = run(cell, "Events", events_syn(event))
    assert event.reads == 1
    assert same(got, run(cell, "Events", events_syn(Event(0.3, 1, 3.0))))


@pytest.mark.parametrize("cell", [Two, Multi])
def test_an_object_that_is_there_twice_is_read_once(cell):
    # the tenth review, 3: the promise is for an object, not for a place
    event = Growing()
    got = run(cell, "Events", events_syn(event, event))
    assert event.reads == 1
    twice = events_syn(Event(0.3, 1, 3.0), Event(0.3, 1, 3.0))
    assert same(got, run(cell, "Events", twice))


class Extra(Event):
    """An Event with a property of its own that must not be asked for."""

    @property
    def extra(self):
        raise RuntimeError("unused Extra.extra")


@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_property_that_a_derived_event_adds_is_not_read(cell):
    # the tenth review, 1
    got = run(cell, "Events", events_syn(Extra(0.3, 1, 3.0)))
    assert same(got, run(cell, "Events", events_syn(Event(0.3, 1, 3.0))))


class Armed(SynParams):
    """A SynParams whose f, once armed, raises or changes the events."""

    does = None

    @property
    def f(self):
        if type(self).does == "raise":
            raise RuntimeError("unused Armed.f")
        if type(self).does == "change":
            self.events = [Event(0.3, 1, 200.0)]
        return 200.0

    @f.setter
    def f(self, value):
        pass


@pytest.fixture
def armed():
    yield Armed
    Armed.does = None


def test_a_field_of_a_derived_syn_that_is_not_used_is_not_read(armed):
    # the tenth review, 1: f is the sine's, no step or table reads it
    syn = Armed(t_end=2.0)
    armed.does = "raise"
    plain = SynParams(t_end=2.0)
    assert same(run(Two, "step", syn), run(Two, "step", plain))
    assert same(synaptic.synaptic(syn), synaptic.synaptic(plain))
    with pytest.raises(RuntimeError, match="unused Armed.f"):
        run(Two, "sine", syn)  # the sine reads it


@pytest.mark.parametrize("cell", [Two, Multi])
def test_an_unused_field_cannot_change_what_a_run_computes_with(cell, armed):
    # the tenth review, 1: the getter of f would put a 200 nS event in
    syn = Armed()
    syn.events = [Event(0.3, 1, 3.0)]
    armed.does = "change"
    got = run(cell, "Events", syn)
    assert same(got, run(cell, "Events", events_syn(Event(0.3, 1, 3.0))))
    assert syn.events[0].g == 3.0


class OwnCall(PairSource):
    """A PairSource of a class with its own __call__, and a counted start."""

    reads = 0
    fails = False

    @property
    def start(self):
        type(self).reads += 1
        if type(self).fails:
            raise RuntimeError("OwnCall.start")
        return 5.0

    @start.setter
    def start(self, value):
        pass

    def __call__(self, delay, amp):
        return (Event(5.0, 1, amp),)


@pytest.mark.parametrize("fails", [False, True])
def test_a_source_with_its_own_call_is_called_and_never_read(fails):
    # the tenth review, 2
    source = OwnCall()
    OwnCall.reads, OwnCall.fails = 0, fails
    try:
        got = coincidence.coincident_threshold(Two(), events=source)
    finally:
        OwnCall.fails = False
    assert OwnCall.reads == 0
    assert got == 95.51506207123082


class Mine(synaptic.Inhibition):
    """An Inhibition of a class of the caller's, for a worker process."""


def test_a_view_reaches_a_worker_process():
    # a view's class is made when it is first needed, in a worker too
    def curve(inh):
        return coincidence.coincident_threshold_curve(
            Two(), [0.0, 0.2], events=PairSource(inh=inh), workers=2
        )

    want = curve(synaptic.Inhibition(g=20.0))
    assert np.array_equal(curve(Mine(g=20.0)), want)


class Tagged(Event):
    """An Event of a class of the caller's, with something of its own."""

    @property
    def extra(self):
        return "mine"


def test_a_fixed_hands_back_events_of_the_class_that_it_was_given():
    # the tenth review, 4
    out = Fixed((Tagged(0.3, 1, 3.0), Event(0.5, 1, 1.0)))(0.0, 2.0)
    assert type(out[0]) is Tagged
    assert out[0].extra == "mine"
    assert type(out[1]) is Event
    assert [e.g for e in out] == [6.0, 2.0]
