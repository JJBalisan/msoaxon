"""How often a call reads each field of an input object of the caller's.

The ninth review of #465: `synaptic.synaptic` read a SynParams of a class
derived from it twice, and computed with the second reading; `main` read it
once. So here is every public function that takes a SynParams, events, an
Inhibition, a PairSource, a Fixed or a Relative, given objects of classes
derived from these whose every field is a property that counts its
readings.

Run as a script, it writes the counts as JSON, for a comparison between
two checkouts: `python tests/field_read_counts.py out.json`.
tests/field_read_counts_main.json is that of `main` (51451386).
tests/test_field_read_counts.py asserts for every case that each field
is read exactly once for each object, and so never more often than on
`main` where `main` read it at all.

A count is for one call of the public function. A search calls an event
source many times; what a source hands out is then counted for each
object that it made ("per object"), so the number does not depend on how
many runs a search needs.
"""

import collections
import dataclasses
import json
import sys
import warnings

import msoaxon
from msoaxon import Event, Multi, Two, coincidence, somatic, synaptic
from msoaxon.coincidence import Relative
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

COUNTS = collections.Counter()
MADE = collections.Counter()
_STORE = {}


def counting(cls):
    """A class derived from cls whose fields count their readings."""
    space = {}
    for field in dataclasses.fields(cls):

        def get(self, name=field.name):
            COUNTS[f"{cls.__name__}.{name}"] += 1
            return _STORE[id(self), name]

        def put(self, value, name=field.name):
            _STORE[id(self), name] = value

        space[field.name] = property(get, put)

    def init(self, *args, **kw):
        before = dict(COUNTS)  # the making is not the call
        cls.__init__(self, *args, **kw)
        COUNTS.clear()
        COUNTS.update(before)
        MADE[cls.__name__] += 1

    space["__init__"] = init
    space["__hash__"] = object.__hash__
    return type(f"Counting{cls.__name__}", (cls,), space)


def like(cls, name):
    """A class of its own, not derived from cls, with cls's fields."""
    space = {}
    for field in dataclasses.fields(cls):

        def get(self, key=field.name):
            COUNTS[f"{name}.{key}"] += 1
            return _STORE[id(self), key]

        space[field.name] = property(get)

    def init(self, *args, **kw):
        made = cls(*args, **kw)
        for field in dataclasses.fields(cls):
            _STORE[id(self), field.name] = getattr(made, field.name)
        MADE[name] += 1

    space["__init__"] = init
    return type(name, (), space)


LikeEvent = like(Event, "LikeEvent")
LikeSyn = like(SynParams, "LikeSyn")
CSyn = counting(SynParams)
CEvent = counting(Event)
CInh = counting(Inhibition)
CPair = counting(PairSource)
CFixed = counting(Fixed)
CRelative = counting(Relative)


def events(kind=CEvent):
    return [kind(5.0, 1, 30.0), kind(5.2, 1, 30.0)]


def source(delay, amp):
    """An event source of the caller's that hands out counting events."""
    return (CEvent(5.0, 1, amp), CEvent(5.0 + delay, 1, amp))


def run(cell, stim, syn, **kw):
    return msoaxon.run(cell(), stim, 0.2, 0.6, 50.0, 1.0, syn=syn, **kw)


def model(cell, syn):
    made = cell()
    fn = msoaxon.two.two_cpt if cell is Two else msoaxon.multi.mso_axon
    args = ("sine", 0.2, 0.6, 50.0, made.node, made.model_type, 1.0)
    return fn(*args, made.v0, 1, syn)


# what stands for `events` in a search: (name, maker)
EVENTS = {
    "a list of events": events,
    "a tuple of events": lambda: tuple(events()),
    "a source's events": lambda: source,
    "a PairSource": CPair,
    "a PairSource with an Inhibition": lambda: CPair(inh=CInh(g=20.0)),
    "an Inhibition in a PairSource itself": lambda: PairSource(
        inh=CInh(g=20.0)
    ),
    "a Fixed": lambda: CFixed(tuple(events())),
    "events in a Fixed itself": lambda: Fixed(tuple(events())),
}
SEARCHES = {
    "step_fires": lambda e, c: somatic.step_fires(
        Two(), 100.0, events=e, criterion=c
    ),
    "step_response": lambda e, c: somatic.step_response(
        Two(), 100.0, events=e, criterion=c
    ),
    "rheobase_current": lambda e, c: somatic.rheobase_current(
        Two(), events=e, criterion=c, guess=150.0
    ),
    "coincident_threshold": lambda e, c: coincidence.coincident_threshold(
        Two(), 0.25, events=e, criterion=c, guess=150.0
    ),
    "coincident_threshold_curve": lambda e, c: (
        coincidence.coincident_threshold_curve(
            Two(), [0.0, 0.2], events=e, criterion=c, workers=1
        )
    ),
    "coincidence_window": lambda e, c: coincidence.coincidence_window(
        Two(), 0.1, events=e, criterion=c
    ),
    "lowest_threshold": lambda e, c: coincidence.lowest_threshold(
        Two(), events=e, criterion=c
    ),
    "coincidence_window_edges": lambda e, c: (
        coincidence.coincidence_window_edges(Two(), 0.1, events=e, criterion=c)
    ),
    "spike_probability": lambda e, c: coincidence.spike_probability(
        Two(),
        [0.0, 0.2],
        60.0,
        n_trials=2,
        seed=1,
        workers=1,
        events=e,
        criterion=c,
    ),
}
# the functions that take a criterion and no events
CRITERIA = {
    "ap_amplitude": lambda c: somatic.ap_amplitude(Two(), 3000.0, criterion=c),
    "spike_criterion": lambda c: coincidence.spike_criterion(Two(), c),
    "spiking_trials": lambda c: coincidence.spiking_trials(
        Two(), [[Event(5.0, 1, 60.0)]], criterion=c, workers=1
    ),
    "bilateral_spike_probability": lambda c: (
        coincidence.bilateral_spike_probability(
            Two(), [0.0], n_trials=1, workers=1, criterion=c
        )
    ),
    "prepulse_coincident_thresholds": lambda c: (
        coincidence.prepulse_coincident_thresholds(
            Two(), (-1.0,), criterion=c, workers=1
        )
    ),
    "coincidence_window with inh": lambda c: coincidence.coincidence_window(
        Two(), 0.1, inh=Inhibition(g=20.0), criterion=c
    ),
}


def _syn_events(holder):
    made = [CEvent(0.1, 1, 30.0), CEvent(0.3, 1, 5.0)]
    return CSyn(t_end=1.0, events=holder(made))


def _late(holder):
    """A SynParams itself whose events are set after it was made."""
    syn = SynParams(t_end=1.0)
    syn.events = holder([CEvent(0.1, 1, 30.0), CEvent(0.3, 1, 5.0)])
    return syn


def _syn():
    return CSyn(t_end=1.0)


def _like_syn():
    return LikeSyn(t_end=1.0)


def _late_like(holder):
    """A SynParams itself whose events, set later, are only like Events."""
    syn = SynParams(t_end=1.0)
    syn.events = holder([LikeEvent(0.1, 1, 30.0), LikeEvent(0.3, 1, 5.0)])
    return syn


def like_events():
    return [LikeEvent(5.0, 1, 30.0), LikeEvent(5.2, 1, 30.0)]


def like_source(delay, amp):
    return (LikeEvent(5.0, 1, amp), LikeEvent(5.0 + delay, 1, amp))


def _pair():
    return CPair(inh=CInh(g=20.0))


def _fixed():
    return CFixed(tuple(events()))


def _relative():
    return CRelative(0.5)


def _trials(e):
    return coincidence.spiking_trials(Two(), e, workers=1)


# each case: (what makes the caller's objects, the public call with them).
# Only the call is counted
CASES = {
    # --- a syn ---------------------------------------------------------
    **{
        f"run {cell.__name__} {stim} | a syn": (
            _syn,
            lambda syn, cell=cell, stim=stim: run(cell, stim, syn),
        )
        for cell in (Two, Multi)
        for stim in ("step", "sine", "Synaptic", "SynapticPair", "EPSG")
    },
    **{
        f"run {cell.__name__} Events | a syn with {name}": (
            lambda holder=holder: _syn_events(holder),
            lambda syn, cell=cell: run(cell, "Events", syn),
        )
        for cell in (Two, Multi)
        for name, holder in (("a tuple", tuple), ("a list", list))
    },
    **{
        f"run {cell.__name__} Events | events set later in {name}": (
            lambda holder=holder: _late(holder),
            lambda syn, cell=cell: run(cell, "Events", syn),
        )
        for cell in (Two, Multi)
        for name, holder in (("a tuple", tuple), ("a list", list))
    },
    # --- what is only like a syn or an event ---------------------------
    **{
        f"run {cell.__name__} {stim} | what is like a syn": (
            _like_syn,
            lambda syn, cell=cell, stim=stim: run(cell, stim, syn),
        )
        for cell in (Two, Multi)
        for stim in ("sine", "Synaptic")
    },
    **{
        f"run {cell.__name__} Events | event-likes set later in {name}": (
            lambda holder=holder: _late_like(holder),
            lambda syn, cell=cell: run(cell, "Events", syn),
        )
        for cell in (Two, Multi)
        for name, holder in (("a tuple", tuple), ("a list", list))
    },
    "synaptic | what is like a syn": (
        lambda: LikeSyn(t_end=2.0),
        synaptic.synaptic,
    ),
    **{
        f"{fn} | {name}": (make, lambda e, fn=fn: SEARCHES[fn](e, 10.0))
        for fn in SEARCHES
        for name, make in (
            ("a list of event-likes", like_events),
            ("a source's event-likes", lambda: like_source),
        )
    },
    "spiking_trials | lists of event-likes": (
        lambda: [like_events(), like_events()],
        _trials,
    ),
    "as_source | a list of event-likes": (like_events, synaptic.as_source),
    "check_events | a tuple of event-likes": (
        lambda: tuple(like_events()),
        lambda e: synaptic.check_events(e, 2, 8.0),
    ),
    "event_arrays | a tuple of event-likes": (
        lambda: tuple(like_events()),
        synaptic.event_arrays,
    ),
    "Fixed() | event-likes": (
        lambda: Fixed(tuple(like_events())),
        lambda e: e(0.1, 2.0),
    ),
    "two_cpt sine | a syn": (_syn, lambda syn: model(Two, syn)),
    "mso_axon sine | a syn": (_syn, lambda syn: model(Multi, syn)),
    "synaptic | a syn": (lambda: CSyn(t_end=2.0), synaptic.synaptic),
    # --- events --------------------------------------------------------
    **{
        f"{fn} | {name}": (make, lambda e, fn=fn: SEARCHES[fn](e, 10.0))
        for fn in SEARCHES
        for name, make in EVENTS.items()
    },
    "spiking_trials | lists of events": (
        lambda: [events(), events()],
        _trials,
    ),
    "as_source | a list of events": (events, synaptic.as_source),
    "as_source | a PairSource": (_pair, synaptic.as_source),
    "as_source | a Fixed": (_fixed, synaptic.as_source),
    "check_events | a tuple of events": (
        lambda: tuple(events()),
        lambda e: synaptic.check_events(e, 2, 8.0),
    ),
    "event_arrays | a tuple of events": (
        lambda: tuple(events()),
        synaptic.event_arrays,
    ),
    "event_syn | a source's events": (
        lambda: source,
        lambda e: synaptic.event_syn(e, 0.1, 30.0, 8.0),
    ),
    "Fixed() | events": (
        lambda: Fixed(tuple(events())),
        lambda e: e(0.1, 2.0),
    ),
    "a Fixed's call | a Fixed": (_fixed, lambda e: e(0.1, 2.0)),
    "PairSource() | an Inhibition": (
        lambda: PairSource(inh=CInh(g=20.0)),
        lambda e: e(0.1, 2.0),
    ),
    "a PairSource's call | a PairSource": (_pair, lambda e: e(0.1, 2.0)),
    # --- an Inhibition as inh= ------------------------------------------
    "coincidence_window | inh": (
        lambda: CInh(g=20.0),
        lambda inh: coincidence.coincidence_window(Two(), 0.1, inh=inh),
    ),
    "spike_probability | inh": (
        lambda: CInh(g=20.0),
        lambda inh: coincidence.spike_probability(
            Two(), [0.0, 0.2], 60.0, n_trials=2, seed=1, workers=1, inh=inh
        ),
    ),
    # --- a Relative ------------------------------------------------------
    **{
        f"{fn} | a Relative": (
            _relative,
            lambda c, fn=fn: SEARCHES[fn](None, c),
        )
        for fn in SEARCHES
    },
    **{
        f"{fn} | a Relative with a source": (
            _relative,
            lambda c, fn=fn: SEARCHES[fn](source, c),
        )
        for fn in ("coincident_threshold", "rheobase_current")
    },
    **{f"{fn} | a Relative": (_relative, CRITERIA[fn]) for fn in CRITERIA},
}


def outcome(name):
    """The readings of each field in one call, and the objects made in it.

    {"reads": {"Event.g": 4, ...}, "made": {"Event": 2}}, with "error"
    if the call raised. What is read while an object is made (its own
    class's check) is not counted.
    """
    make, call = CASES[name]
    MADE.clear()
    _STORE.clear()
    found = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        given = make()
        COUNTS.clear()
        try:
            call(given)
        except Exception as error:  # noqa: BLE001  (an outcome to compare)
            found["error"] = [type(error).__name__, str(error)[:200]]
    found["reads"] = dict(sorted(COUNTS.items()))
    found["made"] = dict(sorted(MADE.items()))
    return found


if __name__ == "__main__":
    found = {name: outcome(name) for name in CASES}
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        json.dump(found, out, indent=1, sort_keys=True)
    print(len(found), "cases")
