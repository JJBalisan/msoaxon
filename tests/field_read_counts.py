"""What a call does with an object of a class of the caller's own.

2.0 checks plain arguments and objects of msoaxon's own classes (an
Event, an Inhibition, a PairSource, a Fixed, a SynParams, a Relative, a
Spike, a Multi, a Two). An object of a class of the caller's, derived
from one of these or only like one, is outside that promise: it is to
be used exactly as on `main`, with the same result, the same error, and
each field read as often as there.

This is the table for that: every public function that takes such an
object, given objects of classes derived from msoaxon's (their fields
properties that count their readings), objects that are only like one
(a class of its own with the same fields, and dataclasses, frozen and
not), classes with a __call__ of their own, one object given twice, and
thread and process pools.

Run as a script, it writes what it found as JSON, for a comparison
between two checkouts on one machine:

    python tests/field_read_counts.py out.json [record-of-main.json]

tests/field_read_counts_main.json is what the record of `main` gives
when it is reduced to what does not depend on the machine (pinned), and
tests/test_field_read_counts.py asserts against it. Four passes:

count: the readings of each field, with the result or the error.
raise: a field that `main` does not read in that call raises when it is
    read, and so does a property that the caller's class adds.
effect: such a field changes the object's other fields instead.
dunder: the caller's classes have an __iter__, __len__, __bool__, __eq__
    and __hash__ of their own, which raise.

In each pass the call is to do what it does on `main`, also where it
fails there.
"""

import collections
import dataclasses
import fractions
import hashlib
import itertools
import json
import sys
import time
import types
import typing
import warnings
from concurrent import futures

import numpy as np

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    coincidence,
    initiation,
    somatic,
    synaptic,
)
from msoaxon.coincidence import Relative
from msoaxon.initiation import Spike
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

READS = collections.Counter()  # (Class.field, the object's number) -> readings
_NUMBER = itertools.count()  # an id can be given again; a number is not
_STORE = {}
_ON = [False]  # whether readings count: not while an object is made
MODE = ["count"]
UNUSED = set()  # the Class.field names that `main` does not read in a case
MODES = ("count", "raise", "effect", "dunder")


FIELDS = set()  # every Class.field name that a class here counts


def _read(self, key, name):
    if _ON[0]:
        READS[key, vars(self)["_number"]] += 1
        if key in UNUSED:
            if MODE[0] == "raise":
                raise RuntimeError(f"{key} is not used, and was read")
            if MODE[0] == "effect":  # the object's numbers become others
                for (at, field), value in list(_STORE.items()):
                    if at == id(self) and type(value) is float:
                        _STORE[at, field] = 3.0 * value + 1.0
    return _STORE[id(self), name]


def _read_own(self, key, name):
    """_read for an object that holds its values itself (duck)."""
    if _ON[0]:
        READS[key, vars(self)["_number"]] += 1
        if key in UNUSED:
            if MODE[0] == "raise":
                raise RuntimeError(f"{key} is not used, and was read")
            if MODE[0] == "effect":
                for field, value in list(vars(self).items()):
                    if field != "_number" and type(value) is float:
                        object.__setattr__(self, field, 3.0 * value + 1.0)
    return object.__getattribute__(self, name)


def _refusing(name):
    def method(self, *args):
        raise RuntimeError(f"{name} of a caller's class was called")

    return method


def _extra(self):
    """A property that the caller's class adds, and that nothing uses."""
    if _ON[0] and MODE[0] == "raise":
        raise RuntimeError("a property of the caller's class was read")
    return 7.0


DUNDERS = {
    name: _refusing(name)
    for name in ("__iter__", "__len__", "__bool__", "__eq__", "__hash__")
}


def counting(cls, dunders=False):
    """A class derived from cls whose fields count their readings."""
    space = {}
    for field in dataclasses.fields(cls):

        def get(self, name=field.name):
            return _read(self, f"{cls.__name__}.{name}", name)

        def put(self, value, name=field.name):
            _STORE[id(self), name] = value

        space[field.name] = property(get, put)
        FIELDS.add(f"{cls.__name__}.{field.name}")

    def init(self, *args, **kw):
        before = _ON[0]
        _ON[0] = False  # the making is not the call
        try:
            cls.__init__(self, *args, **kw)
        finally:
            _ON[0] = before
        vars(self)["_number"] = next(_NUMBER)

    space["__init__"] = init
    space["__hash__"] = object.__hash__
    space["extra"] = property(_extra)
    if dunders:
        space.update(DUNDERS)
    return type(f"Counting{cls.__name__}", (cls,), space)


def like(cls, name, dunders=False):
    """A class of its own, not derived from cls, with cls's fields."""
    space = {}
    for field in dataclasses.fields(cls):

        def get(self, key=field.name):
            return _read(self, f"{name}.{key}", key)

        space[field.name] = property(get)
        FIELDS.add(f"{name}.{field.name}")

    def init(self, *args, **kw):
        made = cls(*args, **kw)
        for field in dataclasses.fields(cls):
            _STORE[id(self), field.name] = getattr(made, field.name)
        vars(self)["_number"] = next(_NUMBER)

    space["__init__"] = init
    space["extra"] = property(_extra)
    if dunders:
        space.update(DUNDERS)
    return type(name, (), space)


def duck(cls, name, frozen, dunders=False):
    """A dataclass of its own, not derived from cls, with cls's fields.

    What a caller writes who wants "something like an Event": the values
    are its own attributes, and dataclasses.replace works on it.
    """
    names = [field.name for field in dataclasses.fields(cls)]
    FIELDS.update(f"{name}.{field}" for field in names)

    def get(self, key):
        if key in names:
            return _read_own(self, f"{name}.{key}", key)
        return object.__getattribute__(self, key)

    def numbered(self):
        object.__setattr__(self, "_number", next(_NUMBER))

    space = {"__getattribute__": get, "__post_init__": numbered}
    if dunders:
        space.update(DUNDERS)
    fields = [
        (field.name, typing.Any)
        if field.default is dataclasses.MISSING
        else (field.name, typing.Any, dataclasses.field(default=field.default))
        for field in dataclasses.fields(cls)
    ]
    return dataclasses.make_dataclass(
        name, fields, namespace=space, frozen=frozen, eq=not dunders
    )


def _call_events(self, delay, amp):
    return (Event(5.0, 1, amp), Event(5.0 + delay, 1, amp))


def _call_fixed(self, delay, amp):
    return (Event(5.0, 1, 30.0 * amp),)


def _classes(dunders):
    made = {
        "LikeEvent": like(Event, "LikeEvent", dunders),
        "LikeSyn": like(SynParams, "LikeSyn", dunders),
        "CSyn": counting(SynParams, dunders),
        "CEvent": counting(Event, dunders),
        "CInh": counting(Inhibition, dunders),
        "CPair": counting(PairSource, dunders),
        "CFixed": counting(Fixed, dunders),
        "CRelative": counting(Relative, dunders),
        "CSpike": counting(Spike, dunders),
        "CTwo": counting(Two, dunders),
        "CMulti": counting(Multi, dunders),
    }
    # dataclasses that are only like msoaxon's, frozen and not
    for cls in (Event, Inhibition, SynParams, Relative, PairSource, Fixed):
        for frozen in (False, True):
            name = ("Frozen" if frozen else "") + "Duck" + cls.__name__
            made[name] = duck(cls, name, frozen, dunders)
    # classes with a __call__ of their own: the caller's function. Of
    # every input class: what is callable is taken for an event source
    for short, call in (
        ("Pair", _call_events),
        ("Fixed", _call_fixed),
        ("Event", _call_events),
        ("Inh", _call_events),
        ("Syn", _call_events),
        ("Relative", _call_events),
        ("Spike", _call_events),
        ("Two", _call_events),
    ):
        made["Call" + short] = type(
            "Call" + short, (made["C" + short],), {"__call__": call}
        )
    return made


_KINDS = {False: _classes(False), True: _classes(True)}
C = types.SimpleNamespace(**_KINDS[False])  # the classes of a pass


# For a pool of processes: classes that can be sent to a worker. They
# count nothing; the result and the error are compared
class MineEvent(Event):
    """An Event of a class of the caller's."""


class MineRelative(Relative):
    """A Relative of a class of the caller's."""


class MinePair(PairSource):
    """A PairSource of a class of the caller's."""


class MineTwo(Two):
    """A Two of a class of the caller's."""


@dataclasses.dataclass
class Duck:
    """What is only like an Event: the eleventh review's."""

    t: float = 5.0
    node: int = 1
    g: float = 1.0
    tau: tuple = synaptic.EPSG_TAU
    e_rev: float = 0.0


@dataclasses.dataclass(frozen=True)
class FrozenDuck:
    """Duck, frozen."""

    t: float = 5.0
    node: int = 1
    g: float = 1.0
    tau: tuple = synaptic.EPSG_TAU
    e_rev: float = 0.0


def events():
    return [C.CEvent(5.0, 1, 30.0), C.CEvent(5.2, 1, 30.0)]


def twice():
    """One event of the caller's, given twice."""
    event = C.CEvent(5.0, 1, 30.0)
    return [event, event]


def source(delay, amp):
    """An event source of the caller's that hands out counting events."""
    return (C.CEvent(5.0, 1, amp), C.CEvent(5.0 + delay, 1, amp))


def run(cell, stim, syn, **kw):
    return msoaxon.run(cell(), stim, 0.2, 0.6, 50.0, 1.0, syn=syn, **kw)


def model(cell, syn):
    made = cell()
    fn = msoaxon.two.two_cpt if cell is Two else msoaxon.multi.mso_axon
    args = ("sine", 0.2, 0.6, 50.0, made.node, made.model_type, 1.0)
    return fn(*args, made.v0, 1, syn)


def _own_call():
    """A PairSource of a class with its own __call__."""
    return C.CallPair()


# what stands for `events` in a search: (name, maker)
EVENTS = {
    "a list of events": events,
    "a tuple of events": lambda: tuple(events()),
    "a source's events": lambda: source,
    "a PairSource": lambda: C.CPair(start=5.0),
    "a PairSource with an Inhibition": lambda: C.CPair(inh=C.CInh(g=20.0)),
    "an Inhibition in a PairSource itself": lambda: PairSource(
        inh=C.CInh(g=20.0)
    ),
    "a Fixed": lambda: C.CFixed(tuple(events())),
    "events in a Fixed itself": lambda: Fixed(tuple(events())),
    # the tenth review: one object twice, and a class with its own __call__
    "the same event twice": twice,
    "the same event twice in a Fixed": lambda: Fixed(tuple(twice())),
    "a PairSource of a class with its own __call__": _own_call,
    "a Fixed of a class with its own __call__": lambda: C.CallFixed(
        tuple(events())
    ),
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
    made = [C.CEvent(0.1, 1, 30.0), C.CEvent(0.3, 1, 5.0)]
    return C.CSyn(t_end=1.0, events=holder(made))


def _late(holder):
    """A SynParams itself whose events are set after it was made."""
    syn = SynParams(t_end=1.0)
    syn.events = holder([C.CEvent(0.1, 1, 30.0), C.CEvent(0.3, 1, 5.0)])
    return syn


def _late_twice():
    """A SynParams itself whose events, set later, are one event twice."""
    syn = SynParams(t_end=1.0)
    event = C.CEvent(0.1, 1, 30.0)
    syn.events = [event, event]
    return syn


def _same_lists():
    one = events()
    return [one, one]


def _syn():
    return C.CSyn(t_end=1.0)


def _like_syn():
    return C.LikeSyn(t_end=1.0)


def _late_like(holder):
    """A SynParams itself whose events, set later, are only like Events."""
    syn = SynParams(t_end=1.0)
    syn.events = holder([C.LikeEvent(0.1, 1, 30.0), C.LikeEvent(0.3, 1, 5.0)])
    return syn


def like_events():
    return [C.LikeEvent(5.0, 1, 30.0), C.LikeEvent(5.2, 1, 30.0)]


def like_source(delay, amp):
    return (C.LikeEvent(5.0, 1, amp), C.LikeEvent(5.0 + delay, 1, amp))


def _pair():
    return C.CPair(inh=C.CInh(g=20.0))


def _fixed():
    return C.CFixed(tuple(events()))


def _relative():
    return C.CRelative(0.5)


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
    **{
        f"run {cell.__name__} Events | the same event twice, set later": (
            _late_twice,
            lambda syn, cell=cell: run(cell, "Events", syn),
        )
        for cell in (Two, Multi)
    },
    "spiking_trials | the same list of events twice": (_same_lists, _trials),
    "Fixed() | the same event twice": (
        lambda: Fixed(tuple(twice())),
        lambda e: e(0.1, 2.0),
    ),
    "check_events | the same event twice": (
        lambda: tuple(C.CEvent(5.0, 1, 30.0) for _ in "a") * 2,
        lambda e: synaptic.check_events(e, 2, 8.0),
    ),
    "event_arrays | the same event twice": (
        lambda: tuple(C.CEvent(5.0, 1, 30.0) for _ in "a") * 2,
        synaptic.event_arrays,
    ),
    "a call of a PairSource of a class with its own __call__": (
        _own_call,
        lambda e: e(0.1, 2.0),
    ),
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
        lambda: C.LikeSyn(t_end=2.0),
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
    "synaptic | a syn": (lambda: C.CSyn(t_end=2.0), synaptic.synaptic),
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
        lambda: PairSource(inh=C.CInh(g=20.0)),
        lambda e: e(0.1, 2.0),
    ),
    "a PairSource's call | a PairSource": (_pair, lambda e: e(0.1, 2.0)),
    # --- an Inhibition as inh= ------------------------------------------
    "coincidence_window | inh": (
        lambda: C.CInh(g=20.0),
        lambda inh: coincidence.coincidence_window(Two(), 0.1, inh=inh),
    ),
    "spike_probability | inh": (
        lambda: C.CInh(g=20.0),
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


# --- the eleventh review: what is outside the promise of 2.0 -------------
DUCKS = ("DuckEvent", "FrozenDuckEvent")


def _ducks(kind):
    made = getattr(C, kind)
    return [made(5.0, 1, 30.0), made(5.2, 1, 30.0)]


def _duck_source(kind):
    def source(delay, amp):
        made = getattr(C, kind)
        return (made(5.0, 1, amp), made(5.0 + delay, 1, amp))

    return source


def _late_ducks(kind, holder):
    syn = SynParams(t_end=1.0)
    made = getattr(C, kind)
    syn.events = holder([made(0.1, 1, 30.0), made(0.3, 1, 5.0)])
    return syn


def _made(kind):
    """What makes an object of one of a pass's classes, with its defaults."""

    def make():
        return getattr(C, kind)()

    return make


SLOW = (0.3, 1.0)  # time constants that are not the default pair's


def _reference(cell, kind, relative):
    """A search with a Relative criterion, whose reference the events give."""
    return (
        lambda: ([getattr(C, kind)(5.0, 1, 1.0, SLOW)], relative()),
        lambda given, cell=cell: coincidence.coincident_threshold(
            cell(), events=given[0], criterion=given[1]
        ),
    )


def _reference_trials(cell, kind, relative):
    return (
        lambda: ([(getattr(C, kind)(5.0, 1, 33.0, SLOW),)], relative()),
        lambda given, cell=cell: coincidence.spiking_trials(
            cell(), given[0], criterion=given[1], workers=1
        ),
    )


def _threads(call):
    """The call with a pool of two threads."""

    def with_pool(given):
        with futures.ThreadPoolExecutor(2) as pool:
            return call(given, pool)

    return with_pool


def _processes(call):
    """The call with a pool of two processes."""

    def with_pool(given):
        with futures.ProcessPoolExecutor(2) as pool:
            return call(given, pool)

    return with_pool


def _trials_in(e, pool):
    return coincidence.spiking_trials(Two(), e, executor=pool)


def _probability_in(e, pool):
    return coincidence.spike_probability(
        Two(), [0.0, 0.2], 60.0, n_trials=2, seed=1, executor=pool, events=e
    )


def _curve_in(e, pool):
    return coincidence.coincident_threshold_curve(
        Two(), [0.0, 0.2], events=e, executor=pool
    )


def _cell_run(cell, stim="step", **kw):
    return lambda made: msoaxon.run(made, stim, 0.2, 0.6, 50.0, 1.0, **kw)


def _events_syn():
    return SynParams(t_end=1.0, events=(Event(0.1, 1, 30.0),))


UNUSUAL = {
    "True": True,
    "a Fraction": fractions.Fraction(61, 2),
    "a float32": np.float32(30.5),
    "text": "30.5",
    "nan": float("nan"),
}

CASES.update(
    {
        # --- dataclasses that are only like an Event -------------------
        **{
            f"{fn} | a list of {kind}s": (
                lambda kind=kind: _ducks(kind),
                lambda e, fn=fn: SEARCHES[fn](e, 10.0),
            )
            for fn in SEARCHES
            for kind in DUCKS
        },
        **{
            f"{fn} | a source's {kind}s": (
                lambda kind=kind: _duck_source(kind),
                lambda e, fn=fn: SEARCHES[fn](e, 10.0),
            )
            for fn in SEARCHES
            for kind in DUCKS
        },
        **{
            f"run {cell.__name__} Events | {kind}s set later in {name}": (
                lambda kind=kind, holder=holder: _late_ducks(kind, holder),
                lambda syn, cell=cell: run(cell, "Events", syn),
            )
            for cell in (Two, Multi)
            for kind in DUCKS
            for name, holder in (("a tuple", tuple), ("a list", list))
        },
        **{
            f"{name} | {kind}s": (make, call)
            for kind in DUCKS
            for name, make, call in (
                (
                    "spiking_trials",
                    lambda kind=kind: [_ducks(kind), _ducks(kind)],
                    _trials,
                ),
                (
                    "as_source",
                    lambda kind=kind: _ducks(kind),
                    synaptic.as_source,
                ),
                (
                    "check_events",
                    lambda kind=kind: tuple(_ducks(kind)),
                    lambda e: synaptic.check_events(e, 2, 8.0),
                ),
                (
                    "event_arrays",
                    lambda kind=kind: tuple(_ducks(kind)),
                    synaptic.event_arrays,
                ),
                (
                    "Fixed()",
                    lambda kind=kind: Fixed(tuple(_ducks(kind))),
                    lambda e: e(0.1, 2.0),
                ),
                (
                    "event_syn",
                    lambda kind=kind: _duck_source(kind),
                    lambda e: synaptic.event_syn(e, 0.1, 30.0, 8.0),
                ),
            )
        },
        # --- dataclasses that are only like the other classes ----------
        **{
            f"run {cell.__name__} {stim} | a {kind}": (
                lambda kind=kind: getattr(C, kind)(t_end=1.0),
                lambda syn, cell=cell, stim=stim: run(cell, stim, syn),
            )
            for cell in (Two, Multi)
            for stim in ("sine", "Synaptic", "EPSG", "Events")
            for kind in ("DuckSynParams", "FrozenDuckSynParams")
        },
        **{
            f"synaptic | a {kind}": (
                lambda kind=kind: getattr(C, kind)(t_end=2.0),
                synaptic.synaptic,
            )
            for kind in ("DuckSynParams", "FrozenDuckSynParams")
        },
        **{
            f"{fn} | inh, a {kind}": (
                lambda kind=kind: getattr(C, kind)(g=20.0),
                call,
            )
            for kind in ("DuckInhibition", "FrozenDuckInhibition")
            for fn, call in (
                (
                    "coincidence_window",
                    lambda inh: coincidence.coincidence_window(
                        Two(), 0.1, inh=inh
                    ),
                ),
                (
                    "coincidence_window with dt_inh",
                    lambda inh: coincidence.coincidence_window(
                        Two(), 0.1, inh=inh, dt_inh=-0.5
                    ),
                ),
                (
                    "spike_probability",
                    lambda inh: coincidence.spike_probability(
                        Two(),
                        [0.0, 0.2],
                        60.0,
                        n_trials=2,
                        seed=1,
                        workers=1,
                        inh=inh,
                    ),
                ),
                (
                    "PairSource()",
                    lambda inh: PairSource(inh=inh)(0.1, 2.0),
                ),
            )
        },
        **{
            f"{fn} | a {kind}": (
                lambda kind=kind: getattr(C, kind)(0.5),
                lambda c, fn=fn: SEARCHES[fn](None, c),
            )
            for fn in (
                "step_fires",
                "coincident_threshold",
                "spike_probability",
            )
            for kind in ("DuckRelative", "FrozenDuckRelative")
        },
        **{
            f"{fn} | a {kind}": (
                _made(kind),
                lambda e, fn=fn: SEARCHES[fn](e, 10.0),
            )
            for fn in ("step_fires", "coincident_threshold")
            for kind in ("DuckPairSource", "FrozenDuckPairSource")
        },
        **{
            f"{fn} | a {kind}": (
                lambda kind=kind: getattr(C, kind)(tuple(events())),
                lambda e, fn=fn: SEARCHES[fn](e, 10.0),
            )
            for fn in ("step_fires", "coincident_threshold")
            for kind in ("DuckFixed", "FrozenDuckFixed")
        },
        # --- a class with a __call__ of its own, of every input class --
        **{
            f"{fn} | events, a callable {kind}": (make, call)
            for fn in (
                "step_fires",
                "coincident_threshold",
                "spike_probability",
            )
            for kind, make, call in (
                (
                    "Event",
                    lambda: C.CallEvent(5.0, 1, 30.0),
                    lambda e, fn=fn: SEARCHES[fn](e, 10.0),
                ),
                (
                    "Event in a list",
                    lambda: [C.CallEvent(5.0, 1, 30.0)],
                    lambda e, fn=fn: SEARCHES[fn](e, 10.0),
                ),
                (
                    "Inhibition",
                    lambda: C.CallInh(g=20.0),
                    lambda e, fn=fn: SEARCHES[fn](e, 10.0),
                ),
                (
                    "SynParams",
                    lambda: C.CallSyn(t_end=1.0),
                    lambda e, fn=fn: SEARCHES[fn](e, 10.0),
                ),
                (
                    "Relative",
                    lambda: C.CallRelative(0.5),
                    lambda e, fn=fn: SEARCHES[fn](e, 10.0),
                ),
            )
        },
        **{
            f"{fn} | criterion, a callable Relative": (
                lambda: C.CallRelative(0.5),
                lambda c, fn=fn: SEARCHES[fn](None, c),
            )
            for fn in (
                "step_fires",
                "coincident_threshold",
                "spike_probability",
            )
        },
        **{
            f"{name} | inh, a callable Inhibition": (
                lambda: C.CallInh(g=20.0),
                call,
            )
            for name, call in (
                (
                    "coincidence_window",
                    lambda inh: coincidence.coincidence_window(
                        Two(), 0.1, inh=inh
                    ),
                ),
                (
                    "coincidence_window with a Relative",
                    lambda inh: coincidence.coincidence_window(
                        Two(), 0.1, inh=inh, criterion=Relative(0.5)
                    ),
                ),
                (
                    "spike_probability",
                    lambda inh: coincidence.spike_probability(
                        Two(),
                        [0.0, 0.2],
                        60.0,
                        n_trials=2,
                        seed=1,
                        workers=1,
                        inh=inh,
                    ),
                ),
                ("PairSource()", lambda inh: PairSource(inh=inh)(0.1, 2.0)),
            )
        },
        **{
            f"run {cell.__name__} {stim} | a callable SynParams": (
                lambda: C.CallSyn(t_end=1.0),
                lambda syn, cell=cell, stim=stim: run(cell, stim, syn),
            )
            for cell in (Two, Multi)
            for stim in ("sine", "Synaptic")
        },
        "run | a callable Two": (_made("CallTwo"), _cell_run(None)),
        "site_fractions | a callable Spike": (
            lambda: [C.CallSpike(1, 5.0, (5.0,))],
            initiation.site_fractions,
        ),
        # --- a Relative criterion, whose reference the events give -----
        **{
            f"coincident_threshold {cell.__name__} | one {kind}, {name}": (
                _reference(cell, kind, relative)
            )
            for cell in (Two, Multi)
            for kind in ("CEvent", "LikeEvent", *DUCKS)
            for name, relative in (
                ("a Relative itself", lambda: Relative(0.5)),
                ("a Relative of the caller's", lambda: C.CRelative(0.5)),
            )
        },
        **{
            f"spiking_trials {cell.__name__} | one {kind}, {name}": (
                _reference_trials(cell, kind, relative)
            )
            for cell in (Two, Multi)
            for kind in ("CEvent", "LikeEvent", *DUCKS)
            for name, relative in (
                ("a Relative itself", lambda: Relative(0.5)),
                ("a Relative of the caller's", lambda: C.CRelative(0.5)),
            )
        },
        # --- a cell and a Spike of a class of the caller's --------------
        **{
            f"run {kind} {stim}": (
                _made(kind),
                _cell_run(None, stim),
            )
            for kind in ("CTwo", "CMulti")
            for stim in ("step", "EPSG")
        },
        **{
            f"run {kind} step with {name}": (
                _made(kind),
                _cell_run(None, **kw),
            )
            for kind in ("CTwo", "CMulti")
            for name, kw in (
                ("max_step", {"max_step": 0.05}),
                ("tol, which is the cell's", {"tol": 1e-6}),
                ("a syn", {"syn": SynParams(t_end=1.0)}),
            )
        },
        **{
            f"{name} | a {kind}": (_made(kind), call)
            for kind in ("CTwo", "CMulti")
            for name, call in (
                ("step_fires", lambda cell: somatic.step_fires(cell, 100.0)),
                (
                    "spiking_trials",
                    lambda cell: coincidence.spiking_trials(
                        cell, [[Event(5.0, 1, 60.0)]], workers=1
                    ),
                ),
                (
                    "spike_criterion",
                    lambda cell: coincidence.spike_criterion(
                        cell, Relative(0.5)
                    ),
                ),
            )
        },
        "coincident_threshold | a CTwo": (
            _made("CTwo"),
            lambda cell: coincidence.coincident_threshold(cell, 0.25),
        ),
        "site_fractions | Spikes of the caller's": (
            lambda: [C.CSpike(1, 5.0, (5.0,)), C.CSpike(2, 6.0, (6.0,))],
            initiation.site_fractions,
        ),
        "site_fractions | the same Spike twice": (
            lambda: [C.CSpike(1, 5.0, (5.0,))] * 2,
            initiation.site_fractions,
        ),
        # --- a pool of threads: the counting objects are shared ---------
        "spiking_trials | lists of events, threads": (
            lambda: [events(), events()],
            _threads(_trials_in),
        ),
        "spiking_trials | the same list twice, threads": (
            _same_lists,
            _threads(_trials_in),
        ),
        "spiking_trials | lists of DuckEvents, threads": (
            lambda: [_ducks("DuckEvent"), _ducks("DuckEvent")],
            _threads(_trials_in),
        ),
        "spike_probability | a source's events, threads": (
            lambda: source,
            _threads(_probability_in),
        ),
        "spike_probability | a PairSource with an Inhibition, threads": (
            _pair,
            _threads(_probability_in),
        ),
        "coincident_threshold_curve | a PairSource, threads": (
            lambda: C.CPair(start=5.0),
            _threads(_curve_in),
        ),
        # --- values that are no plain numbers, in a caller's object -----
        **{
            f"{name} | a caller's event with g {what}": (
                lambda kind=kind, value=value: [
                    getattr(C, kind)(0.1, 1, value)
                ],
                call,
            )
            for what, value in UNUSUAL.items()
            for kind in ("CEvent", "DuckEvent")
            for name, call in (
                (
                    f"run Events {kind}",
                    lambda e: run(
                        Two, "Events", SynParams(t_end=1.0, events=tuple(e))
                    ),
                ),
                (f"Fixed() {kind}", lambda e: Fixed(tuple(e))(0.1, 2.0)),
                (
                    f"step_fires {kind}",
                    lambda e: somatic.step_fires(Two(), 100.0, events=e),
                ),
            )
        },
    }
)

# the same with classes that a worker process can be sent: nothing is
# counted, and only the count pass runs them (a pool takes seconds)
PROCESSES = {
    "spiking_trials | MineEvents, processes": (
        lambda: [[MineEvent(5.0, 1, 60.0)], [MineEvent(5.0, 1, 1.0)]],
        _processes(_trials_in),
    ),
    "spiking_trials | Ducks, processes": (
        lambda: [[Duck(g=60.0)], [FrozenDuck(g=1.0)]],
        _processes(_trials_in),
    ),
    "spiking_trials | a MineRelative, processes": (
        lambda: MineRelative(0.5),
        _processes(
            lambda c, pool: coincidence.spiking_trials(
                Two(), [[Event(5.0, 1, 60.0)]], criterion=c, executor=pool
            )
        ),
    ),
    "spiking_trials | a Duck with a Relative, processes": (
        lambda: [(Duck(g=33.0),)],
        _processes(
            lambda e, pool: coincidence.spiking_trials(
                Two(), e, criterion=Relative(0.5), executor=pool
            )
        ),
    ),
    "spiking_trials | a MineTwo, processes": (
        MineTwo,
        _processes(
            lambda cell, pool: coincidence.spiking_trials(
                cell, [[Event(5.0, 1, 60.0)]], executor=pool
            )
        ),
    ),
    "spike_probability | MineEvents, processes": (
        lambda: [MineEvent(5.0, 1, 30.0), MineEvent(5.2, 1, 30.0)],
        _processes(_probability_in),
    ),
    "coincident_threshold_curve | a MinePair, processes": (
        lambda: MinePair(start=5.0),
        _processes(_curve_in),
    ),
}
CASES.update(PROCESSES)

# The calls that make no search: how often they read a field does not
# depend on how many runs a search needs, so the numbers are the same on
# every machine. tests/test_field_read_counts.py pins the numbers of
# these, and of the searches the fields that are read
STEADY = (
    "run ",
    "two_cpt ",
    "mso_axon ",
    "synaptic ",
    "as_source ",
    "check_events ",
    "event_arrays ",
    "event_syn ",
    "Fixed() ",
    "PairSource() ",
    "a Fixed's call ",
    "a PairSource's call ",
    "a call of ",
    "site_fractions ",
)


def steady(name):
    """Whether a case's readings are the same on every machine."""
    return name.startswith(STEADY)


def digest(value):
    """What a call returned, in a form that JSON holds and == compares."""
    kind = type(value)
    if kind is np.ndarray:
        data = np.ascontiguousarray(value)
        if data.dtype == object:
            return ["array", [digest(item) for item in data.ravel().tolist()]]
        code = hashlib.sha256(data.tobytes()).hexdigest()[:16]
        total = float(np.nansum(data.astype(float))) if data.size else 0.0
        return ["array", str(data.dtype), list(data.shape), code, total]
    if isinstance(value, float | np.floating):
        return ["float", float(value).hex(), repr(float(value))]
    if value is None or isinstance(value, bool | int | str | np.integer):
        return repr(value)
    if isinstance(value, dict):
        return {str(k): digest(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [kind.__name__, *[digest(item) for item in value]]
    held = {f: v for (at, f), v in _STORE.items() if at == id(value)}
    if held:  # an object of a counting class: what it holds, unread
        return [kind.__name__, {f: digest(held[f]) for f in sorted(held)}]
    if dataclasses.is_dataclass(value):
        names = [field.name for field in dataclasses.fields(value)]
        return [
            kind.__name__,
            {name: digest(getattr(value, name)) for name in names},
        ]
    return kind.__name__


def outcome(name, mode="count", unused=()):
    """What one call read and returned.

    {"reads": {"Event.g": 4, ...}, "fields": [...], "most": 2,
    "result": ...}, with "error" in place of "result" if the call raised:
    the class's name and the text. reads: how often each field was read,
    all objects together; most: the most readings of one field of one
    object (0 if nothing was read); result: what the call returned
    (digest). What is read while an object is made is not counted.
    """
    make, call = CASES[name]
    _STORE.clear()
    READS.clear()
    UNUSED.clear()
    UNUSED.update(unused)
    MODE[0] = mode
    vars(C).update(_KINDS[mode == "dunder"])
    found = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            given = make()
        except Exception as error:  # noqa: BLE001  (an outcome to compare)
            found["error"] = ["making: " + type(error).__name__, str(error)]
        else:
            _ON[0] = True
            try:
                result = call(given)
            except Exception as error:  # noqa: BLE001  (an outcome to compare)
                found["error"] = [type(error).__name__, str(error)[:300]]
            finally:
                _ON[0] = False
            if "error" not in found:
                found["result"] = digest(result)
    reads = collections.Counter()
    for (key, _), times in READS.items():
        reads[key] += times
    found["reads"] = dict(sorted(reads.items()))
    found["fields"] = sorted(reads)
    found["most"] = max(READS.values(), default=0)
    vars(C).update(_KINDS[False])
    return found


def unused_in(case):
    """The fields that a call did not read, of a count on `main`."""
    return sorted(FIELDS - set(case["fields"]))


def passes(name):
    """The passes that a case is run in."""
    return MODES[:1] if name in PROCESSES else MODES


def every(record=None, names=None):
    """Each pass of each case; `record` is what this wrote on `main`."""
    names = list(CASES) if names is None else names
    found = {"count": {name: outcome(name) for name in names}}
    counted = (record or found)["count"]
    for mode in MODES[1:]:
        found[mode] = {
            name: outcome(name, mode, unused_in(counted[name]))
            for name in names
            if mode in passes(name)
        }
    return found


def _rounded(value):
    """A digest without what differs from machine to machine.

    A float as its repr and an array as its type, shape and sum, without
    the exact bits: the last bits of a run are not the same on every
    processor, so these are compared to a tolerance.
    """
    if isinstance(value, list):
        if value[:1] == ["float"]:
            return ["float", value[2]]
        if value[:1] == ["array"] and len(value) == 5:
            return ["array", value[1], value[2], ["float", repr(value[4])]]
        return [_rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return value


def pinned(case, name):
    """What of an outcome is the same on every machine and Python.

    The error's class (its text is Python's own in places), the result
    without its last bits, the fields that were read, and for a call that
    makes no search how often each was read.
    """
    kept = {"fields": case["fields"]}
    if "error" in case:
        kept["error"] = case["error"][0]
    else:
        kept["result"] = _rounded(case["result"])
    if steady(name):
        kept["reads"] = case["reads"]
    return kept


def pin(record):
    """A record of every pass, reduced to what every machine gives."""
    return {
        mode: {name: pinned(case, name) for name, case in cases.items()}
        for mode, cases in record.items()
    }


if __name__ == "__main__":
    if sys.argv[1] == "--pin":  # --pin record.json pinned.json
        with open(sys.argv[2], encoding="utf-8") as file:
            kept = pin(json.load(file))
        with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as out:
            json.dump(kept, out, sort_keys=True, separators=(",", ":"))
            out.write("\n")
        sys.exit()
    record = None
    if len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as file:
            record = json.load(file)
    started = time.perf_counter()
    found = every(record)
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as out:
        json.dump(found, out, sort_keys=True, separators=(",", ":"))
    print(
        {mode: len(cases) for mode, cases in found.items()},
        f"{time.perf_counter() - started:.0f} s",
    )
