"""What a call does with an object of a class of the caller's own.

2.0 checks plain arguments and objects of msoaxon's own classes (an
Event, an Inhibition, a PairSource, a Fixed, a SynParams, a Relative, a
Spike, a Multi, a Two). An object of a class of the caller's, derived
from one of these or only like one, is outside that promise: it is to
be used exactly as on `main`, with the same result, the same error, and
each field read as often as there, up to where one of its values goes
into an object of msoaxon's own or into a public function as a plain
argument (ENTERS): there it is checked as any value is.

This is the table for that: every public function that takes such an
object, given objects of classes derived from msoaxon's (their fields
properties that count their readings), objects that are only like one
(a class of its own with the same fields, and dataclasses, frozen and
not), classes with a __call__ of their own, one object given twice, and
thread and process pools; and (CHANGED) every field of every input
class, in a derived class and in a look-alike, set after the object was
made to a Fraction, True, text and a masked array; and (KINDS) what is
no object with fields at all (a number, text, a list, a deque, a
function) and stand-ins for pandas' objects, given as the syn, the inh,
the criterion, the cell and one of the events.

Run as a script, it writes what it found as JSON, for a comparison
between two checkouts on one machine:

    python tests/field_read_counts.py out.json [record-of-main.json]

tests/field_read_counts_main.json.gz is what the record of `main` gives
when it is reduced to what does not depend on the machine (--pin), and
tests/field_read_counts_boundary.json names the calls that end at a
boundary, each with the refusal that it ends with here: its class, the
argument and the function (--boundary, which fails for a difference
anywhere else). tests/test_field_read_counts.py asserts against both.
Of a run the record also holds where the trace spikes (spikes_of),
exactly. Four passes (the calls with a pool of processes and those of
CHANGED and KINDS: the first only):

count: the readings of each field, with the result or the error.
raise: a field that `main` does not read in that call raises when it is
    read, and so does a property that the caller's class adds.
effect: such a field changes the object's other fields instead.
dunder: the caller's classes have an __iter__, __len__, __bool__, __eq__
    and __hash__ of their own, which raise.

In each pass the call is to do what it does on `main`, also where it
fails there.
"""

import array
import collections
import dataclasses
import decimal
import fractions
import functools
import gzip
import hashlib
import itertools
import json
import math
import re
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
    spiking,
    synaptic,
)
from msoaxon.coincidence import Relative
from msoaxon.initiation import Spike
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

READS = collections.Counter()  # (Class.field, the object's number) -> readings
_NUMBER = itertools.count()  # an id can be given again; a number is not
_STORE = {}  # (the object's id, field) -> value
_ALIVE = []  # the objects of _STORE: their ids are not given again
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
        _ALIVE.append(self)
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
        _ALIVE.append(self)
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

# --- the twelfth review: a field changed after the object was made -------
# Every field of every input class, in an object of a class derived from
# it and in a dataclass that is only like it, set to a Fraction, True,
# text and a masked array after the object was made, in every function
# that is given such an object. Only the count pass runs these.
HOWS = ("a Fraction", "True", "text", "a masked array")


def changed(value, how):
    """value as a caller could have set it: no plain number."""
    if how == "True":
        return True
    if how == "text":
        return "3"
    try:
        numbers = np.atleast_1d(np.asarray(value, dtype=float))
        if not numbers.size or not np.isfinite(numbers).all():
            raise ValueError
    except (TypeError, ValueError):
        numbers = np.array([3.0, 4.0])
    if how == "a masked array":
        return np.ma.masked_array(
            numbers, mask=[True] + [False] * (numbers.size - 1)
        )
    made = [fractions.Fraction(float(x)) for x in numbers.ravel()]
    return tuple(made) if isinstance(value, tuple | list) else made[0]


def _changed(make, field, how):
    """make()'s object with one field set after it was made."""

    def maker():
        obj = make()
        object.__setattr__(obj, field, changed(getattr(obj, field), how))
        return obj

    return maker


def _threshold_of(cell):
    return coincidence.coincident_threshold(cell, 0.25, guess=150.0)


_ONE = Event(0.1, 1, 30.0)
# (class's short name, the kinds of class, what makes one, the calls)
_GIVEN = {
    "Event": (
        Event,
        ("CEvent", "DuckEvent"),
        lambda kind: getattr(C, kind)(5.0, 1, 30.0, SLOW, 0.0),
        {
            **{
                name: (lambda e, call=call: call([e], None))
                for name, call in SEARCHES.items()
            },
            "coincident_threshold, a Relative": lambda e: SEARCHES[
                "coincident_threshold"
            ]([e], Relative(0.5)),
            "spiking_trials": lambda e: _trials([[e]]),
            "run Two Events": lambda e: run(
                Two, "Events", SynParams(t_end=8.0, events=(e,))
            ),
            "run Multi Events": lambda e: run(
                Multi, "Events", SynParams(t_end=8.0, events=(e,))
            ),
            "run Two Events, set later": lambda e: run(
                Two, "Events", _set_events(e)
            ),
            "as_source": lambda e: synaptic.as_source([e]),
            "check_events": lambda e: synaptic.check_events((e,), 2, 8.0),
            "event_arrays": lambda e: synaptic.event_arrays((e,)),
            "event_syn": lambda e: synaptic.event_syn(
                lambda d, a: (e,), 0.1, 30.0, 8.0
            ),
            "Fixed()": lambda e: Fixed((e,))(0.0, 2.0),
        },
    ),
    "SynParams": (
        SynParams,
        ("CSyn", "DuckSynParams"),
        lambda kind: getattr(C, kind)(t_end=2.0, events=(_ONE,)),
        {
            **{
                f"run {cell.__name__} {stim}": (
                    lambda syn, cell=cell, stim=stim: run(cell, stim, syn)
                )
                for cell in (Two, Multi)
                for stim in (
                    "step",
                    "ramp",
                    "sine",
                    "Synaptic",
                    "SynapticPair",
                    "EPSG",
                    "Events",
                )
            },
            "two_cpt": lambda syn: model(Two, syn),
            "mso_axon": lambda syn: model(Multi, syn),
            "synaptic": synaptic.synaptic,
        },
    ),
    "Inhibition": (
        Inhibition,
        ("CInh", "DuckInhibition"),
        lambda kind: getattr(C, kind)(g=20.0),
        {
            **{
                name: (lambda i, call=call: call(PairSource(inh=i), None))
                for name, call in SEARCHES.items()
            },
            "coincidence_window, inh": lambda i: coincidence.coincidence_window(
                Two(), 0.1, inh=i
            ),
            "PairSource()": lambda i: PairSource(inh=i)(0.1, 30.0),
            "event_syn": lambda i: synaptic.event_syn(
                PairSource(inh=i), 0.1, 30.0, 8.0
            ),
        },
    ),
    "PairSource": (
        PairSource,
        ("CPair", "DuckPairSource"),
        lambda kind: getattr(C, kind)(start=5.0),
        {
            **{
                name: (lambda e, call=call: call(e, None))
                for name, call in SEARCHES.items()
            },
            "as_source": synaptic.as_source,
            "a PairSource's call": lambda e: e(0.1, 30.0),
            "event_syn": lambda e: synaptic.event_syn(e, 0.1, 30.0, 8.0),
        },
    ),
    "Fixed": (
        Fixed,
        ("CFixed", "DuckFixed"),
        lambda kind: getattr(C, kind)((Event(5.0, 1, 30.0),)),
        {
            **{
                name: (lambda e, call=call: call(e, None))
                for name, call in SEARCHES.items()
            },
            "as_source": synaptic.as_source,
            "a Fixed's call": lambda e: e(0.0, 2.0),
        },
    ),
    "Relative": (
        Relative,
        ("CRelative", "DuckRelative"),
        lambda kind: getattr(C, kind)(0.5),
        {
            **{
                name: (lambda c, call=call: call([Event(5.0, 1, 30.0)], c))
                for name, call in SEARCHES.items()
            },
            **CRITERIA,
        },
    ),
    "Spike": (
        Spike,
        ("CSpike",),
        lambda kind: getattr(C, kind)(3, True, np.array([1.0, 0.5])),
        {"site_fractions": lambda s: initiation.site_fractions([s])},
    ),
    "Two": (
        Two,
        ("CTwo",),
        lambda kind: getattr(C, kind)(),
        {
            "run, a cell": lambda cell: msoaxon.run(
                cell, "step", 0.2, 0.6, 50.0, 1.0
            ),
            "coincident_threshold, a cell": _threshold_of,
            "spike_criterion, a cell": lambda cell: coincidence.spike_criterion(
                cell, Relative(0.5)
            ),
        },
    ),
    "Multi": (
        Multi,
        ("CMulti",),
        lambda kind: getattr(C, kind)(),
        {
            "run, a cell": lambda cell: msoaxon.run(
                cell, "step", 0.2, 0.6, 50.0, 1.0
            ),
            "spike_criterion, a cell": lambda cell: coincidence.spike_criterion(
                cell, Relative(0.5)
            ),
        },
    ),
}


def _set_events(e):
    syn = SynParams(t_end=8.0)
    syn.events = [e]
    return syn


CHANGED = {
    f"changed | {entry} | {kind}.{field.name} = {how}": (
        _changed(lambda make=make, kind=kind: make(kind), field.name, how),
        call,
    )
    for cls, kinds, make, calls in _GIVEN.values()
    for kind in kinds
    for field in dataclasses.fields(cls)
    for how in HOWS
    for entry, call in calls.items()
}
# a class that says it is NumPy's or Python's own (the twelfth review): a
# class derived from an input class is the caller's, whatever it says
CHANGED.update(
    {
        f"changed | run Two {stim} | a syn of a class that says {says}": (
            lambda says=says: type("Says", (C.CSyn,), {"__module__": says})(
                t_end=2.0
            ),
            lambda syn, stim=stim: run(Two, stim, syn),
        )
        for says in ("numpy", "builtins")
        for stim in ("step", "EPSG")
    }
)
CHANGED.update(
    {
        f"changed | run Two {stim} | a syn-like of a class that says {says}": (
            lambda says=says: type(
                "Says", (C.DuckSynParams,), {"__module__": says}
            )(t_end=2.0),
            lambda syn, stim=stim: run(Two, stim, syn),
        )
        for says in ("numpy", "builtins")
        for stim in ("step", "EPSG")
    }
)


class SeriesLike:
    """Stands in for a pandas Series: values, a length, no truth value."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
        self.index = list(range(len(self.values)))

    def __len__(self):
        return len(self.values)

    def __getitem__(self, at):
        return self.values[at]

    def __iter__(self):
        return iter(self.values)

    def __array__(self, dtype=None, copy=None):
        return self.values

    def __bool__(self):
        raise ValueError(
            "The truth value of a Series is ambiguous. Use a.empty, "
            "a.bool(), a.item(), a.any() or a.all()."
        )


class FrameLike(SeriesLike):
    """Stands in for a pandas DataFrame: columns, too."""

    def __init__(self, values):
        super().__init__(values)
        self.columns = ["t", "g"]
        self.empty = not len(self.values)


def _generator():
    yield 1.0


# What is recognisably no object with fields (the thirteenth review, 4),
# and two stand-ins for what pandas hands out, which are objects of a
# class of the caller's. Each is made anew for each call
KINDS = {
    "True": lambda: True,
    "False": lambda: False,
    "the int 0": lambda: 0,
    "the int 3": lambda: 3,
    "a float": lambda: 1.5,
    "a complex": lambda: 1 + 2j,
    "the Decimal 0": lambda: decimal.Decimal(0),
    "the Decimal 1": lambda: decimal.Decimal(1),
    "a Fraction": lambda: fractions.Fraction(1, 2),
    "a NumPy float": lambda: np.float64(0.5),
    "a NumPy int": lambda: np.int64(0),
    "a NumPy bool": lambda: np.True_,
    "no text": lambda: "",
    "text": lambda: "abc",
    "bytes": lambda: b"abc",
    "a bytearray": lambda: bytearray(b"abc"),
    "an empty list": list,
    "a list": lambda: [1.0, 2.0],
    "an empty tuple": tuple,
    "a tuple": lambda: (1.0, 2.0),
    "an empty dict": dict,
    "a dict": lambda: {"g": 1.0},
    "a set": lambda: {1.0},
    "a frozenset": lambda: frozenset({1.0}),
    "an empty deque": collections.deque,
    "a deque": lambda: collections.deque([1.0]),
    "an empty array.array": lambda: array.array("d"),
    "an array.array": lambda: array.array("d", [1.0]),
    "an ndarray": lambda: np.array([1.0, 2.0]),
    "an empty ndarray": lambda: np.array([]),
    "a range": lambda: range(3),
    "a generator": _generator,
    "an iterator": lambda: iter([1.0]),
    "a function": lambda: _generator,
    "a lambda": lambda: lambda: 1.0,
    "a builtin function": lambda: len,
    "a partial": lambda: functools.partial(len, ()),
    "a module": lambda: math,
    "a class": lambda: float,
    "an object()": object,
    "a Series-like": lambda: SeriesLike([1.0, 2.0]),
    "an empty Series-like": lambda: SeriesLike([]),
    "a DataFrame-like": lambda: FrameLike([1.0, 2.0]),
}
# where each is given: as the syn, the inh, the criterion, the cell, and
# an element of the events
ROLES = {
    "run Two step, syn": lambda v: run(Two, "step", v),
    "run Two EPSG, syn": lambda v: run(Two, "EPSG", v),
    "run Two Events, syn": lambda v: run(Two, "Events", v),
    "synaptic, syn": synaptic.synaptic,
    "coincidence_window, inh": lambda v: coincidence.coincidence_window(
        Two(), 0.1, inh=v
    ),
    "coincidence_window with dt_inh, inh": lambda v: (
        coincidence.coincidence_window(Two(), 0.1, dt_inh=-0.5, inh=v)
    ),
    "spike_probability, inh": lambda v: coincidence.spike_probability(
        Two(), [0.0], 60.0, n_trials=1, seed=1, workers=1, inh=v
    ),
    "step_fires, criterion": lambda v: somatic.step_fires(
        Two(), 100.0, criterion=v
    ),
    "coincident_threshold, criterion": lambda v: (
        coincidence.coincident_threshold(Two(), 0.25, criterion=v, guess=150.0)
    ),
    "spike_criterion, criterion": lambda v: coincidence.spike_criterion(
        Two(), v
    ),
    "run, cell": lambda v: msoaxon.run(v, "step", 0.2, 0.6, 50.0, 1.0),
    "step_fires, cell": lambda v: somatic.step_fires(v, 100.0),
    "coincident_threshold, cell": lambda v: coincidence.coincident_threshold(
        v, 0.25, guess=150.0
    ),
    "step_fires, an event": lambda v: somatic.step_fires(
        Two(), 100.0, events=(Event(5.0, 1, 30.0), v)
    ),
    "coincident_threshold, an event": lambda v: (
        coincidence.coincident_threshold(
            Two(), 0.25, events=(Event(5.0, 1, 30.0), v), guess=150.0
        )
    ),
    "run Two Events, an event": lambda v: run(
        Two, "Events", _events_later((Event(5.0, 1, 30.0), v))
    ),
    "event_arrays, an event": lambda v: synaptic.event_arrays(
        (Event(5.0, 1, 30.0), v)
    ),
    "check_events, an event": lambda v: synaptic.check_events(
        (Event(5.0, 1, 30.0), v), 2, 8.0
    ),
    "a Fixed's call, an event": lambda v: Fixed((Event(5.0, 1, 30.0), v))(
        0.0, 2.0
    ),
}


def _events_later(events):
    syn = SynParams(t_end=8.0)
    syn.events = events
    return syn


GIVEN_KINDS = {
    f"kind | {role} = {kind}": (make, call)
    for role, call in ROLES.items()
    for kind, make in KINDS.items()
}
CHANGED.update(GIVEN_KINDS)
CASES.update(CHANGED)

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


def _plain_name(name):
    """A case's name without the family that it is of."""
    return name.removeprefix("changed | ").removeprefix("kind | ")


def steady(name):
    """Whether a case's readings are the same on every machine."""
    return _plain_name(name).startswith(STEADY)


SHOWN = 16  # a float array of up to this many elements is recorded whole
SAMPLES = 16  # of a longer one (the trace of a run): this many


def digest(value):
    """What a call returned, in a form that JSON holds and == compares."""
    kind = type(value)
    if kind is np.ndarray:
        data = np.ascontiguousarray(value)
        if data.dtype == object:
            return ["array", [digest(item) for item in data.ravel().tolist()]]
        code = hashlib.sha256(data.tobytes()).hexdigest()[:16]
        flat = data.ravel()
        if flat.size <= SHOWN or data.dtype.kind != "f":
            # short, or discrete (bools, whole numbers, text): whole
            held, some = "all", flat.tolist()
        else:  # a long trace: SAMPLES of its elements, evenly spaced
            at = np.linspace(0, flat.size - 1, SAMPLES).astype(int)
            held, some = "sampled", flat[at].tolist()
        return ["array", str(data.dtype), list(data.shape), code, held, some]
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


def spikes_of(result):
    """The spike decisions of a run's trace, or None for another result.

    A run returns (t, x): the times and one column for each state, the
    soma's voltage first. For each other column, the samples at which
    spiking.spike_indices counts a spike of that column against the soma
    at the searches' criterion: whole numbers, kept whole and compared
    exactly. A trace is recorded by a few of its samples (digest), and a
    voltage between them that changed could turn "no spike" into "a
    spike" unseen (the thirteenth review, 5); this is what a search
    decides by. Only the columns that have a spike are listed.
    """
    if not (
        type(result) is tuple
        and len(result) == 2
        and all(type(part) is np.ndarray for part in result)
        and result[0].ndim == 1
        and result[1].ndim == 2
        and result[1].dtype.kind == "f"
        and len(result[0]) == len(result[1])
    ):
        return None
    x = result[1]
    found = {}
    for column in range(1, x.shape[1]):
        at = spiking.spike_indices(x[:, 0], x[:, column], coincidence.FACTOR)
        if len(at):
            found[str(column)] = [int(i) for i in at]
    return {"columns": int(x.shape[1]), "spikes": found}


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
    _ALIVE.clear()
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
                found["error"] = [type(error).__name__, str(error)[:2000]]
            finally:
                _ON[0] = False
            if "error" not in found:
                found["result"] = digest(result)
                spikes = spikes_of(result)
                if spikes is not None:
                    found["spikes"] = spikes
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
    return MODES[:1] if name in PROCESSES or name in CHANGED else MODES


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

    A float as its repr and an array as its dtype, its shape and its
    elements (digest), without the hash of the exact bits: the last bits
    of a run are not the same on every processor. Everything else, a
    bool, a count, a name, a class, is kept as it is.
    """
    if isinstance(value, list):
        if value[:1] == ["float"]:
            return ["float", value[2]]
        if value[:1] == ["array"] and len(value) == 6:
            return ["array", value[1], value[2], value[4], value[5]]
        return [_rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    return value


SOLVED = ("run ", "two_cpt ", "mso_axon ")


def tolerance(name):
    """How far a float of a case's result may be from `main`'s record.

    (relative, absolute). A search ends within its rel_tol (1e-4) of the
    threshold, and where one run's decision falls the other way on
    another processor the result moves by up to that: 5e-4. A run's
    voltages differ by the solver's last bits: 1e-5, and 1e-7 mV. What no
    solver made (the events of a source, the arrays of event_arrays, a
    conductance) is arithmetic, with the last bit of exp and log: 1e-12.
    """
    name = _plain_name(name)
    if not steady(name):
        return 5e-4, 1e-9
    if name.startswith(SOLVED):
        return 1e-5, 1e-7
    return 1e-12, 0.0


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
        if "spikes" in case:
            kept["spikes"] = case["spikes"]
    if steady(name):
        kept["reads"] = case["reads"]
    return kept


# Two results have another type than where the record was made (#438). The
# record stays as it is, and as_now says what each must be now: the fields
# of a Fractions, a dataclass there and a named tuple now, in their order;
# and the SpikeAmplitude of a step that does not fire, which was None.
FRACTIONS = ("n_spikes", "ais", "node1", "node2", "other")
NOT_FIRED = {
    "amplitude": math.nan,
    "distinct": False,
    "peak_above_rest": math.nan,
    "t_spike": math.nan,
    "t_inflection": math.nan,
    "v_inflection": math.nan,
    "trace": None,
    "fired": False,  # new: a SpikeAmplitude in the record has the others
}


# The record is of `main` before #550, which renamed two fields of SynParams
_NEW_FIELDS = {"freq": "syn_freq", "f": "sine_freq"}
_OLD_FIELD = re.compile(r"Syn(?:Params)?\.(freq|f)\b")


def with_new_fields(record):
    """The record with SynParams' fields under the names they have now.

    Only names change: in the cases' names, in the lists of fields read
    (sorted by name, as pinned makes them), in the counts of the readings
    and in a SynParams that is a result.
    """
    if isinstance(record, str):
        return _OLD_FIELD.sub(
            lambda old: old[0].removesuffix(old[1]) + _NEW_FIELDS[old[1]],
            record,
        )
    if isinstance(record, list):
        if record[:1] == ["SynParams"] and isinstance(record[1], dict):
            fields = record[1].items()
            return ["SynParams", {_NEW_FIELDS.get(k, k): v for k, v in fields}]
        return [with_new_fields(item) for item in record]
    if not isinstance(record, dict):
        return record
    found = {
        with_new_fields(key): with_new_fields(value)
        for key, value in record.items()
    }
    if "fields" in found:
        found["fields"].sort()
    return found


def _pinned_digest(value):
    return _rounded(digest(value))


def as_now(result, name, form=_pinned_digest):
    """What a case's recorded result must be in this version.

    The record itself but for two changes of type (#438). Each is made only
    if the class has exactly the names, in the order, that are written
    above; for any other class the record stands as it is, and no result of
    that class equals it.

    A Fractions, recorded by field name: the same values by position.
    None from ap_amplitude: NOT_FIRED, every field of it. A SpikeAmplitude
    from ap_amplitude: the recorded fields, then fired, which is True.

    Args:
        result: The recorded result, a digest (pinned or not).
        name: The case's name.
        form: Gives a value the form that the record has.
    """
    if (
        isinstance(result, list)
        and result[0] == "Fractions"
        and isinstance(result[1], dict)
        and sorted(result[1]) == sorted(FRACTIONS)
        and getattr(initiation.Fractions, "_fields", None) == FRACTIONS
    ):
        return ["Fractions", *[result[1][field] for field in FRACTIONS]]
    if not _plain_name(name).startswith("ap_amplitude "):
        return result
    if somatic.SpikeAmplitude._fields != tuple(NOT_FIRED):
        return result
    if result == "None":
        return ["SpikeAmplitude", *[form(v) for v in NOT_FIRED.values()]]
    if (
        isinstance(result, list)
        and result[0] == "SpikeAmplitude"
        and len(result) == len(NOT_FIRED)  # the class, and all but fired
    ):
        return [*result, form(True)]
    return result


# Where a value of a caller's object goes into one of msoaxon's own
# objects, or into a public function as a plain argument, it is checked
# there as any value is: that is where "as in 1.x" ends. By the kind of
# the caller's object: the arguments that its values go into, and of what.
ENTERS = {
    # the IPSG and the EPSGs that a PairSource makes are Events
    "CInh": (("t", "node", "g", "tau", "e_rev"), ("Event",)),
    "DuckInhibition": (("t", "node", "g", "tau", "e_rev"), ("Event",)),
    "CPair": (("t", "node", "tau"), ("Event",)),
    # a cell's v0 and tol are the model's arguments of those names
    "CTwo": (("v0", "tol"), None),
    "CMulti": (("v0", "tol"), None),
    # fraction * the spike's height is the criterion of the runs
    "CRelative": (("criterion", "stop_on_spike"), None),
    # what is only like a Relative is no criterion at all (a number or
    # a Relative is expected): refused when the call is entered
    "DuckRelative": (("criterion",), None),
    "FrozenDuckRelative": (("criterion",), None),
}
_REFUSAL = re.compile(r"\((\S+) of ([\w.]+)\(\)\)$")


def kind_of(name):
    """The class of the caller's object in a case's name."""
    last = name.rsplit(" | ", 1)[-1]
    return last.removeprefix("a ").split(".")[0].split(" = ")[0]


def refusal(case):
    """The refusal that a call ended with: [class, argument, function].

    None for a call that ran, and for an error that is no refusal of an
    argument by its name ("... (g of Event())").
    """
    error = case.get("error")
    found = _REFUSAL.search(error[1]) if error else None
    if not found or error[0] not in ("NotPlainError", "TypeError"):
        return None
    return [error[0], found[1], found[2]]


def role_of(name):
    """What a kind that is no object was given as: syn, inh, criterion."""
    return name.rsplit(" = ", 1)[0].rsplit(", ", 1)[-1]


def at_boundary(name, case):
    """Whether a call was refused where "as in 1.x" ends.

    case is the call's outcome here. True if it raised the refusal of a
    value that is no plain number, for an argument that a value of this
    kind of object goes into (ENTERS); or, for what is no object with
    fields (KINDS), the refusal of the argument that it was given as:
    the syn, the inh or the criterion.
    """
    found = refusal(case)
    if found is None:
        return False
    if name in GIVEN_KINDS:
        return found[1] == role_of(name) and found[1] in (
            "syn",
            "inh",
            "criterion",
        )
    enters = ENTERS.get(kind_of(name))
    if enters is None:
        return False
    arguments, functions = enters
    return found[1] in arguments and (
        functions is None or found[2] in functions
    )


def same(main, here):
    """Whether two outcomes of one machine are one: all but an error's text."""
    return (
        (main.get("error") or [None])[0] == (here.get("error") or [None])[0]
        and main["reads"] == here["reads"]
        and main.get("spikes") == here.get("spikes")
        and json.dumps(main.get("result"), sort_keys=True)
        == json.dumps(here.get("result"), sort_keys=True)
    )


def boundary_names(main, here):
    """The cases that differ from `main`, each with its refusal here.

    {name: [class, argument, function]}: what the call ends with on
    this version, which tests/test_field_read_counts.py asserts for that
    call, to the letter. Each must be at_boundary.

    Raises:
        ValueError: For a case that differs anywhere else.
    """
    names = {}
    for mode, cases in main.items():
        for name, case in cases.items():
            if "result" in case:
                now = as_now(case["result"], name, digest)
                case = case | {"result": now}  # noqa: PLW2901
            if not same(case, here[mode][name]):
                if not at_boundary(name, here[mode][name]):
                    raise ValueError(f"{mode} | {name} differs from main")
                found = refusal(here[mode][name])
                if names.setdefault(name, found) != found:
                    raise ValueError(f"{mode} | {name}: another refusal")
    return dict(sorted(names.items()))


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
        text = json.dumps(kept, sort_keys=True, separators=(",", ":"))
        # packed, and the same bytes for the same record (no time in it)
        with (
            open(sys.argv[3], "wb") as out,
            gzip.GzipFile(
                fileobj=out, mode="wb", mtime=0, filename=""
            ) as packed,
        ):
            packed.write(text.encode("utf-8"))
        sys.exit()
    if sys.argv[1] == "--boundary":  # --boundary main.json here.json out
        with open(sys.argv[2], encoding="utf-8") as file:
            on_main = json.load(file)
        with open(sys.argv[3], encoding="utf-8") as file:
            on_head = json.load(file)
        names = boundary_names(on_main, on_head)
        with open(sys.argv[4], "w", encoding="utf-8", newline="\n") as out:
            json.dump(names, out, indent=0, separators=(",", ":"))
            out.write("\n")
        print(len(names), "cases at a boundary")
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
