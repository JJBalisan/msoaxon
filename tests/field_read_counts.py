"""How often a call reads each field of an input object of the caller's.

Every public function that takes a SynParams, events, an Inhibition, a
PairSource, a Fixed or a Relative, given objects of classes derived from
these (and objects that are only like an Event or a SynParams) whose
every field is a property that counts its readings, for each object.

Run as a script, it writes what it found as JSON, for a comparison
between two checkouts:

    python tests/field_read_counts.py out.json [record-of-main.json]

tests/field_read_counts_main.json is that of `main` (1f04d8a9).
tests/test_field_read_counts.py asserts against it. Four passes:

count: the readings of each field. A call is to read the fields that
    `main` reads, and each once for each object.
raise: a field that `main` does not read in that call raises when it is
    read, and so does a property that the caller's class adds.
effect: such a field changes the object's other fields instead. A call
    that runs on `main` is to run, with the same result.
dunder: the caller's classes have an __iter__, __len__, __bool__, __eq__
    and __hash__ of their own, which raise. Likewise.

A count is for one call of the public function. A search calls an event
source many times; what a source hands out is counted for each object,
so no number depends on how many runs a search needs.
"""

import collections
import dataclasses
import hashlib
import itertools
import json
import sys
import types
import warnings

import numpy as np

import msoaxon
from msoaxon import Event, Multi, Two, coincidence, somatic, synaptic
from msoaxon.coincidence import Relative
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

READS = collections.Counter()  # (Class.field, the object's number) -> readings
_NUMBER = itertools.count()  # an id can be given again; a number is not
_STORE = {}
_ON = [False]  # whether readings count: not while an object is made
MODE = ["count"]
UNUSED = set()  # the Class.field names that `main` does not read in a case
MODES = ("count", "raise", "effect", "dunder")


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
    }

    def call_pair(self, delay, amp):
        return (Event(5.0, 1, amp), Event(5.0 + delay, 1, amp))

    def call_fixed(self, delay, amp):
        return (Event(5.0, 1, 30.0 * amp),)

    # sources whose class has its own __call__: the caller's function
    made["CallPair"] = type(
        "CallPair", (made["CPair"],), {"__call__": call_pair}
    )
    made["CallFixed"] = type(
        "CallFixed", (made["CFixed"],), {"__call__": call_fixed}
    )
    return made


_KINDS = {False: _classes(False), True: _classes(True)}
C = types.SimpleNamespace(**_KINDS[False])  # the classes of a pass
FIELDS = {
    f"{name}.{field.name}"
    for name, cls in (
        ("Event", Event),
        ("LikeEvent", Event),
        ("SynParams", SynParams),
        ("LikeSyn", SynParams),
        ("Inhibition", Inhibition),
        ("PairSource", PairSource),
        ("Fixed", Fixed),
        ("Relative", Relative),
    )
    for field in dataclasses.fields(cls)
}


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


def digest(value):
    """What a call returned, as text that is equal for equal results."""
    kind = type(value)
    if kind is np.ndarray:
        data = np.ascontiguousarray(value)
        if data.dtype == object:
            return ["array", [digest(item) for item in data.ravel().tolist()]]
        code = hashlib.sha256(data.tobytes()).hexdigest()[:16]
        return ["array", str(data.dtype), list(data.shape), code]
    if isinstance(value, float | np.floating):
        return float(value).hex()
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

    {"fields": ["Event.g", ...], "most": 1, "result": "..."}, with
    "error" in place of "result" if the call raised. fields: the fields
    that were read; most: the most readings of one field of one object
    (0 if nothing was read); result: a hash of what the call returned.
    What is read while an object is made (its own class's check) is not
    counted.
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
        given = make()
        _ON[0] = True
        try:
            result = call(given)
        except Exception as error:  # noqa: BLE001  (an outcome to compare)
            found["error"] = [type(error).__name__, str(error)[:200]]
        finally:
            _ON[0] = False
        if "error" not in found:
            text = json.dumps(digest(result), sort_keys=True)
            found["result"] = hashlib.sha256(text.encode()).hexdigest()[:16]
    found["fields"] = sorted({key for key, _ in READS})
    found["most"] = max(READS.values(), default=0)
    vars(C).update(_KINDS[False])
    return found


def unused_in(case):
    """The fields that a call did not read, of a count on `main`."""
    return sorted(FIELDS - set(case["fields"]))


def every(record=None):
    """Each pass of each case; `record` is what this wrote on `main`."""
    found = {"count": {name: outcome(name) for name in CASES}}
    counted = (record or found)["count"]
    for mode in MODES[1:]:
        found[mode] = {
            name: outcome(name, mode, unused_in(counted[name]))
            for name in CASES
            if "error" not in counted[name]
        }
    return found


if __name__ == "__main__":
    record = None
    if len(sys.argv) > 2:
        with open(sys.argv[2], encoding="utf-8") as file:
            record = json.load(file)
    found = every(record)
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as out:
        json.dump(found, out, sort_keys=True, separators=(",", ":"))
    print({mode: len(cases) for mode, cases in found.items()})
