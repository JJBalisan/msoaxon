"""An object of a class of the caller's own is used as on `main` (#431).

2.0 checks plain arguments and objects of msoaxon's own classes (an
Event, an Inhibition, a PairSource, a Fixed, a SynParams, a Relative, a
Spike, a Multi, a Two: the class itself). An object of a class of the
caller's, derived from one of these or only like one, is outside that
promise (the eleventh review of #465): it is used as in 1.x. Its fields
are not checked as plain, and a call may read one more than once.

The table is tests/field_read_counts.py. field_read_counts_main.json.gz
is what that script found on `main`, reduced to what is the same on every
machine (field_read_counts.pinned): whether the call ran, the class of
its error, its result, the fields that it read, and, for a call that
makes no search, how often it read each. Each case is held against it
here, in each pass that it has. A bool, a whole number, a name and a
shape must be the same; a float within the tolerance of its kind of call
(field_read_counts.tolerance); an array element by element (a long trace
by 16 of its elements). The calls named in field_read_counts_boundary.json
end where "as in 1.x" ends, and must end there in the stated way. The
full comparison, with every result to the last bit, every error's text
and every count, is the script run on both checkouts on one machine.
"""

import collections
import dataclasses
import fractions
import gzip
import json
import math
import pathlib

import field_read_counts as table
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _checks,
    _dispatch,
    coincidence,
    initiation,
    somatic,
    synaptic,
)
from msoaxon.coincidence import Relative
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams

HERE = pathlib.Path(__file__).parent
with gzip.open(
    HERE / "field_read_counts_main.json.gz", "rt", encoding="utf-8"
) as f:
    MAIN = table.with_new_fields(json.load(f))
COUNT = MAIN["count"]
# The calls that do not end as on `main`, each with the refusal that it
# ends with here: [class, argument, function]. Each is refused where a
# value of the caller's object goes into one of msoaxon's own objects (an
# Event that a PairSource makes) or into a public function as a plain
# argument (a cell's v0 and tol, the criterion that a Relative gives), or
# is what is only like a Relative where a number or a Relative is
# expected, or is what is no object with fields (a number, text, a list)
# given as a syn, an inh or a criterion. Found by the comparison on one
# machine (field_read_counts.py --boundary), which fails for a difference
# anywhere else.
BOUNDARY = json.loads(
    (HERE / "field_read_counts_boundary.json").read_text(encoding="utf-8")
)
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
    assert len(COUNT) == 4609
    assert len(table.GIVEN_KINDS) == 817
    assert len(table.CHANGED) == 3376 + 817
    assert {mode: len(MAIN[mode]) for mode in table.MODES[1:]} == {
        "raise": 409,
        "effect": 409,
        "dunder": 409,
    }
    failed = collections.Counter(
        mode for mode in MAIN for c in MAIN[mode].values() if "error" in c
    )
    assert failed == {"count": 2839, "raise": 103, "effect": 103, "dunder": 150}
    assert set(COUNT) >= set(BOUNDARY) >= REFUSED_AT_ENTRY
    kinds = {name for name in BOUNDARY if name in table.GIVEN_KINDS}
    assert len(BOUNDARY) - len(kinds) == 552
    assert len(kinds) == 278
    by_kind = collections.Counter(
        table.kind_of(name) for name in set(BOUNDARY) - kinds
    )
    assert set(by_kind) <= set(table.ENTERS)
    # what was given as a syn, an inh or a criterion and is no object
    assert collections.Counter(table.role_of(name) for name in kinds) == {
        "syn": 102,
        "inh": 80,
        "criterion": 96,
    }
    # of the 552, the calls that ran on main and are refused here: a
    # Fraction, True, a masked array or text in a field of a caller's
    # object, where it goes into an Event or a plain argument
    ran = [name for name in set(BOUNDARY) - kinds if "error" not in COUNT[name]]
    assert collections.Counter(name.rsplit(" = ", 1)[-1] for name in ran) == {
        "a Fraction": 35,
        "True": 32,
        "a masked array": 20,
        "text": 14,
    }
    assert all(
        COUNT[name]["error"] == "ValueError" for name in REFUSED_AT_ENTRY
    )
    assert issubclass(_checks.NotPlainError, ValueError)


def _near(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    a, b = float(a), float(b)
    return (a != a and b != b) or math.isclose(
        a, b, rel_tol=tol[0], abs_tol=tol[1]
    )


def close(got, want, tol):
    """Whether two rounded results are one, on any machine.

    Only a float is compared to a tolerance (table.tolerance says which,
    and why), each element of an array by itself. A bool, a whole number,
    a name, a class, a shape and a dtype must be the same.
    """
    if isinstance(want, list) and isinstance(got, list):
        if want[:1] == ["float"] and got[:1] == ["float"] and len(want) == 2:
            return _near(float(got[1]), float(want[1]), tol)
        if want[:1] == ["array"] and got[:1] == ["array"] and len(want) == 5:
            return (
                len(got) == 5
                and got[:4] == want[:4]
                and len(got[4]) == len(want[4])
                and all(
                    _near(g, w, tol)
                    for g, w in zip(got[4], want[4], strict=True)
                )
            )
        return len(got) == len(want) and all(
            close(g, w, tol) for g, w in zip(got, want, strict=True)
        )
    if isinstance(want, dict) and isinstance(got, dict):
        return sorted(got) == sorted(want) and all(
            close(got[key], want[key], tol) for key in want
        )
    return got == want


def test_only_a_float_is_compared_to_a_tolerance():
    search, solved, exact = (5e-4, 1e-9), (1e-5, 1e-7), (1e-12, 0.0)
    assert table.tolerance("coincident_threshold | a Fixed") == search
    assert table.tolerance("run Two step | a syn") == solved
    assert table.tolerance("event_arrays | a tuple of events") == exact

    def rounded(value):
        return table._rounded(table.digest(value))

    assert not close(rounded(100.0), rounded(100.04), solved)
    assert not close(rounded(3.0), rounded(3.001), solved)
    assert not close(rounded(3.0), rounded(3.0 + 1e-9), exact)
    assert close(rounded(100.0), rounded(100.04), search)
    assert not close(rounded(100.0), rounded(100.1), search)
    for tol in (search, solved, exact):
        assert close(rounded(np.nan), rounded(np.nan), tol)
        assert not close(rounded(True), rounded(False), tol)
        assert not close(rounded(3), rounded(4), tol)
        assert not close(rounded(1), rounded(True), tol)
        assert not close(
            rounded(np.array([True, False])),
            rounded(np.array([False, True])),
            tol,
        )
        assert not close(
            rounded(np.array([1.0, 3.0])), rounded(np.array([3.0, 1.0])), tol
        )
        assert not close(
            rounded(np.array([1, 2])), rounded(np.array([1.0, 2.0])), tol
        )
        assert not close(rounded(np.zeros(3)), rounded(np.zeros((3, 1))), tol)
        assert not close(rounded([True, False]), rounded([False, True]), tol)
        long = np.linspace(0.0, 1.0, 1000)
        other = long.copy()
        other[-1] = 2.0
        assert not close(rounded(long), rounded(other), tol)


def _rounded(value):
    return table._rounded(table.digest(value))


def _others(cls, values):
    """Results that differ from cls(*values) in one thing each.

    A field's value, a field's name, the order of two fields (with their
    values, and without), a field too many or too few.
    """
    names = list(cls._fields)
    n = len(names)

    def made(names, values):
        return collections.namedtuple(cls.__name__, names)(*values)

    for i in range(n):
        old = values[i]
        for new in (1.5, True, False, None, math.nan):
            if not (new is old or (new != new and old != old)):
                yield made(names, [*values[:i], new, *values[i + 1 :]])
        yield made([*names[:i], "another", *names[i + 1 :]], values)
        for j in range(i + 1, n):
            at = list(range(n))
            at[i], at[j] = j, i
            order = [names[k] for k in at]
            yield made(order, [values[k] for k in at])
            yield made(order, values)
    yield made([*names, "more"], [*values, 0.0])
    yield made(names[:-1], values[:-1])
    yield tuple(values)
    yield None


def _passes(result, recorded, name, monkeypatch, where):
    """Whether a result, its class being msoaxon's, is what is recorded."""
    with monkeypatch.context() as patch:
        if hasattr(result, "_fields"):
            patch.setattr(where, type(result).__name__, type(result))
        want = table.as_now(recorded, name)
        return close(_rounded(result), want, (1e-12, 0.0))


def test_an_object_is_not_taken_for_one_that_is_gone():
    """A new object can have the address of an old one: not its values.

    The store is by address. Once, a run on Linux showed an Event's values
    for the Fractions of the next test.
    """
    made = dataclasses.make_dataclass("Made", ["a"])
    for kind in (table.C.CEvent, table.C.LikeEvent):
        for _ in range(200):
            kind(5.0, 1, 30.0)  # gone at once
            assert _rounded(made(0.5)) == ["Made", {"a": ["float", "0.5"]}]


def test_a_fractions_is_held_against_the_recorded_dataclass(monkeypatch):
    # The record has it by field name; it is a named tuple now (#438)
    name = "site_fractions | a Spike"
    values = (8, 0.5, 0.25, 0.125, 0.0625)
    old = dataclasses.make_dataclass("Fractions", table.FRACTIONS)(*values)
    recorded = _rounded(old)
    assert recorded == [
        "Fractions",
        {
            "n_spikes": "8",
            "ais": ["float", "0.5"],
            "node1": ["float", "0.25"],
            "node2": ["float", "0.125"],
            "other": ["float", "0.0625"],
        },
    ]
    now = collections.namedtuple("Fractions", table.FRACTIONS)
    assert _passes(now(*values), recorded, name, monkeypatch, initiation)
    for other in _others(now, values):
        assert not _passes(other, recorded, name, monkeypatch, initiation)


def test_a_step_that_does_not_fire_is_held_against_none(monkeypatch):
    # ap_amplitude gave None; it gives a SpikeAmplitude now (#438)
    name = "ap_amplitude | a Relative"
    now = collections.namedtuple("SpikeAmplitude", table.NOT_FIRED)
    values = tuple(table.NOT_FIRED.values())
    assert _passes(now(*values), "None", name, monkeypatch, somatic)
    for other in _others(now, values):
        if other is None:  # as before, where the class is as before
            continue
        assert not _passes(other, "None", name, monkeypatch, somatic)
    monkeypatch.setattr(somatic, "SpikeAmplitude", now)
    assert not close("None", table.as_now("None", name), (1e-12, 0.0))
    # and None of any other call is None
    assert table.as_now("None", "run Two step | a syn") == "None"


def test_a_step_that_fires_has_the_recorded_fields_and_fired(monkeypatch):
    name = "ap_amplitude | a Relative"
    names = tuple(table.NOT_FIRED)
    assert names[-1] == "fired"
    values = (40.5, True, 33.25, 7.5, 7.25, -50.5, None)
    old = collections.namedtuple("SpikeAmplitude", names[:-1])(*values)
    now = collections.namedtuple("SpikeAmplitude", names)
    recorded = _rounded(old)
    assert _passes(now(*values, True), recorded, name, monkeypatch, somatic)
    for other in _others(now, (*values, True)):
        if getattr(other, "_fields", None) == names[:-1]:
            continue  # the class as it was, which the record is of
        assert not _passes(other, recorded, name, monkeypatch, somatic)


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
    raw = table.outcome(name, mode, unused)
    found = table.pinned(raw, name)
    main = MAIN[mode][name]
    if name in BOUNDARY:
        # as in 1.x up to where the value enters an object of msoaxon's
        # own or a public function: refused there, by that argument's name
        # by that argument's name: the refusal recorded for this call
        assert table.refusal(raw) == BOUNDARY[name], raw.get("error")
        assert table.at_boundary(name, raw)
        return
    assert found.get("error") == main.get("error")
    assert found["fields"] == main["fields"]
    assert found.get("reads") == main.get("reads")
    tol = table.tolerance(name)
    # (two results have another type now: table.as_now)
    want = table.as_now(main.get("result"), name)
    assert close(found.get("result"), want, tol)
    # where a trace spikes is a decision: whole numbers, exactly
    assert found.get("spikes") == main.get("spikes")


def test_another_refusal_is_no_refusal_at_the_boundary():
    # The thirteenth review, 5. Each call has its own recorded refusal:
    # one of another field of the same kind of object does not pass
    name = "changed | PairSource() | CInh.g = a Fraction"
    assert BOUNDARY[name] == ["NotPlainError", "g", "Event"]
    wrong = {"error": ["TypeError", "wrong (node of Event())"]}
    assert table.at_boundary(name, wrong)  # the kind of place is right
    assert table.refusal(wrong) != BOUNDARY[name]  # the refusal is not
    assert table.refusal({"error": ["ValueError", "x (g of Event())"]}) is None
    assert table.refusal({"result": 1.0}) is None
    for refusal in BOUNDARY.values():
        assert refusal[0] in ("NotPlainError", "TypeError")
        assert len(refusal) == 3


def test_a_spike_between_the_samples_of_a_trace_is_seen():
    # The thirteenth review, 5. A trace is recorded by 16 of its
    # samples; one voltage between them that turns "no spike" into "a
    # spike" must still change the record
    t = np.linspace(0.0, 1.0, 176)
    x = np.full((176, 11), -60.0)
    quiet = table.spikes_of((t, x))
    assert quiet == {"columns": 11, "spikes": {}}
    sampled = set(np.linspace(0, x.size - 1, table.SAMPLES).astype(int))
    row = 100
    assert row * 11 + 1 not in sampled
    spiking = x.copy()
    spiking[row, 1] = 0.0  # the axon, 60 mV above the soma for one sample
    assert table._rounded(table.digest(spiking)) == table._rounded(
        table.digest(x)
    )
    assert table.spikes_of((t, spiking)) != quiet
    # and a discrete array is recorded whole, however long
    flags = np.zeros(1000, dtype=bool)
    other = flags.copy()
    other[501] = True
    assert table.digest(flags)[4] == "all"
    assert table._rounded(table.digest(flags)) != table._rounded(
        table.digest(other)
    )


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
    assert same(
        run(Two, "sine", FalseSyn(sine_freq=3.0)), run(Two, "sine", None)
    )
    assert not same(
        run(Two, "sine", SynParams(sine_freq=3.0)), run(Two, "sine", None)
    )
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
    """A SynParams whose sine_freq counts its readings."""

    reads = 0

    @property
    def sine_freq(self):
        type(self).reads += 1
        return 200.0

    @sine_freq.setter
    def sine_freq(self, value):
        pass


def test_a_field_of_a_caller_s_object_may_be_read_more_than_once():
    # as in 1.x: the checks of a run read it, and the run reads it again
    syn = Twice(t_end=1.0)
    Twice.reads = 0
    got = run(Two, "sine", syn)
    reads = COUNT["run Two sine | a syn"]["reads"]
    assert Twice.reads == reads["SynParams.sine_freq"]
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
