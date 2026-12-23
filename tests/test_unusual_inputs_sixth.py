"""The sixth review of #431: read once, check, compute with what was checked.

A check of one reading says nothing of the next: a property of a class of
the caller's may give another value each time, and a source that a search
calls may change an object that was checked when the call was entered. So
a value of the caller's is read once, checked there, and computed with as
it was checked. tests/test_field_reads.py keeps the list of every read;
here are the cases: an object whose field is a plain number at one
reading and a recording object at the next, at every consumer, and the
reproductions of the review. (Its first finding, a plain int in a
source's events, is tests/test_source_kinds.py.)
"""

import fractions
import types
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _checks,
    coincidence,
    initiation,
    somatic,
    synaptic,
)
from msoaxon.synaptic import Fixed, Inhibition, PairSource, SynParams


class Recorder:
    """Counts every use of it as a number; none must happen."""

    calls = 0

    def _used(self, *_):
        Recorder.calls += 1
        return 0.5

    __mul__ = __rmul__ = __add__ = __radd__ = __sub__ = __rsub__ = _used
    __float__ = __index__ = __int__ = __neg__ = __bool__ = _used
    __gt__ = __lt__ = __ge__ = __le__ = __eq__ = __ne__ = _used
    __hash__ = None

    def __repr__(self):
        Recorder.calls += 1
        raise RuntimeError("called repr")


@pytest.fixture
def unused():
    Recorder.calls = 0
    yield
    assert Recorder.calls == 0


VALUES = {
    "Fraction": lambda: fractions.Fraction(1, 2),
    "bool": lambda: True,
    "object": Recorder,
}


def turns(good, bad):
    """A property that is `good` at one reading and `bad()` at the next."""
    count = [0]

    def read(_):
        count[0] += 1
        return good if count[0] % 2 else bad()

    return property(read, lambda _, value: None)


def settled(call, want):
    """Calls four times: each is refused, or gives what the good value gives."""
    for _ in range(4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                got = call()
            except TypeError as error:
                assert " must be " in str(error), error
                continue
        assert got == want


# --- a field that changes between two readings ------------------------------


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("field", ["t", "g", "e_rev"])
def test_an_event_that_says_another_value_each_time(field, value, unused):
    kind = type("Turning", (Event,), {field: turns(5.0, VALUES[value])})
    plain = Event(5.0, 1, 5.0, e_rev=5.0)

    def event():
        return kind(5.0, 1, 5.0, e_rev=5.0)

    settled(lambda: Fixed((event(),))(0.0, 2.0), Fixed((plain,))(0.0, 2.0))
    arrays = synaptic.event_arrays([plain])
    for _ in range(4):
        try:
            got = synaptic.event_arrays([event()])
        except TypeError:
            continue
        assert all(np.array_equal(got[k], arrays[k]) for k in arrays)
    for search in (
        lambda e: somatic.step_fires(Two(), 100.0, events=[e]),
        lambda e: somatic.step_fires(Two(), 100.0, events=lambda d, a: [e]),
        lambda e: coincidence.spiking_trials(Two(), [[e]], workers=1).tolist(),
    ):
        settled(lambda search=search: search(event()), search(plain))


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("field", ["dt", "g", "e_rev"])
def test_an_inhibition_that_says_another_value_each_time(field, value, unused):
    numbers = {"dt": 0.5, "g": 0.5, "e_rev": 0.5, "tau": (0.28, 1.5), "node": 1}
    like = type("Like", (), {**numbers, field: turns(0.5, VALUES[value])})
    plain = PairSource(inh=Inhibition(**numbers))

    def source():
        made = PairSource()
        object.__setattr__(made, "inh", like())
        return made

    settled(lambda: source()(0.1, 1.0), plain(0.1, 1.0))
    settled(
        lambda: somatic.step_fires(Two(), 100.0, events=source()),
        somatic.step_fires(Two(), 100.0, events=plain),
    )


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("field", ["start", "node"])
def test_a_source_that_says_another_value_each_time(field, value, unused):
    good = {"start": 5.0, "node": 1}[field]
    kind = type("Turning", (PairSource,), {field: turns(good, VALUES[value])})
    settled(lambda: kind()(0.1, 1.0), PairSource()(0.1, 1.0))


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_cell_that_says_another_value_each_time(cell, value, unused):
    kind = type("Turning", (cell,), {"v0": turns(cell().v0, VALUES[value])})

    def made():
        try:
            return kind()
        except TypeError:  # refused when made: the reading of its check
            return None

    want = somatic.step_fires(cell(), 100.0)
    for _ in range(4):
        given = made()
        if given is not None:
            settled(lambda given=given: somatic.step_fires(given, 100.0), want)


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_syn_that_says_another_value_each_time(cell, value, unused):
    kind = type("Turning", (SynParams,), {"f": turns(200.0, VALUES[value])})

    def run(syn):
        t, x = msoaxon.run(cell(), "sine", 0.0, 0.5, 100.0, 0.5, syn=syn)
        return t.tobytes(), x.tobytes()

    want = run(SynParams())
    for _ in range(4):
        try:
            syn = kind()
        except TypeError:
            continue
        settled(lambda syn=syn: run(syn), want)


# --- the reproductions of the review ----------------------------------------


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("cell", [Two, Multi])
@pytest.mark.parametrize("stim", ["step", "sine"])
def test_the_epsg_tau_of_any_syn_is_checked_by_every_run(
    stim, cell, value, unused
):
    # the stimulus is built with epsg_tau whatever the stimulus is
    # (named as the argument since the eighth review: the model's wrapper
    # checks the copy that it read, as it checks a SynParams itself)
    syn = types.SimpleNamespace(epsg_tau=(VALUES[value](), 0.18))
    with pytest.raises(TypeError, match=r"^syn\.epsg_tau must be"):
        msoaxon.run(cell(), stim, 0.0, 0.1, 1.0, 0.1, syn=syn)


@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_syn_that_is_only_like_one_runs_as_the_syn_it_is_like(cell):
    like = types.SimpleNamespace(epsg_tau=(0.1, 0.3))
    got = msoaxon.run(cell(), "EPSG", 0.0, 0.5, 30.0, 0.5, syn=like)
    want = msoaxon.run(
        cell(), "EPSG", 0.0, 0.5, 30.0, 0.5, syn=SynParams(epsg_tau=(0.1, 0.3))
    )
    assert all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))


READ_A_CRITERION = {
    "step_response": lambda source, rel: somatic.step_response(
        Two(), 100.0, events=source, criterion=rel
    ),
    "step_fires": lambda source, rel: somatic.step_fires(
        Two(), 100.0, events=source, criterion=rel
    ),
    "spike_probability": lambda source, rel: coincidence.spike_probability(
        Two(), [0.0], 30.0, n_trials=1, events=source, criterion=rel, workers=1
    ),
}


@pytest.mark.parametrize("reader", READ_A_CRITERION)
@pytest.mark.parametrize("value", VALUES)
def test_a_criterion_that_a_source_changes_is_read_where_it_is_used(
    reader, value, unused
):
    rel = coincidence.Relative(0.5)

    def source(delay, amp):
        object.__setattr__(rel, "fraction", VALUES[value]())
        return (Event(5.0, 1, amp), Event(5.0 + delay, 1, amp))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(TypeError, match=r"criterion\.fraction must be"):
            READ_A_CRITERION[reader](source, rel)


@pytest.mark.parametrize("value", VALUES)
def test_a_search_uses_the_fraction_that_it_read_before_its_source_ran(
    value, unused
):
    # the search reads the fraction once, before it calls the source: what
    # the source does to the Relative afterwards changes nothing
    def search(change):
        rel = coincidence.Relative(0.5)

        def source(delay, amp):
            if change:
                object.__setattr__(rel, "fraction", VALUES[value]())
            return (Event(5.0, 1, amp), Event(5.0 + delay, 1, amp))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return coincidence.coincident_threshold(
                Two(), events=source, criterion=rel
            )

    assert search(change=True) == search(change=False)


def test_a_fraction_out_of_range_set_by_a_source_is_refused():
    rel = coincidence.Relative(0.5)

    def source(delay, amp):
        object.__setattr__(rel, "fraction", 1.5)
        return (Event(5.0, 1, amp),)

    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        somatic.step_fires(Two(), 100.0, events=source, criterion=rel)


@pytest.mark.parametrize(
    "compartment",
    [fractions.Fraction(3), "3", True, 3.5 + 0j, Recorder],
    ids=["Fraction", "text", "bool", "complex", "object"],
)
def test_the_compartment_of_a_spike_is_checked_where_it_is_counted(
    compartment, unused
):
    if compartment is Recorder:
        compartment = Recorder()
    spike = initiation.Spike(compartment, 1.0, np.zeros(45))
    with pytest.raises(TypeError, match=r"^spikes\[0\]\.compartment must be"):
        initiation.site_fractions([spike])


def test_a_plain_compartment_of_any_kind_is_counted_as_before():
    spikes = [
        initiation.Spike(kind(3), 1.0, np.zeros(45))
        for kind in (int, np.int64, np.int32, float, np.float64)
    ]
    want = initiation.site_fractions([spikes[0]] * 5)
    assert initiation.site_fractions(spikes) == want


def test_one_number_of_an_input_object_is_not_told_to_pass_a_list():
    event = Event(5.0, 1, 30.0)
    fixed = Fixed([event])
    object.__setattr__(event, "g", range(1, 2))
    source = PairSource()
    object.__setattr__(source, "start", range(1, 2))
    for call in (lambda: fixed(0.0, 1.0), lambda: source(0.0, 1.0)):
        with pytest.raises(_checks.NotPlainError) as e:
            call()
        assert "Pass " not in str(e.value)
    object.__setattr__(event, "node", "2")
    object.__setattr__(event, "g", 30.0)
    with pytest.raises(_checks.NotPlainError, match=r"Pass int\(\.\.\.\)"):
        fixed(0.0, 1.0)


@pytest.mark.parametrize(
    "text",
    ["\u0661e-999", "\uff11e-999", "1e-999", "\u0661e500", "1_0e-999"],
    ids=ascii,
)
def test_no_float_is_advised_for_text_in_any_digits_that_it_would_lose(text):
    assert float(text) in (0.0, float("inf"))
    for call in (
        lambda: Two(v0=text),
        lambda: initiation.initiation_fractions(Multi(), lead=text),
    ):
        with pytest.raises(_checks.NotPlainError) as e:
            call()
        assert "Pass " not in str(e.value)


@pytest.mark.parametrize(
    "text", ["\u0660", "\u0660e5", "0.0e-999", "\u0665", "-inf", "Infinity"]
)
def test_float_is_advised_for_text_in_any_digits_that_it_keeps(text):
    with pytest.raises(_checks.NotPlainError, match=r"Pass float\(\.\.\.\)"):
        Two(v0=text)


# --- the seventh review: advice that would change the number -----------------


def test_no_float_is_advised_for_a_long_decimal_that_underflows():
    tiny = "0." + "0" * 323 + "1"
    assert float(tiny) == 0.0
    with pytest.raises(_checks.NotPlainError) as e:
        Two(v0=tiny)
    assert "Pass " not in str(e.value)
    with pytest.raises(_checks.NotPlainError, match=r"Pass float\(\.\.\.\)"):
        Two(v0="0." + "0" * 323)  # a zero is a zero


@pytest.mark.parametrize(
    ("node", "advice"), [("2.5", None), (2.5 + 0j, None), ("2", "int")]
)
def test_a_compartment_of_an_event_is_never_told_float(node, advice):
    like = types.SimpleNamespace(
        t=5.0, node=node, g=1.0, tau=(0.1, 0.18), e_rev=0.0
    )
    with pytest.raises(_checks.NotPlainError) as e:
        synaptic.event_arrays([like])
    assert "float(...)" not in str(e.value)
    if advice:
        assert f"Pass {advice}(...)" in str(e.value)
        like.node = int(node)
        assert synaptic.event_arrays([like])["k"].tolist() == [1]


def test_a_compartment_that_is_not_whole_counts_as_before():
    # as on main: 3.5 is no compartment of a group, so it is "other"
    spike = initiation.Spike(3.5, 1.0, np.zeros(45))
    assert initiation.site_fractions([spike]).other == 1.0
