"""An event of 0 nS uses no random draw in spike_probability (#477).

So the draws of the events after it, and of the trials after its trial, are
the same with and without it. It keeps its own onset: neither `jitter` nor
`inh_jitter` moves it. Seeded results without such an event are pinned
elsewhere (test_driver.py, test_pair_delay_in_run.py, published_counts.json).
"""

import dataclasses

import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _dispatch, coincidence, synaptic

AXON = synaptic.PairSource(node=2)
NOISE = {"amp_cv": 0.1, "jitter": 0.05, "inh_jitter": 0.2}
DELAYS = [0.0, 0.1]
SILENT = [0.0, -0.0]


@dataclasses.dataclass(frozen=True)
class Theirs(Event):
    """An event of a class of the caller's."""


def drawn(monkeypatch, events, amp=6.3, **kw):
    """The event lists that a call hands to its runs, and its generator."""
    seen = []

    def keep(cell, trials, *args, **kwargs):
        seen.extend(trials)
        return np.zeros(len(trials), bool)

    rng = np.random.default_rng(1)
    with monkeypatch.context() as m:
        m.setattr(coincidence, "_trial_spikes", keep)
        coincidence.spike_probability(
            Two(),
            DELAYS,
            amp,
            events=events,
            n_trials=5,
            seed=rng,
            **{**NOISE, **kw},
        )
    return seen, rng.bit_generator.state


def loud(trials):
    return [tuple(e for e in trial if e.g != 0) for trial in trials]


def silent(trials):
    return [e for trial in trials for e in trial if e.g == 0]


def with_event(make, place):
    """AXON's pair with one more event at `place` in the list."""

    def source(delay, amp):
        events = list(AXON(delay, amp))
        events.insert(place, make(delay))
        return tuple(events)

    return source


@pytest.mark.parametrize("g", SILENT)
@pytest.mark.parametrize("cls", [Event, Theirs])
@pytest.mark.parametrize("e_rev", [0.0, -80.0], ids=["epsg", "ipsg"])
@pytest.mark.parametrize("place", [0, 1, 2])
def test_a_silent_event_uses_no_draw(monkeypatch, g, cls, e_rev, place):
    more = with_event(lambda d: cls(4.9 + d, 1, g, e_rev=e_rev), place)
    plain, state = drawn(monkeypatch, AXON)
    trials, state_with = drawn(monkeypatch, more)
    assert state_with == state
    assert loud(trials) == plain
    # at its own onset, whatever jitter was asked for
    assert [e.t for e in silent(trials)] == [4.9] * 5 + [5.0] * 5


@pytest.mark.parametrize("g", SILENT)
@pytest.mark.parametrize("inh_jitter", [None, 0.0, 0.2])
def test_a_pair_source_with_silent_inhibition_and_pre_pulse(
    monkeypatch, g, inh_jitter
):
    kw = {"inh_jitter": inh_jitter}
    more = dataclasses.replace(
        AXON, pre=((-0.5, g),), inh=synaptic.Inhibition(-0.2, g)
    )
    plain, state = drawn(monkeypatch, AXON, **kw)
    trials, state_with = drawn(monkeypatch, more, **kw)
    assert (loud(trials), state_with) == (plain, state)


def test_an_event_with_a_conductance_still_draws(monkeypatch):
    more = with_event(lambda d: Event(4.9, 1, 5e-324), 0)
    _, state = drawn(monkeypatch, AXON)
    trials, state_with = drawn(monkeypatch, more)
    assert state_with != state
    assert len({trial[0].t for trial in trials}) == len(trials)


def test_an_onset_before_the_run_is_still_moved_to_zero(monkeypatch):
    trials, _ = drawn(monkeypatch, with_event(lambda d: Event(-1, 1, 0.0), 0))
    assert {e.t for e in silent(trials)} == {0.0}


@pytest.mark.parametrize("events", [None, synaptic.PairSource()])
def test_a_pair_of_no_amplitude_uses_the_draws_of_its_amplitudes(events):
    rng, same = np.random.default_rng(1), np.random.default_rng(1)
    got = coincidence.spike_probability(
        Two(), DELAYS, 0.0, events=events, n_trials=3, seed=rng, workers=1
    )
    same.normal(1, 0.03, 6)
    assert got.tolist() == [0.0, 0.0]
    assert rng.bit_generator.state == same.bit_generator.state


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("native", [True, False], ids=["rust", "python"])
@pytest.mark.parametrize(
    ("cell", "events", "amp", "criterion"),
    [  # the first is the issue's case: 0.45 without the IPSG, 0.50 with it
        (Two(), AXON, 6.3, coincidence.Relative(0.5)),
        (Multi(), synaptic.PairSource(), 47.6, 10.0),
    ],
    ids=["two", "multi"],
)
def test_the_probability_is_the_same(
    monkeypatch, cell, events, amp, criterion, native, workers
):
    if not native:
        if workers == 2:
            pytest.skip("a stand-in does not reach the workers")
        # one run a trial, decided in Python, not a chunk in Rust
        monkeypatch.setattr(_dispatch, "event_trials", lambda *a, **k: None)
    kw = {
        "n_trials": 20,
        "seed": 1,
        "workers": workers,
        "criterion": criterion,
    }
    more = dataclasses.replace(events, inh=synaptic.Inhibition(0.0, 0.0))
    plain, got = (
        coincidence.spike_probability(cell, [0.0], amp, events=e, **kw)
        for e in (events, more)
    )
    assert 0 < plain[0] < 1
    assert got.tolist() == plain.tolist()


def test_inhibition_of_no_conductance_by_its_own_arguments():
    kw = {"n_trials": 20, "seed": 1, "workers": 1}
    plain = coincidence.spike_probability(Two(), DELAYS, 48.0, **kw)
    got = coincidence.spike_probability(
        Two(), DELAYS, 48.0, dt_inh=-0.2, inh=synaptic.Inhibition(g=0.0), **kw
    )
    assert 0 < plain[0] < 1
    assert got.tolist() == plain.tolist()


@pytest.mark.parametrize(
    ("bad", "says"),
    [
        (Event(5.0, 99, 0.0), r"events\[1\]\.node must be 1\.\."),
        (Event(-np.inf, 1, 0.0), "event onsets"),
        (Event(np.nan, 1, 0.0), "event onsets"),
        (Event(99.0, 1, 0.0), r"events\[1\]\.t must be in"),
        (Event(5.0, 1, 0.0, (0.5, 0.2)), r"events\[1\]\.tau needs"),
        (Event(5.0, 1, 0.0, e_rev=np.inf), r"events\[1\] needs finite"),
        (Event(5.0, 1, np.nan), r"events\[1\] needs finite"),
    ],
)
def test_a_bad_silent_event_is_still_refused(bad, says):
    with pytest.raises(ValueError, match=says):
        coincidence.spike_probability(
            msoaxon.Two(),
            [0.0],
            6.3,
            n_trials=2,
            workers=1,
            events=with_event(lambda d: bad, 1),
        )


def read_log(e, monkeypatch, g_of=None):
    """Makes the caller's own `e` log its reads; `g_of(n)` is its nth g.

    Only of this one object: the events that msoaxon makes of it are read
    further on, as often as before.
    """
    reads = []

    def read(self, name):
        if self is e and name in ("t", "node", "g", "tau", "e_rev"):
            reads.append(name)
            if name == "g" and g_of is not None:
                return g_of(reads.count("g"))
        return object.__getattribute__(self, name)

    monkeypatch.setattr(Theirs, "__getattribute__", read, raising=False)
    return reads


@pytest.mark.parametrize("g", [0.0, 3.0])
def test_each_field_is_read_as_often_as_before(monkeypatch, g):
    e = Theirs(5.0, 1, g)
    reads = read_log(e, monkeypatch)
    trials, _ = drawn(monkeypatch, lambda delay, amp: (e,))
    # one t for the onsets' check, then _jittered. msoaxon 1.x read g after
    # node; it is read before the draw now, since it decides on the draw
    once = ["t", "t", "e_rev", "g", "node", "tau", "e_rev"]
    assert reads == once * len(trials)


@pytest.mark.parametrize("g", [0.0, 3.0])
def test_a_conductance_that_can_be_read_once_is_enough(monkeypatch, g):
    def g_of(n):
        if n > 1:
            raise RuntimeError("a second reading of g")
        return g

    e = Theirs(5.0, 1, g)
    reads = read_log(e, monkeypatch, g_of)
    got = coincidence.spike_probability(
        Two(), [0.0], 6.3, events=lambda d, a: (e,), n_trials=1, workers=1
    )
    assert got.tolist() == [0.0]
    assert reads.count("g") == 1


@pytest.mark.parametrize(("first", "then"), [(0.0, 42.0), (42.0, 0.0)])
def test_the_conductance_that_decides_is_the_one_of_the_event(
    monkeypatch, first, then
):
    e = Theirs(5.0, 1, first)
    read_log(e, monkeypatch, lambda n: first if n == 1 else then)
    rng = np.random.default_rng(1)
    made = coincidence._jittered(e, 0, rng, 0.05, None)
    assert made.g == first
    assert (made.t == 5.0) == (first == 0)


def test_a_conductance_that_is_no_argument_of_the_class(monkeypatch):
    # dataclasses.replace refuses such a field by name: the class sets it
    @dataclasses.dataclass(frozen=True)
    class Fixed0(Event):
        g: float = dataclasses.field(init=False, default=0.0)

    trials, _ = drawn(monkeypatch, lambda delay, amp: (Fixed0(5.0, 1),))
    assert {(type(e), e.t, e.g) for t in trials for e in t} == {
        (Fixed0, 5.0, 0.0)
    }
