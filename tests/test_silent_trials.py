"""An event of zero conductance changes no trial's result (#649).

The trials watched for a spike from the first event listed. After an event
of zero conductance, the drift of a cell that does not start at rest then
counted as a spike. A trial is now the run of its events with a
conductance. A list in which no event has one is run as given.
"""

import numpy as np
import pytest

from msoaxon import Multi, Two, _dispatch, coincidence, models, synaptic

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

E = synaptic.Event
PAIR = (E(5.0, g=1.0), E(5.0, g=1.0))  # far too weak to fire a cell
FIRES = (E(5.0, g=60.0), E(5.0, g=60.0))
AT_0 = E(0.0, g=0.0)
AT_04 = E(0.4, g=0.0)
LATE = E(7.0, g=0.0, tau=(0.5, 9.0))  # after the input, and slow to end

# the issue's table: with node 9 or 20 the pair alone "spiked" after a
# silent event at 0 ms, and from -62 mV after one at 0.4 ms too; with the
# default node 3 it never did
TABLE = [
    (v0, node) for v0 in (-62.0, -60.0, -58.0, -55.0) for node in (9, 20, 3)
]
# a Two starts at its rest unless its axon is made to fire from there
TWO_OFF_REST = Two(v0=-56.0, params={"gNa2": 1000.0})


def lists_of(pair):
    return [
        pair,
        (AT_0, *pair),
        (AT_04, *pair),
        (*pair, AT_0),  # the order of a list does not count
        (AT_0, AT_04, *pair, LATE),
    ]


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(("v0", "node"), TABLE)
def test_a_silent_event_fires_no_cell_of_the_issue(v0, node, workers):
    cell = Multi(v0=v0, node=node)
    hits = coincidence.spiking_trials(cell, lists_of(PAIR), workers=workers)
    assert hits.tolist() == [False] * 5


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "cell", [Multi(v0=-60.0, node=9), Multi(), Two(), TWO_OFF_REST], ids=repr
)
def test_a_silent_event_hides_no_spike(cell, workers):
    lists = lists_of(FIRES)
    hits = coincidence.spiking_trials(cell, lists, workers=workers)
    assert hits.tolist() == [bool(hits[0])] * 5
    if cell is not TWO_OFF_REST:  # that one fires with no input too
        assert hits[0]


def trials(cell, lists):
    """Each list's (spiked, t_last), from the one Rust call."""
    cell = models._enter(cell, fn="spiking_trials", run={"max_step": None})
    factor = coincidence._resolve_criterion(coincidence.FACTOR, cell)
    t_end = coincidence.T_END
    run = _dispatch.event_trials(cell, lists[0], t_end, factor=factor)
    return run(lists)


@pytest.mark.parametrize(
    "cell",
    [Multi(v0=-60.0, node=9), Multi(), Two(), Two(v0=-66.0), TWO_OFF_REST],
    ids=repr,
)
@pytest.mark.parametrize("pair", [PAIR, FIRES], ids=["weak", "strong"])
def test_a_trial_is_the_run_of_its_events_with_a_conductance(cell, pair):
    # to the bit, and to the time the run stopped: not one more cut
    got = trials(cell, lists_of(pair))
    assert got == [got[0]] * 5


def test_a_trial_run_from_python_drops_them_too(monkeypatch):
    # under a stand-in for _dispatch._run each trial is a run of its own
    cell = Multi(v0=-60.0, node=9)
    monkeypatch.setattr(_dispatch, "event_trials", lambda *a, **k: None)
    hits = coincidence.spiking_trials(cell, lists_of(PAIR), workers=1)
    assert hits.tolist() == [False] * 5


def test_spike_probability_counts_no_drift_after_an_amplitude_of_zero():
    # a pair with one amplitude of zero: the event at 0 ms has no conductance
    cell = Multi(v0=-60.0, node=9)
    source = synaptic.Fixed((E(0.0, g=0.0), E(5.0, g=1.0)))
    kw = {"n_trials": 3, "amp_cv": 0.0, "jitter": 0.0, "workers": 1}
    alone = synaptic.Fixed((E(5.0, g=1.0),))
    for events in (alone, source):
        hits = coincidence.spike_probability(
            cell, [0.0], 1.0, events=events, **kw
        )
        assert hits.tolist() == [0.0]


@pytest.mark.parametrize("workers", [1, 2])
def test_a_list_with_no_conductance_at_all_is_run_as_given(workers):
    # docs/literature.md: it is watched from the first event listed, so the
    # drift of this cell counts from 0 ms on and not from 5 ms on
    cell = Multi(v0=-60.0, node=9)
    lists = [(AT_0,), (E(5.0, g=0.0),), (AT_0, AT_04), (AT_04, E(5.0, g=0.0))]
    hits = coincidence.spiking_trials(cell, lists, workers=workers)
    assert hits.tolist() == [True, False, True, False]


def test_a_silent_event_is_still_checked():
    cell = Multi(v0=-60.0, node=9)
    for bad in (E(-1.0, g=0.0), E(1.0, node=99, g=0.0)):
        with pytest.raises(ValueError, match=r"events\[0\]"):
            coincidence.spiking_trials(cell, [(bad, *PAIR)], workers=1)


def test_a_list_without_a_silent_event_goes_to_rust_as_it_was():
    ev = synaptic.event_arrays(PAIR)
    assert synaptic._input_alone(ev) is ev
    none = synaptic.event_arrays((AT_0, AT_04))
    assert synaptic._input_alone(none) is none
    some = synaptic._input_alone(synaptic.event_arrays((AT_0, *PAIR, LATE)))
    assert {k: v.tolist() for k, v in some.items()} == {
        k: v.tolist() for k, v in ev.items()
    }
    assert not any(a.flags.writeable for a in some.values())
    assert np.all(some["g"] != 0)
