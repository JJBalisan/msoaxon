"""What a spike before the input is, and what is searched all the same (#476).

A search refuses a cell if, before its input, one compartment both rises by
30 mV above its own start and has an upstroke of 100 mV/ms
(_solve.start_up_spike). The search's criterion does not count. A start that
only drifts, or a node that rests above the soma, is searched. The rule before
(#430) was a voltage criterion: it refused such cells, and missed a spike with
which the soma rises.

A default cell's start fires from a v0 of -62.63499 mV up. The cells here stay
0.005 mV away from that on either side: solver tolerances from 1e-6 to 1e-10
agree there.
"""

import collections

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    _dispatch,
    _solve,
    coincidence,
    multi,
    resonance,
    somatic,
    synaptic,
    two,
)

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

DRIFTS = Multi(v0=-62.64)  # the far axon rises 7.05 mV, with no spike
FIRES = Multi(v0=-62.63)
STIFF = Multi(  # a dendrite drifts up by 11 mV until the input starts
    morph=multi.with_dendrites(dendrite_ra=1000.0),
    membrane={
        "soma_klt_scale": 5,
        "dendrite_klt_scale": 0,
        "ih_density_scale": 2,
    },
)
# the axon spikes and the soma rises with it
SHORT = Multi(
    morph=multi.with_axon(
        internode_length=5.0, diameter=2.0, ais_length=2.0, node_length=0.1
    ),
    membrane={"soma_klt_scale": 0},
)
# its node rests 11.82 mV above its soma
RESTS_HIGH = Multi(v0=-80.0, node=45, membrane={"rebalance_rest": True})
# its rest is not stable: with `kicked` its axon spikes at 2.49 ms, by 99 mV
# and up to 97 mV above the soma
TWO_FIRES = Two(v0=-56.0, params={"gNa2": 1000.0})
PAIR = synaptic.PairSource()


def as_callable(delay, g):
    """PAIR's events from a source that is searched in Python."""
    return PAIR(delay, g)


SEARCHES = {
    "threshold": lambda c: coincidence.coincident_threshold(c, 0.0),
    "threshold, PairSource": lambda c: coincidence.coincident_threshold(
        c, 0.0, events=PAIR
    ),
    "threshold, callable": lambda c: coincidence.coincident_threshold(
        c, 0.0, events=as_callable
    ),
    "threshold, Relative": lambda c: coincidence.coincident_threshold(
        c, 0.0, criterion=coincidence.Relative(0.5)
    ),
    "curve": lambda c: coincidence.coincident_threshold_curve(
        c, [0.0, 0.1], workers=1
    )[0],
    "lowest": lambda c: coincidence.lowest_threshold(c).threshold,
    "window": lambda c: coincidence.coincidence_window(c, 0.03).width,
    "edges": lambda c: (
        coincidence.coincidence_window_edges(c, 0.03, events=PAIR).hi
    ),
    "edges, callable": lambda c: (
        coincidence.coincidence_window_edges(c, 0.03, events=as_callable).hi
    ),
    "spike height": coincidence.axon_spike_height,
    "rheobase": somatic.rheobase_current,
    "rheobase, callable": lambda c: somatic.rheobase_current(
        c, events=as_callable
    ),
    "sine": lambda c: resonance.sine_threshold_current(c, 300.0),
    "train": lambda c: resonance.epsg_train_threshold_conductance(c, 300.0),
}


# --- the cells of the issue ---------------------------------------------------


@pytest.mark.parametrize(
    ("cell", "threshold", "rheobase"),
    [
        (STIFF, 60.110923, 5891.749776),
        (RESTS_HIGH, 3.618469, 199.645996),
        (Multi(), 48.007840, 3784.100575),
    ],
    ids=["stiff dendrites", "node rests high", "default"],
)
def test_a_cell_that_does_not_spike_before_its_input_is_searched(
    cell, threshold, rheobase
):
    assert coincidence.coincident_threshold(cell, 0.0) == pytest.approx(
        threshold, rel=1e-6
    )
    assert somatic.rheobase_current(cell) == pytest.approx(rheobase, rel=1e-6)


def test_a_drift_past_the_criterion_is_searched_and_warned_of():
    # above 6 mV by either part of the rule of #430
    with pytest.warns(msoaxon.NotAtRestWarning):
        found = coincidence.coincident_threshold(DRIFTS, 0.0, criterion=6.0)
    assert found == pytest.approx(45.616148, abs=1e-3)
    assert somatic.rheobase_current(DRIFTS, criterion=6.0) == pytest.approx(
        3552.8011, abs=0.1
    )


@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_takes_a_node_that_rests_above_the_criterion(name):
    assert 0 < SEARCHES[name](RESTS_HIGH) < np.inf


@pytest.mark.parametrize(
    ("cell", "criterion", "value"),
    [
        (RESTS_HIGH, 10.0, 3.618469),
        # the node drifts to 6.93 mV above the soma, and is at 2.61 mV when
        # the input starts: past one criterion there, and back below the other
        (Multi(v0=-63.0, node=45), 2.0, 1.5621),
        (Multi(v0=-63.0, node=45), 5.0, 18.6501),
    ],
    ids=["rests above", "still above", "back below"],
)
def test_rust_and_python_agree_where_the_node_passed_the_criterion(
    cell, criterion, value
):
    found = [
        coincidence.coincident_threshold(
            cell, 0.0, events=source, criterion=criterion
        )
        for source in (PAIR, as_callable)
    ]
    assert found == pytest.approx([value, value], rel=5e-4)
    edges = [
        coincidence.coincidence_window_edges(
            cell, 0.03, events=source, criterion=criterion
        ).hi
        for source in (PAIR, as_callable)
    ]
    # two searches to 1e-4 each; cells at rest differ by up to 5e-4 ms too
    assert edges[0] == pytest.approx(edges[1], abs=2e-3)


@pytest.mark.parametrize("name", SEARCHES)
@pytest.mark.parametrize("cell", [FIRES, SHORT], ids=["fires", "short axon"])
def test_every_search_refuses_a_cell_that_spikes_before_its_input(name, cell):
    with pytest.raises(
        msoaxon.FiresWithoutInputError,
        match=r"before the input starts, at t = 5 ms, compartment \d+ has "
        r"already spiked",
    ):
        SEARCHES[name](cell)


@pytest.mark.parametrize("node", [3, 9])
def test_the_error_names_the_compartment_wherever_the_node_is(node):
    with pytest.raises(msoaxon.FiresWithoutInputError) as e:
        coincidence.coincident_threshold(Multi(v0=-60.0, node=node), 0.0)
    assert (
        "compartment 45 has already spiked. At t = 0.395 ms it stood 111.4 mV "
        "above its own starting voltage, and it rose by up to 1907 mV/ms"
    ) in str(e.value)


@pytest.mark.parametrize("criterion", [0.5, 6.0, 10.0, 130.0])
def test_the_criterion_does_not_decide_what_a_start_up_spike_is(criterion):
    # 130 mV, above the spike's 111 mV, gave inf
    with pytest.raises(msoaxon.FiresWithoutInputError, match="already spiked"):
        coincidence.coincident_threshold(
            Multi(v0=-60.0), 0.0, criterion=criterion
        )
    found = coincidence.coincident_threshold(
        Multi(v0=-63.0), 0.0, criterion=min(criterion, 10.0)
    )
    assert 0 < found < np.inf  # its axon drifts by 2 mV


# --- what else goes by the rule -----------------------------------------------


@pytest.mark.parametrize("workers", [1, 2])
def test_a_batch_and_a_scan_go_by_the_rule(workers):
    rows = msoaxon.batch(
        coincidence.coincident_threshold,
        [Multi(), RESTS_HIGH, SHORT],
        workers=workers,
    )
    assert [r["error"] for r in rows[:2]] == [None, None]
    assert [r["value"] for r in rows[:2]] == pytest.approx(
        [48.007840, 3.618469], rel=1e-6
    )
    assert rows[2]["error"].startswith("FiresWithoutInputError: ")
    assert "already spiked" in rows[2]["error"]
    curve = coincidence.coincident_threshold_curve(
        RESTS_HIGH, [0.0, 0.1], workers=workers
    )
    assert curve == pytest.approx([3.618469, 3.650818], rel=1e-6)


def test_a_probability_with_a_relative_criterion_goes_by_the_rule():
    # it searches for the spike height first
    kw = {
        "n_trials": 4,
        "workers": 1,
        "criterion": coincidence.Relative(0.5),
    }
    hits = coincidence.spike_probability(RESTS_HIGH, [0.0], 30.0, **kw)
    assert hits.tolist() == [1.0]
    with pytest.raises(msoaxon.FiresWithoutInputError, match="already spiked"):
        coincidence.spike_probability(SHORT, [0.0], 30.0, **kw)


def test_a_drift_before_the_input_is_no_spike_elsewhere_in_the_axon():
    # nothing fires up to 1 nS, and the far axon has drifted past 6 mV long
    # before the input: that is no axon that the input fired (#506)
    for events in (None, PAIR, as_callable):
        assert (
            coincidence.coincident_threshold(
                DRIFTS, 0.0, guess=0.5, ceiling=1.0, criterion=6.0,
                events=events,
            )
            == np.inf
        )  # fmt: skip


def test_a_two_goes_by_the_rule_in_both_compartments(monkeypatch):
    # a Two starts at its rest: here its soma is moved, and its axon spikes
    real = two.initial_state

    def moved(params):
        x0 = np.array(real(params), dtype=float)
        x0[0] = 0.0
        return x0

    seen = []
    rule = _solve.start_up_spike

    def spy(prefix, n_volt):
        seen.append(n_volt)
        return rule(prefix, n_volt)

    monkeypatch.setattr(_solve, "start_up_spike", spy)
    assert coincidence.coincident_threshold(Two(), 0.0) < np.inf
    monkeypatch.setattr(two, "initial_state", moved)
    with pytest.raises(
        msoaxon.FiresWithoutInputError, match="compartment 2 has already spiked"
    ):
        coincidence.coincident_threshold(Two(v0=-67.5), 0.0)
    assert seen == [2, 2]


# a long last internode: at 0.5 ms the far axon has drifted up by 2.98 mV, it
# rises by 0.39 mV more with no input, and with 1 nS there it spikes
LONG_END = Multi(
    v0=-63.0,
    morph=multi.with_axon(internode_scale=np.r_[np.ones(20), 80.0]),
)


@pytest.mark.parametrize("criterion", [1.0, 2.0, 5.0, 10.0])
def test_a_spike_elsewhere_that_starts_above_the_criterion_is_seen(criterion):
    # at 1 and 2 mV compartment 45 is past the criterion when the input
    # starts, and does not come below it before it spikes: inf was returned
    for node, spikes in ((1, False), (45, True)):
        events = synaptic.PairSource(start=0.5, node=node)(0.0, 1.0)
        t, y = msoaxon.run(
            LONG_END, "Events", 0.0, 0.0, 1.0, 20.0,
            syn=synaptic.SynParams(t_end=20.0, events=events),
        )  # fmt: skip
        far = y[:, 44] - y[0, 44]
        assert far[t <= 0.5][-1] == pytest.approx(2.98, abs=0.02)
        assert (far[t >= 0.5].max() > 80) == spikes
    with pytest.raises(ValueError, match="no spike at the cell's node") as e:
        coincidence.coincident_threshold(
            LONG_END, events=synaptic.PairSource(start=0.5, node=45),
            criterion=criterion, guess=1.0, ceiling=1.0,
        )  # fmt: skip
    assert not isinstance(e.value, msoaxon.FiresWithoutInputError)
    assert "45 rose" in str(e.value)


@pytest.mark.parametrize("criterion", [1.0, 2.0])
def test_a_drift_past_the_criterion_with_no_spike_after_it_is_silence(
    criterion,
):
    # the same drift, and an input that only the soma gets
    found = coincidence.coincident_threshold(
        LONG_END, events=synaptic.PairSource(start=0.5),
        criterion=criterion, guess=1.0, ceiling=1.0,
    )  # fmt: skip
    assert found == np.inf


def test_which_compartments_the_other_run_is_made_for():
    stands = coincidence._stands
    soma = np.array([0.0, 0.0, 20.0, 0.0])
    during = np.array([False, True, True, True])
    v = np.column_stack(
        [
            soma,
            [0.0, 12.0, 32.0, 12.0],  # it stands high all along: compared
            [0.0, 0.0, 29.0, 9.0],  # never by 10 mV on both
            [0.0, 9.0, 31.0, 9.0],
            [12.0, 12.0, 32.0, 12.0],
            [0.0, -12.0, 1.0, 1.0],  # only to its own start
        ]
    )
    want = [False, True, False, True, True, False]
    assert stands(v, during, 10.0).tolist() == want
    before = np.column_stack([soma * 0, [0.0, 12.0, 9.0, 9.0]])
    late = np.array([False, False, True, True])
    assert stands(before, late, 10.0).tolist() == [False, False]


def test_an_axon_that_rises_with_its_soma_is_no_spike_elsewhere():
    t = np.linspace(0.0, 20.0, 2001)
    drift, epsp = hump(t, 6.0, 25.0, 4.0), hump(t, 8.0, 20.0)
    alone = np.column_stack([0 * t, drift, drift, drift])
    v = np.column_stack([epsp, drift + epsp, drift, drift + hump(t, 8.0, 90.0)])
    found = coincidence._by_input(t, v, t, alone, 5.0, 10.0)
    assert found.tolist() == [False, False, False, True]
    # a soma that falls under an axon that stays is none
    falls = np.column_stack([-epsp, 0 * t])
    assert not coincidence._by_input(t, falls, t, 0 * falls, 5.0, 10.0).any()


# --- the run without the input that a spike elsewhere is compared with --------

BY_ITSELF = Multi(v0=-60.0)  # its far axon spikes at 0.4 ms, and once


def elsewhere(cell, events, criterion=10.0, ceiling=1.0):
    return coincidence.coincident_threshold(
        cell, events=events, criterion=criterion, guess=ceiling, ceiling=ceiling
    )


@pytest.mark.parametrize(
    ("cell", "criterion"),
    [
        (LONG_END, 0.3), (LONG_END, 1.0), (LONG_END, 3.0),
        (DRIFTS, 0.3), (DRIFTS, 1.0), (DRIFTS, 3.0), (DRIFTS, 6.0),
    ],
)  # fmt: skip
@pytest.mark.parametrize("g", [1e-12, 1.0])
def test_a_drift_still_under_way_at_the_onset_is_silence(cell, criterion, g):
    events = synaptic.PairSource(start=0.5)
    assert elsewhere(cell, events, criterion, g) == np.inf


@pytest.mark.parametrize("start", [0.1, 0.3])
@pytest.mark.parametrize("criterion", [6.0, 10.0])
def test_a_spike_that_the_input_only_moves_is_not_its_own(start, criterion):
    # the axon spikes by itself after the onset, whatever the input is
    for g in (1e-12, 0.3):
        events = synaptic.PairSource(start=start)
        assert elsewhere(BY_ITSELF, events, criterion, g) == np.inf


def test_a_moved_spike_is_silence_also_where_it_just_meets_the_criterion():
    # compartments near the node reach 6 mV in only one of the two runs
    events = synaptic.PairSource(start=0.1, node=45)
    assert elsewhere(Multi(v0=-62.0), events, 6.0, 0.1) == np.inf
    assert elsewhere(Multi(v0=-62.0), events, 10.0, 0.1) == np.inf


@pytest.mark.parametrize("criterion", [6.0, 10.0])
def test_a_further_spike_that_the_input_adds_is_seen(criterion):
    # one by itself, and one that the events at 10 ms fire
    events = (synaptic.Event(0.1, 1, 1e-9), synaptic.Event(10.0, 45, 1.0))
    with pytest.raises(ValueError, match="no spike at the cell's node"):
        elsewhere(BY_ITSELF, events, criterion, 5.0)


def test_the_run_without_input_is_made_once_and_only_before_the_error(
    monkeypatch,
):
    made, real = [], _dispatch._run

    def run(*args, **kw):
        if "_decide" not in kw:
            made.append((args, kw))
        return real(*args, **kw)

    monkeypatch.setattr(_dispatch, "_run", run)
    assert coincidence.coincident_threshold(Multi()) < np.inf
    assert made == []  # a threshold is found
    assert coincidence.coincident_threshold(Multi(), ceiling=1.0) == np.inf
    assert len(made) == 1  # nothing rose
    made.clear()
    with pytest.raises(ValueError, match="no spike at the cell's node"):
        coincidence.coincident_threshold(Multi(), input_node=4)
    assert [args[4] for args, _ in made] == [2000.0, 0.0]
    made.clear()
    # events of a fixed size are input too
    source = synaptic.PairSource(node=45, pre=((-1.0, 50.0),))
    with pytest.raises(ValueError, match="no spike at the cell's node"):
        coincidence.coincident_threshold(Multi(), events=source, ceiling=5.0)
    (_, driven), (_, quiet) = made
    assert [e.g for e in driven["syn"].events] == [50.0, 5.0, 5.0]
    assert [e.g for e in quiet["syn"].events] == [0.0] * 3
    onsets = [[e.t for e in kw["syn"].events] for kw in (driven, quiet)]
    assert onsets[0] == onsets[1]


def test_the_error_stays_where_the_run_without_input_fails(monkeypatch):
    failed, real = [], _dispatch._run

    def run(*args, **kw):
        if "_decide" in kw or args[4]:
            return real(*args, **kw)
        failed.append(args)
        error = RuntimeError("integration failed on [5.0, 20.0]: diffsol: no")
        error.from_solver = True  # as the solver's is, claimed for its run
        if kw.get("_own") is not None:
            kw["_own"].claim(error)
        raise error

    monkeypatch.setattr(_dispatch, "_run", run)
    with pytest.raises(ValueError, match="no spike at the cell's node"):
        coincidence.coincident_threshold(Multi(), input_node=4)
    assert len(failed) == 1


@pytest.mark.parametrize(
    ("cell", "delay", "kw"),
    [
        # an IPSG of the source moves the axon between the first onset, where
        # a drift has it high, and the spike
        (
            Multi(v0=-62.64, node=2),
            0.0,
            {
                "events": (
                    synaptic.Event(1.0, 1, 0.001),
                    synaptic.Event(10.0, 1, 20000.0, (0.05, 3.0), 30.0),
                    synaptic.Event(10.0, 45, 0.3),
                ),
                "criterion": 30.0,
                "ceiling": 1.0,
            },
        ),
        (
            Multi(v0=-62.6351),
            9.2,
            {
                "events": synaptic.PairSource(start=0.8, node2=45),
                "guess": 0.12215,
                "ceiling": 0.12215,
            },
        ),
    ],
    ids=["fixed list", "PairSource"],
)
def test_a_rise_is_judged_by_the_other_run_and_not_from_the_onset(
    cell, delay, kw
):
    # at the first onset the axon stands high, by a drift that then ends
    with pytest.raises(ValueError, match="no spike at the cell's node"):
        coincidence.coincident_threshold(cell, delay, **kw)


class OwnInit(synaptic.Event):
    """An event whose constructor is not Event's."""

    def __init__(self, amp, t=5.0, node=4):
        super().__init__(t, node, amp)


Named = collections.namedtuple("Named", "t node g tau e_rev")


@pytest.mark.parametrize(
    "make",
    [OwnInit, lambda amp: Named(5.0, 4, amp, synaptic.EPSG_TAU, 0.0)],
    ids=["own __init__", "named tuple"],
)
def test_events_of_the_callers_own_class_are_compared_too(make):
    def source(delay, amp):  # noqa: ARG001
        return (make(amp), make(amp))

    with pytest.raises(ValueError, match="compartments 4 to 45 rose"):
        coincidence.coincident_threshold(Multi(), events=source)


def hump(t, at, height, width=0.5):
    return height * np.exp(-(((t - at) / width) ** 2))


def test_the_two_runs_are_compared_at_equal_times():
    fine, coarse = np.linspace(0, 20, 4001), np.linspace(0, 20, 1501)

    def judge(driven, quiet, factor=10.0):
        a, b = (
            np.column_stack([0 * t, f(t)])
            for f, t in ((driven, fine), (quiet, coarse))
        )
        return coincidence._by_input(fine, a, coarse, b, 2.0, factor).tolist()[
            1
        ]

    def drift(t):
        return hump(t, 4.0, 25.0, 2.0)

    assert not judge(drift, drift, 1.0)  # other steps, the same drift
    assert judge(lambda t: drift(t) + hump(t, 6.0, 80.0), drift)
    assert judge(lambda t: drift(t) + hump(t, 12.0, 15.0), drift)
    assert not judge(lambda t: drift(t) + hump(t, 12.0, 9.0), drift)
    # an input that pushes a drift down for a moment makes two peaks of it,
    # neither higher than the drift is at that time without the input
    long = [lambda t: hump(t, 10.0, 25.0, 4.0)]
    long.append(lambda t: long[0](t) - hump(t, 10.0, 20.0))
    assert not judge(long[1], long[0])
    # a hump and a spike that only come earlier
    assert not judge(lambda t: hump(t, 4.0, 25.0), lambda t: hump(t, 6.0, 25.0))
    assert not judge(
        lambda t: hump(t, 4.0, 111.0), lambda t: hump(t, 6.0, 109.0), 1.0
    )
    # two spikes for one, on a drift that never falls below the criterion
    assert judge(
        lambda t: 5 + hump(t, 4.0, 90.0) + hump(t, 12.0, 90.0) - 5 * (t == 0),
        lambda t: 5 + hump(t, 4.0, 90.0) - 5 * (t == 0),
        1.0,
    )


def test_the_peaks_of_a_height():
    def peaks(height, least):
        return coincidence._peaks(np.array(height, float), least).tolist()

    ripple = [0, 5, 4, 9, 8, 20, 19, 19.5, 3, 3, 12, 12, 2, 6]
    assert peaks(ripple, 0.0) == [20, 19.5, 12, 9, 6, 5]
    assert peaks(ripple, 5.0) == [20, 12]
    assert peaks(ripple, 4.0) == [20, 12, 6]
    assert peaks([7, 3, 1], 2.0) == [7]  # it starts in one
    assert peaks([-9, -3, -8], 5.0) == [-3]
    assert peaks([0, 0], 1.0) == [0]


def test_a_peak_is_the_inputs_own_if_it_beats_its_match():
    own = coincidence._new_peak
    one, two = np.array([0.0, 90, 0]), np.array([0.0, 90, 0, 80, 0])
    slow = np.array([0.0, 35, 0])
    assert own(two, one, True, 10.0)
    assert not own(one, np.array([0.0, 75, 0]), True, 10.0)  # both spikes
    assert own(one, slow, False, 10.0)  # a drift hides none
    # just under the criterion without the input, and just over it with it
    assert not own(
        np.array([0.0, 10.1, 0]), np.array([0.0, 9.9, 0]), True, 10.0
    )


# --- an event of no conductance before the input ------------------------------

HIGH_NODE = Multi(v0=-63.0, node=45)  # it drifts 6.9 mV above the soma


@pytest.mark.parametrize("before", [5.0, 4.6, 3.0], ids="{} ms before".format)
@pytest.mark.parametrize("in_python", [False, True], ids=["Rust", "Python"])
@pytest.mark.parametrize(
    "name", ["threshold", "rheobase", "lowest", "window", "edges"]
)
def test_a_silent_event_does_not_make_a_drift_a_spike(name, before, in_python):
    # the search's spike event watched from the silent event on
    silent = synaptic.PairSource(pre=((-before, 0.0),))

    def called(delay, g):
        return silent(delay, g)

    def search(events):
        kw = {"events": events, "criterion": 5.0}
        if name == "threshold":
            return coincidence.coincident_threshold(HIGH_NODE, **kw)
        if name == "rheobase":
            return somatic.rheobase_current(HIGH_NODE, **kw)
        if name == "lowest":
            return coincidence.lowest_threshold(HIGH_NODE, **kw).threshold
        if name == "window":
            return coincidence.coincidence_window(HIGH_NODE, 0.03, **kw).width
        found = coincidence.coincidence_window_edges(HIGH_NODE, 0.03, **kw)
        return found.hi - found.lo

    assert search(called if in_python else silent) == pytest.approx(
        search(PAIR), rel=2e-3
    )


@pytest.mark.parametrize("cell", [FIRES, SHORT], ids=["fires", "short axon"])
def test_a_spike_after_a_silent_event_is_still_refused(cell):
    for before in (5.0, 4.9):
        silent = synaptic.PairSource(pre=((-before, 0.0),))
        with pytest.raises(msoaxon.FiresWithoutInputError, match="at t = 5 ms"):
            coincidence.coincident_threshold(cell, events=silent)


def test_a_search_is_split_only_where_a_drift_meets_the_criterion(monkeypatch):
    # the solver's last step before an onset knows the amplitude, by some
    # 1e-8 of the answer: a search that needs no split keeps every bit
    silent = synaptic.PairSource(pre=((-3.0, 0.0),))
    now = coincidence.coincident_threshold(Multi(), events=silent)
    monkeypatch.setattr(_solve, "_unwatched", lambda *a, **kw: None)
    assert coincidence.coincident_threshold(Multi(), events=silent) == now


def test_a_split_search_is_the_same_in_rust_and_in_python():
    silent = synaptic.PairSource(pre=((-4.6, 0.0),))

    def called(delay, g):
        return silent(delay, g)

    def search(events):
        return coincidence.coincident_threshold(
            HIGH_NODE, events=events, criterion=5.0
        )

    assert search(silent) == search(called)


@pytest.mark.parametrize(
    "make",
    [
        lambda t, amp: OwnInit(amp, t, 1),
        lambda t, amp: Named(t, 1, amp, synaptic.EPSG_TAU, 0.0),
    ],
    ids=["own __init__", "named tuple"],
)
def test_a_silent_event_of_the_callers_own_class(make):
    def source(delay, amp):  # noqa: ARG001
        return make(0.0, 0.0), make(5.0, amp), make(5.0, amp)

    found = coincidence.coincident_threshold(
        HIGH_NODE, events=source, criterion=5.0
    )
    assert found == pytest.approx(18.65, rel=2e-3)


# --- a Two, whatever its input ------------------------------------------------

SPIKED = "compartment 2 has already spiked"
# an event of no conductance at 0 ms, before the pair at 5 ms
SILENT_FIRST = synaptic.PairSource(pre=((-5.0, 0.0),))


def silent_first(delay, g):
    """SILENT_FIRST's events from a source that is searched in Python."""
    return SILENT_FIRST(delay, g)


@pytest.fixture
def kicked(monkeypatch):
    """Starts a Two 0.1 mV below v0 in its axon.

    TWO_FIRES by itself leaves its rest by rounding error, so when it spikes
    could differ between computers.
    """
    real = two.initial_state

    def moved(params):
        x0 = np.array(real(params), dtype=float)
        x0[1] -= 0.1
        return x0

    monkeypatch.setattr(two, "initial_state", moved)
    _solve.clear_quiet_cache()  # not keyed by the start
    yield
    _solve.clear_quiet_cache()


@pytest.mark.usefixtures("kicked")
@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_refuses_a_two_that_spikes_before_its_input(name):
    with pytest.raises(msoaxon.FiresWithoutInputError, match=SPIKED):
        SEARCHES[name](TWO_FIRES)


@pytest.mark.usefixtures("kicked")
@pytest.mark.parametrize("criterion", [10.0, 100.0])
@pytest.mark.parametrize("stim", ["step", "Synaptic", "SynapticPair", "EPSG"])
def test_a_two_is_checked_for_a_stimulus_with_no_shared_stretch(
    stim, criterion
):
    # a step and the synaptic inputs share no stretch (they are on at
    # t = start), and were not checked: 4245 pA at 100 mV
    def search(cell):
        return _dispatch.search(
            cell, stim, 5.0, 6.0 if stim == "SynapticPair" else 25.0, 1.0,
            30.0, syn=synaptic.SynParams(t_end=30.0), factor=criterion,
        )  # fmt: skip

    with pytest.raises(msoaxon.FiresWithoutInputError, match=SPIKED):
        search(TWO_FIRES)
    assert search(Two()) is not None


@pytest.mark.usefixtures("kicked")
@pytest.mark.parametrize("criterion", [10.0, 100.0])
@pytest.mark.parametrize(
    "source",
    [SILENT_FIRST, silent_first],
    ids=["PairSource", "callable"],
)
def test_an_event_that_opens_nothing_does_not_end_a_twos_stretch(
    source, criterion
):
    for search in (
        lambda c: coincidence.coincident_threshold(
            c, events=source, criterion=criterion
        ),
        lambda c: somatic.rheobase_current(
            c, events=source, criterion=criterion
        ),
    ):
        with pytest.raises(
            msoaxon.FiresWithoutInputError, match="at t = 5 ms, " + SPIKED
        ):
            search(TWO_FIRES)
        if criterion == 10.0:
            assert 0 < search(Two()) < np.inf


@pytest.mark.usefixtures("kicked")
def test_a_twos_moving_first_input_is_checked_at_each_amplitude():
    def moves(delay, g):  # noqa: ARG001
        # the guess's input comes before the spike, a larger one's after it
        return (
            synaptic.Event(0.0, 1, 0.0),
            synaptic.Event(4.0 if g >= 100 else 2.0, 1, g),
        )

    with pytest.raises(
        msoaxon.FiresWithoutInputError, match="at t = 4 ms, " + SPIKED
    ):
        coincidence.coincident_threshold(
            TWO_FIRES, events=moves, criterion=100.0, guess=1.0, ceiling=300.0
        )


@pytest.mark.usefixtures("kicked")
def test_a_twos_probe_at_zero_is_checked_up_to_the_protocols_input():
    # the input comes at 2 ms, before the cell spikes by itself, which is
    # below the criterion: the probe at zero, where no event has a
    # conductance, is not read to the end of the run
    early = synaptic.PairSource(start=2.0, pre=((-1.0, 0.0),))

    def in_python(delay, g):
        return early(delay, g)

    found = [
        coincidence.coincident_threshold(
            TWO_FIRES, events=source, criterion=100.0, ceiling=300.0
        )
        for source in (early, in_python)
    ]
    assert found[0] == pytest.approx(found[1], rel=1e-3)


@pytest.mark.usefixtures("kicked")
def test_a_twos_probe_at_zero_is_watched_from_the_protocols_input():
    # the protocol's input comes at 2 ms, and at zero its source lists an
    # event at 4 ms alone: the cell spikes between the two (next at 5.1 ms,
    # after this run), which the probe's own spike event must see
    late = synaptic.Event(4.0, 1, 1e-9)

    def spiked(check):
        return _dispatch.response(
            TWO_FIRES, "Events", 0.0, 0.0, 1.0, 4.8,
            syn=synaptic.SynParams(t_end=4.8, events=(late,)),
            factor=10.0, check_quiet=check,
        )[0]  # fmt: skip

    assert spiked(_dispatch.Kept(2.0))
    assert not spiked(False)


# --- the rule itself ----------------------------------------------------------


def made_up(*volts, dt=0.25):
    """A stretch: volts[k] is compartment k + 1 at samples dt [ms] apart."""
    y = np.array([*volts, *([0.0, 99.0, *[0.0] * 9][: len(v)] for v in volts)])
    return dt * np.arange(y.shape[1]), y  # each compartment has a gate


REST = [-68.0] * 4


def test_one_compartment_must_meet_both_parts_of_the_rule():
    rule = _solve.start_up_spike
    # 25 mV in 0.25 ms is 100 mV/ms: both limits themselves count
    assert rule(made_up(REST, [-60.0, -35.0, -30.0, -52.0]), 2) == (
        2, 0.5, 30.0, 100.0,
    )  # fmt: skip
    just = np.nextafter(30.0, 0.0)
    assert rule(made_up([0.0, 25.0, just, 0.0], [0.0] * 4), 2) is None
    assert rule(made_up([0.0, 24.99, 31.0, 0.0], [0.0] * 4), 2) is None
    # 60 mV, but slowly; and 200 mV/ms, but back to its start
    slow = [-68.0, -48.0, -28.0, -8.0]
    quick = [-68.0, -100.0, -50.0, -68.0]
    assert rule(made_up(slow, REST), 2) is None
    assert rule(made_up(REST, quick), 2) is None
    assert rule(made_up(slow, quick), 2) is None  # one each is no spike


def test_the_two_parts_need_not_come_together():
    # it falls, comes back at 160 mV/ms, and later drifts past 30 mV
    late = [-62.0, -102.0, -62.0, -52.0, -42.0, -32.0, -30.0]
    assert _solve.start_up_spike(made_up(late), 1) == (1, 1.5, 32.0, 160.0)


def test_the_rule_looks_at_every_compartment_and_at_voltages_only():
    rule = _solve.start_up_spike
    spike = [-68.0, -20.0, 20.0, -60.0]
    assert rule(made_up(spike, REST), 2) == (1, 0.5, 88.0, 192.0)  # the soma
    together = made_up(spike, [-68.0, -20.0, 22.0, -60.0], spike)
    assert rule(together, 3) == (2, 0.5, 90.0, 192.0)  # the highest rise
    last = made_up(REST, REST, spike)
    assert rule(last, 3).compartment == 3
    assert rule(last, 2) is None  # only the first 2 are voltages
    assert rule(last, None) is None
    assert rule(made_up([-56.0] * 4, REST), 2) is None  # high, at rest


def test_a_stretch_of_fewer_than_two_samples_holds_no_spike():
    rule = _solve.start_up_spike
    assert rule(None, 3) is None
    assert rule((np.zeros(1), np.full((4, 1), 50.0)), 2) is None
    assert rule((np.zeros(0), np.zeros((4, 0))), 2) is None


def test_the_error_gives_what_was_measured_and_the_rule():
    _bisect.check_quiet_prefix(5.0, None)
    with pytest.raises(msoaxon.FiresWithoutInputError) as e:
        _bisect.check_quiet_prefix(
            5.0, _solve.StartUp(45, 0.3951, 111.39, 1907.4)
        )
    assert str(e.value) == (
        "the cell fires with no input: before the input starts, at t = 5 ms, "
        "compartment 45 has already spiked. At t = 0.395 ms it stood 111.4 mV "
        "above its own starting voltage, and it rose by up to 1907 mV/ms (a "
        "spike here is a rise of at least 30 mV with an upstroke of at least "
        "100 mV/ms that reaches -30 mV or more, whatever the search's "
        "criterion), so there is no smallest input that fires. v0 is not a "
        "resting potential of this cell, or the cell is spontaneously active. "
        + _bisect.REST_HINT
    )
