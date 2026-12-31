"""A Relative criterion's reference spike follows the call (#428).

Relative(f) is a fraction of the spike of an EPSG pair. Before #428 that pair
had the call's epsg_tau and sites whatever the call drove the cell with: an
event source with other time constants or compartments, inhibition, a
pre-pulse, event lists or a fibre drive were measured against the spike of
a pair they were not. Now the reference is the call's own pair. With the
default time constants and sites and no inhibition or pre-pulse it is the
plain pair it always was.
"""

import dataclasses
import itertools

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _dispatch,
    coincidence,
    models,
    multi,
    somatic,
    synaptic,
)

EV, PS, INH = synaptic.Event, synaptic.PairSource, synaptic.Inhibition
R = coincidence.Relative(0.5)
TAU = tuple(synaptic.EPSG_TAU)
SLOW = (0.2, 0.6)
M, T = Multi(), Two()
CELLS = {"Multi": M, "Two": T}
PLAIN = (TAU, "EPSGpair", 1, None)
SEEN = 30.0  # the height the stand-ins give: a criterion of 15 mV


def own(delay, amp):
    """A source that is a function of the caller's: it cannot be read."""
    return (EV(5.0, 1, amp, SLOW), EV(5.0 + abs(delay), 1, amp, SLOW))


def slow_pair(cell, node=1):
    """One list: the slow pair at twice its 10 mV threshold, coincident."""
    g = 2 * coincidence.coincident_threshold(cell, 0.0, epsg_tau=SLOW)
    return [(EV(5.0, node, g, SLOW), EV(5.0, node, g, SLOW))]


def height_of(cell, source):
    """The spike height of a source, measured here as #428 defines it."""
    th = coincidence.coincident_threshold(
        cell, 0.0, events=source, rel_tol=coincidence.HEIGHT_REL_TOL
    )
    resolved = models._resolve(cell)
    _, x = _dispatch._run(
        resolved,
        "Events",
        0.0,
        0.0,
        1.0,
        coincidence.T_END,
        input_node=1,
        syn=synaptic.event_syn(
            source, 0.0, coincidence.HEIGHT_AT * th, coincidence.T_END
        ),
    )
    return float((x[:, _dispatch.axon_column(resolved)] - x[:, 0]).max())


@pytest.fixture
def seen(monkeypatch):
    """Stands in for the two height measurements and keeps what they got."""
    calls = []

    def pair_height(
        cell,
        epsg_tau=synaptic.EPSG_TAU,
        *,
        stim="EPSGpair",
        input_node=1,
        input_node2=None,
    ):
        calls.append((tuple(epsg_tau), stim, input_node, input_node2))
        return SEEN

    def source_height(cell, source, named=None):
        calls.append(source)
        return SEEN

    monkeypatch.setattr(coincidence, "_spike_height", pair_height)
    # raising=False: the base of #428 has no height for a source
    monkeypatch.setattr(
        coincidence, "_source_height", source_height, raising=False
    )
    return calls


def lists(tau=TAU, node=1, node2=None, g=30.0):
    """Two trials of a pair, as spiking_trials takes them."""
    other = node if node2 is None else node2
    return [
        (EV(5.0, node, g, tau), EV(5.0 + dt, other, g, tau))
        for dt in (0.0, 0.1)
    ]


FEW = {"n_trials": 2, "workers": 1}
# each call with what it drives the cell with, and the pair whose spike its
# Relative criterion is then a fraction of: (tau, stim, node, node2)
FOLLOWS = {
    "threshold, a source's tau": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=PS(tau=SLOW), criterion=R
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "threshold, a source's node": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=PS(node=3), criterion=R
        ),
        (TAU, "EPSGpair", 3, None),
    ),
    "threshold, a tuple's tau": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=lists(SLOW, g=1.0)[0], criterion=R
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "curve, a source's two sites": (
        lambda c: coincidence.coincident_threshold_curve(
            c, [0.0], events=PS(node=1, node2=3), criterion=R, workers=1
        ),
        (TAU, "EPSGbilateral", 1, 3),
    ),
    "window, a source's tau": (
        lambda c: coincidence.coincidence_window(
            c, 0.03, events=PS(tau=SLOW), criterion=R, delay_tol=0.05
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "window edges, a source's node": (
        lambda c: coincidence.coincidence_window_edges(
            c, 0.03, events=PS(node=3), criterion=R, delay_tol=0.05
        ),
        (TAU, "EPSGpair", 3, None),
    ),
    "lowest threshold, a source's tau": (
        lambda c: coincidence.lowest_threshold(
            c, events=PS(tau=SLOW), criterion=R
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "probability, a source's tau": (
        lambda c: coincidence.spike_probability(
            c, [0.0], 40.0, events=PS(tau=SLOW), criterion=R, **FEW
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "trials, the lists' tau": (
        lambda c: coincidence.spiking_trials(
            c, lists(SLOW), criterion=R, workers=1
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "trials, the lists' node": (
        lambda c: coincidence.spiking_trials(
            c, lists(node=3, g=7.0), criterion=R, workers=1
        ),
        (TAU, "EPSGpair", 3, None),
    ),
    "trials, the lists' two sites": (
        lambda c: coincidence.spiking_trials(
            c, lists(node=3, node2=1), criterion=R, workers=1
        ),
        (TAU, "EPSGbilateral", 1, 3),
    ),
    "bilateral probability, tau": (
        lambda c: coincidence.bilateral_spike_probability(
            c, [0.0], tau=SLOW, criterion=R, **FEW
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    "bilateral probability, nodes": (
        lambda c: coincidence.bilateral_spike_probability(
            c, [0.0], nodes=(1, 3), criterion=R, **FEW
        ),
        (TAU, "EPSGbilateral", 1, 3),
    ),
    "fibre window, tau and nodes": (
        lambda c: coincidence.fibre_window(
            c, [0.0], tau=SLOW, nodes=(3, 3), criterion=R, repeats=1, **FEW
        ),
        (SLOW, "EPSGpair", 3, None),
    ),
    "ITD tuning, tau": (
        lambda c: coincidence.itd_tuning(
            c, [0.0], tau=SLOW, n_syn=4, criterion=R, **FEW
        ),
        (SLOW, "EPSGpair", 1, None),
    ),
    # the call names the pair itself: that setting is the call's, as before
    "threshold, epsg_tau given too": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=PS(tau=SLOW), epsg_tau=(0.3, 0.9), criterion=R
        ),
        ((0.3, 0.9), "EPSGpair", 1, None),
    ),
    "threshold, input_node given too": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=PS(tau=SLOW, node=3), input_node=5, criterion=R
        ),
        (SLOW, "EPSGpair", 5, None),
    ),
    # nothing to follow: the plain pair, as ever
    "threshold, the pair": (
        lambda c: coincidence.coincident_threshold(c, 0.0, criterion=R),
        PLAIN,
    ),
    "threshold, a default source": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=PS(), criterion=R
        ),
        PLAIN,
    ),
    "threshold, a function of the caller's": (
        lambda c: coincidence.coincident_threshold(
            c, 0.0, events=own, criterion=R
        ),
        PLAIN,
    ),
    "trials, default lists": (
        lambda c: coincidence.spiking_trials(
            c, lists(), criterion=R, workers=1
        ),
        PLAIN,
    ),
    "bilateral probability, the default drive": (
        lambda c: coincidence.bilateral_spike_probability(
            c, [0.0], criterion=R, **FEW
        ),
        PLAIN,
    ),
}


@pytest.mark.parametrize("name", FOLLOWS)
def test_the_reference_pair_is_the_calls_own(seen, name):
    call, pair = FOLLOWS[name]
    call(M)
    assert seen
    assert set(seen) == {pair}


INHIBITED = {
    "window, dt_inh": lambda c: coincidence.coincidence_window(
        c, 0.03, dt_inh=-0.2, criterion=R, delay_tol=0.05
    ),
    "window, inh": lambda c: coincidence.coincidence_window(
        c, 0.03, inh=INH(dt=-0.2), criterion=R, delay_tol=0.05
    ),
    "probability, dt_inh": lambda c: coincidence.spike_probability(
        c, [0.0], 60.0, dt_inh=-0.2, criterion=R, **FEW
    ),
    "threshold, a source's inh": lambda c: coincidence.coincident_threshold(
        c, 0.0, events=PS(inh=INH(dt=-0.2)), criterion=R
    ),
    "window edges, a source's inh": (
        lambda c: coincidence.coincidence_window_edges(
            c, 0.03, events=PS(inh=INH(dt=-0.2)), criterion=R, delay_tol=0.05
        )
    ),
}


@pytest.mark.parametrize("name", INHIBITED)
def test_with_inhibition_the_reference_is_the_inhibited_pair(seen, name):
    INHIBITED[name](T)
    assert seen
    assert set(seen) == {PS(inh=INH(dt=-0.2))}


def test_a_pre_pulse_threshold_has_the_pre_pulsed_pair_as_reference(seen):
    coincidence.prepulse_coincident_thresholds(
        T, [-1.0, -0.5], criterion=R, workers=1
    )
    assert seen == [
        PLAIN,  # th0: no pre-pulse
        PS(pre=((-1.0, 37.0),)),
        PS(pre=((-0.5, 37.0),)),
    ]


def test_the_inhibited_reference_keeps_the_calls_sites(seen):
    coincidence.coincidence_window(
        M, 0.03, dt_inh=-0.2, input_node=3, criterion=R, delay_tol=0.05
    )
    assert {(s.node, s.node2, s.inh.dt) for s in seen} == {(3, None, -0.2)}


@pytest.mark.parametrize("name", ["Multi", "Two"])
def test_a_slow_source_is_measured_against_the_slow_pairs_spike(name):
    cell = CELLS[name]
    slow = coincidence.spike_criterion(cell, R, epsg_tau=SLOW)
    fast = coincidence.spike_criterion(cell, R)
    assert slow < 0.995 * fast
    got = coincidence.coincident_threshold(
        cell, 0.0, events=PS(tau=SLOW), criterion=R
    )
    assert got == coincidence.coincident_threshold(
        cell, 0.0, events=PS(tau=SLOW), criterion=slow
    )
    assert got != coincidence.coincident_threshold(
        cell, 0.0, events=PS(tau=SLOW), criterion=fast
    )


def test_a_source_at_the_ais_is_measured_against_a_spike_from_there():
    at_ais = coincidence.spike_criterion(M, R, input_node=3)
    assert at_ais == pytest.approx(0.5 * 19.611, abs=5e-4)
    got = coincidence.coincident_threshold(
        M, 0.0, events=PS(node=3), criterion=R
    )
    assert got == coincidence.coincident_threshold(
        M, 0.0, events=PS(node=3), criterion=at_ais
    )
    assert got == pytest.approx(3.4547, abs=5e-4)  # 6.9513 nS before #428


@pytest.mark.parametrize("name", ["Multi", "Two"])
def test_the_inhibited_spike_is_the_one_measured_under_the_ipsg(name):
    cell = CELLS[name]
    source = PS(inh=INH(dt=-0.2))
    factor = 0.5 * height_of(cell, source)
    assert factor != pytest.approx(
        coincidence.spike_criterion(cell, R), rel=5e-4
    )
    assert coincidence.coincident_threshold(
        cell, 0.0, events=source, criterion=R
    ) == pytest.approx(
        coincidence.coincident_threshold(
            cell, 0.0, events=source, criterion=factor
        ),
        rel=1e-12,
    )
    kw = {"dt_inh": -0.2, "delay_tol": 1e-3, "rel_tol": 1e-3}
    assert tuple(
        coincidence.coincidence_window(cell, 0.03, criterion=R, **kw)
    ) == pytest.approx(
        tuple(
            coincidence.coincidence_window(cell, 0.03, criterion=factor, **kw)
        ),
        rel=1e-12,
    )


def test_the_pre_pulsed_spike_is_the_one_measured_after_the_pre_pulse():
    source = PS(pre=((-0.75, 37.0),))
    factor = 0.5 * height_of(T, source)
    plain = coincidence.spike_criterion(T, R)
    assert factor < 0.97 * plain
    th0, th = coincidence.prepulse_coincident_thresholds(
        T, [-0.75], criterion=R, workers=1
    )
    assert th0 == coincidence.coincident_threshold(T, 0.0, criterion=R)
    assert th[0] == pytest.approx(
        coincidence.coincident_threshold(
            T, 0.0, events=source, criterion=factor
        ),
        rel=1e-12,
    )
    assert th[0] == coincidence.coincident_threshold(
        T, 0.0, events=source, criterion=R
    )


def test_a_float_criterion_is_one_criterion_for_every_pre_pulse(seen):
    th0, th = coincidence.prepulse_coincident_thresholds(
        T, [-0.75], criterion=15.0, workers=1
    )
    assert not seen
    assert th[0] == coincidence.coincident_threshold(
        T, 0.0, events=PS(pre=((-0.75, 37.0),)), criterion=15.0
    )


# the slow pair's own spike, at twice its threshold, is 1.1% (Multi) and 1.6%
# (Two) lower than the default pair's: it passes 99.5% of its own height and
# not of the default pair's
HIGH = coincidence.Relative(0.995)


@pytest.mark.parametrize("name", ["Multi", "Two"])
def test_slow_lists_spike_by_their_own_reference(name):
    cell = CELLS[name]
    trial = slow_pair(cell)
    assert coincidence.spiking_trials(
        cell, trial, criterion=HIGH, workers=1
    ).tolist() == [True]
    old = 0.995 * coincidence.axon_spike_height(cell)
    assert coincidence.spiking_trials(
        cell, trial, criterion=old, workers=1
    ).tolist() == [False]


def test_slow_fibre_drives_spike_by_their_own_reference():
    g = slow_pair(T)[0][0].g
    drive = {"tau": SLOW, "g": g, "jitter": 0.0, "criterion": HIGH, **FEW}
    window = coincidence.fibre_window(
        T, [-0.4, 0.0, 0.4], n_fibres=1, repeats=1, **drive
    )
    assert window.probability.tolist() == [[0.0, 1.0, 0.0]]
    tuning = coincidence.itd_tuning(
        T, [-0.3, 0.0, 0.3], n_syn=1, release_p=1.0, **drive
    )
    assert tuning.probability.tolist() == [0.0, 1.0, 0.0]
    old = 0.995 * coincidence.axon_spike_height(T)
    assert not coincidence.fibre_window(
        T, [0.0], n_fibres=1, repeats=1, **drive | {"criterion": old}
    ).probability.any()


def test_two_sites_of_a_fibre_drive_are_the_reference_pairs():
    now = coincidence.spike_criterion(M, R, input_node=1, input_node2=3)
    old = coincidence.spike_criterion(M, R)
    assert now == pytest.approx(0.5 * 32.527, abs=5e-4)
    lo, hi = (
        coincidence.coincident_threshold(
            M, 0.0, input_node=1, input_node2=3, criterion=c
        )
        for c in (now, old)
    )
    assert lo < 0.95 * hi
    drive = {"nodes": (1, 3), "n": 1, "g": (lo * hi) ** 0.5, **FEW}
    assert coincidence.bilateral_spike_probability(
        M, [0.0], criterion=R, **drive
    ).tolist() == [[1.0]]
    assert coincidence.bilateral_spike_probability(
        M, [0.0], criterion=old, **drive
    ).tolist() == [[0.0]]


def test_lists_at_the_twos_axon_are_measured_against_events_there():
    # events at the Two's axon are driven by the axon's voltage: their
    # spike is 37.28 mV. The plain pair there is driven by the soma's, and
    # its spike of 56.66 mV is another drive's (first review of #469)
    old = coincidence.spike_criterion(T, R)  # 19.02 mV: the pair at the soma
    now = 0.5 * 37.284234

    def spikes(g, criterion):
        trial = [(EV(5.0, 2, g), EV(5.0, 2, g))]
        return coincidence.spiking_trials(
            T, trial, criterion=criterion, workers=1
        )[0]

    assert spikes(6.33, R) and spikes(6.33, now)  # threshold 6.290 nS
    assert not spikes(6.33, old)  # 6.363 nS
    assert not spikes(6.2, R)
    assert not spikes(6.6, coincidence.spike_criterion(T, R, input_node=2))


@pytest.mark.parametrize("name", ["Multi", "Two"])
def test_defaults_keep_the_plain_pairs_criterion_to_the_bit(name):
    cell = models._resolve(CELLS[name])
    plain = coincidence._resolve_criterion(R, cell)
    assert plain == coincidence.spike_criterion(CELLS[name], R)
    for source in (
        PS(),
        PS(start=7.0),
        synaptic.Fixed((EV(5.0, 1, 1.0), EV(5.1, 1, 1.0))),
        synaptic.Fixed((EV(5.0, 1, 20.0), EV(5.0, 1, 5.0, (1.0, 2.0), -90.0))),
        own,
        coincidence._drive_pair({}),
        coincidence._drive_pair({"n": 4, "g": 20.0, "jitter": 0.3}),
    ):
        assert coincidence._resolve_criterion(R, cell, source=source) == plain


EVENTS_PAIR = {
    "one site": ([EV(5.0, 1, 3.0), EV(5.2, 1, 4.0)], (TAU, 1, None)),
    "two sites, the lower first": (
        [EV(5.0, 7, 3.0), EV(5.2, 3, 4.0)],
        (TAU, 3, 7),
    ),
    "the two sites with the most conductance": (
        [EV(5.0, 1, 30.0), EV(5.1, 3, 10.0), EV(5.1, 7, 5.0), EV(5.3, 7, 4.0)],
        (TAU, 1, 3),
    ),
    "the time constants with the most conductance": (
        [EV(5.0, 1, 5.0), EV(5.1, 1, 3.0, SLOW), EV(5.2, 1, 3.0, SLOW)],
        (SLOW, 1, None),
    ),
    "a tie: the shorter time constants, the lower compartments": (
        [EV(5.0, 9, 5.0, SLOW), EV(5.1, 4, 5.0), EV(5.1, 2, 5.0, SLOW)]
        + [EV(5.0, 6, 5.0)],
        (TAU, 2, 4),
    ),
    "inhibition and empty events are not part of the pair": (
        [EV(5.0, 1, 30.0), EV(5.0, 3, 90.0, (0.3, 1.5), -90.0)]
        + [EV(5.0, 5, 0.0, SLOW)],
        (TAU, 1, None),
    ),
    "no excitation": ([EV(5.0, 1, 40.0, (0.3, 1.5), -90.0)], None),
}


@pytest.mark.parametrize("name", EVENTS_PAIR)
def test_the_pair_read_from_an_event_list(name):
    events, pair = EVENTS_PAIR[name]
    assert coincidence._events_pair(events, "multi") == pair


def test_in_the_two_every_compartment_but_1_is_the_axon():
    events = [EV(5.0, 1, 3.0), EV(5.2, 2, 2.0), EV(5.2, 3, 2.0)]
    assert coincidence._events_pair(events, "two") == (TAU, 1, 2)
    assert coincidence._events_pair(events[1:], "two") == (TAU, 2, None)
    assert coincidence._events_pair(events[:1], "two") == (TAU, 1, None)


def test_only_inhibitory_lists_keep_the_plain_pair(seen):
    silent = [(EV(5.0, 1, 40.0, (0.3, 1.5), -90.0),)]
    assert not coincidence.spiking_trials(T, silent, criterion=R, workers=1)[0]
    assert seen == [PLAIN]


def test_the_height_under_inhibition_is_measured_once(monkeypatch):
    source = PS(inh=INH(dt=-0.25, g=35.0))
    cell = models._resolve(T)
    first = coincidence._source_height(cell, source)

    def again(*_, **__):
        raise AssertionError("measured again")

    monkeypatch.setattr(coincidence, "_threshold", again)
    assert coincidence._source_height(cell, PS(inh=INH(-0.25, 35.0))) == first
    with pytest.raises(AssertionError, match="measured again"):
        coincidence._source_height(cell, PS(inh=INH(dt=-0.25, g=36.0)))


def test_no_spike_under_the_inhibition_is_an_error_that_says_so():
    drowned = PS(inh=INH(dt=0.0, g=1e7))
    assert np.isinf(coincidence.coincident_threshold(T, 0.0, events=drowned))
    with pytest.raises(ValueError, match="there is no spike") as e:
        coincidence.coincident_threshold(T, 0.0, events=drowned, criterion=R)
    text = str(e.value)
    assert text.startswith("coincidence.coincident_threshold(Two(")
    assert "with these pre-pulses or this inhibition" in text
    assert text.endswith("give the criterion in mV")


# --- after the first review of #469 -----------------------------------------


@pytest.fixture
def cold():
    """Empties the cache of heights, before and after."""
    coincidence._HEIGHTS.clear()
    yield coincidence._HEIGHTS
    coincidence._HEIGHTS.clear()


# The numbers of the pull request's table, each from its own call.
HEIGHTS = {
    "Multi, the slow pair": (M, PS(tau=SLOW), 38.001288),
    "Multi, a pair at the AIS": (M, PS(node=3), 19.611149),
    "Multi, an IPSG 0.2 ms before": (M, PS(inh=INH(dt=-0.2)), 38.481886),
    "Two, an IPSG 0.2 ms before": (T, PS(inh=INH(dt=-0.2)), 38.109957),
    "Multi, a pre-pulse 1 ms before": (M, PS(pre=((-1.0, 37.0),)), 35.965145),
    "Multi, a pre-pulse 0.75 ms before": (
        M,
        PS(pre=((-0.75, 37.0),)),
        35.510691,
    ),
    "Multi, a pre-pulse 0.5 ms before": (M, PS(pre=((-0.5, 37.0),)), 36.229632),
    "Multi, two sites": (M, PS(node=1, node2=3), 32.527142),
    "Two, events at the axon": (T, PS(node=2), 37.284234),
    "Two, events at both sites": (T, PS(node=1, node2=2), 43.165401),
    "Two, both sites under an IPSG": (
        T,
        PS(node=2, node2=1, inh=INH()),
        42.619565,
    ),
}


@pytest.mark.parametrize("name", HEIGHTS)
def test_the_reference_spikes_height(name):
    cell, source, height = HEIGHTS[name]
    got = coincidence._resolve_criterion(
        coincidence.Relative(0.5), models._resolve(cell), source=source
    )
    assert 2 * got == pytest.approx(height, abs=2e-6)


def test_the_thresholds_of_the_table():
    th = coincidence.coincident_threshold
    assert th(M, 0.0, events=PS(tau=SLOW), criterion=R) == pytest.approx(
        37.051108, abs=2e-6
    )
    assert th(M, 0.0, events=PS(node=3), criterion=R) == pytest.approx(
        3.454737, abs=2e-6
    )
    # a setting the call names is the call's: these are the results before #428
    assert th(
        M, 0.0, events=PS(tau=SLOW), epsg_tau=(0.3, 0.9), criterion=R
    ) == pytest.approx(37.045041, abs=2e-6)
    assert th(M, 0.0, events=PS(), input_node=2, criterion=R) == pytest.approx(
        49.021883, abs=2e-6
    )


@pytest.mark.parametrize(
    ("name", "width", "th0"),
    [("Multi", 0.198857119, 59.397318), ("Two", 0.197349579, 58.618589)],
)
def test_the_inhibited_windows_of_the_table(name, width, th0):
    got = coincidence.coincidence_window(
        CELLS[name],
        0.03,
        dt_inh=-0.2,
        criterion=R,
        delay_tol=1e-3,
        rel_tol=1e-3,
    )
    assert got.width == pytest.approx(width, abs=2e-9)
    assert got.threshold == pytest.approx(th0, abs=2e-6)


@pytest.mark.parametrize(
    ("name", "th0", "th"),
    [
        ("Multi", 48.806954, (66.873738, 68.783789, 58.022283)),
        ("Two", 48.261543, (67.043412, 68.973634, 57.964323)),
    ],
)
def test_the_pre_pulse_thresholds_of_the_table(name, th0, th):
    got = coincidence.prepulse_coincident_thresholds(
        CELLS[name], criterion=R, workers=1
    )
    assert got.baseline == pytest.approx(th0, abs=2e-6)
    assert tuple(got.thresholds) == pytest.approx(th, abs=2e-6)


def test_the_probabilities_of_the_table():
    slow = coincidence.spike_probability(
        M, [0, 0.2], 40.0, events=PS(tau=SLOW), criterion=R,
        n_trials=20, amp_cv=0.1, seed=1, workers=1,
    )  # fmt: skip
    assert slow.tolist() == [0.8, 0.8]  # 0.75, 0.8 before #428
    sides = coincidence.bilateral_spike_probability(
        M, [0.0], nodes=(1, 3), n=1, g=12.68, criterion=R, **FEW
    )
    assert sides.tolist() == [[1.0]]  # 0 before #428


# 1. One reference for one set of values, whichever call measured it first


def narrow_and_wide(kind):
    narrow = np.float16(-0.2)
    make = {
        "an IPSG": lambda d: PS(inh=INH(dt=d)),
        "a pre-pulse": lambda d: PS(pre=((d, 37.0),)),
    }[kind]
    return make(narrow), make(float(narrow))


@pytest.mark.parametrize("kind", ["an IPSG", "a pre-pulse"])
def test_a_narrow_timing_gives_one_reference_in_either_order(kind, cold):
    sources = narrow_and_wide(kind)
    got = []
    for order in (sources, sources[::-1]):
        cold.clear()
        th = {
            type(s.inh.dt if s.inh else s.pre[0][0]).__name__: (
                coincidence.coincident_threshold(T, 0.0, events=s, criterion=R)
            )
            for s in order
        }
        got.append(th)
    assert got[0] == got[1]
    assert set(got[0]) == {"float16", "float"}


@pytest.mark.parametrize("kind", ["an IPSG", "a pre-pulse"])
def test_the_references_numbers_are_pythons_own(kind):
    narrow, wide = (
        coincidence._reference("multi", s) for s in narrow_and_wide(kind)
    )
    assert narrow == wide
    source = narrow.source
    numbers = [source.start, *source.tau, *(x for p in source.pre for x in p)]
    if source.inh is not None:
        inh = source.inh
        numbers += [inh.dt, inh.g, *inh.tau, inh.e_rev]
    assert {type(x) for x in numbers} == {float}
    assert coincidence._source_key(source) == coincidence._source_key(
        wide.source
    )


@pytest.mark.parametrize("bad", [3.5, "3", np.inf, np.nan])
@pytest.mark.parametrize("warm", [False, True])
def test_a_site_is_checked_before_the_cache_is_read(bad, warm, cold):
    source = PS(inh=INH(-0.2))
    if warm:
        coincidence.coincident_threshold(
            T, 0.0, events=source, input_node=2, criterion=R
        )
    # text is no plain number (#431): refused by name, and before the cache
    told = "a number, got '3': text is not taken" if bad == "3" else "a whole"
    with pytest.raises(ValueError, match=f"input_node must be {told}"):
        coincidence.coincident_threshold(
            T, 0.0, events=source, input_node=bad, criterion=R
        )
    with pytest.raises(ValueError, match=f"input_node2 must be {told}"):
        coincidence.coincident_threshold(
            M, 0.0, events=source, input_node2=bad, criterion=R
        )


# 2. The pair read from lists does not depend on their order


def pair_at(node, g):
    return (EV(5.0, node, g), EV(5.0, node, g))


FOUR = [pair_at(2, 6.6), pair_at(1, 6.6), pair_at(2, 0.2), pair_at(1, 0.2)]


def test_the_order_of_the_events_does_not_break_a_tie():
    # 6.6 + 6.6 + 0.2 + 0.2 is 13.6 or 13.599999999999998 by the order
    for model in ("two", "multi"):
        pairs = {
            coincidence._events_pair([e for t in order for e in t], model)
            for order in itertools.permutations(FOUR)
        }
        assert pairs == {(TAU, 1, 2)}
    third = [*FOUR, pair_at(3, 6.8)]  # all three receive 13.6 nS
    pairs = {
        coincidence._events_pair([e for t in order for e in t], "multi")
        for order in itertools.permutations(third)
    }
    assert pairs == {(TAU, 1, 2)}  # a tie: the lower compartments


def test_the_order_of_the_trials_does_not_change_a_trial():
    first = coincidence.spiking_trials(T, FOUR, criterion=R, workers=1)
    moved = [FOUR[2], FOUR[1], FOUR[0], FOUR[3]]
    second = coincidence.spiking_trials(T, moved, criterion=R, workers=1)
    assert first.tolist() == [second[2], second[1], second[0], second[3]]


def test_narrow_peaks_are_summed_as_doubles():
    f = np.float16  # 2048 + 1 is 2048 in float16
    events = [EV(5.0, 3, f(2048)), EV(5.0, 7, f(2048)), EV(5.0, 9, f(2048))]
    events += [EV(5.0, 9, f(1)), EV(5.0, 9, f(1))]
    assert coincidence._events_pair(events, "multi") == (TAU, 3, 9)
    slow = [EV(5.0, 1, f(2048)), EV(5.0, 1, f(2048), SLOW)]
    slow += [EV(5.0, 1, f(1), SLOW), EV(5.0, 1, f(1), SLOW)]
    assert coincidence._events_pair(slow, "multi") == (SLOW, 1, None)


# 3. In the Two, the reference of events at the axon is measured by events


def test_an_ipsg_of_no_conductance_does_not_change_the_twos_reference():
    th = coincidence.coincident_threshold
    plain = th(T, 0.0, events=PS(node=2), criterion=R)
    inert = th(T, 0.0, events=PS(node=2, inh=INH(g=0.0)), criterion=R)
    assert plain == pytest.approx(6.289790, abs=2e-6)  # 6.862760 before
    assert inert == pytest.approx(plain, rel=1e-9)
    # the plain pair at the axon is another drive, with another spike
    assert th(T, 0.0, input_node=2, criterion=R) == pytest.approx(
        4.847858, abs=2e-6
    )


def test_the_order_of_the_twos_sites_does_not_change_its_reference():
    a, b = PS(node=1, node2=2), PS(node=2, node2=1)
    assert coincidence._reference("two", a) == coincidence._reference("two", b)
    th = coincidence.coincident_threshold
    assert th(T, 0.0, events=a, criterion=R) == pytest.approx(
        12.277640, abs=2e-6
    )
    assert th(T, 0.0, events=b, criterion=R) == pytest.approx(
        12.277640, abs=2e-6
    )
    inhibited = [
        th(T, 0.0, events=PS(node=x, node2=y, inh=INH()), criterion=R)
        for x, y in ((1, 2), (2, 1))
    ]
    assert inhibited[0] == inhibited[1] == pytest.approx(12.641686, abs=2e-6)
    drive = {"n": 1, "g": 12.2, "jitter": 0.0, "criterion": R, **FEW}
    for nodes in ((1, 2), (2, 1)):
        assert coincidence.bilateral_spike_probability(
            T, [0.0], nodes=nodes, **drive
        ).tolist() == [[0.0]]
        assert coincidence.bilateral_spike_probability(
            T, [0.0], nodes=nodes, **drive | {"g": 12.4}
        ).tolist() == [[1.0]]


def test_which_of_the_twos_references_run_through_events():
    ref = coincidence._reference
    assert ref("two", PS()).source is None  # the soma: the plain pair
    assert ref("two", PS(node2=1)).source is None
    assert ref("two", PS(tau=SLOW)) == (SLOW, "EPSGpair", 1, None, None)
    assert ref("two", PS(node=2)).source == PS(node=2)
    assert ref("two", PS(node=2, node2=2)).source == PS(node=2)
    assert ref("two", PS(), input_node=2).source == PS(node=2)
    at_axon = synaptic.Fixed(pair_at(2, 1.0))
    assert ref("two", at_axon).source == PS(node=2)
    both = synaptic.Fixed((EV(5.0, 2, 1.0), EV(5.0, 1, 1.0)))
    assert ref("two", both).source == PS(node=1, node2=2)
    # a pre-pulse enters at the first site: there the order is a setting
    pre = PS(node=2, node2=1, pre=((-1.0, 5.0),))
    assert ref("two", pre).source == pre
    # the other model keeps the plain pair wherever it is
    assert ref("multi", PS(node=2)).source is None
    assert ref("multi", PS(node=3, node2=1))[1:] == (
        "EPSGbilateral",
        3,
        1,
        None,
    )
    # no events, or a function of the caller's: the call's own pair
    assert ref("two", None, input_node=2).source is None
    assert ref("two", own, input_node=2).source is None


@pytest.mark.parametrize("name", ["window", "probability", "threshold"])
def test_the_two_still_refuses_a_second_site(name):
    sites = {"input_node": 2, "input_node2": 1}
    call = {
        "window": lambda c: coincidence.coincidence_window(
            T, 0.03, dt_inh=0.0, criterion=c, **sites
        ),
        "probability": lambda c: coincidence.spike_probability(
            T, [0.0], 12.2, dt_inh=0.0, criterion=c, **sites, **FEW
        ),
        "threshold": lambda c: coincidence.coincident_threshold(
            T, 0.0, events=PS(), criterion=c, **sites
        ),
    }[name]
    with pytest.raises(ValueError, match="input_node2 only apply to the multi"):
        call(R)


# 4. Array-likes


def test_array_likes_are_read_as_their_numbers():
    th = coincidence.coincident_threshold
    assert th(
        T, 0.0, events=PS(pre=np.array([[-0.75, 37.0]])), criterion=R
    ) == th(T, 0.0, events=PS(pre=((-0.75, 37.0),)), criterion=R)
    assert th(
        M, 0.0, events=PS(node2=np.array(3), inh=INH()), criterion=R
    ) == th(M, 0.0, events=PS(node2=3, inh=INH()), criterion=R)
    assert th(
        M, 0.0, events=PS(inh=INH()), input_node2=np.array(3), criterion=R
    ) == th(M, 0.0, events=PS(inh=INH()), input_node2=3, criterion=R)


# 5. A pre-pulse that fires the cell: the error names the user's call


def test_a_pre_pulse_that_fires_alone_is_said_in_the_users_call():
    def call():
        return coincidence.prepulse_coincident_thresholds(
            Two(), [-1.0], g_pre=130.0, criterion=R, workers=1
        )

    with pytest.raises(coincidence._bisect.FiresWithoutInputError) as e:
        call()
    text = str(e.value)
    assert text.startswith(
        "coincidence.prepulse_coincident_thresholds(Two(v0=-68.0, node=3), "
        "pre_dts=[-1.0], g_pre=130.0, criterion=coincidence.Relative(0.5)): "
    )
    assert "a pre-pulse of 130 nS at -1 ms" in text
    assert "measures the spike height for the Relative criterion" in text
    assert "coincidence.coincident_threshold(" not in text
    # with a criterion in mV it is the same call that is named
    with pytest.raises(coincidence._bisect.FiresWithoutInputError) as e:
        coincidence.prepulse_coincident_thresholds(
            Two(), [-1.0], g_pre=130.0, workers=1
        )
    assert str(e.value).startswith(text.split(", criterion=", maxsplit=1)[0])


def test_a_sources_pre_pulse_that_fires_alone_names_the_threshold_call():
    with pytest.raises(coincidence._bisect.FiresWithoutInputError) as e:
        coincidence.coincident_threshold(
            T, 0.0, events=PS(pre=((-1.0, 130.0),)), criterion=R
        )
    text = str(e.value)
    assert text.startswith("coincidence.coincident_threshold(Two(")
    assert "criterion=coincidence.Relative(0.5)" in text
    assert "rel_tol=0.001" not in text  # the reference's own, not the call's
    assert "a pre-pulse of 130 nS at -1 ms" in text


# --- second review of #469 ---------------------------------------------------

TWICE = PS(node=1, node2=1)  # one site, named twice
SEARCHES_OF_A_SOURCE = {
    "threshold": lambda c, ev: coincidence.coincident_threshold(
        c, 0.0, events=ev, criterion=R
    ),
    "curve": lambda c, ev: coincidence.coincident_threshold_curve(
        c, [0.0, 0.1], events=ev, criterion=R, workers=1
    ).tolist(),
    "probability": lambda c, ev: coincidence.spike_probability(
        c, [0.0], 50.0, n_trials=8, events=ev, criterion=R, workers=1
    ).tolist(),
    "lowest": lambda c, ev: tuple(
        coincidence.lowest_threshold(c, events=ev, criterion=R)
    ),
    "window": lambda c, ev: tuple(
        coincidence.coincidence_window(c, 0.03, events=ev, criterion=R)
    ),
    "edges": lambda c, ev: tuple(
        coincidence.coincidence_window_edges(c, 0.03, events=ev, criterion=R)
    ),
}


@pytest.mark.parametrize("name", SEARCHES_OF_A_SOURCE)
def test_a_source_with_one_site_named_twice_is_the_plain_source(name):
    # the Two raised "unknown stimType 'EPSGbilateral'": the stimulus was
    # chosen before the equal sites became one
    search = SEARCHES_OF_A_SOURCE[name]
    assert search(T, TWICE) == search(T, PS())
    if name == "threshold":
        assert search(T, PS()) == pytest.approx(48.261543, abs=2e-6)


def test_one_site_named_twice_is_one_site_in_a_multi_too():
    th = coincidence.coincident_threshold
    cell = Multi(node=2)
    plain = th(cell, 0.0, events=PS(), criterion=R)
    assert th(cell, 0.0, events=TWICE, criterion=R) == plain  # to the bit
    assert plain == pytest.approx(50.479842, abs=2e-6)
    assert th(cell, 0.0, events=PS(node=2, node2=2), criterion=R) == th(
        cell, 0.0, events=PS(node=2), criterion=R
    )
    ref = coincidence._reference
    assert ref("multi", TWICE) == ref("multi", PS()) == (*PLAIN, None)
    assert ref("two", TWICE) == ref("two", PS()) == (*PLAIN, None)
    assert ref("multi", PS(node=3, node2=3)) == ref("multi", PS(node=3))


@pytest.mark.parametrize("dt", [-0.2, 0.0, 0.1, 1.0])
def test_an_ipsg_of_no_conductance_is_no_part_of_the_reference(dt, cold):
    # at dt = 0.1 the Two's axonal height was 37.2597 for 37.2842 mV: the
    # inert IPSG is one more onset for the solver, and trials beside the
    # criterion went the other way
    ref = coincidence._reference
    inert = INH(dt=dt, g=0.0)
    for model in ("two", "multi"):
        for pair in (PS(), PS(node=2), PS(start=1.0), PS(node=1, node2=2)):
            with_it = dataclasses.replace(pair, inh=inert)
            assert ref(model, with_it) == ref(model, pair)
    cell = models._resolve(T)
    axonal = coincidence._resolve_criterion(R, cell, source=PS(node=2))
    assert axonal == pytest.approx(0.5 * 37.284234, abs=1e-6)
    assert (
        coincidence._resolve_criterion(R, cell, source=PS(node=2, inh=inert))
        == axonal
    )


def test_a_pre_pulse_of_no_conductance_is_no_part_of_the_reference():
    ref = coincidence._reference
    for model in ("two", "multi"):
        for pair in (PS(start=2.0), PS(start=2.0, node=2)):
            for pre in (((-1.0, 0.0),), ((-0.5, 0.0), (-1.0, 0.0))):
                assert ref(model, dataclasses.replace(pair, pre=pre)) == ref(
                    model, pair
                )
        # one that drives stays, with the inert one beside it gone
        real = PS(start=2.0, pre=((-1.0, 0.0), (-0.5, 20.0)))
        assert ref(model, real).source.pre == ((-0.5, 20.0),)
    # the order of a Two's sites is free again once no pre-pulse drives
    assert ref(
        "two", PS(start=2.0, node=2, node2=1, pre=((-1.0, 0.0),))
    ) == ref("two", PS(start=2.0, node=1, node2=2))


def test_an_inert_ipsg_leaves_the_multis_threshold_at_the_plain_one():
    th = coincidence.coincident_threshold
    plain = th(M, 0.0, events=PS(start=1.0), criterion=R)
    assert plain == pytest.approx(49.245700, abs=2e-6)
    # coincident with the pair's first EPSG it adds no onset: to the bit
    assert (
        th(M, 0.0, events=PS(start=1.0, inh=INH(g=0.0)), criterion=R) == plain
    )
    # at another time the runs themselves stop at one more onset; the
    # reference is the same, and the answer moves in its last digits only
    late = th(M, 0.0, events=PS(start=1.0, inh=INH(dt=0.3, g=0.0)), criterion=R)
    assert late == pytest.approx(plain, rel=2e-6)


LOUD = PS(start=2.0, pre=((-1.0, 130.0),))  # the pre-pulse fires the Two alone


@pytest.mark.parametrize(
    ("name", "call"),
    [
        ("curve", r"coincidence\.coincident_threshold_curve\(Two\(v0=-68\.0, "
         r"node=3\), delays=\[0\.0, 0\.1\], events=<a PairSource>, "
         r"criterion=coincidence\.Relative\(0\.5\)\)"),
        ("probability", r"coincidence\.spike_probability\(Two\(v0=-68\.0, "
         r"node=3\), delays=\[0\.0\], amp=50\.0, n_trials=8, "
         r"events=<a PairSource>, criterion=coincidence\.Relative\(0\.5\)\)"),
    ],
)  # fmt: skip
def test_a_reference_that_fires_alone_names_the_call_that_was_made(name, call):
    with pytest.raises(
        coincidence._bisect.FiresWithoutInputError, match=call
    ) as e:
        SEARCHES_OF_A_SOURCE[name](T, LOUD)
    assert "coincidence.coincident_threshold(" not in str(e.value)
    assert "a pre-pulse of 130 nS at -1 ms" in str(e.value)


# numbers of the PR text's tables that had no test


def jittered(node, g, tau=TAU, n=12):
    """The table's 12 jittered pairs."""
    rng = np.random.default_rng(3)
    return [
        tuple(
            EV(5.0 + abs(rng.normal(0, 0.1)), node, g * rng.normal(1, 0.1), tau)
            for _ in range(2)
        )
        for _ in range(n)
    ]


def test_the_twelve_jittered_pairs_at_compartment_3():
    lists = jittered(3, 7.0)
    now = coincidence.spiking_trials(M, lists, criterion=R, workers=1)
    assert now.sum() == 12
    old = 0.5 * coincidence.axon_spike_height(M)  # the reference before #428
    before = coincidence.spiking_trials(M, lists, criterion=old, workers=1)
    assert before.sum() == 4


def test_the_height_of_a_dendritic_pair():
    cell = Multi(morph=multi.with_dendrites())
    assert coincidence.axon_spike_height(cell) == pytest.approx(
        36.114, abs=1e-3
    )
    ref = coincidence._reference(
        "multi", coincidence._drive_pair({"nodes": (46, 51)})
    )
    assert (ref.node, ref.node2) == (46, 51)
    assert 2 * coincidence._resolve_criterion(
        R,
        models._resolve(cell),
        source=coincidence._drive_pair({"nodes": (46, 51)}),
    ) == pytest.approx(35.974, abs=1e-3)


def test_an_explicit_axonal_site_with_events_on_a_two():
    th = coincidence.coincident_threshold
    assert th(T, 0.0, events=PS(), input_node=2, criterion=R) == pytest.approx(
        48.2554, abs=1e-4
    )


# --- a NumPy number as the fraction (#343) ------------------------------------


def by_function(delay, amp):
    return (EV(5.0, 1, amp), EV(5.0 + delay, 1, amp))


# searches in Rust alone, and those over a Python function
FOUND = {
    "threshold": lambda q: coincidence.coincident_threshold(
        T, 0.1, criterion=q
    ),
    "threshold of a list": lambda q: coincidence.coincident_threshold(
        T, events=(EV(5.0),) * 2, criterion=q
    ),
    # the first peaks are so low that peak / criterion underflows a float16
    "threshold from a low guess": lambda q: coincidence.coincident_threshold(
        T, events=(EV(5.0),) * 2, criterion=q, guess=1e-3
    ),
    "threshold, multi": lambda q: coincidence.coincident_threshold(
        M, events=by_function, criterion=q
    ),
    "rheobase": lambda q: somatic.rheobase_current(T, criterion=q),
    "rheobase of a source": lambda q: somatic.rheobase_current(
        T, events=by_function, criterion=q
    ),
    "window": lambda q: coincidence.coincidence_window(T, 0.2, criterion=q),
    "edges of a source": lambda q: coincidence.coincidence_window_edges(
        T, 0.05, events=by_function, criterion=q
    ),
    "criterion": lambda q: coincidence.spike_criterion(T, q),
}


class Derived(coincidence.Relative):
    """Of a caller's class: its fraction is read where 1.x read it."""


@pytest.mark.parametrize("under", ["ignore", "raise"])
@pytest.mark.parametrize("kind", [coincidence.Relative, Derived])
@pytest.mark.parametrize("find", FOUND)
def test_a_numpy_fraction_gives_the_plain_floats_result(find, kind, under):
    """np.float16(0.5) * height rounded the criterion to 11 bits."""
    plain = FOUND[find](kind(0.5))
    for number in (np.float16, np.float32, np.float64):
        for fraction in (number(0.5), np.array(0.5, dtype=number)):
            with np.errstate(under=under):
                got = FOUND[find](kind(fraction))
            # to the bit, and of the same type
            assert repr(got) == repr(plain), repr(fraction)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("form", [np.array, np.ma.array])
def test_only_an_exact_array_of_no_dimension_is_a_float(form, dtype):
    """A masked array may hide its number: it is left as it is."""
    fraction = form(0.5, dtype=dtype)
    got = coincidence._double(fraction)
    if form is np.array:
        assert type(got) is float and got == 0.5
    else:
        assert got is fraction
    for other in (np.array([0.5], dtype=dtype), np.array("0.5"), "0.5"):
        assert coincidence._double(other) is other


def test_a_ceiling_is_met_by_a_fraction_in_an_array():
    """In float16 the criterion was too high for this ceiling: inf."""
    for fraction in (0.5, np.array(0.5, dtype=np.float16)):
        found = somatic.rheobase_current(
            M,
            events=(EV(5.0),) * 2,
            ceiling=48.8052,
            criterion=coincidence.Relative(fraction),
        )
        assert found == pytest.approx(48.8052, abs=1e-4)
