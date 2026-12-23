"""A Relative criterion's reference spike follows the call (#428).

Relative(f) is a fraction of the spike of an EPSG pair. Up to 2.0 that pair
had the call's epsg_tau and sites whatever the call drove the cell with: an
event source with other time constants or compartments, inhibition, a
pre-pulse, event lists or a fibre drive were measured against the spike of
a pair they were not. Now the reference is the call's own pair. With the
default time constants and sites and no inhibition or pre-pulse it is the
plain pair it always was.
"""

import numpy as np
import pytest

from msoaxon import Multi, Two, _dispatch, coincidence, models, synaptic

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

    def source_height(cell, source):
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
    # the call names the pair itself: that setting is the call's, as in 2.0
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
    assert got == pytest.approx(3.4547, abs=5e-4)  # 6.9513 nS up to 2.0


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


def test_lists_at_the_twos_axon_are_measured_against_a_spike_from_there():
    now = coincidence.spike_criterion(T, R, input_node=2)
    old = coincidence.spike_criterion(T, R)
    assert now > 1.4 * old  # 28.33 mV and 19.02 mV
    trial = [(EV(5.0, 2, 6.6), EV(5.0, 2, 6.6))]
    assert coincidence.spiking_trials(T, trial, criterion=old, workers=1)[0]
    assert not coincidence.spiking_trials(T, trial, criterion=R, workers=1)[0]
    assert not coincidence.spiking_trials(T, trial, criterion=now, workers=1)[0]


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


def test_the_two_has_one_site_for_a_pair():
    events = [EV(5.0, 1, 3.0), EV(5.2, 2, 2.0), EV(5.2, 3, 2.0)]
    # compartments 2 and 3 are both its axon, which so receives the most
    assert coincidence._events_pair(events, "two") == (TAU, 2, None)
    assert coincidence._events_pair(events[:2], "two") == (TAU, 1, None)
    ref = coincidence._reference("two", PS(node=1, node2=2))
    assert (ref.stim, ref.node, ref.node2) == ("EPSGpair", 1, None)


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
