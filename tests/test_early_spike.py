"""A search raises if the cell fires before its input starts (#280).

Every probe of a search shares one run of the stretch before the input, and
no probe's spike test looks at that stretch. A search on a cell that fires
there used to return a threshold for the cell as that spike had left it.
"""

import pickle

import numpy as np
import pytest

from msoaxon import (
    _bisect,
    _fast,
    _solve,
    coincidence,
    models,
    multi,
    resonance,
    somatic,
    synaptic,
    threshold,
)

# the case of #280: axon - soma reaches 108.7 mV at 1 ms, the input is at 5
EARLY = models.Multi(v0=-63.0, node=10, model_type="active-sodium")
# no KLT, rest not rebalanced: 34.7 mV at 1 ms (what the hint warns of)
NO_KLT = {"soma_klt_scale": 0.0, "ais_klt_scale": 0.0}
# a fixed pair, and a source that is no synaptic.PairSource: searched from
# Python
EVENTS = (synaptic.Event(5.0, 1, 1.0), synaptic.Event(5.1, 1, 1.0))


def _source(delay, amp):
    return (
        synaptic.Event(5.0, 1, amp),
        synaptic.Event(5.0 + abs(delay), 1, amp),
    )


SEARCHES = {
    "rheobase": somatic.rheobase_current,
    "rheobase, events": lambda c: somatic.rheobase_current(c, events=EVENTS),
    "threshold": lambda c: coincidence.coincident_threshold(c, 0.1),
    "threshold, events": lambda c: coincidence.coincident_threshold(
        c, events=EVENTS
    ),
    "threshold, PairSource": lambda c: coincidence.coincident_threshold(
        c, 0.1, events=synaptic.PairSource()
    ),
    "window": lambda c: coincidence.coincidence_window(c, 0.03),
    "window, threshold0": lambda c: coincidence.coincidence_window(
        c, 0.03, threshold0=60.0
    ),
    "edges": lambda c: coincidence.coincidence_window_edges(
        c, 0.03, events=_source
    ),
    "edges, reference": lambda c: coincidence.coincidence_window_edges(
        c, 0.03, events=_source, reference=(0.0, 60.0)
    ),
    "lowest": lambda c: coincidence.lowest_threshold(c, events=_source),
    "spike height": coincidence.axon_spike_height,
    "curve": lambda c: coincidence.coincident_threshold_curve(
        c, [0.0, 0.1], workers=1
    ),
    "sine": lambda c: resonance.sine_threshold_current(c, 300.0),
    "EPSG train": lambda c: resonance.epsg_train_threshold_conductance(
        c, 300.0
    ),
}


@pytest.mark.parametrize("name", SEARCHES)
def test_a_search_raises_if_the_cell_fires_before_the_input(name):
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"before the input starts, at t = 5 ms, axon - soma has already "
        r"reached 108\.\d mV \(the criterion is 10 mV\)",
    ):
        SEARCHES[name](EARLY)


def test_the_halving_search_raises_too():
    kw = {"mem": multi.membrane(-68.0, **NO_KLT)}
    task = ("multi", "EPSGpair", 1, 3, 10.0, 150.0, 1.0, 0.04, kw)
    with pytest.raises(_bisect.FiresWithoutInputError, match="at t = 5 ms"):
        threshold._point(task)


def test_single_runs_and_trials_do_not_raise():
    """They report the run: no spike after the onset, and the peak it had."""
    cell = models.Multi(v0=-55.0)  # 6.5 mV before the input
    got = somatic.step_response(cell, 0.0, criterion=6.0)
    assert not got.spiked
    assert got.peak == pytest.approx(6.5, abs=0.05)
    assert not somatic.step_fires(cell, 0.0, criterion=6.0)
    site = ("EPSGpair", 1, None)
    run = (3, -55.0, synaptic.EPSG_TAU, site, {}, 6.0)
    trials = [(1.0, 5.0, 5.1), (1.0, 6.0, 5.5)]
    assert coincidence._trial_chunk(("multi", trials, *run)) == [False, False]
    lists = [[synaptic.Event(5.0, 1, 1.0)]]
    hits = coincidence.spiking_trials(cell, lists, workers=1, criterion=6.0)
    assert not hits.any()


def test_the_criterion_decides_what_counts_as_an_early_spike():
    """The default cell settles by a fraction of a mV, as any other may."""
    # the far axon rises 2.0 mV before the input, 6.4 mV more than the soma,
    # and the cell's node 0.2 mV: every compartment counts, by its own rise
    # and by its rise over the soma (#430). Until then the cell here was
    # Multi(v0=-55.0), 6.5 mV at its node, whose far axon fires a spike at
    # the start: every search refuses it now
    cell = models.Multi(v0=-63.0)
    assert np.isfinite(coincidence.coincident_threshold(cell, rel_tol=0.01))
    assert np.isfinite(coincidence.coincident_threshold(cell, criterion=6.0))
    with pytest.raises(
        _bisect.FiresWithoutInputError, match="compartment 45 .* stood 2.03"
    ):
        coincidence.coincident_threshold(cell, criterion=1.5)
    with pytest.raises(_bisect.FiresWithoutInputError, match="grown by 112.4"):
        coincidence.coincident_threshold(models.Multi(v0=-55.0))


@pytest.mark.parametrize("events", [None, synaptic.PairSource()])
def test_the_cell_is_checked_once_not_per_probe(events, monkeypatch):
    checks, prefixes = [], []
    check, prefix = _bisect.check_quiet_prefix, _fast.Native.quiet_prefix
    monkeypatch.setattr(
        _bisect,
        "check_quiet_prefix",
        lambda *a: (checks.append(a), check(*a))[1],
    )
    monkeypatch.setattr(
        _fast.Native,
        "quiet_prefix",
        lambda *a: (prefixes.append(1), prefix(*a))[1],
    )
    coincidence.coincident_threshold(models.Two(), 0.1, events=events)
    assert len(checks) == 1
    assert checks[0][1:] == (10.0, 5.0, None)  # a Two: only its node
    assert len(prefixes) == 1  # no probe comes back to Python


@pytest.mark.parametrize("search", ["threshold", "rheobase"])
def test_a_source_is_asked_only_for_the_searchs_amplitudes(search):
    """Not for an amplitude of 1, which this source refuses."""
    asked = []

    def source(delay, amp):  # noqa: ARG001
        asked.append(amp)
        if amp > 0.5:
            raise ValueError(f"{amp} is out of range")
        return (synaptic.Event(5.0, 1, 400.0 * amp),)

    cell = models.Two()
    if search == "threshold":
        got = coincidence.coincident_threshold(
            cell, events=source, guess=0.2, ceiling=0.5, rel_tol=1e-3
        )
    else:
        got = somatic.rheobase_current(
            cell, events=source, guess=0.45, rel_tol=1e-3
        )
    assert got == pytest.approx(0.2388, abs=1e-3)
    assert asked[0] == (0.2 if search == "threshold" else 0.45)


def _late(delay, amp):  # noqa: ARG001
    """One EPSG: at 0 for an amplitude of 1 or above 100, else at 5 ms."""
    return (synaptic.Event(0.0 if amp == 1 or amp > 100 else 5.0, 1, amp),)


@pytest.mark.parametrize(
    ("guess", "text"),
    [(50.0, "at t = 5 ms"), (150.0, r"with no input \(x = 0")],
)
def test_every_onset_a_search_meets_is_checked(guess, text):
    """The first probe at 150 nS has no stretch; a later one has.

    From 150 nS the next probe is the one at zero. It keeps the stretch of
    the guess (none) and is refused as the run at zero that it is, which
    fires; it used to be refused by its own listed onset, at 5 ms (third
    review of #468: what is left of a list at zero sets no stretch).
    """
    cell = models.Multi(membrane=NO_KLT)
    for search in (
        lambda: coincidence.coincident_threshold(
            cell, events=_late, guess=guess
        ),
        lambda: somatic.rheobase_current(cell, events=_late, guess=guess),
    ):
        with pytest.raises(_bisect.FiresWithoutInputError, match=text):
            search()


# third review of #468: a Multi off its rest, whose start crosses the
# criterion in the far axon at 0.4 ms and not at its node
OFF_REST = models.Multi(v0=-60.0)


def _moving(delay, g):  # noqa: ARG001
    """One EPSG: at 0.1 ms above 100 nS and at zero, else at 5 ms."""
    return (synaptic.Event(0.1 if g > 100 or g == 0 else 5.0, 1, g),)


def _padded(delay, g):
    """_moving behind an event of no conductance at 0."""
    return (synaptic.Event(0.0, 1, 0.0), *_moving(delay, g))


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("source", [_moving, _padded])
@pytest.mark.parametrize("guess", [50.0, 150.0])
def test_an_inert_event_does_not_hide_a_moving_onset(source, guess):
    # padded, from 150 nS, returned 93.498 nS and 93.495: the stretch kept
    # was the guess's 0.1 ms, and the check of each onset took the first
    # event listed, the inert one at 0
    for search in (
        lambda: coincidence.coincident_threshold(
            OFF_REST, events=source, guess=guess
        ),
        lambda: somatic.rheobase_current(OFF_REST, events=source, guess=guess),
    ):
        with pytest.raises(
            _bisect.FiresWithoutInputError,
            match="at t = 5 ms, compartment 45 has already crossed",
        ):
            search()


_INHIBITED = synaptic.PairSource(
    start=0.1, inh=synaptic.Inhibition(dt=1.0, g=1.0)
)


def _exact(delay, g):
    return _INHIBITED(delay, g)


def _compact(delay, g):
    """_INHIBITED without its events of no conductance (at zero: the IPSG)."""
    return tuple(e for e in _INHIBITED(delay, g) if e.g != 0)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("guess", [10.0, 50.0])
def test_a_source_that_drops_inert_events_agrees_at_any_guess(guess):
    # compact raised from a guess that fires: at zero it lists the IPSG at
    # 1.1 ms alone, and that stretch shows the start's crossing
    want = coincidence.coincident_threshold(
        OFF_REST, 0.1, events=_INHIBITED, guess=guess
    )
    for source in (_exact, _compact):
        got = coincidence.coincident_threshold(
            OFF_REST, 0.1, events=source, guess=guess
        )
        assert got == want
    assert want == pytest.approx(37.55, abs=2e-3)
    rheobase = [
        somatic.rheobase_current(OFF_REST, events=source, guess=guess)
        for source in (_INHIBITED, _exact, _compact)
    ]
    assert rheobase[0] == rheobase[1] == rheobase[2]
    assert rheobase[0] == pytest.approx(34.125, abs=2e-3)


def test_a_window_checks_each_delays_onset():
    """The edges were nan: the cell fires before delay 0, not before -0.5."""
    with pytest.raises(_bisect.FiresWithoutInputError, match="at t = 1 ms"):
        coincidence.coincidence_window_edges(
            EARLY,
            0.03,
            events=synaptic.PairSource(start=1.0),
            reference=(-0.5, 50.0),
            max_delay=0.5,
        )


def test_the_error_survives_a_worker_process():
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        _bisect.check_quiet_prefix(12.0, 10.0, 5.0)
    again = pickle.loads(pickle.dumps(err.value))  # noqa: S301
    assert type(again) is _bisect.FiresWithoutInputError
    assert str(again) == str(err.value)
    assert "rebalance_rest" in str(again)
    _bisect.check_quiet_prefix(9.99, 10.0, 5.0)
    _bisect.check_quiet_prefix(-np.inf, 10.0, 5.0)  # no stretch to look at


def test_a_delay_only_the_grid_tries_is_checked(monkeypatch):
    """lowest_threshold's extra probes skipped the check (#300)."""

    def events(delay, amp):
        if delay == 0.5:  # late and tiny: only the cell's own spike is left
            return (synaptic.Event(5.0, 1, amp * 1e-3),)
        return (synaptic.ipsg(0.0, 100.0, 3), synaptic.Event(5.0, 1, amp))

    # a threshold for every delay: only the probes run
    monkeypatch.setattr(coincidence, "_threshold", lambda *a, **kw: 106.3)
    monkeypatch.setattr(coincidence, "GRID_DELAYS", 3)
    with pytest.raises(_bisect.FiresWithoutInputError):
        coincidence.lowest_threshold(
            models.Multi(v0=-55.0), events=events, criterion=6.0, rel_tol=0.01
        )


# fourth review of #468: the watched node crosses the criterion once, at
# 1.27 ms, with no input: after the protocol's stretch (0.1 ms) and before
# what a probe at zero still lists
EDGE = models.Multi(-62.5, morph=multi.with_axon(ais_length=50.0))
_EDGE_PAIR = synaptic.PairSource(
    start=0.1, inh=synaptic.Inhibition(dt=2.0, g=1.0)
)


def _edge_exact(delay, g):
    return _EDGE_PAIR(delay, g)


def _edge_compact(delay, g):
    """At zero: the IPSG at 2.1 ms alone."""
    return tuple(e for e in _EDGE_PAIR(delay, g) if e.g != 0)


def _edge_marked(delay, g):
    return (synaptic.Event(0.1, 1, 0.0), *_edge_compact(delay, g))


def _edge_gap(delay, g):  # noqa: ARG001
    """#280's source for this cell: at zero one inert event, at 5 ms."""
    if g == 0:
        return (synaptic.Event(5.0, 1, 0.0),)
    return (synaptic.Event(0.1, 1, g),)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize(
    "source", [_EDGE_PAIR, _edge_exact, _edge_compact, _edge_marked, _edge_gap]
)
@pytest.mark.parametrize("guess", [40.0, 50.0])
def test_a_crossing_between_the_stretch_and_the_first_listed_event(
    source, guess
):
    # compact returned 17.360254 nS and 17.359669: the probe at zero ran
    # its quiet prefix to 2.1 ms, checked the stretch to 0.1 ms, and watched
    # for a spike from 2.1 ms on only
    for search in (coincidence.coincident_threshold, somatic.rheobase_current):
        with pytest.raises(
            _bisect.FiresWithoutInputError, match=r"with no input \(x = 0"
        ):
            search(EDGE, events=source, guess=guess)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_the_same_crossing_in_the_default_morphology():
    pair = synaptic.PairSource(
        start=0.1, inh=synaptic.Inhibition(dt=1.0, g=1.0)
    )

    def compact(delay, g):
        return tuple(e for e in pair(delay, g) if e.g != 0)

    cell = models.Multi(-62.0)
    for source in (pair, compact):
        for search in (
            coincidence.coincident_threshold,
            somatic.rheobase_current,
        ):
            with pytest.raises(_bisect.FiresWithoutInputError):
                search(cell, events=source, guess=50.0, criterion=4.65)


def test_the_watched_node_is_read_from_the_end_of_the_stretch():
    spike = _solve.SpikeStop(axon_col=2, factor=10.0)
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    y = np.zeros((4, 5))
    y[2] = [0.0, 12.0, 4.0, 10.0, 3.0]  # axon - soma: the soma stays at 0
    # the crossing at 0.5 ms is the stretch's; the one at 1.5 ms is the run's
    assert _solve._spike_after((t, y), spike, 0.5) == (True, 12.0, 1.5)
    assert _solve._spike_after((t, y), spike, 0.0) == (True, 12.0, 0.5)
    assert _solve._spike_after((t, y), spike, 1.5) is None
