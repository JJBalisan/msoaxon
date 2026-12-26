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
    _dispatch,
    _fast,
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
        c, 0.03, threshold=60.0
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
        lambda *a, **kw: (prefixes.append(1), prefix(*a, **kw))[1],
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


# fifth review of #468: the probe at zero is the run that the list with its
# inert events makes, cut at the end of the protocol's stretch and watched
# from there by the solver's own spike event

RESTS_HIGH = models.Multi(-80.0, node=45, membrane={"rebalance_rest": True})


def _sources(start, dt):
    """A pair with a later IPSG of fixed size, as four sources."""
    pair = synaptic.PairSource(
        start=start, inh=synaptic.Inhibition(dt=dt, g=1.0)
    )

    def exact(delay, g):
        return pair(delay, g)

    def compact(delay, g):
        return tuple(e for e in pair(delay, g) if e.g != 0)

    def marked(delay, g):
        return (synaptic.Event(start, 1, 0.0), *compact(delay, g))

    return pair, exact, compact, marked


def test_a_node_that_rests_above_the_criterion_is_no_crossing():
    # node 45 stands 11.82 mV above the soma and does not move. Read from
    # the samples of the quiet stretch that was a crossing at once, and
    # the source that drops its inert events was refused; the solver's
    # event wants a rising crossing, and the three others were searched
    pair, exact, compact, marked = _sources(0.0, 2.0)
    for search, value in (
        (coincidence.coincident_threshold, 3.618469),
        (somatic.rheobase_current, 3.618431),
    ):
        want = search(RESTS_HIGH, events=exact, guess=50.0)
        assert want == pytest.approx(value, abs=2e-6)
        for source in (pair, compact, marked):
            got = search(RESTS_HIGH, events=source, guess=50.0)
            if source is pair:  # in Rust: the same search to its tolerance
                assert got == pytest.approx(want, rel=2e-4)
            else:
                assert got == want  # the same runs, to the bit


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_a_crossing_at_the_criterion_itself_is_read_on_one_grid():
    # the node peaks at 10.79482 mV at 1.27 ms. A criterion of 10.7948 was
    # passed on the samples of a quiet prefix to 2.1 ms (10.794819) and not
    # on those of the run cut at 0.1 ms (10.794781): now both are that run
    _, exact, compact, marked = _sources(0.1, 2.0)
    for search in (coincidence.coincident_threshold, somatic.rheobase_current):
        want = search(EDGE, events=exact, guess=50.0, criterion=10.7948)
        assert 17.0 < want < 18.0
        for source in (compact, marked):
            assert (
                search(EDGE, events=source, guess=50.0, criterion=10.7948)
                == want
            )


# sixth review of #468: with two excitatory onsets the dropping source's
# probe at zero had the first back as a breakpoint and not the second, so
# its steps differed from the full list's (the node peaked at 9.99999785
# against 10.00046517 mV) and it alone was searched: 23.057696 nS

TWO_ONSETS = models.Multi(-62.5, morph=multi.with_axon(ais_length=45.73))


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_the_probe_at_zero_keeps_every_onset_of_the_protocol():
    pair, exact, compact, marked = _sources(0.04, 2.0)
    for source in (pair, exact, compact, marked):
        with pytest.raises(_bisect.FiresWithoutInputError):
            coincidence.coincident_threshold(
                TWO_ONSETS, 0.2, events=source, guess=50.0
            )

        def at_delay(delay, g, source=source):  # noqa: ARG001
            return source(0.2, g)

        with pytest.raises(_bisect.FiresWithoutInputError):
            somatic.rheobase_current(TWO_ONSETS, events=at_delay, guess=50.0)


def _nothing_at_zero(delay, g):
    if not g:
        return ()
    return (synaptic.Event(5.0, 1, g), synaptic.Event(5.0 + delay, 1, g))


def _silent_at_zero(delay, g):
    return (synaptic.Event(5.0, 1, g), synaptic.Event(5.0 + delay, 1, g))


def test_a_source_that_gives_no_event_at_zero_is_searched_by_both():
    # seventh review of #468: the event rheobase checked the empty list of
    # the probe at zero before the protocol's events were back in it
    cell = models.Multi()
    for search, value in (
        (coincidence.coincident_threshold, 48.005992),
        (somatic.rheobase_current, 48.005980),
    ):
        want = search(cell, events=_silent_at_zero, guess=150.0)
        assert want == pytest.approx(value, abs=2e-6)
        assert search(cell, events=_nothing_at_zero, guess=150.0) == want


def test_an_empty_list_with_no_protocol_is_refused_as_before():
    def never(delay, g):  # noqa: ARG001
        return ()

    for search in (coincidence.coincident_threshold, somatic.rheobase_current):
        with pytest.raises(ValueError, match="at least one Event"):
            search(models.Multi(), events=never, guess=150.0)
    with pytest.raises(ValueError, match="at least one Event"):
        somatic.step_response(models.Multi(), 0.0, events=_nothing_at_zero)
    for search in (coincidence.coincident_threshold, somatic.rheobase_current):
        with pytest.raises(ValueError, match="at least one Event"):
            search(models.Two(), events=_nothing_at_zero, guess=150.0)


def test_the_probe_at_zero_has_the_protocols_events_at_no_conductance():
    _, exact, compact, _ = _sources(0.04, 2.0)
    stretch = _dispatch.Stretch()
    assert stretch.of(compact(0.2, 0.0), 0.0, 100.0) is True  # none yet
    assert stretch.of(compact(0.2, 50.0), 50.0, 100.0) == 0.04
    kept = stretch.of(compact(0.2, 0.0), 0.0, 100.0)
    assert type(kept) is _dispatch.Kept
    assert kept == 0.04
    assert [(e.t, e.g, e.tau) for e in kept.inert] == [
        (e.t, 0.0, e.tau) for e in exact(0.2, 50.0)
    ]
    # a later probe that is not at zero does not change the protocol
    assert type(stretch.of(compact(0.3, 60.0), 60.0, 100.0)) is float
    assert stretch.of(compact(0.2, 0.0), 0.0, 100.0).inert == kept.inert


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("cell", [EDGE, TWO_ONSETS, RESTS_HIGH, models.Multi()])
@pytest.mark.parametrize("start", [0.0, 0.04, 0.1])
@pytest.mark.parametrize("delay", [0.0, 0.2, 0.4])
def test_the_probe_at_zero_is_the_run_of_the_list_with_its_inert_events(
    cell, start, delay
):
    _, exact, compact, _ = _sources(start, 2.0)
    stretch = _dispatch.Stretch()
    stretch.of(exact(delay, 50.0), 50.0, coincidence.T_END)
    assert stretch.until == start
    runs = []
    for source in (exact, compact):
        syn = synaptic.event_syn(source, delay, 0.0, coincidence.T_END)
        until = stretch.of(syn.events, 0.0, coincidence.T_END)
        try:
            runs.append(
                _dispatch.response(
                    cell,
                    "Events",
                    0.0,
                    0.0,
                    1.0,
                    coincidence.T_END,
                    syn=syn,
                    factor=10.0,
                    check_quiet=until,
                )  # fmt: skip
            )
        except _bisect.FiresWithoutInputError as e:
            # the node's own check, on the stretch before the input: the
            # cell whose node rests 11.82 mV above its soma (as on main)
            runs.append(str(e))
    assert runs[0] == runs[1]  # spiked and peak, to the bit
    assert isinstance(runs[0], str) == (cell is RESTS_HIGH and start > 0)
