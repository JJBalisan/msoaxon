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

MODES = [
    "exact",
    *(
        pytest.param(
            mode,
            marks=pytest.mark.skipif(
                not _fast.available(), reason="needs the fast extra"
            ),
        )
        for mode in ("fast", "native")
    ),
]
# the case of #280: axon - soma reaches 108.7 mV at 1 ms, the input is at 5
EARLY = models.Multi(v0=-63.0, node=10, model_type="active-sodium")
# no KLT, rest not rebalanced: 34.7 mV at 1 ms (what the hint warns of)
NO_KLT = {"soma_klt_scale": 0.0, "ais_klt_scale": 0.0}
# a fixed pair, and a source that is no synaptic.PairSource: searched from
# Python in every mode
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", SEARCHES)
def test_a_search_raises_if_the_cell_fires_before_the_input(
    name, mode, monkeypatch
):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"before the input starts, at t = 5 ms, axon - soma has already "
        r"reached 108\.\d mV \(the criterion is 10 mV\)",
    ):
        SEARCHES[name](EARLY)


@pytest.mark.parametrize("mode", MODES)
def test_the_halving_search_raises_too(mode, monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    kw = {"mem": multi.membrane(-68.0, **NO_KLT)}
    task = ("multi", "EPSGpair", 1, 3, 10.0, 150.0, 1.0, 0.04, kw)
    with pytest.raises(_bisect.FiresWithoutInputError, match="at t = 5 ms"):
        threshold._point(task)


@pytest.mark.parametrize("mode", MODES)
def test_single_runs_and_trials_do_not_raise(mode, monkeypatch):
    """They report the run: no spike after the onset, and the peak it had."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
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


@pytest.mark.parametrize("mode", MODES)
def test_the_criterion_decides_what_counts_as_an_early_spike(mode, monkeypatch):
    """The default cell settles by a fraction of a mV, as any other may."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
    cell = models.Multi(v0=-55.0)  # 6.5 mV before the input
    assert np.isfinite(coincidence.coincident_threshold(cell, rel_tol=0.01))
    with pytest.raises(_bisect.FiresWithoutInputError, match="reached 6.5"):
        coincidence.coincident_threshold(cell, criterion=6.0)


@pytest.mark.parametrize("events", [None, synaptic.PairSource()])
@pytest.mark.parametrize("mode", MODES)
def test_the_cell_is_checked_once_not_per_probe(mode, events, monkeypatch):
    checks, prefixes = [], []
    check, prefix = _bisect.check_quiet_prefix, _solve._quiet_prefix
    monkeypatch.setenv("MSOAXON_MODE", mode)
    monkeypatch.setattr(
        _bisect,
        "check_quiet_prefix",
        lambda *a: (checks.append(a), check(*a))[1],
    )
    monkeypatch.setattr(
        _solve,
        "_quiet_prefix",
        lambda *a: (prefixes.append(1), prefix(*a))[1],
    )
    coincidence.coincident_threshold(models.Two(), 0.1, events=events)
    assert len(checks) == 1
    assert checks[0][1:] == (10.0, 5.0)
    if mode == "native":  # no probe comes back to Python
        assert len(prefixes) == 1


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("search", ["threshold", "rheobase"])
def test_a_source_is_asked_only_for_the_searchs_amplitudes(
    search, mode, monkeypatch
):
    """Not for an amplitude of 1, which this source refuses."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("guess", [50.0, 150.0])
def test_every_onset_a_search_meets_is_checked(guess, mode, monkeypatch):
    """The first probe at 150 nS has no stretch; a later one has."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
    cell = models.Multi(membrane=NO_KLT)
    for search in (
        lambda: coincidence.coincident_threshold(
            cell, events=_late, guess=guess
        ),
        lambda: somatic.rheobase_current(cell, events=_late, guess=guess),
    ):
        with pytest.raises(_bisect.FiresWithoutInputError, match="at t = 5 ms"):
            search()


@pytest.mark.parametrize("mode", MODES)
def test_a_window_checks_each_delays_onset(mode, monkeypatch):
    """The edges were nan: the cell fires before delay 0, not before -0.5."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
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


@pytest.mark.parametrize("mode", MODES)
def test_a_delay_only_the_grid_tries_is_checked(mode, monkeypatch):
    """lowest_threshold's extra probes skipped the check (#300)."""
    monkeypatch.setenv("MSOAXON_MODE", mode)

    def events(delay, amp):
        if delay == 0.5:  # late and tiny: only the cell's own spike is left
            return (synaptic.Event(5.0, 1, amp * 1e-3),)
        return (synaptic.ipsg(0.0, 100.0, 3), synaptic.Event(5.0, 1, amp))

    # a threshold for every delay: only the probes run (exact mode is slow)
    monkeypatch.setattr(coincidence, "threshold", lambda *a, **kw: 106.3)
    monkeypatch.setattr(coincidence, "GRID_DELAYS", 3)
    with pytest.raises(_bisect.FiresWithoutInputError):
        coincidence.lowest_threshold(
            models.Multi(v0=-55.0), events=events, criterion=6.0, rel_tol=0.01
        )
