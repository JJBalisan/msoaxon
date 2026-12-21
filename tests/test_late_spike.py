"""A search finds a spike that comes long after the input (#363).

Near an unstable rest a cell can hesitate for milliseconds before it fires. The
searches used to stop a run once every voltage fell after the input, so they
called it silent and gave a threshold that is too high: 0.03% for the sine
here, 4% for the pair of the two compartments. Complete runs decide.
"""

import functools

import pytest

from msoaxon import (
    Event,
    Multi,
    SynParams,
    Two,
    _dispatch,
    _fast,
    coincidence,
    resonance,
    run,
    somatic,
    threshold,
)

OFF = 3e-4  # how far either side of a threshold, found to 1e-4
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
WEAK = Two(params={"couple12": 0.1, "couple21": 0.1, "gNa2": 2e4})
LOW_KLT = {
    "rebalance_rest": True,
    "soma_klt_scale": 0.13,
    "ais_klt_scale": 0.13,
}
F, DUR = 390.9620769881752, 21.480811890016696


def pair(amp, delay=0.0):
    them = Event(5.0, 1, amp), Event(5.0 + delay, 1, amp)
    return "Events", 0.0, 0.0, 1.0, 20.0, SynParams(t_end=20.0, events=them)


def sine(amp):
    t_end = 5.0 + DUR + resonance.TAIL
    return "sine", 5.0, 5.0 + DUR, amp, t_end, SynParams(t_end=t_end, f=F)


SINE = functools.partial(resonance.sine_threshold_current, f=F, dur=DUR)
CASES = {
    "sine": (SINE, Two(v0=-63.0, node=6), sine),
    "pair, two": (coincidence.coincident_threshold, WEAK, pair),
    "pair, multi": (
        coincidence.coincident_threshold,
        Multi(-54.17, 9, membrane=LOW_KLT),
        pair,
    ),
}


def crosses(cell, stimulus):
    """When axon - soma first reaches 10 mV in a complete run [ms], or None."""
    *stimulus, syn = stimulus
    t, x = run(cell, *stimulus, syn=syn)
    site = cell.node - 1 if isinstance(cell, Multi) else 1
    above = x[:, site] - x[:, 0] >= 10.0
    return t[above.argmax()] if above.any() else None


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", CASES)
def test_a_threshold_counts_a_late_spike(name, mode, monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    search, cell, at = CASES[name]
    found = search(cell, rel_tol=1e-4)
    late = crosses(cell, at(found * (1 + OFF)))
    assert late is not None
    assert late > (30.0 if at is sine else 12.0)
    assert crosses(cell, at(found * (1 - OFF))) is None


@pytest.mark.parametrize("mode", MODES)
def test_a_window_counts_a_late_spike(mode, monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    found = coincidence.coincidence_window(WEAK, 0.03)
    amp, edge = 1.03 * found.th0, found.width / 2
    late = crosses(WEAK, pair(amp, edge - OFF))
    assert late is not None
    assert late > 12.0
    assert crosses(WEAK, pair(amp, edge + OFF)) is None


@pytest.mark.parametrize("mode", MODES)
def test_the_halving_search_counts_a_late_spike(mode, monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    zoom = 0.01  # [nS]; the last amplitude it tries is this near the threshold
    point = "two", "EPSGpair", 1, WEAK.node, 10.0, 20.0, zoom, 0.04
    found = threshold._point((*point, dict(WEAK.params)))
    late = crosses(WEAK, pair(found + 2 * zoom))
    assert late is not None
    assert late > 12.0
    assert crosses(WEAK, pair(found - 2 * zoom)) is None


@pytest.mark.parametrize("mode", MODES)
def test_a_spike_height_is_kept_for_its_stop_only(mode, monkeypatch):
    """The height is of a run at twice the threshold, which the stop moves."""
    monkeypatch.setenv("MSOAXON_MODE", mode)
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    with monkeypatch.context() as patch:
        patch.setattr(_dispatch, "STOP_WHEN_SETTLED", True)
        stopped = coincidence.axon_spike_height(WEAK)
    found = coincidence.axon_spike_height(WEAK)
    coincidence._HEIGHTS.clear()
    assert found == coincidence.axon_spike_height(WEAK) != stopped


@pytest.mark.parametrize("mode", MODES)
def test_a_trial_counts_a_late_spike(mode, monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", mode)
    amps = (9.0, 9.2, 9.4, 9.7)  # it fires from 9.155 nS
    trials = [(Event(5.0, 1, a), Event(5.0, 1, a)) for a in amps]
    found = coincidence.spiking_trials(WEAK, trials, workers=1)
    assert list(found) == [False, True, True, True]
    for amp, spiked in zip(amps, (0, 1, 1, 1), strict=True):
        pairs = coincidence.spike_probability(
            *(WEAK, [0.0], amp),
            **{"n_trials": 1, "amp_cv": 0.0, "jitter": 0.0, "workers": 1},
        )
        assert pairs == [spiked]
        both = (Event(5.0, 1, 1.0),) * 2
        assert somatic.step_fires(WEAK, amp, events=both) == spiked
