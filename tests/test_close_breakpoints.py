"""Native runs whose breakpoints nearly coincide.

diffsol cannot step to a stop time within 100 eps (|t| + |h|) of the
current one, 1e-13 ms at t = 5, and two onsets can be closer than that
(coincidence.best_delay's minimiser tries such delays). Such a segment is
one Euler step in Rust (integrate.rs, Eqn::short_step); these runs raised
RuntimeError before. The breakpoints are Python's in either mode.
"""

import numpy as np
import pytest
import test_golden

import msoaxon
from msoaxon import _fast, coincidence, multi, synaptic, two

pytestmark = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)

T_END = 12.0
AXON = {multi.mso_axon: 2, two.two_cpt: 1}  # node 3's column
PAIR = synaptic.PairSource()
# one ulp at 5 ms, the gap the bug was found at, and either side of the limit
GAPS = (1e-15, 1e-14, 9.3e-14, 1.2e-13, 3e-13)


@pytest.fixture(autouse=True)
def _no_drift_warning(monkeypatch):
    monkeypatch.setitem(_fast._STATE, "warned_native", True)


def run(model, stim, start, stop, mode, amp=100.0):
    """(t, x) of a pair of EPSGs, as EPSGpair or as two Events."""
    syn = synaptic.SynParams(t_end=T_END)
    if stim == "Events":
        ev = (synaptic.Event(start, 1, amp), synaptic.Event(stop, 1, amp))
        syn, amp = synaptic.SynParams(t_end=T_END, events=ev), 1.0
    return model(
        stim, start, stop, amp, 3, "active-full", T_END, -68.0, 1, syn,
        mode=mode,
    )  # fmt: skip


def assert_native_is_exact(model, stim, start, stop):
    t, x = run(model, stim, start, stop, "native")
    assert np.all(np.diff(t) > 0) and t[-1] == T_END
    assert {s for s in (start, stop) if 0 < s < T_END} <= set(t)
    t_exact, x_exact = run(model, stim, start, stop, "exact")
    times = [s for s in test_golden.TIMES if s <= T_END]
    for col in (0, AXON[model]):
        np.testing.assert_allclose(
            np.interp(times, t, x[:, col]),
            np.interp(times, t_exact, x_exact[:, col]),
            **test_golden.TOLERANCE,
        )


@pytest.mark.parametrize("model", AXON)
@pytest.mark.parametrize("stim", ["EPSGpair", "Events"])
@pytest.mark.parametrize("gap", GAPS)
def test_onsets_that_nearly_coincide(model, stim, gap):
    assert_native_is_exact(model, stim, 5.0, 5.0 + gap)


@pytest.mark.parametrize("model", AXON)
@pytest.mark.parametrize(
    ("start", "stop"),
    [
        (1e-20, 5.0),  # the quiet prefix [0, 1e-20]
        (5.0, np.nextafter(T_END, 0.0)),  # the last segment
    ],
)
def test_a_first_or_last_segment_too_short_to_step(model, start, stop):
    assert_native_is_exact(model, "EPSGpair", start, stop)


@pytest.mark.parametrize("cell", [msoaxon.Multi(), msoaxon.Two()])
def test_the_searches_and_trials_run_at_such_a_gap(cell):
    gap = 5e-14
    th0 = coincidence.coincident_threshold(cell)
    for events in (None, PAIR):  # an EPSG pair's search, an event source's
        th = coincidence.coincident_threshold(cell, gap, events=events)
        assert th == pytest.approx(th0, rel=2e-4)
    # the delay search: the input at 3% above still spikes at max_delay
    window = coincidence.coincidence_window(
        cell, 0.03, threshold0=th0, max_delay=gap
    )
    assert np.isnan(window.width)
    for events in (None, PAIR):  # pair trials, then event trials
        got = [
            coincidence.spike_probability(
                cell,
                [gap],
                scale * th0,
                n_trials=2,
                amp_cv=0.0,
                jitter=0.0,
                workers=1,
                events=events,
            )[0]
            for scale in (0.9, 1.1)
        ]
        assert got == [0.0, 1.0]
