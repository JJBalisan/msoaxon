"""The settings of a search reach its runs, by whole runs (#342).

Four faults of the crate were seen only by comparison with the same code in
Python, which 2.0.0 removes: R06, R13, R15 and R23 of the test review. Here
the answer comes from whole runs or from how the input is made.
"""

import numpy as np
import pytest
from scipy import special

from msoaxon import (
    Event,
    Multi,
    SynParams,
    Two,
    coincidence,
    initiation,
    multi,
    resonance,
    run,
    somatic,
    synaptic,
    threshold,
)

pytestmark = pytest.mark.usefixtures("native")  # the crate's searches
START, T_END = synaptic.T0, coincidence.T_END


def fires(cell, *args, **kw):
    t, x = run(cell, *args, **kw)
    site = cell.node - 1 if isinstance(cell, Multi) else 1
    return (x[:, site] - x[:, 0]).max() >= 10.0


def pair_fires(cell, amp, delay):
    events = Event(START, 1, amp), Event(START + delay, 1, amp)
    syn = SynParams(t_end=T_END, events=events)
    return fires(cell, "Events", 0.0, 0.0, 1.0, T_END, syn=syn)


def test_a_search_takes_steps_as_long_as_a_run_does():  # R06
    # at so coarse a tolerance only the largest step, 0.1 ms, keeps the error
    # small: without it these thresholds move by 0.4 to 7%
    cell = Two(tol=1e-2)
    amp = somatic.rheobase_current(cell, rel_tol=1e-6)
    assert fires(cell, "step", 5.0, 105.0, amp, 110.0)
    assert not fires(cell, "step", 5.0, 105.0, amp * (1 - 2e-6), 110.0)

    amp = resonance.sine_threshold_current(cell, 300.0, rel_tol=1e-6)
    syn = SynParams(t_end=60.0, f=300.0)
    assert fires(cell, "sine", 5.0, 55.0, amp, 60.0, syn=syn)
    assert not fires(cell, "sine", 5.0, 55.0, amp * (1 - 2e-6), 60.0, syn=syn)

    _, (amp,) = threshold.halving_threshold(
        *("step", 1, 3, 10.0, 2e4, 1e-3),
        rounded=False,
        workers=1,
        model_kw={"tol": 1e-2},
    )
    assert fires(cell, "step", 5.0, 15.0, amp + 2e-3, 20.0)
    assert not fires(cell, "step", 5.0, 15.0, amp - 2e-3, 20.0)


@pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])
def test_a_window_is_as_exact_as_asked(cell):  # R13
    for margin in (0.02, 0.05, 0.1, 0.2, 0.3):
        for tol in (0.05, 0.01):
            got = coincidence.coincidence_window(cell, margin, delay_tol=tol)
            amp, edge = (1 + margin) * got.th0, got.width / 2
            assert pair_fires(cell, amp, edge - tol / 2), (margin, tol)
            assert not pair_fires(cell, amp, edge + tol / 2), (margin, tol)


@pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])
def test_a_trials_delay_counts_whichever_input_is_first(cell):  # R23
    amp = 60.0  # enough for inputs together, not 0.4 ms apart
    delays = (-0.4, -0.1, 0.0, 0.1, 0.4)
    whole = [pair_fires(cell, amp, abs(d)) for d in delays]
    assert whole == [False, True, True, True, False]
    got = coincidence.spike_probability(
        cell, delays, amp, n_trials=1, amp_cv=0.0, jitter=0.0, workers=1
    )
    assert list(got) == whole


def test_a_spike_is_found_among_three_samples():  # R15
    # its window, from 0.6 ms before the last node's rise to 0.1 ms after it,
    # holds the samples at 7.5, 7.75 and 8 ms
    t = np.arange(0.0, 16.0, 0.25)
    onset = np.full(multi.LUMPED.n, 8.0)
    onset[4] = 7.7  # node 1 leads
    x = -68.0 + 100.0 * special.expit((t[:, None] - onset) / 0.1)
    x[:, 0] = -68.0  # the soma stays at rest
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == 5
