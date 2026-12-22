"""A short input is not stepped over at a tight tolerance (deep review B1).

From rest at the onset the BDF's first step could pass a whole EPSG pair or
the first lobes of a sine unseen: at a tolerance of 1e-11 a rest-balanced
Multi stepped from 5 ms to 5.992 ms and 6.984 ms, the soma never moved, and
searches said inf. The first step after an onset now ends at most half way
to the EPSG's peak, and steps while a sine is on are at most a quarter of
its period. At the default tolerance no step comes near either bound (the
runs are bit for bit).
"""

import math

import pytest

from msoaxon import Multi, SynParams, coincidence, resonance, run, synaptic

TAU = (0.01, 0.018)  # a short EPSG, peak at 0.0132 ms


def tight():
    return Multi(tol=1e-11, membrane={"rebalance_rest": True})


@pytest.mark.parametrize(
    ("stim", "stop", "amp", "syn"),
    [
        ("sine", 7.0, 5000.0, SynParams(f=800.0)),
        ("EPSGpair", 5.0, 700.0, SynParams(epsg_tau=TAU)),
    ],
    ids=["sine", "pair"],
)
def test_a_tight_run_sees_the_input(stim, stop, amp, syn):
    peaks = []
    for kw in ({}, {"max_step": 0.02}):
        ts, x = run(tight(), stim, 5.0, stop, amp, 12.0, syn=syn, **kw)
        peaks.append((x[:, 2] - x[:, 0]).max())
    assert peaks[0] > 30.0  # 32.672 and 37.207 mV; it was 0
    assert peaks[0] == pytest.approx(peaks[1], abs=1e-3)


def test_a_tight_pair_search_finds_its_threshold():
    got = coincidence.coincident_threshold(tight(), epsg_tau=TAU)
    small = coincidence.coincident_threshold(
        tight(), epsg_tau=TAU, max_step=0.02
    )
    assert math.isfinite(got)  # it was inf
    assert got == pytest.approx(small, rel=2e-4)  # 300.60 nS


def test_a_tight_sine_search_finds_its_threshold():
    got = resonance.sine_threshold_current(tight(), 800.0, dur=2.0)
    small = resonance.sine_threshold_current(
        tight(), 800.0, dur=2.0, max_step=0.02
    )
    assert math.isfinite(got)  # it was inf
    assert got == pytest.approx(small, rel=2e-4)  # 4734.0 pA


def test_a_tight_trial_spikes():
    events = [
        synaptic.Event(5.0, 1, 700.0, TAU),
        synaptic.Event(5.0, 1, 700.0, TAU),
    ]
    got = coincidence.spiking_trials(tight(), [events], workers=1)
    assert got.tolist() == [True]
