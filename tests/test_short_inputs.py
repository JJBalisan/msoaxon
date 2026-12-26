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

from msoaxon import (
    Multi,
    SynParams,
    Two,
    coincidence,
    resonance,
    run,
    synaptic,
)

TAU = (0.01, 0.018)  # a short EPSG, peak at 0.0132 ms


def tight():
    return Multi(tol=1e-11, membrane={"rebalance_rest": True})


@pytest.mark.parametrize(
    ("stim", "stop", "amp", "syn"),
    [
        ("sine", 7.0, 5000.0, SynParams(sine_freq=800.0)),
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


@pytest.mark.parametrize("cell", [Two(), tight()], ids=["two", "tight-multi"])
@pytest.mark.parametrize("start", [0.0, 1.0, 5.0])
@pytest.mark.parametrize("stim", ["EPSGpair", "Events"])
def test_a_rise_shorter_than_a_step_can_be_is_seen(stim, start, cell):
    # half way to this peak is a step diffsol cannot take: without a bound
    # the tight run saw no input, and with one that short it raised
    tau = (1e-15, 0.018)
    if stim == "Events":
        event = synaptic.Event(start, 1, 2.0, tau=tau)
        syn = SynParams(events=(event,))
    else:
        syn = SynParams(epsg_tau=tau)
    peaks = []
    for kw in ({}, {"max_step": 0.02}):
        end = start + 7.0
        _, x = run(cell, stim, start, start, 700.0, end, syn=syn, **kw)
        axon = 1 if isinstance(cell, Two) else 2
        peaks.append((x[:, axon] - x[:, 0]).max())
    assert peaks[0] > 30.0
    assert peaks[0] == pytest.approx(peaks[1], abs=1e-2)


def test_a_pulse_of_picoseconds_and_a_huge_peak_is_seen():
    syn = SynParams(epsg_tau=(1.5e-11, 3e-11))
    _, x = run(Two(tol=1e-5), "EPSGpair", 1.0, 1.0, 2e11, 2.0, syn=syn)
    assert (x[:, 1] - x[:, 0]).max() == pytest.approx(40.06, abs=0.1)


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
def test_a_sine_of_no_amplitude_bounds_no_step(cell):
    # 100 MHz for 0.1 ms: 40,000 steps with the bound
    syn = SynParams(sine_freq=1e8)
    ts, _ = run(cell, "sine", 0.0, 0.1, 0.0, 0.1, syn=syn)
    assert len(ts) < 200
