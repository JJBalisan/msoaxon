"""two.applied_current, the input trace that the figures draw (#440).

It is a Python copy of the input that the solver applies (TwoCptODE.m's
Iapp). Only "step", "ramp2" and "EPSGpair" ran in a test; here every
stimulus is compared with the tests' reference model and with values worked
out by hand.
"""

import math

import numpy as np
import pytest
from reference import inputs

from msoaxon import _common, synaptic, two

T_END = 20.0
START, STOP = 5.0, 9.0
# before, at and after each edge, and between them
TIMES = (0.0, 4.999, 5.0, 5.001, 5.3, 6.25, 7.0, 8.999, 9.0, 9.001, 12.5, 19.9)
SYN = synaptic.SynParams(t_end=T_END, sine_freq=400.0, diff=0.7, random_in=3)
AMP = {"Synaptic": 0.0, "SynapticPair": 0.0, "EPSG": 30.0, "EPSGpair": 30.0}


def current(stim, t, v=-68.0, amp=None, start=START, stop=STOP):
    amp = AMP.get(stim, 250.0) if amp is None else amp
    s = _common.stimulus(stim, start, stop, amp, T_END, SYN)
    return two.applied_current(t, v, stim, s)


@pytest.mark.parametrize(
    "stim",
    ["step", "ramp", "ramp2", "sine", "Synaptic", "SynapticPair", "EPSG"]
    + ["EPSGpair"],
)
@pytest.mark.parametrize("v", [-68.0, -40.0])
def test_the_trace_is_the_reference_s_input(stim, v):
    amp = AMP.get(stim, 250.0)
    reference = inputs.Input(stim, START, STOP, amp, T_END, SYN)
    got = [current(stim, t, v) for t in TIMES]
    want = [float(reference.twocpt(t, v)) for t in TIMES]
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)
    assert any(i != 0 for i in got)  # the stimulus is on somewhere
    assert got[0] == 0  # and off at 0


def test_no_stimulus_is_no_current():
    s = _common.stimulus("none", START, STOP, 250.0, T_END, SYN)
    assert two.applied_current(7.0, -68.0, "none", s) == 0.0


def test_a_ramp_rises_to_its_amplitude_and_ends_there():
    # from start to stop, both ends included, then nothing
    want = {4.999: 0.0, 5.0: 0.0, 6.0: 62.5, 7.0: 125.0, 9.0: 250.0, 9.001: 0.0}
    for t, i in want.items():
        assert current("ramp", t) == pytest.approx(i, abs=1e-9)


def test_a_sine_is_its_upper_half_between_start_and_stop():
    # 400 Hz: a period of 2.5 ms, so the top is 0.625 ms after start
    assert current("sine", 5.625) == pytest.approx(250.0)
    assert current("sine", 5.3125) == pytest.approx(
        250.0 * math.sin(math.pi / 4)
    )
    assert current("sine", 6.875) == 0.0  # the lower half is cut off
    assert current("sine", 8.125) == pytest.approx(250.0)  # the second top
    assert current("sine", 10.625) == 0.0  # a top after stop
    assert current("sine", 4.375) == 0.0  # and one before start


@pytest.mark.parametrize("stim", ["Synaptic", "SynapticPair"])
def test_a_synaptic_input_follows_the_conductance_and_the_driving_force(stim):
    t_syn, g_syn = synaptic.synaptic(SYN)
    inside = [t for t in TIMES if START <= t <= STOP]
    for t in inside:
        g = float(np.interp(t, t_syn, g_syn))
        if stim == "SynapticPair":  # the same train again, 0.7 ms ahead
            g += float(np.interp(t + SYN.diff, t_syn, g_syn))
        for v in (-68.0, -40.0):
            assert current(stim, t, v) == pytest.approx(-g * (v - SYN.VsynE))
    assert max(abs(current(stim, t)) for t in inside) > 0
    for t in (0.0, 4.999, 9.001, 12.5):  # outside start to stop
        assert current(stim, t) == 0.0


def test_the_second_synaptic_input_ends_before_the_run_does():
    # t + diff at or past t_end: only the first input is left
    t_syn, g_syn = synaptic.synaptic(SYN)
    t = T_END - SYN.diff / 2
    g = float(np.interp(t, t_syn, g_syn))
    got = current("SynapticPair", t, stop=T_END)
    assert got == pytest.approx(-g * (-68.0 - SYN.VsynE))
    assert got == current("Synaptic", t, stop=T_END)


def test_an_epsg_is_not_cut_off_at_stop():
    # peak conductance amp, tau[0] * tau[1] / (tau[1] - tau[0]) * ln(ratio)
    # after the onset; the driving force is from 0 mV
    rise, decay = SYN.epsg_tau
    t_peak = rise * decay / (decay - rise) * math.log(decay / rise)
    # to 1e-5: the default kinetics keep MATLAB's rounded norm (EPSG_NORM)
    near = {"rel": 1e-5}
    assert current("EPSG", START + t_peak) == pytest.approx(30.0 * 68.0, **near)
    assert current("EPSG", START + t_peak, -40.0) == pytest.approx(
        30.0 * 40.0, **near
    )
    for dt in (-0.01, 0.01):  # and it is the top
        assert current("EPSG", START + t_peak + dt) < current(
            "EPSG", START + t_peak
        )
    assert current("EPSG", 4.999) == 0.0
    late = current("EPSG", STOP + 0.5)  # two_cpt ignores stop for an EPSG
    assert 0 < late < current("EPSG", STOP - 0.5)
    assert current("EPSG", 5.2, stop=5.1) == current("EPSG", 5.2, stop=9.0)
