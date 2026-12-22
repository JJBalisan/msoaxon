"""A negative ramp2 falls to its target and holds there (deep review A3).

Both MATLAB files take min(ramp, target), which for a negative target is the
target before the onset and the ever-falling ramp after it.
"""

import numpy as np
import pytest
from reference import inputs

from msoaxon import Multi, Two, _common, run, synaptic, two


def _two_current(t, amp):
    s = _common.stimulus("ramp2", 5.0, 6.0, amp, 20.0, synaptic.SynParams())
    return two.applied_current(t, -68.0, "ramp2", s)


def _reference(stim_model, t, amp):
    syn = synaptic.SynParams(t_end=20.0)
    inp = inputs.Input("ramp2", 5.0, 6.0, amp, 20.0, syn)
    if stim_model == "two":
        return inp.twocpt(t, -68.0)
    # msoAxon.m's density at the soma, back to pA
    return -inp.msoaxon(t, -68.0, 1.0, 1.0)


@pytest.mark.parametrize("amp", [-100.0, 100.0])
def test_the_current_before_during_and_after(amp):
    # Two from 5 ms whatever start is, Multi from start (here also 5)
    want = {4.0: 0.0, 5.5: amp / 2, 6.0: amp, 10.0: amp, 15.0: amp}
    for t, i in want.items():
        assert _two_current(t, amp) == pytest.approx(i, abs=1e-9)
        assert _reference("two", t, amp) == pytest.approx(i, abs=1e-9)
        assert _reference("multi", t, amp) == pytest.approx(i, abs=1e-9)


@pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])
def test_the_soma_levels_off_below_rest(cell):
    """1.14.0: -69.71 mV at 10 ms and -71.78 at 15 in Multi, still falling."""
    down = {}
    for amp in (-100.0, 100.0):
        t, x = run(cell, "ramp2", 5, 6, amp, 15, max_step=0.01)
        down[amp] = np.interp([10.0, 15.0], t, x[:, 0])
    t, x = run(cell, "ramp2", 5, 6, 0.0, 15, max_step=0.01)
    rest = np.interp([10.0, 15.0], t, x[:, 0])
    assert abs(down[-100.0][1] - down[-100.0][0]) < 0.01
    # the same size as the step up, the other way
    np.testing.assert_allclose(
        rest - down[-100.0], down[100.0] - rest, rtol=0.15
    )
