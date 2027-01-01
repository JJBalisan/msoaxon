"""A cell that only relaxes from a deep start is searched (#476).

A start far below the rest rises fast and far with no spike: it is the
passive return to the rest. Version 2.0 searched such cells. The two
conditions of _solve.start_up_spike, a rise of 30 mV and an upstroke of
100 mV/ms, called that return a spike. A spike also reaches a voltage
that no return can: _bisect.START_UP_LEVEL.
"""

import math

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, _bisect, _solve, coincidence, somatic

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

# the cell, and what version 2.0 gives for coincident_threshold(cell, 0.0,
# rel_tol=1e-2) [nS], as the review of 2.1 measured it. None of them goes
# above -62 mV in the 5 ms before the input.
RELAXES = {
    "passive": (Multi(v0=-140.0, model_type="passive"), math.inf),
    "deep": (Multi(v0=-140.0), 50.6520),
    "soma KLT": (
        Multi(v0=-115.0, membrane={"soma_klt_scale": 4.0}),
        78.5844,
    ),
    "AIS KLT": (Multi(v0=-110.0, membrane={"ais_klt_scale": 4.0}), 53.3867),
}


@pytest.mark.parametrize("name", RELAXES)
def test_a_return_from_a_deep_start_is_searched_as_in_2_0(name):
    cell, was = RELAXES[name]
    found = coincidence.coincident_threshold(cell, 0.0, rel_tol=1e-2)
    assert found == pytest.approx(was, rel=1e-5)


def test_a_cell_has_a_rheobase_from_a_deep_start():
    cell = RELAXES["deep"][0]
    assert 0.0 < somatic.rheobase_current(cell) < math.inf


def test_a_rise_that_stays_below_the_level_is_no_spike():
    level = _bisect.START_UP_LEVEL
    # a rise of 69 mV at 200 mV/ms, as the passive cell above, to -71 mV
    t = np.array([0.0, 0.25, 1.0, 5.0])
    v = np.array([[-140.0, -90.0, -75.0, -71.0]])
    assert _solve.start_up_spike((t, v), 1) is None
    # the same rise to just below the level, and to the level
    below = np.array([[-140.0, -90.0, -75.0, level - 0.01]])
    assert _solve.start_up_spike((t, below), 1) is None
    at = np.array([[-140.0, -90.0, -75.0, level]])
    found = _solve.start_up_spike((t, at), 1)
    assert found == _solve.StartUp(1, 5.0, level + 140.0, 200.0)


def test_the_level_is_above_what_a_cell_without_sodium_can_reach():
    # no current but sodium's reverses above -35 mV (constants.E_H)
    assert -35.0 < _bisect.START_UP_LEVEL < 0.0


def test_the_compartment_that_is_named_reached_the_level():
    # one compartment rises far and fast and stays low; another spikes
    t = np.array([0.0, 0.25, 1.0, 5.0])
    low = [-140.0, -90.0, -75.0, -40.0]
    spike = [-68.0, -60.0, 20.0, -65.0]
    found = _solve.start_up_spike((t, np.array([low, spike])), 2)
    assert found.compartment == 2 and found.rise == 88.0


def test_the_message_names_the_three_conditions():
    with pytest.raises(msoaxon.FiresWithoutInputError) as refused:
        coincidence.coincident_threshold(Multi(v0=-62.63), 0.0)
    text = str(refused.value)
    for part in ("30 mV", "100 mV/ms", "-30 mV"):
        assert part in text
