"""A cell in another order gives the results of the default order (#648).

The issue is done when a cell built by hand, with dendrites at other
numbers, gives the same results as the same cell in the default order.
tests/test_hand_built_dendrites.py holds that for the membrane and for
one run. Here it is held for results of the public functions: what they
measure, the heights and thresholds that they search, and where a spike
starts.
"""

import pytest
import test_hand_built_dendrites as built

import msoaxon
from msoaxon import Multi, coincidence, initiation, measure, somatic

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
SCALES = {"dendrite_klt_scale": 2.0, "dendrite_kht_scale": 2.0}
DEFAULT = Multi(node=3, morph=built.BUILT, membrane=SCALES)
OTHER = Multi(node=3, morph=built.OTHER_ORDER, membrane=SCALES)
# the lateral dendrite: compartment 46 by default, 4 in the other order
LATERAL = ((DEFAULT, 46), (OTHER, 4))
# A search ends on a last step of rel_tol, 1e-4. The two orders add the
# same currents in another order, so their runs differ in the last bits
# (3e-14 of a threshold as observed): far from a step of the search.
SEARCHED = 1e-9


def test_the_passive_response_is_that_of_the_default_order():
    default, other = (
        measure.passive_response(cell) for cell in (DEFAULT, OTHER)
    )
    assert other == pytest.approx(default, rel=1e-9)
    assert 2.0 < default.rin_steady < 4.0  # MOhm: a cell, not a stub


def test_the_spike_height_is_that_of_the_default_order():
    default, other = (
        coincidence.axon_spike_height(cell, input_node=lateral)
        for cell, lateral in LATERAL
    )
    assert other == pytest.approx(default, rel=1e-9)
    assert default > 20.0  # mV above the soma: a spike


def test_a_threshold_into_the_dendrites_is_that_of_the_default_order():
    default, other = (
        coincidence.coincident_threshold(
            cell, 0.1, input_node=lateral, input_node2=47
        )
        for cell, lateral in LATERAL
    )
    assert other == pytest.approx(default, rel=SEARCHED)
    assert 10.0 < default < 500.0  # nS: found, not a limit of the search


def test_the_rheobase_is_that_of_the_default_order():
    default, other = (
        somatic.rheobase_current(cell) for cell in (DEFAULT, OTHER)
    )
    assert other == pytest.approx(default, rel=SEARCHED)


def test_a_spike_starts_where_it_starts_in_the_default_order():
    step = ("step", 1.0, 2.0, 6000.0, 6.0)
    found = []
    for cell in (DEFAULT, OTHER):
        t, x = msoaxon.run(cell, *step)
        morph = cell.morph
        spikes = initiation.spike_sites(t, x, morph)
        found.append(
            (
                [morph.labels[s.compartment - 1] for s in spikes],
                [s.time for s in spikes],
                initiation.site_fractions(spikes, morph),
            )
        )
    default, other = found
    assert default[0] == other[0] == ["AIS"]
    assert other[1] == pytest.approx(default[1], abs=1e-6)
    assert other[2] == default[2]
