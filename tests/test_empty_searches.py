"""Searches that said inf where the cell fires (deep review B3 and B4).

B4: a guess above the ceiling gave inf with no run, a threshold that says
"nothing up to the ceiling fires" when the caller's own ceiling fires. Now
the search is the one that starts at the ceiling, run for run.

B3: a guess that does not fire, with nothing firing up to the ceiling, gave
inf when a firing range lies below the guess. Now the search halves down
from the guess too, and a Relative criterion's search starts again from
the amplitude its spike-height reference fired at.
"""

import math

import pytest

from msoaxon import Multi, Two, coincidence, resonance, somatic, synaptic
from msoaxon.coincidence import Relative

# TwoCpt.m's value for a node it did not calibrate, given by hand (#438)
NODE_7 = Two(node=7, params={"gNa2": 140.0})


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
def test_a_ceiling_below_the_default_guess_is_searched(cell):
    # the hidden default guess is 50 nS; both cells fire below 49
    got = coincidence.coincident_threshold(cell, ceiling=49.0)
    assert got == coincidence.coincident_threshold(
        cell, ceiling=49.0, guess=49.0
    )
    assert 47.0 < got < 49.0  # 47.757 and 48.008 nS


def test_a_train_search_starts_at_its_ceiling():
    # sine thresholds near 4485 pA, EPSG trains near 95.5 nS at 300 Hz
    sine = resonance.sine_threshold_current(
        Two(), 300.0, guess=3e4, ceiling=2e4
    )
    assert sine == resonance.sine_threshold_current(
        Two(), 300.0, guess=2e4, ceiling=2e4
    )
    train = resonance.epsg_train_threshold_conductance(
        Two(), 300.0, guess=3000.0, ceiling=2000.0
    )
    assert train == resonance.epsg_train_threshold_conductance(
        Two(), 300.0, guess=2000.0, ceiling=2000.0
    )
    assert math.isfinite(sine) and math.isfinite(train)


@pytest.mark.parametrize(
    ("cell", "guess"),
    [(Two(), 3e5), (Two(), 1.1e6), (Multi(), 1e5)],
    ids=["two", "two-above-the-ceiling", "multi"],
)
def test_a_rheobase_below_a_silent_guess_is_found(cell, guess):
    # the spike shrinks under the criterion far above the rheobase
    got = somatic.rheobase_current(cell, guess=guess)
    assert got == pytest.approx(somatic.rheobase_current(cell), rel=2e-4)


@pytest.mark.parametrize(
    "criterion", [Relative(0.98), 118.0], ids=["relative", "fixed"]
)
def test_a_pair_threshold_below_a_silent_guess_is_found(criterion):
    # node 7 of Two fires near 10.46 nS only; at 50 nS the spike is too low
    got = coincidence.coincident_threshold(NODE_7, criterion=criterion)
    assert 10.4 < got < 10.5


@pytest.mark.parametrize(
    ("cell", "guess"),
    [(NODE_7, 1e5), (Two(), 1e6), (Multi(), 1e6)],
    ids=["two-node-7", "two", "multi"],
)
def test_the_spike_height_reference_is_a_firing_probe(cell, guess, monkeypatch):
    # halving from the guess misses these; the reference's own pair fires
    kw = {"criterion": Relative(0.98), "ceiling": 1e7}
    got = coincidence.coincident_threshold(cell, guess=guess, **kw)
    want = coincidence.coincident_threshold(cell, criterion=Relative(0.98))
    assert got == pytest.approx(want, rel=2e-4)
    monkeypatch.setattr(coincidence, "_known_firing", lambda *a: None)
    if isinstance(cell, Multi):  # its axon fires beyond node 3 there (#506)
        with pytest.raises(ValueError, match="at another compartment"):
            coincidence.coincident_threshold(cell, guess=guess, **kw)
        return
    assert coincidence.coincident_threshold(cell, guess=guess, **kw) == math.inf


def test_the_lower_of_two_firing_ranges_below_the_guess_is_found():
    # the first halving, 198.5 nS, fires in a narrow range of its own
    kw = {"criterion": 115.0}
    got = coincidence.coincident_threshold(NODE_7, 1.0, guess=397.0, **kw)
    want = coincidence.coincident_threshold(NODE_7, 1.0, guess=22.0, **kw)
    assert got == pytest.approx(want, rel=2e-4)  # 20.911 nS; it was 198.137


def test_the_spike_height_reference_is_a_probe_for_event_sources():
    kw = {"criterion": Relative(0.98), "guess": 1e5, "ceiling": 1e7}
    got = coincidence.coincident_threshold(
        NODE_7, events=synaptic.PairSource(), **kw
    )
    want = coincidence.coincident_threshold(NODE_7, **kw)
    assert got == pytest.approx(want, rel=2e-4)  # 10.455 nS; it was inf
