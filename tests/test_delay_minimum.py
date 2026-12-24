"""lowest_threshold with a prepulse, and at the span's ends (deep review B2).

A PairSource without inhibition skipped the grid, though a prepulse lets the
second EPSG sum with an earlier event: a lower minimum at another delay.
"""

import pytest

from msoaxon import Multi, Two, coincidence, synaptic

PRE = synaptic.PairSource(pre=((-0.7, 85.0),))


def same_events(delay, amp):
    """PRE's events through a function, which always took the grid."""
    return PRE(delay, amp)


def test_a_prepulse_pair_finds_the_lower_minimum():
    got = coincidence.lowest_threshold(Two(), events=PRE)
    same = coincidence.lowest_threshold(Two(), events=same_events)
    assert got == same
    assert got.delay == -0.5  # the end of the span: it falls on beyond
    assert got.threshold == pytest.approx(17.388, rel=1e-4)  # not 111.6


def test_a_prepulse_pair_window_is_around_that_minimum():
    edges = coincidence.coincidence_window_edges(Two(), 0.03, events=PRE)
    assert edges.delay == -0.5
    assert edges.lo == pytest.approx(-0.92508, abs=1e-3)
    assert edges.hi == pytest.approx(-0.49477, abs=1e-3)


def test_a_plain_pair_minimum_beyond_the_span_is_its_end():
    # bilateral pair whose minimum is near +0.2 ms; Brent alone stops short
    src = synaptic.PairSource(node=1, node2=2)
    got = coincidence.lowest_threshold(Multi(), events=src, span=0.1)
    assert got.delay == 0.1
    assert got.threshold == coincidence.coincident_threshold(
        Multi(), 0.1, events=src
    )
