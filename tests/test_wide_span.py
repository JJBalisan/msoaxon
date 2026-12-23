"""lowest_threshold over a wide span, and a pair delay before the run (#442).

The plain pair's threshold curve has a narrow dip at delay 0, is flat
further out, and has a shallow dip near +-2.35 ms. One minimisation over a
span of 2.5 ms or more ended in the shallow dip or on the flat part, far
above the threshold at delay 0, which the search itself had computed. And
a delay below -5 ms put the second EPSG before the start of the run.
"""

import math

import pytest

from msoaxon import Multi, Two, coincidence, synaptic


@pytest.mark.parametrize("span", [2.5, 3.0])
def test_a_wide_span_finds_the_dip_at_delay_0(span):
    """Not the side dip: 84.1 nS at 2.35 ms."""
    cell = Two()
    at_0 = coincidence.coincident_threshold(cell, 0.0)
    got = coincidence.lowest_threshold(cell, span=span)
    assert got.threshold <= at_0
    assert got.threshold == pytest.approx(47.757, rel=1e-4)
    assert abs(got.delay) <= 2e-3
    usual = coincidence.lowest_threshold(cell)
    assert got.threshold == pytest.approx(usual.threshold, rel=1e-6)


def test_a_wide_span_leaves_the_flat_curve_between_the_dips():
    """Multi() at 2.5 ms: 96.0 nS at 0.59 ms, where the curve is flat."""
    cell = Multi()
    got = coincidence.lowest_threshold(cell, span=2.5)
    assert got.threshold <= coincidence.coincident_threshold(cell, 0.0)
    assert got.threshold == pytest.approx(48.008, rel=1e-4)
    assert abs(got.delay) <= 2e-3


def test_a_pair_source_is_searched_the_same_way():
    got = coincidence.lowest_threshold(
        Two(), events=synaptic.PairSource(), span=3.0
    )
    assert got.threshold == pytest.approx(47.757, rel=1e-4)
    assert abs(got.delay) <= 2e-3


def curve(delay):
    """Flat at 100, with a dip to 60 that is 0.05 ms wide, at 1.65 ms."""
    return 100.0 - 40.0 * math.exp(-(((delay - 1.65) / 0.05) ** 2))


@pytest.fixture
def probes(monkeypatch):
    """The searches as `curve`; returns the delays of the single runs."""
    asked = []

    def threshold(_cell, delay, *_args, **_kw):
        return curve(delay)

    def respond(_model, amp, delay, *_args, **_kw):
        asked.append(delay)
        return amp >= curve(delay), 0.0

    monkeypatch.setattr(coincidence, "_threshold", threshold)
    monkeypatch.setattr(coincidence, "_respond", respond)
    return asked


def test_the_grid_stays_fine_over_a_wide_span(probes):
    """21 delays over 6 ms are 0.3 ms apart: the dip lies between two."""
    got = coincidence.lowest_threshold(Two(), span=3.0)
    assert len(probes) == 121  # every 0.05 ms
    assert got.delay == pytest.approx(1.65, abs=2e-3)
    assert got.threshold == pytest.approx(60.0, abs=0.1)


def test_the_default_span_keeps_its_21_delays(probes):
    got = coincidence.lowest_threshold(Two())
    assert len(probes) == coincidence.GRID_DELAYS == 21
    assert probes[0] == -0.5
    assert probes[10] == 0.0
    assert probes[-1] == 0.5
    assert got.threshold == pytest.approx(100.0)


def dip_beside_0(delay):
    """Flat at 100, with a narrow dip to 49 at 0.005 ms: 50.4 at delay 0."""
    return 100.0 - 51.0 * math.exp(-(((delay - 0.005) / 0.03) ** 2))


def test_a_dip_at_delay_0_that_the_minimisation_missed_is_found(monkeypatch):
    """By the grid, or by the value at delay 0: then searched again."""
    calls = []

    def threshold(_cell, delay, *_args, **_kw):
        calls.append(delay)
        return dip_beside_0(delay)

    def respond(_model, amp, delay, *_args, **_kw):
        return amp >= dip_beside_0(delay), 0.0

    monkeypatch.setattr(coincidence, "_threshold", threshold)
    monkeypatch.setattr(coincidence, "_respond", respond)
    got = coincidence.lowest_threshold(Two(), span=3.0)
    assert calls[0] == 0.0  # the search begins with it
    assert got.threshold < dip_beside_0(0.0) < 50.5
    assert got.threshold == pytest.approx(49.0, abs=0.2)
    assert got.delay == pytest.approx(0.005, abs=4e-3)


def test_the_result_is_never_above_the_threshold_at_delay_0(monkeypatch):
    """Also by less than the grid's runs can tell: 2 * rel_tol."""

    def threshold(_cell, delay, *_args, **_kw):
        # the search's own value at delay 0 is a little lower than all others
        return 50.0 if delay == 0.0 else 50.004

    def respond(_model, amp, delay, *_args, **_kw):
        return amp >= threshold(None, delay), 0.0

    monkeypatch.setattr(coincidence, "_threshold", threshold)
    monkeypatch.setattr(coincidence, "_respond", respond)
    got = coincidence.lowest_threshold(Two())
    assert got == (0.0, 50.0)  # was 50.004: no run at 49.994 fires


def test_a_real_search_is_not_above_its_own_value_at_delay_0():
    """Multi() over 1 ms gave 48.007851 nS; at delay 0 it is 48.007840."""
    cell = Multi()
    got = coincidence.lowest_threshold(cell, span=1.0)
    assert got.threshold <= coincidence.coincident_threshold(cell, 0.0)
    assert got.threshold == pytest.approx(48.00783, rel=1e-6)


REFUSED = {
    "threshold": lambda: coincidence.coincident_threshold(Two(), -5.01),
    "threshold, two sites": lambda: coincidence.coincident_threshold(
        Multi(), -6.0, input_node2=2
    ),
    "curve": lambda: coincidence.coincident_threshold_curve(
        Two(), [0.0, -6.0], workers=1
    ),
    "probability": lambda: coincidence.spike_probability(
        Two(), [0.0, -6.0], 50.0, workers=1
    ),
    "calibration": lambda: coincidence.calibrated_gna2(Two(), 50.0, delay=-7.0),
    "lowest": lambda: coincidence.lowest_threshold(Two(), span=5.5),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_pair_delay_before_the_run_is_refused(name, monkeypatch):
    """As events=PairSource() refuses it; before any run."""

    def no_run(*_args, **_kw):
        raise AssertionError("a run was made")

    monkeypatch.setattr(coincidence, "_respond", no_run)
    with pytest.raises(ValueError, match="start before the run"):
        REFUSED[name]()


def test_the_pair_source_refuses_the_same_delay():
    with pytest.raises(ValueError, match=r"events\[1\].t must be in \[0"):
        coincidence.coincident_threshold(
            Two(), -6.0, events=synaptic.PairSource()
        )


def test_a_second_epsg_at_the_start_of_the_run_is_taken():
    cell = Two()
    got = coincidence.coincident_threshold(cell, -5.0)
    assert math.isfinite(got)
    assert got == pytest.approx(
        coincidence.coincident_threshold(
            cell, -5.0, events=synaptic.PairSource()
        ),
        rel=1e-6,
    )
    low = coincidence.lowest_threshold(cell, span=5.0)
    assert low.threshold == pytest.approx(47.757, rel=1e-4)
