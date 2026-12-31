"""The scan below a train's threshold skips nothing just below it (#557).

The scan passed over a step whose peak was under 80% of the criterion, though
in some cells the silent peak right beside a firing range is a third of it.
"""

import math

import msoaxon_core
import pytest
import python_searches as reference

from msoaxon import Multi, _bisect, resonance

LEVEL = 10.0
STEP = reference.SCAN_STEP
BOTH = pytest.mark.parametrize(
    "module", [reference, msoaxon_core], ids=["python", "rust"]
)

# (v0, node, sine [Hz], duration [ms]): the lower edge [pA] of the range that
# was missed and its width [%], then the value the search gave. The edges are
# from bisections to 1e-4 pA. A width of 0.110011% always counts, so the margin
# is the rest. Another platform rounds otherwise: changes of that size in v0,
# the frequency and the duration (3e-14, relative) moved an edge by 0.6 pA
# (0.009%) at most in the cell at 322 Hz, and by 0.05 pA in the others. The
# margins are 0.03% (1.2 pA) and more, and 0.0033% (0.23 pA) in the issue's
# cell.
MISSED = {
    "at the default v0": (-68.0, 4, 314.4, 38.3, 3808.13, 0.142, 3819.01),
    "0.37% too high": (-58.98, 8, 322.23, 27.92, 6326.49, 0.247, 6347.17),
    "node 8": (-59.08, 8, 282.15, 26.31, 6702.43, 0.227, 6720.70),
    "node 7": (-57.93, 7, 287.92, 23.21, 7076.10, 0.212, 7095.21),
    "the issue's": (-58.0, 6, 296.378, 27.494, 6929.26, 0.113, 6938.48),
}


@pytest.mark.parametrize("name", MISSED)
def test_a_range_just_below_the_threshold_is_found(name):
    v0, node, freq, dur, edge, _, old = MISSED[name]
    cell = Multi(v0, node, membrane={"rebalance_rest": True})
    got = resonance.sine_threshold_current(cell, freq, dur=dur)
    assert got == pytest.approx(edge, rel=3e-4)
    assert got < old * (1 - 1e-3)


def quiet(top, *ranges):
    """A cell that fires from `top` up and in `ranges`, and else is quiet.

    Its silent peak rises to only 0.36 of the level, as in the issue's cell.
    """
    asked = []

    def respond(x):
        asked.append(x)
        fires = x >= top or any(a <= x < b for a, b in ranges)
        return fires, LEVEL if fires else 0.36 * LEVEL * min(x / top, 1) ** 9

    return respond, asked


@BOTH
@pytest.mark.parametrize("shift", [k / 8 for k in range(8)])
@pytest.mark.parametrize("below", [0.0004, 0.0010, 0.0016])
def test_nothing_is_skipped_within_four_steps(module, below, shift):
    """Wherever the grid lies, and wherever in the four steps the range is."""
    top = 83.4 * math.exp(shift * 4 * STEP)
    b = top * math.exp(-below)  # the range ends here
    a = b / 1.0012
    respond, _ = quiet(top, (a, b))
    got = module.lowest_crossing(respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert a <= got <= a * (1 + reference.EDGE_TOL)


@BOTH
def test_the_four_steps_go_down_with_the_lowest_firing_value(module):
    """A range too narrow to count, and a wide one just below that."""
    top = 83.4
    narrow = top * math.exp(-1.5 * STEP)
    wide = narrow * math.exp(-3.5 * STEP)
    respond, asked = quiet(
        top, (narrow / 1.0009, narrow), (wide / 1.0012, wide)
    )
    got = module.lowest_crossing(respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert any(narrow / 1.0009 <= x < narrow for x in asked)
    assert wide / 1.0012 <= got < wide


@BOTH
def test_a_quiet_cell_costs_few_more_runs(module):
    """The rest of the scan still skips where the peak is low."""
    respond, asked = quiet(83.4)
    module.lowest_crossing(respond, 50.0, 2000.0, 1e-4, LEVEL)
    grid = [k for x in asked if x for k in [math.log(x) / STEP]]
    scan = [k for k in grid if abs(k - round(k)) < 1e-6]
    assert 5 <= len(scan) <= 8


@BOTH
def test_a_silent_ceiling_costs_no_more_runs(module):
    """No firing value, nothing to look below: one run of the scan, as ever."""
    respond, asked = quiet(3000.0)
    got = module.lowest_crossing(respond, 50.0, 2000.0, 1e-4, LEVEL)
    assert got == math.inf
    grid = [math.log(x) / STEP for x in asked if x]
    assert sum(abs(k - round(k)) < 1e-6 for k in grid) == 1


# the value whose width is tested lies up to the tolerance above the edge, over
# itself; a rel_tol above EDGE_TOL acts as EDGE_TOL
ALWAYS = (1 + _bisect.MIN_WIDTH) / (1 - reference.EDGE_TOL) - 1


def edge_at(offset, width, rel_tol, module):
    """Searches for a range of `width` from `offset` of a grid step up."""
    low, high = math.exp(5500 * STEP), math.exp(5501 * STEP)
    a = low + (high - low) * offset
    top, end = a * 1.0025, a * (1 + width)

    def respond(x):
        fires = a <= x <= end or x >= top
        return fires, LEVEL if fires else 0.36 * LEVEL * x / top

    got = module.lowest_crossing(respond, 50.0, 2000.0, rel_tol, LEVEL)
    return a, top, got


@BOTH
@pytest.mark.parametrize("rel_tol", [1e-2, 1e-4, 1e-6])
def test_a_range_of_the_promised_width_is_found_wherever_it_lies(
    module, rel_tol
):
    """0.111%, as the docs say, and the bound itself."""
    assert 0.00110011 < ALWAYS < 0.0011002 < 0.00111
    for width in (0.00111, ALWAYS + 1e-9):
        # just above seven eighths is the worst place: see the next test
        for offset in [k / 64 + d for k in range(64) for d in (0, 2e-7)]:
            a, _, got = edge_at(offset, width, rel_tol, module)
            assert a <= got <= a * (1 + 1.0002 * reference.EDGE_TOL)


@BOTH
def test_a_range_just_under_the_promised_width_can_be_left_out(module):
    """0.110001% wide, of the review of #576; a finer rel_tol finds it."""
    where = 7 / 8 + 1.6e-7, 0.00110001
    _, top, got = edge_at(*where, 1e-4, module)
    assert top <= got <= top * (1 + reference.EDGE_TOL)
    a, _, got = edge_at(*where, 1e-6, module)
    assert a <= got <= a * (1 + 1e-6)
