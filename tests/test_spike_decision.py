"""A run that stops early is read as a spike only above 0.75 of the criterion.

#488: the planted fault B24 moved the test in _solve.spike_decision from
0.75 of the criterion to 0.45, and no test failed. A settled stop ends at
or below half the criterion and a spike stop at the criterion itself, so a
run that settles between 0.45 and 0.5 was read as a spike. The Rust half
(Run::decision) has its own test at the boundary, in integrate.rs.
"""

import math

import numpy as np
import pytest

from msoaxon import Multi, Two, _dispatch, _solve, multi

T_END = 20.0
# (the last axon - soma as a fraction of the criterion, spiked)
READ = [
    (-0.2, False),
    (0.0, False),
    (0.44, False),
    (0.46, False),  # B24 read these five (0.46 to 0.75) as spikes
    (0.48, False),
    (0.5, False),  # where a settled stop can end (SETTLED_FRACTION)
    (0.74, False),
    (0.75, False),  # the boundary itself: the test is strict
    (math.nextafter(0.75, 1.0), True),
    (0.76, True),
    (0.8, True),
    (1.0, True),  # where a spike stop ends
    (1.3, True),
]


def _trace(last, n_states=2, axon_col=1, t_last=8.0):
    """A run of three rows that ends at t_last with axon - soma `last`.

    The soma stays at 0, so that the margin is `last` to the bit. The
    margin was larger on the way (2 * |last| + 1), which must not count.
    """
    y = np.full((3, n_states), 99.0)  # the other states are not looked at
    y[:, 0] = 0.0
    y[:, axon_col] = [0.0, 2.0 * abs(last) + 1.0, last]
    return np.array([0.0, t_last / 2, t_last]), y


@pytest.mark.parametrize("factor", [20.0, 6.0, 0.07])
@pytest.mark.parametrize("fraction, spiked", READ)
def test_a_stopped_run_spiked_above_three_quarters_of_the_criterion(
    factor, fraction, spiked
):
    assert _solve.SPIKE_TEST_FRACTION == 0.75
    assert _solve.SETTLED_FRACTION == 0.5
    last = fraction * factor
    t, y = _trace(last)
    got = _solve.spike_decision(t, y, 1, factor, T_END)
    assert got == _solve.Decision(spiked, 2.0 * abs(last) + 1.0, 8.0)
    assert type(got.spiked) is bool


@pytest.mark.parametrize("fraction, _", READ)
def test_a_run_that_reaches_its_end_did_not_spike(fraction, _):
    # whatever the margin: only a run that stopped early is asked
    t, y = _trace(fraction * 20.0, t_last=T_END)
    assert not _solve.spike_decision(t, y, 1, 20.0, T_END).spiked


def test_the_margin_is_the_named_column_above_the_soma():
    t = np.array([0.0, 4.0])
    # axon - soma ends at 9.6 = 0.48 of 20 in column 2, at 16 in column 1
    y = np.array([[-68.0, -68.0, -68.0], [-60.0, -44.0, -50.4]])
    assert _solve.spike_decision(t, y, 1, 20.0, T_END).spiked
    assert not _solve.spike_decision(t, y, 2, 20.0, T_END).spiked
    assert _solve.spike_decision(t, y, 2, 20.0, T_END).peak == pytest.approx(
        9.6
    )
    # a high axon alone is no spike: 16 above a soma that rose with it
    assert not _solve.spike_decision(t, y, 1, 22.0, T_END).spiked


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
@pytest.mark.parametrize(
    "fraction, spiked",
    [(0.46, False), (0.48, False), (0.74, False), (0.76, True), (0.8, True)],
)
def test_a_cell_s_run_is_read_the_same_way(monkeypatch, cell, fraction, spiked):
    """_dispatch._margin_run reads a run that comes back as (t, x).

    The ordinary callers take Rust's reading (only a run asked for with
    decide=False is read here), so the run here is a
    stand-in's: it is the way through _dispatch to _solve.spike_decision,
    with each cell's own column (1 for Two, node - 1 for Multi).
    """
    factor = 12.0
    col = _dispatch.axon_column(cell)
    assert col == (1 if isinstance(cell, Two) else 2)
    asked = {}

    def stand_in(*_, **kw):
        asked.update(kw)
        return _trace(fraction * factor, n_states=col + 3, axon_col=col)

    monkeypatch.setattr(_dispatch, "_run", stand_in)
    got = _dispatch._margin_run(
        cell, "EPSG", 5.0, 5.0, 30.0, T_END, 1, None, factor, {}
    )
    assert got == (spiked, 2.0 * fraction * factor + 1.0)
    assert asked["stop_on_spike"] == factor and asked["_decide"] is True


def test_a_real_run_that_settles_just_under_half_the_criterion():
    """The 45-compartment cell, weak input, a criterion of 0.071 mV.

    The run stops as settled with axon - soma at 0.475 of the criterion,
    inside the band that B24 read as a spike. Python's reading of the
    trace says no spike, as Rust's of the same run does. (No such run was
    found for the two-compartment cell: its axon ends below its soma.)
    """
    args = ("EPSGpair", 5, 5.1, 10, 3, "active-full", T_END, -68.0, 1)
    stop = {"stop_on_spike": 0.071, "stop_when_settled": True}
    t, x = multi.mso_axon(*args, **stop)
    last = (x[-1, 2] - x[-1, 0]) / 0.071
    assert t[-1] < T_END - 5  # it stopped early
    assert 0.46 < last < 0.49  # between B24's 0.45 and the settled half
    read = _solve.spike_decision(t, x, 2, 0.071, T_END)
    assert not read.spiked
    assert read == multi.mso_axon(*args, **stop, _decide=True)
