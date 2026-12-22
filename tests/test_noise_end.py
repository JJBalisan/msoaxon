"""The noise input ends at SynParams.t_end, as MATLAB's 0:dt:t_end (A13).

The table used to take the grid point nearest t_end, up to half a step
(5 us) after it, and with it the conductance up to that point.
"""

import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import synaptic

DT = 0.01


def table(t_end):
    return synaptic.synaptic(synaptic.SynParams(t_end=t_end))


@pytest.mark.parametrize(
    "t_end", [20.004, 20.0049999, 20.005, 20.0050001, 20.006]
)
def test_an_end_off_the_grid_keeps_the_points_before_it(t_end):
    t, g = table(t_end)
    assert t[-1] == pytest.approx(20.0, abs=1e-12)
    assert t[-1] <= t_end
    assert synaptic.interp_g(t, g, 20.002) == 0
    assert synaptic.interp_g(t, g, 20.008) == 0


@pytest.mark.parametrize("k", [0, 1, 7, 30, 1000, 2000, 2001, 3000, 12345])
def test_an_end_on_the_grid_keeps_its_point(k):
    # 0.3 / 0.01 is 29.999999999999996, 0.07 / 0.01 is 7.000000000000001
    for t_end in (k * DT, k / 100):
        t, g = table(t_end)
        assert len(t) == k + 1
        assert t.tobytes() == np.arange(0, t_end + DT / 2, DT).tobytes()


def test_the_table_off_the_grid_is_the_start_of_the_one_on_it():
    t1, g1 = table(20.006)
    t2, g2 = table(20.01)
    assert t1.tobytes() == t2[:-1].tobytes()
    # the convolution's last digit may depend on the length (on macOS)
    np.testing.assert_allclose(g1, g2[:-1], rtol=1e-12, atol=1e-12 * g2.max())


@pytest.mark.parametrize("cell", [msoaxon.Two(), msoaxon.Multi()])
def test_a_run_gets_no_input_after_t_end(cell):
    def soma(t_end):
        syn = synaptic.SynParams(t_end=t_end)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", msoaxon.ShortInputWarning)
            return msoaxon.run(cell, "Synaptic", 5.0, 25.0, 0.0, 25.0, syn=syn)

    t_on, y_on = soma(20.0)
    t_off, y_off = soma(20.006)
    late = 20.5
    assert np.interp(late, t_off, y_off[:, 0]) == pytest.approx(
        np.interp(late, t_on, y_on[:, 0]), abs=1e-6
    )


def test_a_float32_end_has_the_table_of_the_equal_float():
    end = np.float32(25.05)
    synaptic._table.cache_clear()
    first = synaptic.synaptic(synaptic.SynParams(t_end=end))
    synaptic._table.cache_clear()
    second = synaptic.synaptic(synaptic.SynParams(t_end=float(end)))
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[0][-1] <= float(end)
