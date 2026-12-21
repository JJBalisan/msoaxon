"""Cells that cannot fire, driven up to the searches' ceiling (#339).

A search on such a cell ends at 1 uA, where the voltage is thousands of mV
and the exps in the gates' time constants overflow. Native mode's Jacobian
then held a NaN in a window 8 mV wide, and a run that updated it there failed
with "Step size is too small".
"""

import against_reference
import numpy as np
import pytest

import msoaxon
from msoaxon import _fast, constants, somatic

native = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", "native")
    monkeypatch.setitem(_fast._STATE, "warned_native", True)


def step(cell, amp):
    return msoaxon.run(cell, "step", 5.0, 55.0, amp, 60.0)


@native
@pytest.mark.parametrize(
    "cell",
    [
        msoaxon.Two(model_type="active-H", node=9),  # the cells of #339
        msoaxon.Two(model_type="active-H", node=11, v0=-63.0),
        msoaxon.Two(model_type="active-KLT", node=9),
        msoaxon.Multi(model_type="active-H"),
        msoaxon.Multi(model_type="active-KLT"),
    ],
    ids=lambda c: f"{type(c).__name__}-{c.model_type}-{c.node}",
)
def test_a_cell_that_cannot_fire_has_no_rheobase(cell):
    # as scipy's solver over numpy's equations found, in minutes
    assert somatic.rheobase_current(cell) == np.inf


@native
@pytest.mark.parametrize(
    ("cell", "held"),
    [
        (msoaxon.Two(model_type="passive"), 4892.0),  # tau_w
        (msoaxon.Multi(model_type="active-KLT"), -5736.0),  # tau_z
    ],
    ids=["Two", "Multi"],
)
def test_a_voltage_held_where_a_time_constant_overflows(cell, held):
    # nothing but leak and axial currents is left at these voltages, so the
    # soma's is linear in the current: hold it in the middle of the window
    amps = np.copysign([1e5, 2e5], held)
    volts = [step(cell, amp)[1][:, 0] for amp in amps]
    v = [x[np.abs(x).argmax()] for x in volts]
    amp = amps[0] + (held - v[0]) * (amps[1] - amps[0]) / (v[1] - v[0])
    t, x = step(cell, amp)
    assert np.abs(x[:, 0]).max() == pytest.approx(abs(held), abs=1.0)
    with np.errstate(over="ignore"):
        t_ref, x_ref = against_reference.run(cell, "step", 5.0, 55.0, amp, 60.0)
    # while it is held: a line between two steps misses the curves at the edges
    times = np.linspace(20, 54, 35)
    for col in (0, 1):
        np.testing.assert_allclose(
            np.interp(times, t, x[:, col]),
            np.interp(times, t_ref, x_ref[:, col]),
            rtol=1e-4,
            atol=0.05,
        )


@native
def test_a_two_gate_h_current_where_its_time_constant_overflows():
    # tau = 1e5 / exp(-V / 6.5) is infinite from 4630 mV on: the gate stands
    # still, and its derivative was NaN
    tau = constants.HTau(1e5, 0, 0, 10, 1, 0, 6.5)
    pair = constants.TwoGateH(0.5, tau, tau)
    cell = msoaxon.Two(model_type="active-H", params={"ih_two_gate": pair})
    held = (cell, "step", 1.0, 3.0, 5e5, 5.0)
    t, x = msoaxon.run(*held)
    assert np.abs(x[:, :2]).max() > 4631
    with np.errstate(over="ignore"):
        t_ref, x_ref = against_reference.run(*held)
    times = np.linspace(1.5, 2.9, 15)
    for col in (0, 1):
        np.testing.assert_allclose(
            np.interp(times, t, x[:, col]),
            np.interp(times, t_ref, x_ref[:, col]),
            rtol=1e-3,
        )
