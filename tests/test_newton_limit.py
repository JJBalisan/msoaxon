"""Long native runs whose Newton failures add up (#245).

diffsol counts every Newton failure since the solver was built against its
limit of 50. Each of these runs passes it, one recovered failure at a time,
in its one long segment, and raised RuntimeError before Integrator::run
(integrate.rs) made the limit per step.
"""

import numpy as np
import pytest
import test_golden

import msoaxon
from msoaxon import _fast, multi, synaptic

pytestmark = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", "native")
    monkeypatch.setitem(_fast._STATE, "warned_native", True)


def run(cell, g_e, t_end):
    syn = synaptic.SynParams(t_end=t_end, freq=350.0, gE=g_e, random_in=1396)
    return msoaxon.run(cell, "Synaptic", 5.0, t_end, 0.0, t_end, syn=syn)


def test_the_run_of_issue_245_finishes():
    morph = multi.with_axon(myelin_cap=0.02)
    t, x = run(msoaxon.Multi(morph=morph), 4e7, 200.0)
    assert t[-1] == 200.0
    # a tighter run takes other steps (fast mode agrees too, but takes 15 s)
    t_ref, x_ref = run(msoaxon.Multi(morph=morph, tol=1e-9), 4e7, 200.0)
    # it failed at 181.8 ms
    times = np.linspace(180.0, 200.0, 201)
    for col in (0, 2):
        np.testing.assert_allclose(
            np.interp(times, t, x[:, col]),
            np.interp(times, t_ref, x_ref[:, col]),
            **test_golden.TOLERANCE,
        )


def test_a_long_default_run_finishes():
    # the default two-compartment cell at the default drive failed at 876 ms
    t, x = run(msoaxon.Two(), 1.3e7, 1000.0)
    assert t[-1] == 1000.0
    assert np.isfinite(x).all()
