"""The Scott et al 2010 Na inactivation setting (#79).

constants.NA_VHALF_SCOTT_2010 (-77 mV) at the soma, selected with
soma_na_vhalf or the SCOTT_2010_NA presets of multi and two. The default
stays -62.5 mV, so nothing published moves; with the model's own slope the
setting gives about 92% of somatic Na channels inactivated at -58 mV.
"""

import dataclasses

import numpy as np
import pytest

from msoaxon import constants as C, multi, synaptic, two

# Scott, Mathews & Golding 2010: about 92% inactivated at rest, about -58 mV
SCOTT_REST = -58.0
SCOTT_INACTIVATED = 0.92


def _inactivated(v, neg_vhalf):
    """The fraction of Na channels inactivated at v [mV]."""
    return 1.0 - float(C.hinf(v, neg_vhalf))


def test_constants():
    assert C.NA_VHALF_DEFAULT == -62.5
    assert C.NA_VHALF_SCOTT_2010 == -77.0
    assert C.NA_H_SLOPE == 7.77
    # the default of hinf is the default V-half
    assert C.hinf(-60.0) == C.hinf(-60.0, -C.NA_VHALF_DEFAULT)
    assert multi.SCOTT_2010_NA["soma_na_vhalf"] == C.NA_VHALF_SCOTT_2010
    assert two.SCOTT_2010_NA == {"soma_na_vhalf": C.NA_VHALF_SCOTT_2010}


def test_hinf_reproduces_scott_and_the_issue_table():
    """The 2 x 2 of #79's inactivated fractions, from constants.hinf."""
    frac = {
        (v, vh): _inactivated(v, -vh)
        for v in (-68.0, -58.0)
        for vh in (C.NA_VHALF_DEFAULT, C.NA_VHALF_SCOTT_2010)
    }
    assert frac[(-68.0, -62.5)] == pytest.approx(0.33, abs=0.005)
    assert frac[(-68.0, -77.0)] == pytest.approx(0.76, abs=0.005)
    assert frac[(-58.0, -62.5)] == pytest.approx(0.64, abs=0.005)
    assert frac[(SCOTT_REST, -77.0)] == pytest.approx(
        SCOTT_INACTIVATED, abs=0.005
    )


def test_multi_default_membrane_unchanged():
    """membrane() is membrane(soma_na_vhalf=-62.5) everywhere."""
    d = multi.membrane(-68.0)
    e = multi.membrane(-68.0, soma_na_vhalf=C.NA_VHALF_DEFAULT)
    assert d.key == e.key
    np.testing.assert_array_equal(d.na_vhalf, np.full(multi.N, 62.5))
    np.testing.assert_array_equal(d.vlk, e.vlk)
    assert d.y0_gates is None and d.v_rest is None


def test_multi_scott_rests_92_percent_inactivated():
    mem = multi.membrane(SCOTT_REST, **multi.SCOTT_2010_NA)
    # the soma only: the AIS and the axon keep the default
    assert mem.na_vhalf[0] == -C.NA_VHALF_SCOTT_2010
    np.testing.assert_array_equal(mem.na_vhalf[1:], 62.5)
    v_soma = SCOTT_REST if mem.v_rest is None else mem.v_rest[0]
    assert v_soma == pytest.approx(SCOTT_REST, abs=1e-6)
    h_soma = mem.y0_gates[1][0]
    assert 1.0 - h_soma == pytest.approx(SCOTT_INACTIVATED, abs=0.005)


def test_multi_scott_run_holds_rest():
    """A run without input at the Scott setting stays at -58 mV."""
    mem = multi.membrane(SCOTT_REST, **multi.SCOTT_2010_NA)
    t, y = multi.mso_axon(
        "step", 0.0, 1.0, 0.0, 3, "active-full", 20.0, SCOTT_REST, 1,
        mem=mem, mode="exact",
    )  # fmt: skip
    n = multi.N
    assert abs(y[-1, 0] - SCOTT_REST) < 1e-3
    assert 1.0 - y[-1, 2 * n] == pytest.approx(SCOTT_INACTIVATED, abs=0.005)


def test_two_default_params_unchanged():
    d = two.get_params(-68.0, 3, 1, "active-full")
    e = two.get_params(
        -68.0, 3, 1, "active-full", soma_na_vhalf=C.NA_VHALF_DEFAULT
    )
    for f in dataclasses.fields(d):
        assert getattr(d, f.name) == getattr(e, f.name), f.name
    assert d.na_vhalf1 == d.na_vhalf2 == 62.5


def test_two_default_run_unchanged():
    """two_cpt's default trace is bit-identical to the explicit -62.5."""
    syn = synaptic.SynParams()
    args = ("EPSG", 1.0, 2.0, 30.0, 3, "active-full", 5.0, -68.0, 1, syn)
    t0, x0 = two.two_cpt(*args, mode="exact")
    t1, x1 = two.two_cpt(*args, mode="exact", soma_na_vhalf=C.NA_VHALF_DEFAULT)
    np.testing.assert_array_equal(t0, t1)
    np.testing.assert_array_equal(x0, x1)


def test_two_scott_rests_92_percent_inactivated():
    p = two.get_params(SCOTT_REST, 3, 1, "active-full", **two.SCOTT_2010_NA)
    assert p.na_vhalf1 == -C.NA_VHALF_SCOTT_2010
    assert p.na_vhalf2 == 62.5
    t, x = two.two_cpt(
        "step", 0.0, 1.0, 0.0, 3, "active-full", 20.0, SCOTT_REST, 1,
        mode="exact", **two.SCOTT_2010_NA,
    )  # fmt: skip
    assert abs(x[-1, 0] - SCOTT_REST) < 1e-6
    # state order V1, V2, w1, h1, ...: h1 is the soma's inactivation gate
    assert 1.0 - x[-1, 3] == pytest.approx(SCOTT_INACTIVATED, abs=0.005)
