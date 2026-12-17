"""The h reversal potential (`ih_reversal`, #248), -35 mV by default."""

import dataclasses
import math

import numpy as np
import pytest

from msoaxon import (
    _common,
    _dispatch,
    _fast,
    constants as C,
    multi,
    synaptic,
    two,
)
from msoaxon.models import Multi, Two

needs_ext = pytest.mark.skipif(
    not _fast.available(), reason="needs the msoaxon-fast extension"
)
pytestmark = pytest.mark.filterwarnings("ignore::msoaxon._fast.DriftWarning")

E = -41.5
FAST = C.HTau(5e3, 3.0, -60.0, 1.5, 40.0, -50.0, 20.0)
PAIR = {"ih_two_gate": C.TwoGateH(0.7, FAST, FAST._replace(num=4e4))}
ALL = (True,) * 6
STIM = _common.stimulus(
    "EPSGpair", 5.0, 5.2, 60.0, 20.0, synaptic.SynParams(t_end=20.0)
)


def params(v0=-68.0, **kw):
    return two.get_params(v0, 3, 1, "active-full", **kw)


def test_the_default_changes_nothing():
    assert multi.V_H == params().Vh == C.E_H == -35.0
    for same in (-35.0, -35):
        a, b = multi.membrane(-68.0), multi.membrane(-68.0, ih_reversal=same)
        assert (a.key, a.morph_key, a.fits) == (b.key, b.morph_key, b.fits)
        P = params(ih_reversal=same)
        assert repr(P) == repr(params()) and type(P.Vh) is float


@pytest.mark.parametrize("gates", [{}, PAIR], ids=["one gate", "two gates"])
@pytest.mark.parametrize("morph", [multi.LUMPED, multi.with_dendrites()])
def test_it_moves_multis_h_current_everywhere(morph, gates):
    mem, old = (
        multi.membrane(-68.0, morph=morph, ih_reversal=e, **gates)
        for e in (E, -35.0)
    )
    n = morph.n
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(-90, 0, n), rng.random((mem.blocks - 1) * n)]
    a = x[6 * n : 7 * n]
    if gates:
        a = 0.7 * a + 0.3 * x[-n:]
    args = ("EPSGpair", STIM, 1)
    new = multi._dv(5.1, x, *args, mem, morph)
    want = multi._dv(5.1, x, *args, old, morph) + (
        morph.g_h * a * (E + 35.0) / morph.cap
    )
    np.testing.assert_allclose(new, want, rtol=1e-11, atol=1e-11)
    full = multi._rhs(5.1, x, *args, ALL, mem, morph)
    np.testing.assert_array_equal(full[:n], new)
    if _fast.available():
        rust = _fast._build(*args, ALL, mem, morph)(5.1, x)
        np.testing.assert_allclose(rust, full, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("kind", [None, "chord", "slope"])
@pytest.mark.parametrize("v0", [-68.0, -58.0])
def test_multis_rebalanced_leak_balances_it(v0, kind):
    kw = {"rebalance_rest": True, "klt_to_leak": kind}
    mem, old = (multi.membrane(v0, ih_reversal=e, **kw) for e in (E, -35.0))
    x = multi.initial_state(mem.morph, mem, v0)
    quiet = multi._rhs(0.0, x, "none", None, 1, ALL, mem, mem.morph)
    assert x[0] == v0 and np.abs(quiet).max() < multi._REST_RESIDUAL
    assert mem.morph_key != old.morph_key or kind is None
    if v0 == multi.AXON_REST:  # in closed form, compartment by compartment
        shift = mem.morph.g_h * C.ainf(v0) * (-35.0 - E) / mem.morph.g_lk
        np.testing.assert_allclose(mem.vlk - old.vlk, shift, atol=1e-9)


def test_its_key_names_it_beside_the_other_fits():
    base = multi.membrane(-68.0).key
    entry = ("ih_reversal", E)
    mem = multi.membrane(-68.0, ih_reversal=E)
    assert mem.key == (*base, entry)
    assert f", ih_reversal=({E},)" in _dispatch.describe("multi", 3, -68.0, mem)
    slope = multi.membrane(-68.0, ih_slope=8.0).key
    assert multi.membrane(-68.0, ih_slope=8.0, ih_reversal=E).key == (
        *slope,
        entry,
    )


@pytest.mark.parametrize("extra", [{}, PAIR, {"gh": 70.0}, {"gKHT2": 50.0}])
def test_two_takes_it_and_keeps_every_conductance(extra):
    P, Q = params(ih_reversal=E, **extra), params(**extra)
    moved = {"Vh", "Ih0_1", "Ih0_2"}
    for f in dataclasses.fields(P):
        if f.name not in moved:
            assert getattr(P, f.name) == getattr(Q, f.name), f.name
    assert P.Vh == E
    for k in ("1", "2"):
        want = getattr(P, "gh" + k) * C.ainf(-68.0) * (-68.0 - E)
        assert getattr(P, "Ih0_" + k) == pytest.approx(want, rel=1e-12)
    x = two.initial_state(P)
    assert np.abs(two._rhs(0.0, x, P, "none", None)).max() < 1e-12
    # 0 mV is a value, not "unset"
    assert params(ih_reversal=0.0).Vh == 0.0
    if _fast.available():
        x = np.r_[-90.0, -20.0, np.random.default_rng(2).random(x.size - 2)]
        rust = _fast._build_two("EPSGpair", STIM, P)(5.1, x)
        want = two._rhs(5.1, x, P, "EPSGpair", STIM)
        np.testing.assert_allclose(rust, want, rtol=1e-11, atol=1e-12)


@needs_ext
@pytest.mark.parametrize(
    "cell",
    [
        Multi(membrane={"rebalance_rest": True, "ih_reversal": E}),
        Two(params={"ih_reversal": E}),
    ],
    ids=["multi", "two"],
)
def test_the_three_modes_agree_and_differ_from_the_default(
    cell, fresh_quiet_cache
):
    """A step that opens h, where 6.5 mV of driving force shows."""

    def soma(knobs, mode):
        args = ("step", 2.0, 60.0, -3000.0, 3, "active-full", 60.0, -68.0, 1)
        if isinstance(cell, Two):
            t, y = two.two_cpt(*args, mode=mode, **knobs)
        else:
            mem = multi.membrane(-68.0, **knobs)
            t, y = multi.mso_axon(*args, mem=mem, mode=mode)
        return np.interp(np.linspace(0, 60, 400), t, y[:, 0])

    knobs = dict(cell.params if isinstance(cell, Two) else cell.membrane)
    exact = soma(knobs, "exact")
    for mode in ("fast", "native"):
        np.testing.assert_allclose(
            soma(knobs, mode), exact, rtol=1e-4, atol=5e-3
        )
    default = soma({**knobs, "ih_reversal": -35.0}, "exact")
    assert (default - exact)[-1] > 0.5


@pytest.mark.parametrize("bad", [math.nan, math.inf, -90.0, 69.0, 10**400])
def test_it_lies_between_e_k_and_e_na(bad):
    for build in (multi.membrane, params):
        with pytest.raises(ValueError, match="ih_reversal must be between"):
            build(-68.0, ih_reversal=bad)
