"""The axon's own h activation curve (`ih_axon_curve`, #246), off by default."""

import dataclasses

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

SOMA = {"ih_vhalf": -65.7, "ih_slope": 8.7}
AXON = (-64.4, 10.0)
AXON_ALONE = {"ih_vhalf": AXON[0], "ih_slope": AXON[1]}
BOTH = {**SOMA, "ih_axon_curve": AXON}
TWO_GATES = {"ih_two_gate": C.IH_TWO_GATE_KHURANA_2011}
MORPHS = [multi.LUMPED, multi.with_dendrites()]
ALL = (True,) * 6
STIM = _common.stimulus(
    "EPSGpair", 5.0, 5.2, 60.0, 20.0, synaptic.SynParams(t_end=20.0)
)
gates = pytest.mark.parametrize(
    "more", [{}, TWO_GATES], ids=["one gate", "two gates"]
)


def params(v0=-68.0, node=3, **kw):
    return two.get_params(v0, node, 1, "active-full", **kw)


def in_axon(morph):
    """The compartments that are neither the soma nor a dendrite."""
    out = np.ones(morph.n, dtype=bool)
    out[0] = False
    out[45:] = False
    return out


def test_the_default_changes_nothing():
    a, b = multi.membrane(-68.0), multi.membrane(-68.0, ih_axon_curve=None)
    assert (a.key, a.fits, a.fits.ih_axon) == (b.key, C.GATE_FITS, None)
    P = params(ih_axon_curve=None)
    assert repr(P) == repr(params())
    # the axon's numbers follow the soma's settings
    P = params(**SOMA)
    assert (P.ih_vhalf2, P.ih_k2) == (P.ih_vhalf, P.ih_k) == (65.7, 1 / 8.7)


def test_only_the_soma_the_dendrites_and_the_ais_have_h():
    """So "axon" here means the AIS; the two-compartment axon has it at 3."""
    for morph in MORPHS:
        has = np.flatnonzero(in_axon(morph) & (morph.g_h > 0))
        assert has.tolist() == [1, 2]
        assert [morph.labels[i] for i in has] == ["AIS", "AIS"]


@gates
@pytest.mark.parametrize("morph", MORPHS, ids=["45", "dendrites"])
def test_multis_axon_has_its_curve_and_the_rest_the_somas(morph, more):
    """Each compartment's h gates as if its curve were the whole cell's."""
    mem, soma, axon = (
        multi.membrane(-68.0, morph=morph, **kw, **more)
        for kw in (BOTH, SOMA, AXON_ALONE)
    )
    n = morph.n
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(-90, 0, n), rng.random((mem.blocks - 1) * n)]
    args = ("EPSGpair", STIM, 1, ALL)
    got, s, a = (
        multi._rhs(5.1, x, *args, m, morph).reshape(-1, n)
        for m in (mem, soma, axon)
    )
    want = s.copy()
    want[6:, in_axon(morph)] = a[6:, in_axon(morph)]
    np.testing.assert_allclose(got, want, rtol=1e-13)
    assert (got[6:, in_axon(morph)] != s[6:, in_axon(morph)]).all()
    if _fast.available():
        rust = _fast._build(*args, mem, morph)(5.1, x).reshape(-1, n)
        np.testing.assert_allclose(rust, got, rtol=1e-11, atol=1e-12)


@gates
def test_twos_axon_has_its_curve_and_the_soma_its_own(more):
    P, soma, axon = (params(**kw, **more) for kw in (BOTH, SOMA, AXON_ALONE))
    for f in dataclasses.fields(P):
        of = axon if f.name in AXON_FIELDS else soma
        assert getattr(P, f.name) == getattr(of, f.name), f.name
    n = two.initial_state(P).size
    x = np.r_[-90.0, -20.0, np.random.default_rng(2).random(n - 2)]
    got, s, a = (
        np.array(two._rhs(5.1, x, p, "EPSGpair", STIM)) for p in (P, soma, axon)
    )
    gates2 = [10, n - 1] if more else [10]
    np.testing.assert_array_equal(got[gates2], a[gates2])
    rest = np.setdiff1d(np.arange(2, n), gates2)
    np.testing.assert_array_equal(got[rest], s[rest])
    if _fast.available():
        rust = _fast._build_two("EPSGpair", STIM, P)(5.1, x)
        np.testing.assert_allclose(rust, got, rtol=1e-11, atol=1e-12)


AXON_FIELDS = ("gh2", "Ih0_2", "ih_vhalf2", "ih_k2")


def test_twos_fixed_gh_is_split_as_without_it():
    P, Q = params(**BOTH, gh=70.0), params(**SOMA, gh=70.0)
    assert (P.gh1, P.gh2) == (Q.gh1, Q.gh2) and P.gh2 > 0
    open2 = 1 / (1 + np.exp((-68.0 - AXON[0]) / AXON[1]))
    want = P.gh2 * open2 * (-68.0 + 35.0)
    assert P.Ih0_2 == pytest.approx(want, rel=1e-12)
    assert P.Ih0_1 == Q.Ih0_1


@gates
@pytest.mark.parametrize("morph", MORPHS, ids=["45", "dendrites"])
@pytest.mark.parametrize("v0", [-68.0, -58.0])
@pytest.mark.parametrize("kind", [None, "chord", "slope"])
def test_multis_rebalanced_rest_holds(v0, morph, more, kind):
    kw = {"morph": morph, "rebalance_rest": True, "klt_to_leak": kind, **more}
    mem, soma = (multi.membrane(v0, **kw, **k) for k in (BOTH, SOMA))
    x = multi.initial_state(mem.morph, mem, v0)
    quiet = multi._rhs(0.0, x, "none", None, 1, ALL, mem, mem.morph)
    assert x[0] == v0 and np.abs(quiet).max() < multi._REST_RESIDUAL
    ais = [1, 2]
    if v0 == multi.AXON_REST:  # in closed form: the AIS's leak alone moves
        assert (mem.vlk != soma.vlk).nonzero()[0].tolist() == ais
    V = x[: morph.n]
    open_ais = 1 / (1 + np.exp((V[ais] - AXON[0]) / AXON[1]))
    np.testing.assert_allclose(x[6 * morph.n :][ais], open_ais, rtol=1e-12)
    # klt_to_leak's cache key, which holds the gates its leak is built from
    assert (mem.morph_key != soma.morph_key) == (kind is not None)


@gates
@pytest.mark.parametrize("node", [3, 5])
def test_twos_rest_holds(node, more):
    for v0 in (-68.0, -58.0):
        for gh in ({}, {"gh": 70.0}):
            P = params(v0, node, **BOTH, **gh, **more)
            d = two._rhs(0.0, two.initial_state(P), P, "none", None)
            assert np.abs(d).max() < 1e-9


def test_its_key_names_it_beside_the_other_fits():
    entry = ("ih_axon_curve", *AXON)
    mem = multi.membrane(-68.0, ih_axon_curve=AXON)
    assert mem.key == (*multi.membrane(-68.0).key, entry)
    text = _dispatch.describe("multi", 3, -68.0, mem)
    assert ", ih_axon_curve=(-64.4, 10.0)" in text
    e_h = ("ih_reversal", -38.0)
    kw = {**BOTH, "ih_reversal": -38.0}
    assert multi.membrane(-68.0, **kw).key == (
        *multi.membrane(-68.0, **SOMA).key,
        e_h,
        entry,
    )


def test_the_stability_check_sees_it(monkeypatch):
    """The same axon curve as the soma's is the same rest; another is not."""

    def worst(**kw):
        return two._leading_eigenvalue(params(**kw), STIM)

    assert worst(**SOMA, ih_axon_curve=(-65.7, 8.7)) == worst(**SOMA)
    assert worst(**SOMA, ih_axon_curve=(-90.0, 2.0), gh=70.0) != worst(
        **SOMA, gh=70.0
    )
    seen = []
    monkeypatch.setattr(
        multi, "_warn_if_unstable", lambda mem, *_: seen.append(mem.fits)
    )
    multi.membrane(-68.0, rebalance_rest=True, **BOTH)
    assert [f.ih_axon for f in seen] == [AXON]


@pytest.mark.parametrize(
    "curve",
    [
        *("12", b"12", ("-64", "10"), -64.4, (None, 2), (-64.4, None)),
        *((-64.4,), (-64.4, 10.0, 1.0), (np.nan, 10.0), (-64.4, np.inf)),
        *((-64.4, 0.0), (-64.4, -10.0), (-64.4, 1e-320), (10**400, 10.0)),
    ],
    ids=repr,
)
def test_anything_but_two_numbers_is_refused(curve):
    for build in (multi.membrane, params):
        with pytest.raises(ValueError, match="ih_axon_curve must be two fin"):
            build(-68.0, ih_axon_curve=curve)


def test_a_numpy_midpoint_opens_both_compartments_alike():
    """In float32 the soma's share at rest is 1e-7 off the float's."""
    P = params(ih_vhalf=np.float32(-65.7), ih_slope=8.7)
    Q = params()
    assert P.gh2 / P.gh1 == pytest.approx(Q.gh2 / Q.gh1, rel=1e-13)
    assert P.Ih0_2 / P.gh2 == pytest.approx(P.Ih0_1 / P.gh1, rel=1e-13)


def test_two_names_an_axon_curve_shut_at_rest():
    with pytest.raises(ValueError, match=r"ih_axon_curve=\(-300.0, 8.0\).*sh"):
        params(**SOMA, ih_axon_curve=(-300.0, 8.0))
    P = params(**SOMA, ih_axon_curve=(-300.0, 8.0), gh=70.0)
    assert P.gh2 > 0 and abs(P.Ih0_2) < 1e-9


@needs_ext
@pytest.mark.parametrize(
    "cell",
    [
        Multi(membrane={**BOTH, "rebalance_rest": True}),
        Multi(membrane={**BOTH, **TWO_GATES, "rebalance_rest": True}),
        Two(params=BOTH),
        Two(params={**BOTH, **TWO_GATES}),
    ],
    ids=["multi", "multi, two gates", "two", "two, two gates"],
)
def test_the_three_modes_agree(cell, fresh_quiet_cache):
    """A hyperpolarising step, then h gates far from rest in the axon."""
    args = ("step", 2.0, 60.0, -3000.0, 3, "active-full", 70.0, -68.0, 1)
    grid = np.linspace(0, 70, 400)

    def gates_in_axon(mode):
        if isinstance(cell, Two):
            t, y = two.two_cpt(*args, mode=mode, **dict(cell.params))
            a = y[:, 10]
        else:
            mem = multi.membrane(-68.0, **dict(cell.membrane))
            t, y = multi.mso_axon(*args, mem=mem, mode=mode)
            a = y[:, 6 * 45 + 1]
        return np.interp(grid, t, a)

    exact = gates_in_axon("exact")
    assert np.ptp(exact) > 0.02
    for mode in ("fast", "native"):
        np.testing.assert_allclose(gates_in_axon(mode), exact, atol=1e-4)
