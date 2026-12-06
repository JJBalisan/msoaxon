"""The two-compartment model's axon (AIS) KHT, off by default (#85).

Off: TwoCptParams, the state and every run are as before, bit for bit. On:
rest stays a steady state, the gate p2 is the soma's KHT gate at V2, _dv
agrees with _rhs, the Rust right-hand side agrees with numpy (rtol 1e-12;
bit for bit on darwin-arm64) and native runs agree with exact ones.
"""

import math
import platform
import sys
import warnings

import numpy as np
import pytest

from msoaxon import _common, _fast, coincidence, constants as C, synaptic, two

BITWISE = sys.platform == "darwin" and platform.machine() == "arm64"
needs_ext = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
# Goldwyn et al 2019's passive calibration and Jing et al 2025's deprivation
# scenario on it, as in test_kv7.py
GOLDWYN = {"r1": 8.5, "tau_est": 0.34, "gKHT": 0.0}
DEPRIVED = {"klt_to_m": True, "axon_cap_scale": 1.5, "axon_leak_scale": 1.5}


# --- off ---------------------------------------------------------------------


def test_off_by_default_is_eleven_states_and_the_same_parameters():
    base = two.get_params(-68.0, 3, 1, "active-full")
    for P in (base, two.get_params(-68.0, 3, 1, "active-full", gKHT2=0.0)):
        assert (P.gKHT2, P.IKHT0_2, P.has_kht2, P.has_u) == (0, 0, False, False)
        assert two.initial_state(P).size == 11
    zero = two.get_params(-68.0, 3, 1, "active-full", gKHT2=0.0)
    assert vars(zero) == vars(base)
    # with M alone the state is still 13
    m = two.get_params(-68.0, 3, 1, "active-full", gM2=5.0)
    assert m.has_u and not m.has_kht2 and two.initial_state(m).size == 13


def test_off_runs_are_bit_for_bit_as_before():
    args = ("EPSGpair", 5, 5, 60.0, 3, "active-full", 12, -68.0, 1)
    t0, x0 = two.two_cpt(*args, mode="exact")
    t1, x1 = two.two_cpt(*args, mode="exact", gKHT2=0.0)
    np.testing.assert_array_equal(t0, t1)
    np.testing.assert_array_equal(x0, x1)


# --- on ----------------------------------------------------------------------


def test_on_appends_p2_after_the_m_gates_at_rest():
    P = two.get_params(-58.0, 3, 1, "active-full", gKHT2=150.0, **GOLDWYN)
    assert P.has_kht2 and P.has_u and not P.has_m
    assert P.gKHT2 == 150.0
    want = 150.0 * C.pinf(-58.0) * (-58.0 - P.VK)
    assert want == P.IKHT0_2
    x0 = two.initial_state(P)
    assert x0.size == 14
    assert x0[11] == x0[12] == C.uinf(-58.0)
    assert x0[13] == C.pinf(-58.0)
    # rest stays a steady state: the resting current is subtracted
    assert np.abs(two._rhs(0.0, x0, P, "none", None)).max() < 1e-12


def test_the_leak_and_every_other_conductance_keep_their_value():
    base = two.get_params(-58.0, 3, 1, "active-full", **GOLDWYN, **DEPRIVED)
    on = two.get_params(
        -58.0, 3, 1, "active-full", gKHT2=225.0, **GOLDWYN, **DEPRIVED
    )
    changed = {k for k in vars(base) if vars(base)[k] != vars(on)[k]}
    assert changed == {"gKHT2", "IKHT0_2"}


def test_p2_is_the_soma_s_kht_gate_at_v2_and_dv_matches():
    P = two.get_params(
        -58.0, 3, 1, "active-full", gKHT2=150.0, gM1=20.0, **GOLDWYN, **DEPRIVED
    )
    syn = synaptic.SynParams(t_end=20.0)
    s = _common.stimulus("EPSGpair", 5.0, 5.2, 40.0, 20.0, syn)
    x = two.initial_state(P) + np.linspace(-0.05, 0.05, 14)
    x[1] = -20.0
    f = two._rhs(5.3, x, P, "EPSGpair", s)
    assert f[13] == (C.pinf(x[1]) - x[13]) / C.taup(x[1])
    np.testing.assert_array_equal(two._dv(5.3, x, P, "EPSGpair", s), f[:2])
    # the axon loses exactly IKHT2 / cap2 against the same cell without it
    off = two.get_params(
        -58.0, 3, 1, "active-full", gM1=20.0, **GOLDWYN, **DEPRIVED
    )
    g = two._rhs(5.3, x[:13], off, "EPSGpair", s)
    ikht2 = P.gKHT2 * x[13] * (x[1] - P.VK) - P.IKHT0_2
    assert g[1] - f[1] == pytest.approx(ikht2 / P.cap2, rel=1e-12)
    assert f[0] == g[0] and f[2:13] == g[2:13]


def test_the_axonal_kht_makes_the_cell_less_excitable():
    # Goldwyn's passive targets: the pair threshold goes up with gKHT2
    kw = dict(GOLDWYN)
    ths = [
        coincidence.threshold(
            "two", 0.0, 3, -58.0, model_kw={**kw, "gKHT2": g}, rel_tol=1e-3
        )
        for g in (0.0, 150.0, 600.0)
    ]
    assert ths[0] < ths[1] < ths[2]


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"gKHT2": -1.0}, "gKHT2"),
        ({"gKHT2": math.nan}, "gKHT2"),
        ({"gKHT2": math.inf}, "gKHT2"),
    ],
)
def test_bad_values_are_rejected(kw, match):
    with pytest.raises(ValueError, match=match):
        two.get_params(-68.0, 3, 1, "active-full", **kw)


@pytest.mark.parametrize("model_type", ["active-KLT", "active-H", "passive"])
def test_it_needs_a_model_type_with_kht(model_type):
    with pytest.raises(ValueError, match="gKHT2 needs a model type with KHT"):
        two.get_params(-68.0, 3, 1, model_type, gKHT2=10.0)
    # 0 is allowed with any model type: it is no channel
    assert not two.get_params(-68.0, 3, 1, model_type, gKHT2=0.0).has_kht2
    assert two.get_params(-68.0, 3, 1, "active-KHT", gKHT2=10.0).has_kht2


# --- numpy against Rust ------------------------------------------------------


def _assert_same(got, want):
    if BITWISE:
        np.testing.assert_array_equal(got, want)
        return
    for block in (slice(0, 2), slice(2, 11), slice(11, 14)):
        g, w = got[block], want[block]
        atol = max(1e-12 * float(np.max(np.abs(w))), 1e-15)
        np.testing.assert_allclose(g, w, rtol=1e-12, atol=atol)


@needs_ext
@pytest.mark.parametrize("with_m", [False, True])
@pytest.mark.parametrize("input_node", [1, 2])
def test_rust_two_rhs_matches_numpy_with_kht2(with_m, input_node):
    extra = DEPRIVED if with_m else {}
    P = two.get_params(
        -58.0, 3, input_node, "active-full", gKHT2=150.0, **GOLDWYN, **extra
    )
    syn = synaptic.SynParams(t_end=60.0)
    s = _common.stimulus("EPSGpair", 5.0, 5.2, 40.0, 60.0, syn)
    fast = _fast._build_two("EPSGpair", s, P)
    rng = np.random.default_rng(85)
    for t in (1.0, 5.1, 5.3, 30.0):
        xs = [two.initial_state(P)]
        for _ in range(4):
            xs.append(np.concatenate([rng.uniform(-90, 40, 2), rng.random(12)]))
        for x in xs:
            want = np.array(two._rhs(t, x, P, "EPSGpair", s))
            got = fast(t, x)
            assert got.shape == want.shape == (14,)
            _assert_same(got, want)


@needs_ext
@pytest.mark.filterwarnings("ignore::msoaxon.DriftWarning")
# 400 pA stays subthreshold. 6 nA takes V2 over Jing et al's -20 mV spike
# criterion (scripts/jing_deprivation.py), which this cell first reaches
# between about 4.3 and 5.2 nA (#85's table), so the two modes are compared
# through a spike with the axon's KHT active
@pytest.mark.parametrize("amp", [400.0, 6000.0])
def test_native_matches_exact_with_kht2(amp):
    # the golden traces' tolerance, as test_kv7.py's
    runs = {
        mode: two.two_cpt(
            "step",
            5,
            40,
            amp,
            3,
            "active-full",
            50,
            -58.0,
            1,
            mode=mode,
            gKHT2=225.0,
            **GOLDWYN,
            **DEPRIVED,
        )  # fmt: skip
        for mode in ("exact", "native")
    }
    assert runs["native"][1].shape[1] == 14
    for mode in runs:
        spiked = runs[mode][1][:, 1].max() >= -20.0
        assert spiked == (amp > 5226.0), mode
    grid = np.linspace(0, 50, 1000)
    for col in (0, 1):
        a = np.interp(grid, runs["exact"][0], runs["exact"][1][:, col])
        b = np.interp(grid, runs["native"][0], runs["native"][1][:, col])
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=5e-3)


@needs_ext
def test_a_rust_two_rhs_with_kht2_rejects_an_m_sized_state():
    P = two.get_params(-68.0, 3, 1, "active-full", gKHT2=10.0)
    syn = synaptic.SynParams(t_end=20.0)
    s = _common.stimulus("step", 5.0, 10.0, 100.0, 20.0, syn)
    fast = _fast._build_two("step", s, P)
    with warnings.catch_warnings(), pytest.raises(ValueError):
        warnings.simplefilter("ignore")
        fast(1.0, two.initial_state(P)[:13])
