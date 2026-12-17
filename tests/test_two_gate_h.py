"""The two-gate h current (`ih_two_gate`, #248), off by default."""

import dataclasses
import decimal
import math

import numpy as np
import pytest

from msoaxon import (
    _common,
    _dispatch,
    _fast,
    _solve,
    coincidence,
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

FAST = C.HTau(5e3, 3.0, -60.0, 1.5, 40.0, -50.0, 20.0)
SLOW = C.HTau(4e5, 20.0, -59.0, 2.0, 0.5, 40.0, 15.0)
PAIR = C.TwoGateH(0.7, FAST, SLOW)
H = {"ih_vhalf": -62.0, "ih_slope": 7.0, "ih_two_gate": PAIR}
M = {"ais_m_density": 1.5, "node_m_density": 0.3}
ALL = (True,) * 6


def stimulus(name, start=5.0, stop=5.2, amp=60.0):
    syn = synaptic.SynParams(t_end=20.0)
    return _common.stimulus(name, start, stop, amp, 20.0, syn)


def membrane(v0=-68.0, **kw):
    return multi.membrane(v0, **{**H, "rebalance_rest": True, **kw})


def test_off_adds_nothing():
    mem = multi.membrane(-68.0, ih_two_gate=None)
    assert mem.key == multi.membrane(-68.0).key
    assert (mem.blocks, mem.fits) == (7, C.GATE_FITS)
    assert multi.jac_sparsity(mem.morph, mem) is mem.morph.jac
    P = two.get_params(-68.0, 3, 1, "active-full", ih_two_gate=None)
    assert type(P) is two.TwoCptParams
    assert two.initial_state(P).size == 11
    # nor to the key of a membrane with another fit (#246)
    key = multi.membrane(-68.0, ih_slope=8.0).key[-1]
    assert key == ("fits", 1 / 8.0, C.GATE_FITS.ih_tau)


def test_the_key_holds_each_changed_part_of_the_fits():
    tau, kht = C.GATE_FITS.ih_tau, {"kht_vhalf": -44.9, "kht_power": 2}
    for settings, want in (
        ({"ih_two_gate": PAIR}, (0.1, tau, PAIR)),
        (kht, (0.1, tau, 44.9, 6.0, 2.0, 0.0)),
        ({"ih_two_gate": PAIR, **kht}, (0.1, tau, 44.9, 6.0, 2.0, 0.0, PAIR)),
    ):
        key = multi.membrane(-68.0, **settings).key
        assert key == (*multi.membrane(-68.0).key, ("fits", *want))


@pytest.mark.parametrize("tau", [FAST, SLOW])
def test_tau_is_the_formula_and_its_limit(tau):
    def formula(v):
        x = v - tau.v_a
        a = tau.a * x / (1 - math.exp(-x / tau.k_a))
        return tau.num / (a + tau.b * math.exp(-(v - tau.v_b) / tau.k_b))

    V = np.arange(-120.25, 40.0)
    want = np.array([formula(v) for v in V])
    np.testing.assert_allclose(C.tau_ih(V, 1.0, tau), want, rtol=1e-12)
    np.testing.assert_allclose(C.tau_ih(V, 2.5, tau), want / 2.5, rtol=1e-12)
    # 0 / 0 as printed at v_a, which is a v0 a user can ask for
    mean = (formula(tau.v_a - 1e-4) + formula(tau.v_a + 1e-4)) / 2
    assert C.tau_ih(tau.v_a, 1.0, tau) == pytest.approx(mean, rel=1e-7)
    assert C.tau_ih(np.array([tau.v_a]), 1.0, tau) == pytest.approx(mean)


@pytest.mark.parametrize("extra", [{}, M, {"temperature": 30.0}])
def test_multis_slow_gate_is_the_last_block(extra):
    mem = membrane(**extra)
    n, blocks = mem.morph.n, 9 if extra is M else 8
    assert mem.blocks == blocks
    x = multi.initial_state(mem.morph, mem, -68.0)
    assert x.size == blocks * n
    # at rest both gates are at the one steady state, and nothing moves
    np.testing.assert_array_equal(x[-n:], x[6 * n : 7 * n])
    np.testing.assert_array_equal(x[-n:], C.ainf(x[:n], 62.0, 1 / 7.0))
    args = ("none", None, 1, ALL, mem, mem.morph)
    assert np.abs(multi._rhs(0.0, x, *args)).max() < 1e-9
    assert multi.jac_sparsity(mem.morph, mem).shape == (x.size, x.size)
    # away from it: the mixed open fraction, and each gate's own rate
    rng = np.random.default_rng(1)
    x = np.r_[rng.uniform(-90, 0, n), rng.random((blocks - 1) * n)]
    a, b = x[6 * n : 7 * n], x[-n:]
    d = multi._rhs(0.0, x, *args)
    np.testing.assert_array_equal(
        multi._dv(0.0, x, "none", None, 1, mem, mem.morph), d[:n]
    )
    q, inf = mem.ih_rate, C.ainf(x[:n], 62.0, 1 / 7.0)
    for rate, gate, tau in (
        (d[6 * n : 7 * n], a, FAST),
        (d[-n:], b, SLOW),
    ):
        want = (inf - gate) / C.tau_ih(x[:n], q, tau)
        np.testing.assert_allclose(rate, want, rtol=1e-13)
    one = multi.membrane(
        -68.0, rebalance_rest=True, ih_vhalf=-62.0, ih_slope=7.0, **extra
    )
    one = dataclasses.replace(one, vlk=mem.vlk)
    mixed = x[:-n].copy()
    mixed[6 * n : 7 * n] = 0.7 * a + 0.3 * b
    want = multi._dv(0.0, mixed, "none", None, 1, one, one.morph)
    np.testing.assert_allclose(d[:n], want, rtol=1e-9, atol=1e-9)
    # without h in the model both gates are frozen
    frozen = multi._rhs(0.0, x, "none", None, 1, (1, 1, 1, 1, 1, 0), mem)
    assert not frozen[-n:].any() and not frozen[6 * n : 7 * n].any()


def test_rest_is_one_gates():
    """Equal steady states: rest and the resting current do not move."""
    for v0 in (-68.0, -60.0, -59.0):
        mem = membrane(v0)
        one = membrane(v0, ih_two_gate=None)
        np.testing.assert_array_equal(mem.vlk, one.vlk)
        P, Q = (
            two.get_params(v0, 3, 1, "active-full", **{**H, "ih_two_gate": g})
            for g in (PAIR, None)
        )
        assert isinstance(P, two.TwoGateParams)
        for f in dataclasses.fields(Q):
            assert getattr(P, f.name) == getattr(Q, f.name), f.name
        x = two.initial_state(P)
        assert x.size == 13 and x[-1] == x[-2] == x[9] == x[10]
        assert np.abs(two._rhs(0.0, x, P, "none", None)).max() < 1e-12


def test_equal_gates_are_open_as_one_to_the_last_bit():
    a = np.random.default_rng(5).random(1000)
    for share in (0.65, 0.3):
        np.testing.assert_array_equal(C.h_open(a, a, share), a)
    assert C.h_open(1.0, 0.0, 0.65) == 0.65


def test_not_rebalanced_both_gates_start_at_msoaxon_ms_literal():
    mem = multi.membrane(-68.0, ih_two_gate=PAIR)
    x = multi.initial_state(mem.morph, mem, -68.0)
    assert set(x[-45:]) == set(x[6 * 45 : 7 * 45]) == {0.22}


TWO = {"": {}, "M": {"gM1": 20.0}, "KHT2": {"gKHT2": 50.0}}


@pytest.mark.parametrize("extra", sorted(TWO))
def test_twos_slow_gates_come_last(extra):
    P, Q = (
        two.get_params(
            -68.0,
            3,
            1,
            "active-full",
            **TWO[extra],
            **{**H, "ih_two_gate": g},
        )
        for g in (PAIR, None)
    )
    n = two.initial_state(Q).size
    assert two.initial_state(P).size == n + 2
    rng, s = np.random.default_rng(2), stimulus("EPSGpair")
    for v1, v2 in ((-60.0, -59.0), (-90.0, -20.0)):
        x = np.r_[v1, v2, rng.random(n)]
        d = np.array(two._rhs(5.1, x, P, "EPSGpair", s))
        assert two._dv(5.1, x, P, "EPSGpair", s) == list(d[:2])
        mixed = x[:n].copy()
        mixed[9:11] = 0.7 * x[9:11] + 0.3 * x[-2:]
        want = np.array(two._rhs(5.1, mixed, Q, "EPSGpair", s))
        keep = np.r_[0:9, 11:n]
        np.testing.assert_allclose(d[keep], want[keep], rtol=1e-11)
        V = x[:2]
        for rate, gate, tau in (
            (d[9:11], x[9:11], FAST),
            (d[-2:], x[-2:], SLOW),
        ):
            want = (C.ainf(V, 62.0, 1 / 7.0) - gate) / C.tau_ih(V, 1.0, tau)
            np.testing.assert_allclose(rate, want, rtol=1e-13)


@needs_ext
@pytest.mark.parametrize("model_type", ["active-full", "active-KLT"])
@pytest.mark.parametrize("extra", ["", "M", "dendrites", "30 C, slowed"])
def test_rust_multi_matches_numpy(extra, model_type):
    kw = {
        "": {},
        "M": M,
        "dendrites": {"morph": multi.with_dendrites()},
        "30 C, slowed": {"temperature": 30.0, "ih_tau_scale": 1.7},
    }[extra]
    mem = membrane(**kw)
    n = mem.morph.n
    active = tuple(bool(g) for g in multi.ACTIVE_GATES[model_type])
    args = ("EPSGpair", stimulus("EPSGpair"), 1, active, mem, mem.morph)
    rust = _fast._build(*args)
    rng = np.random.default_rng(3)
    for t in (1.0, 5.1):
        V = rng.uniform(-110, 30, n)
        V[:2] = -60.0, -59.0
        x = np.r_[V, rng.random((mem.blocks - 1) * n)]
        want = multi._rhs(t, x, *args)
        np.testing.assert_allclose(rust(t, x), want, rtol=1e-11, atol=1e-13)


@needs_ext
@pytest.mark.parametrize("extra", sorted(TWO))
def test_rust_two_matches_numpy(extra):
    P = two.get_params(-58.0, 3, 1, "active-full", **H, **TWO[extra])
    s = stimulus("EPSGpair")
    rust = _fast._build_two("EPSGpair", s, P)
    rng, n = np.random.default_rng(4), two.initial_state(P).size
    for v1, v2 in ((-60.0, -59.0), (-59.0, -60.0), (-90.0, 10.0)):
        x = np.r_[v1, v2, rng.random(n - 2)]
        want = two._rhs(5.1, x, P, "EPSGpair", s)
        np.testing.assert_allclose(rust(5.1, x), want, rtol=1e-11, atol=1e-13)


RUNS = {
    "multi": ("multi", {"mem": {}}),
    "multi, M": ("multi", {"mem": M}),
    "multi, dendrites": ("multi", {"mem": {"morph": "dendrites"}}),
    "two": ("two", {}),
    "two, KHT2": ("two", TWO["KHT2"]),
}


MODES = ("exact", "fast", "native") if _fast.available() else ("exact",)


COLUMNS = {
    "multi": 8 * 45,
    "multi, M": 9 * 45,
    "multi, dendrites": 8 * 55,
    "two": 13,
    "two, KHT2": 16,
}


def run(name, stim, mode, **kw):
    """A run of RUNS[name] from -60 mV, a removable point, and its V."""
    model, settings = RUNS[name]
    ev = (synaptic.Event(5.0, 1, 60.0), synaptic.Event(5.2, 3, 20.0))
    syn = synaptic.SynParams(t_end=12.0, events=ev)
    amp = {"EPSGpair": 70.0, "Events": 1.0, "step": -2000.0}[stim]
    args = (stim, 5.0, 5.2 if stim == "EPSGpair" else 11.0, amp, 3)
    if model == "two":
        kw = {**H, **settings, **kw}
        return two.two_cpt(*args, "active-full", 12.0, -60.0, 1, syn=syn,
                           mode=mode, **kw)  # fmt: skip
    knobs = {**settings["mem"], **kw}
    if "morph" in knobs:
        knobs["morph"] = multi.with_dendrites()
    mem = membrane(-60.0, **knobs)
    return multi.mso_axon(*args, "active-full", 12.0, -60.0, 1, syn=syn,
                          mem=mem, mode=mode)  # fmt: skip


@needs_ext
@pytest.mark.parametrize("stim", ["EPSGpair", "Events", "step"])
@pytest.mark.parametrize("name", sorted(RUNS))
def test_the_three_modes_agree(name, stim):
    out = {m: run(name, stim, m) for m in ("exact", "fast", "native")}
    assert {y.shape[1] for _, y in out.values()} == {COLUMNS[name]}
    grid, (t, y) = np.linspace(0, 12, 400), out["exact"]
    k = 1 if name.startswith("two") else 2
    for mode in ("fast", "native"):
        for col in (0, k):
            # the golden traces' tolerance
            np.testing.assert_allclose(
                np.interp(grid, out[mode][0], out[mode][1][:, col]),
                np.interp(grid, t, y[:, col]),
                rtol=1e-4,
                atol=5e-3,
            )


@pytest.mark.parametrize("name", ["multi", "two"])
def test_two_equal_gates_are_one_gate(name):
    """Equal time constants: the gates stay equal, whatever the share."""
    grid, n = np.linspace(0, 12, 200), 45 if name == "multi" else 2
    a = slice(6 * n, 7 * n) if name == "multi" else slice(9, 11)
    soma = []
    for share in (0.2, 0.9):
        pair = C.TwoGateH(share, FAST, FAST)
        t, y = run(name, "step", "exact", ih_two_gate=pair)
        np.testing.assert_allclose(y[:, a], y[:, -n:], atol=1e-7)
        soma.append(np.interp(grid, t, y[:, 0]))
    np.testing.assert_allclose(*soma, atol=1e-4)


def test_cells_that_differ_in_one_number_share_no_cache(fresh_quiet_cache):
    """Each has its own key, and its own prefix before the stimulus."""
    other = PAIR._replace(slow=SLOW._replace(num=3e5))
    assert membrane().key != membrane(ih_two_gate=other).key
    text = _dispatch.describe("multi", 3, -68.0, mem=membrane())
    assert "TwoGateH(fast_share=0.7" in text
    for name in ("multi", "two"):
        for mode in MODES:
            _solve.clear_quiet_cache()
            want = run(name, "EPSGpair", mode, ih_two_gate=other)
            _solve.clear_quiet_cache()
            run(name, "EPSGpair", mode)
            got = run(name, "EPSGpair", mode, ih_two_gate=other)
            assert _solve.quiet_cache_len() == 2
            # scipy's solver does not repeat itself to the bit on an Intel Mac:
            # in Apple's Accelerate the norm of a vector depends in its last
            # digit on where the vector lies in memory. The Rust solver does
            if mode == "native":
                np.testing.assert_array_equal(got[1], want[1])


@needs_ext
def test_thresholds_take_the_setting_in_both_cells():
    for cell in (
        Multi(membrane={**H, "rebalance_rest": True}),
        Two(params=H),
    ):
        got = coincidence.coincident_threshold(cell)
        assert 40.0 < got < 60.0


def replaced(**kw):
    return PAIR._replace(fast=FAST._replace(**kw))


def htau(*numbers):
    return PAIR._replace(fast=C.HTau(*numbers))


BAD = {
    "a share above 1": (PAIR._replace(fast_share=1.1), "fast_share"),
    "a share that is nan": (PAIR._replace(fast_share=math.nan), "fast_share"),
    "nan": (replaced(a=math.nan), "fast time constant: a must be 0 or between"),
    "num of 0": (replaced(num=0.0), "num must be between 0.001 and 1e.09"),
    "a negative": (replaced(b=-1.0), "b must be 0 or between"),
    "both rates 0": (replaced(a=0.0, b=0.0), "1e-9 and 1e12 ms"),
    "tau too long": (htau(1e4, 1, 100, 1, 0, 0, 1), "1e-9 and 1e12 ms"),
    "tau too short": (htau(1, 0, 0, 1, 1, 100, 8), "1e-9 and 1e12 ms"),
    # the cases of #248's reviews: a pole at -59.5 mV; 1e20 ms at -198.5; two
    # where an underflow spoilt the value; one whose slope was wrong
    "a pole": (htau(1e4, 1, -59, 0.0005, 1, -200, 0.2), "k_a must be"),
    "a near pole": (htau(1, 1, -198, 0.01, 1e6, -200, 0.025), "k_a must be"),
    "exp underflows": (htau(1e-23, 1e-31, -300, 1, 1e300, -4570, 6), "num"),
    "subnormal": (htau(1.5410880214184536e-9, 1e298, 4999, 7, 0, 0, 1), "num"),
    "a huge a": (htau(1e4, 7.4e22, -60, 0.8, 0, -56, 23), "a must be 0 or"),
    "past a float": (replaced(a=10**400), "seven finite numbers"),
    "slow": (PAIR._replace(slow=SLOW._replace(num=-1.0)), "slow time constant"),
    "six numbers": ((0.5, FAST[:6], SLOW), "must be a constants.TwoGateH"),
    "a float": (0.65, "must be a constants.TwoGateH"),
    "one tau": ((0.65, FAST), "must be a constants.TwoGateH"),
}
for _key, (_low, _high) in C._HTAU_LIMITS.items():
    BAD[f"{_key} too low"] = (
        replaced(**{_key: _low - 1e-3 * abs(_low)}),
        f"fast time constant: {_key} must be",
    )
    BAD[f"{_key} too high"] = (
        replaced(**{_key: _high * 1.001}),
        f"fast time constant: {_key} must be",
    )


def exact_tau(v, tau):
    """HTau's formula in 60 digits (a k_a at its removable point)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        ctx.Emin, ctx.Emax = -99999, 99999
        num, a, v_a, k_a, b, v_b, k_b = map(decimal.Decimal, tau)
        v = decimal.Decimal(v)
        x = (v - v_a) / k_a
        linoid = x / (1 - (-x).exp()) if x else 1
        return float(num / (a * k_a * linoid + b * (-(v - v_b) / k_b).exp()))


def test_tau_keeps_its_digits_in_the_whole_accepted_range():
    """Random numbers from all of it, and its corners, in both languages."""
    rng = np.random.default_rng(248)
    limits = C._HTAU_LIMITS
    taken, mem = 0, membrane()
    stim = ("none", stimulus("none"), 1, ALL)
    for i in range(600):
        numbers = {}
        for key, (low, high) in limits.items():
            if i % 3 == 0:  # a corner
                numbers[key] = float(rng.choice([low, high]))
            elif low > 0:
                numbers[key] = float(np.exp(rng.uniform(*np.log([low, high]))))
            else:
                numbers[key] = rng.uniform(low, high)
        if i % 7 == 0:
            numbers[str(rng.choice(["a", "b"]))] = 0.0
        tau = C.HTau(**numbers)
        V = np.r_[rng.uniform(-200, 100, 40), -200, 100, tau.v_a, tau.v_b, 0]
        want = np.array([exact_tau(v, tau) for v in V])
        # tau_ih itself: whatever the time constant is
        np.testing.assert_allclose(C.tau_ih(V, 1.0, tau), want, rtol=1e-12)
        pair = C.TwoGateH(0.5, tau, SLOW)
        try:
            C.two_gate_h(pair, C.IH_TAU_DORSAL_BAUMANN_2013)
        except ValueError:
            v = np.arange(-200.0, 101.0)
            ms = C.tau_ih(v, 1.0, tau)
            assert ms.min() < 1e-9 or ms.max() > 1e12
            continue
        taken += 1
        # nor is there a pole between two whole mV
        assert 1e-9 / math.e <= want.min() and want.max() <= 1e12 * math.e
        if _fast.available():
            cell = dataclasses.replace(
                mem, fits=mem.fits._replace(two_gate=pair)
            )
            x = np.r_[V, np.full((mem.blocks - 1) * 45, 0.25)]
            got = _fast._build(*stim, cell, cell.morph)(0.0, x)[6 * 45 : 7 * 45]
            rate = (C.ainf(V, 62.0, 1 / 7.0) - 0.25) / want
            np.testing.assert_allclose(got, rate, rtol=1e-11)
    assert taken > 100


@pytest.mark.parametrize("mode", ["exact", "fast", "native"])
def test_a_term_that_is_off_stays_off_outside_the_checked_range(mode):
    """b = 0 times exp(712) at -256 mV was nan, and stopped such a run."""
    if mode != "exact" and not _fast.available():
        pytest.skip("needs the msoaxon-fast extension")
    tau = C.HTau(1e4, 1.0, -200.0, 20.0, 0.0, 100.0, 0.5)
    assert C.tau_ih(-256.0, 1.0, tau) == pytest.approx(2757.97, abs=0.01)
    times, v = [], []
    for t in (tau, tau._replace(v_b=0.0)):
        args = ("step", 1.0, 3.0, -17000.0, 3, "active-full", 4.0, -68.0, 1)
        out = two.two_cpt(*args, ih_two_gate=C.TwoGateH(0.5, t, t), mode=mode)
        times.append(out[0])
        v.append(out[1][:, 0])
    assert v[0].min() < -256.0
    if mode == "native":
        np.testing.assert_allclose(v[0], v[1], rtol=1e-9)
    else:  # equal runs can take other steps on an Intel Mac (5e-4 mV apart)
        grid = np.linspace(0.0, 4.0, 401)
        on_grid = [np.interp(grid, *x) for x in zip(times, v, strict=True)]
        np.testing.assert_allclose(*on_grid, atol=0.005, rtol=0)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name", sorted(BAD))
def test_bad_settings_are_named(name):
    bad, message = BAD[name]
    with pytest.raises(ValueError, match=message):
        multi.membrane(-68.0, ih_two_gate=bad)
    with pytest.raises(ValueError, match=message):
        two.get_params(-68.0, 3, 1, "active-full", ih_two_gate=bad)


def test_it_replaces_ih_tau_fit_and_the_rate_is_checked_too():
    kw = {"ih_two_gate": PAIR, "ih_tau_fit": C.IH_TAU_VENTRAL_BAUMANN_2013}
    for build in (
        lambda: multi.membrane(-68.0, **kw),
        lambda: two.get_params(-68.0, 3, 1, "active-full", **kw),
    ):
        with pytest.raises(ValueError, match="not both"):
            build()
    with pytest.raises(ValueError, match="rate factor"):
        multi.membrane(-68.0, ih_two_gate=PAIR, ih_tau_scale=1e306)
    # a rate factor for h that underflows to 0, with one gate too
    for gates in ({}, {"ih_two_gate": PAIR}):
        with pytest.raises(ValueError, match="ih_tau_scale"):
            multi.membrane(
                -68.0, temperature=-600.0, ih_tau_scale=1e300, **gates
            )
    # a plain tuple is taken as the NamedTuple it stands for
    plain = (0.7, tuple(FAST), list(SLOW))
    assert multi.membrane(-68.0, ih_two_gate=plain).fits.two_gate == PAIR
    P = two.get_params(-68.0, 3, 1, "active-full", ih_two_gate=plain)
    assert P.ih_two_gate == PAIR and isinstance(P.ih_two_gate.slow, C.HTau)
