"""The rebalanced rest (#128): soma-only rebalance, steady state, stability.

membrane(rebalance_rest=True) rebalances the soma, AIS and dendrites to v0
and the axon to axon_rest (default -68 mV), root-finds the steady state when
the two differ, and warns when the rest is unstable. A whole cable rebalanced
to -58 mV fires from its nodes at 461 Hz.
"""

import dataclasses
import importlib.util
import pathlib
import re
import sys
import warnings

import numpy as np
import pytest
from against_reference import multi_rates, multi_reference, two_reference
from numpy._core._multiarray_umath import __cpu_features__ as cpu
from reference import solve

import msoaxon
from msoaxon import (
    _common,
    _fast,
    _parallel,
    coincidence,
    constants as C,
    measure,
    models,
    multi,
    resonance,
    synaptic,
    two,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
D = multi.with_dendrites()
needs_ext = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)


def _uniform_vlk(v0, morph=multi.LUMPED, **knobs):
    """membrane()'s leak reversals before #128: every compartment at v0."""
    mem = multi.membrane(v0, morph=morph, **knobs)  # for g_klt, na_vhalf
    V = np.full(morph.n, float(v0))
    mi, hi, pi, wi, zi = (
        C.minf(V),
        C.hinf(V, mem.na_vhalf),
        C.pinf(V),
        C.winf(V),
        C.zinf(V),
    )
    I_ion = (
        C.na_open(mi, hi, morph.g_na) * (V - multi.V_NA)
        + morph.g_kht * pi * (V - multi.V_K)
        + mem.g_klt * wi**4 * zi * (V - multi.V_K)
        + morph.g_h * C.ainf(V) * (V - multi.V_H)
    )
    return V + I_ion / morph.g_lk


def _quiet(mem):
    """Builds mem with UnstableRestWarning raised as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        return mem()


def _residual(mem):
    x = multi.initial_state(mem.morph, mem, mem.key[0])
    return np.abs(multi_rates(0.0, x, "none", None, 1, (True,) * 6, mem)).max()


@pytest.mark.parametrize(
    "v0, morph, knobs",
    [
        (-68.0, multi.LUMPED, {}),
        (-68.0, multi.LUMPED, {"soma_klt_scale": 0, "ais_klt_scale": 0}),
        (-68.0, multi.LUMPED, {"soma_klt_scale": 3, "soma_na_vhalf": -77}),
        (-68.0, D, {"dendrite_klt_scale": 2.0}),
        (-58.0, multi.LUMPED, {"axon_rest": -58.0}),
    ],
)
def test_uniform_rebalance_is_unchanged_bit_for_bit(v0, morph, knobs):
    # at v0 = -68 the default axon_rest is v0, so the cable is rebalanced as
    # before #128 (the rebalanced golden traces depend on it); so is a whole
    # cable rebalanced to v0 by asking for it. A uniform -68 rest must not
    # warn (an error here); the whole cable at -58 must
    def build():
        return multi.membrane(v0, morph=morph, rebalance_rest=True, **knobs)

    if v0 == -68.0:
        mem = _quiet(build)
    else:
        with pytest.warns(multi.UnstableRestWarning):
            mem = build()
    rest = {k: v for k, v in knobs.items() if k != "axon_rest"}
    assert mem.vlk.tobytes() == _uniform_vlk(v0, morph, **rest).tobytes()
    assert mem.v_rest is None
    x = multi.initial_state(morph, mem, v0)
    assert np.array_equal(x[: morph.n], np.full(morph.n, v0))


def test_axon_rest_needs_a_rebalance():
    with pytest.raises(ValueError, match="axon_rest needs rebalance_rest"):
        multi.membrane(-58.0, axon_rest=-58.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_axon_rest_must_be_finite(bad):
    with pytest.raises(ValueError, match="axon_rest must be finite"):
        multi.membrane(-58.0, rebalance_rest=True, axon_rest=bad)


TWO_UNSTABLE = ("EPSG", 5, 10, 100, 9, "active-full", 6, -50.0, 1)


def test_two_cpt_warns_at_an_unstable_rest():
    with pytest.warns(multi.UnstableRestWarning, match="node 9"):
        two.two_cpt(*TWO_UNSTABLE)


@pytest.mark.parametrize("v0", [-68.0, -58.0])
@pytest.mark.parametrize("node", [3, 5])
def test_two_cpt_is_quiet_at_the_published_rests(node, v0):
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        two.two_cpt("EPSG", 5, 10, 0.0, node, "active-full", 6, v0, 1)


def test_two_cpt_is_quiet_with_frozen_gates():
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        two.two_cpt("step", 5, 10, 2.0, 3, "passive", 6, -68.0, 1)


def test_two_cpt_warns_at_the_caller():
    with pytest.warns(multi.UnstableRestWarning) as record:
        two.two_cpt(*TWO_UNSTABLE)
    assert record[0].filename == __file__


def test_two_cpt_reports_the_leading_eigenvalue():
    # pinned values, so a Jacobian off by a factor fails
    with pytest.warns(multi.UnstableRestWarning, match=r"is \+73\.711 /ms"):
        two.two_cpt(*TWO_UNSTABLE)
    s = _common.stimulus("EPSG", 5, 10, 0.0, 6, synaptic.SynParams(t_end=6))
    P = two.get_params(-68.0, 3, 1, "active-full")
    assert two._leading_eigenvalue(P, s) == pytest.approx(-0.00299, rel=1e-3)


def test_two_cpt_threshold_sits_between_the_closest_rests():
    # the least unstable rest measured, +0.0088 /ms; the published rests lead
    # at -0.0028 /ms or below (test_two_cpt_is_quiet_at_the_published_rests)
    with pytest.warns(multi.UnstableRestWarning, match=r"is \+0\.009 /ms"):
        two.two_cpt("EPSG", 5, 10, 0.0, 32, "active-full", 6, -65.0, 1)


# explicit values for every per-node lookup, so nodes 9 and 20 share P
SAME_P = {
    "couple12": C.COUPLING1[7],
    "couple21": C.COUPLING2[7],
    "area_ratio": C.AREA_RATIO[8],
    "klt1": C.KLT_FRAC[0],
    "klt2": C.KLT_FRAC[8],
    "h1": C.H_FRAC[0],
    "h2": C.H_FRAC[8],
    "na1": C.NA_FRAC[0],
    "gNa2": 140.0,
}


def test_two_cpt_names_each_runs_own_node(monkeypatch):
    # one cached verdict serves both nodes; the message is the run's own
    monkeypatch.setattr(two, "_STABILITY", {})
    for node in (9, 20):
        with pytest.warns(multi.UnstableRestWarning, match=f"node {node},"):
            two.two_cpt(
                "EPSG", 5, 10, 0.0, node, "active-full", 6, -58.0, 1,
                **SAME_P,
            )  # fmt: skip
    assert len(two._STABILITY) == 1


def test_two_cpt_verdicts_follow_every_parameter(monkeypatch):
    # the same gNa2 at two rests: unstable at -50 mV, stable at -68 mV
    monkeypatch.setattr(two, "_STABILITY", {})
    with pytest.warns(multi.UnstableRestWarning):
        two.two_cpt(
            "EPSG", 5, 10, 0.0, 9, "active-full", 6, -50.0, 1,
            gNa2=140.0,
        )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        two.two_cpt(
            "EPSG", 5, 10, 0.0, 9, "active-full", 6, -68.0, 1,
            gNa2=140.0,
        )  # fmt: skip


def test_pool_workers_follow_the_parents_warning_filters():
    # two_cpt warns in the worker that runs it, so a filter set in the
    # parent (here "error", the one a worker's result can show) must reach it
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        with _parallel.process_pool(1) as pool:
            run = pool.submit(two.two_cpt, *TWO_UNSTABLE)
            with pytest.raises(multi.UnstableRestWarning, match="node 9"):
                run.result()


def test_pool_workers_get_only_filters_for_msoaxon_warnings():
    class Local(UserWarning):
        pass

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Local)  # could not unpickle in a worker
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.filterwarnings("ignore", "probe", multi.UnstableRestWarning)
        sent = _parallel.warning_filters()
    categories = [category for _, _, category, _, _ in sent]
    assert Local not in categories
    assert DeprecationWarning not in categories
    action, message, category, _, _ = sent[0]
    assert (action, message.pattern, category) == (
        "ignore",
        "probe",
        multi.UnstableRestWarning,
    )


def test_two_cpt_checks_a_rest_once_and_still_warns_each_run(monkeypatch):
    calls = []
    leading = two._leading_eigenvalue

    def counted(*args):
        calls.append(args)
        return leading(*args)

    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(two, "_leading_eigenvalue", counted)
    for _ in range(2):
        with pytest.warns(multi.UnstableRestWarning):
            two.two_cpt(*TWO_UNSTABLE)
    assert len(calls) == 1


def test_two_cpt_rest_verdicts_are_bounded(monkeypatch):
    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(two, "_STABILITY_SIZE", 2)
    for g in (1000.0, 1100.0, 1200.0):
        two.two_cpt(
            "EPSG", 5, 5.1, 0.0, 3, "active-full", 5.2, -68.0, 1, gNa2=g
        )
    assert len(two._STABILITY) == 2


def test_unstable_rest_warning_is_re_exported():
    import msoaxon  # noqa: PLC0415

    assert msoaxon.UnstableRestWarning is multi.UnstableRestWarning
    assert "UnstableRestWarning" in msoaxon.__all__
    assert issubclass(msoaxon.UnstableRestWarning, UserWarning)


def test_axon_rest_is_part_of_the_key():
    a = multi.membrane(-60.0, rebalance_rest=True)
    b = _quiet(
        lambda: multi.membrane(-60.0, rebalance_rest=True, axon_rest=-64)
    )
    assert a.key[6] == multi.AXON_REST == -68.0
    assert b.key[6] == -64.0
    assert a.key != b.key


@pytest.mark.parametrize("vhalf", [-62.5, -77.0])
def test_soma_only_rebalance_holds_the_soma_and_rests_the_axon(vhalf):
    mem = _quiet(
        lambda: multi.membrane(-58.0, soma_na_vhalf=vhalf, rebalance_rest=True)
    )
    V = mem.v_rest
    assert V[0] == -58.0  # held exactly: vlk[0] is the unknown
    assert np.allclose(V[1:3], -58.0, atol=0.5)  # the AIS follows the soma
    nodes = np.array(mem.morph.labels) == "node"
    # the nodes stay below their Hopf point (-60.5 mV), the distal ones
    # near the axon's own -68
    assert V[nodes].max() < -60.0
    assert V[-1] == pytest.approx(-67.87, abs=0.05)
    # the axon's leak reversals are the -68 mV balance, untouched
    axon = np.isin(mem.morph.labels, ("internode", "node"))
    assert np.array_equal(mem.vlk[axon], _uniform_vlk(-68.0)[axon])


@pytest.mark.parametrize(
    "build",
    [
        lambda: multi.membrane(-58.0, rebalance_rest=True),
        lambda: multi.membrane(-58.0, soma_na_vhalf=-77, rebalance_rest=True),
        lambda: multi.membrane(
            -60.0, soma_klt_scale=3, soma_na_vhalf=-77, rebalance_rest=True
        ),
        lambda: multi.membrane(-58.0, rebalance_rest=True, morph=D),
        lambda: multi.membrane(-58.0, rebalance_rest=True, klt_to_leak="slope"),
        lambda: multi.membrane(-58.0, rebalance_rest=True, klt_to_leak="chord"),
    ],
    ids=["-58", "-58-vhalf", "-60-klt3", "-58-dendrites", "slope", "chord"],
)
def test_rebalanced_rest_is_a_steady_state(build):
    mem = _quiet(build)
    assert mem.v_rest is not None
    assert _residual(mem) < 1e-9


@pytest.mark.parametrize(
    "morph", [multi.LUMPED, D], ids=["lumped", "dendrites"]
)
def test_rebalanced_cell_stays_at_rest(morph):
    mem = _quiet(
        lambda: multi.membrane(-58.0, rebalance_rest=True, morph=morph)
    )
    n = morph.n
    x0 = multi.initial_state(morph, mem, -58.0)
    t, y = multi.mso_axon(
        "step", 5, 10, 0.0, 3, "active-full", 20, -58.0, 1, mem=mem
    )
    assert t[-1] == 20
    assert np.abs(y[:, :n] - x0[:n]).max() < 1e-6


def test_whole_cable_rebalance_to_minus_58_warns():
    with pytest.warns(multi.UnstableRestWarning, match="node compartments"):
        multi.membrane(-58.0, rebalance_rest=True, axon_rest=-58.0)


@pytest.mark.parametrize("vhalf", [-62.5, -77.0])
def test_soma_only_rebalance_to_minus_58_does_not_warn(vhalf):
    _quiet(
        lambda: multi.membrane(-58.0, soma_na_vhalf=vhalf, rebalance_rest=True)
    )


def test_rest_jacobian_finds_the_nodal_hopf_mode():
    # #128's linearisation: +1.088 +- 2.250j /ms at a uniform -58, and the
    # soma-only cell's slowest mode decays (-0.003 /ms)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", multi.UnstableRestWarning)
        uniform = multi.membrane(-58.0, rebalance_rest=True, axon_rest=-58.0)
    lam = np.linalg.eigvals(multi.rest_jacobian(uniform)[0])
    lead = lam[np.argmax(lam.real)]
    assert lead.real == pytest.approx(1.088, abs=2e-3)
    assert abs(lead.imag) == pytest.approx(2.250, abs=2e-3)
    soma_only = multi.membrane(-58.0, rebalance_rest=True)
    lam = np.linalg.eigvals(multi.rest_jacobian(soma_only)[0])
    # measured -0.0028 /ms: the slowest gate, at the soma
    assert lam.real.max() == pytest.approx(-0.0028, abs=1e-4)


def _columnwise(rhs, x):
    """The Jacobian of rhs at x, a central difference for each column."""
    J = np.empty((x.size, x.size))
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        J[:, j] = (rhs(up) - rhs(down)) / (2 * h)
    return J


@pytest.mark.parametrize(
    "morph", [multi.LUMPED, D], ids=["lumped", "dendrites"]
)
def test_rest_jacobian_equals_column_by_column_differences(morph):
    # the grouped columns share no row, so each entry is the one a
    # column-by-column central difference gives, bit for bit
    mem = multi.membrane(-58.0, rebalance_rest=True, morph=morph)
    J, x = multi.rest_jacobian(mem)
    rhs = multi._quiet_rhs(mem, morph)  # rest_jacobian's own
    assert np.array_equal(J, _columnwise(rhs, x))


def test_a_cached_verdict_still_warns_every_time():
    # the verdict is cached by the membrane's settings; the warning is not
    for _ in range(2):
        with pytest.warns(multi.UnstableRestWarning, match="node"):
            multi.membrane(-58.0, rebalance_rest=True, axon_rest=-58.0)
    key = multi.membrane(-58.0, rebalance_rest=True).key
    assert (key, "lumped") in multi._STABILITY
    assert multi._STABILITY[key, "lumped"] is None


def _na_availability():
    spec = importlib.util.spec_from_file_location(
        "na_availability", REPO / "scripts" / "na_availability.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_ext
def test_ripple_watches_every_compartment():
    script = _na_availability()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", multi.UnstableRestWarning)
        firing = multi.membrane(-58.0, rebalance_rest=True, axon_rest=-58.0)
    # the nodes fire 110 mV spikes; the soma sees 0.18 mV of them
    rip = script.ripple("multi", -58.0, {"mem": firing})
    assert rip > 50
    # each compartment is compared with its own rest: the soma-only cell's
    # axon rests 10 mV below the soma and is steady
    steady = multi.membrane(-58.0, rebalance_rest=True)
    rip = script.ripple("multi", -58.0, {"mem": steady})
    assert rip < script.RIPPLE_MAX


# --- on the crate's right-hand side (#28) ----------------------------------

# membrane's arguments: a uniform rest, root-found ones, an unstable one
RESTS = (
    {"v0": -68.0, "soma_klt_scale": 3.0},
    {"v0": -60.0},
    {"v0": -64.0, "axon_rest": -64.0},
    {"v0": -62.0, "axon_rest": -66.0, **multi.SCOTT_2010_NA},
    {"v0": -60.0, "soma_m_density": 0.2, "temperature": 25.0},
    {"v0": -60.0, "klt_to_leak": "slope", "ih_tau_scale": 0.1},
    {"v0": -60.0, "morph": D, "dendrite_klt_scale": 1.5},
    {"v0": -60.0, "axon_rest": -58.0},
    {"v0": -58.0},
    {"v0": -58.0, "morph": D},
)


# On Linux x86_64 numpy's AVX-512 functions round differently from the C
# library, which the crate uses, so there the two cannot be identical.
# NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" turns them off, and
# then they are. On Windows they are identical with AVX-512 on as well, and on
# macOS and arm64 no rate of change differs (_fast.self_check in CI).
AVX512 = sys.platform == "linux" and cpu.get("X86_V4", False)


def _same(got, want, limit):
    """Identical, or within limit where numpy's AVX-512 functions are on.

    And finite: assert_allclose takes two nans as equal.
    """
    assert np.isfinite(got).all() and np.isfinite(want).all()
    np.testing.assert_allclose(got, want, rtol=0, atol=limit if AVX512 else 0)


def _rest_by_the_reference(kw):
    """_rest(kw) by tests/reference: its own balance, root and eigenvalue."""
    kw = {"rebalance_rest": True, **kw}
    kind = kw.pop("klt_to_leak", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", multi.UnstableRestWarning)
        mem = multi.membrane(**kw)
    g_klt = mem.g_klt
    V, vlk = solve.rest(mem, kw["v0"], kw.get("axon_rest", multi.AXON_REST))
    g_lk = mem.morph.g_lk
    if kind:
        more, e = solve.klt_as_leak(kind, g_klt, V)
        vlk = (g_lk * vlk + more * e) / (g_lk + more)
        g_lk, g_klt = g_lk + more, 0 * g_klt
    morph = dataclasses.replace(mem.morph, g_lk=g_lk)
    mem = dataclasses.replace(mem, morph=morph, g_klt=g_klt, vlk=vlk)
    rhs = multi_reference(("none", 0, 0, 0, 1, None), mem)
    x = np.concatenate([V, *rhs.steady(V)])
    return x, vlk, solve.leading_eigenvalue(rhs, x)


def _rest(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", multi.UnstableRestWarning)
        mem = multi.membrane(**{"rebalance_rest": True, **kw})
    J, x = multi.rest_jacobian(mem)
    return x, mem.vlk, np.linalg.eigvals(J).real.max()


@needs_ext
@pytest.mark.parametrize("kw", RESTS, ids=str)
def test_the_crates_rest_is_the_references(kw):
    x, vlk, lead = _rest_by_the_reference(kw)
    got_x, got_vlk, got_lead = _rest(kw)
    # largest differences measured with AVX-512 on, over these cells, 20 more
    # and those of PYTHON.md's tables: 1.4e-14 mV, 4.4e-16 for the gates,
    # 1.8e-12 mV for the leak reversals and 2.0e-11 /ms
    n = vlk.size  # x: n voltages, then the gates
    _same(got_x[:n], x[:n], 1e-13)
    _same(got_x[n:], x[n:], 3e-15)
    _same(got_vlk, vlk, 1e-11)
    _same(got_lead, lead, 1e-10)


@needs_ext
@pytest.mark.parametrize(
    "morph", [multi.LUMPED, D], ids=["lumped", "dendrites"]
)
def test_the_crates_rest_jacobian_is_the_references(morph):
    # every entry, against the reference's rates one column at a time; the
    # eigenvalue alone, or J against the crate itself, misses a wrong rate.
    # With AVX-512 on, entries of up to 2200 /ms differ by 2.8e-8 at most
    mem = multi.membrane(-58.0, rebalance_rest=True, morph=morph)
    J, x = multi.rest_jacobian(mem)
    rhs = multi_reference(("none", 0, 0, 0, 1, None), mem)
    want = _columnwise(lambda x: rhs(0.0, x), x)
    _same(J, want, 1e-7)


@needs_ext
@pytest.mark.parametrize("v0", [-72.0, -68.0, -58.0])
@pytest.mark.parametrize(
    "kw",
    [{}, {"gh": 70.0}, two.NABEL_2019_KHT, {"klt_to_m": True}],
    ids=["default", "gh", "kht", "m"],
)
def test_the_crates_two_cpt_eigenvalue_is_the_references(v0, kw):
    P = two.get_params(v0, 3, 1, "active-full", **kw)
    rhs = two_reference(("none", 0, 0, 0, 1, None), P)
    # no stimulus: a quiet right-hand side ignores it
    got = two._leading_eigenvalue(P, None)
    # 3.2e-15 /ms at most with AVX-512 on, over the cells of PYTHON.md's tables
    _same(got, solve.leading_eigenvalue(rhs, rhs.start()), 1e-14)


@pytest.mark.old_modes
@needs_ext
def test_rests_and_their_stability_run_without_numpys_right_hand_side(
    monkeypatch,
):
    def gone(*args, **kw):
        raise AssertionError("numpy's right-hand side was called")

    for mode in ("native", "fast"):
        monkeypatch.setenv(_fast.MODE_ENV, mode)
        for module in (multi, two):
            monkeypatch.setattr(module, "_STABILITY", {})
            monkeypatch.setattr(module, "_rhs", gone)
            monkeypatch.setattr(module, "_dv", gone)
        for kw in RESTS:
            _rest(kw)
        P = two.get_params(-68.0, 3, 1, "active-full")
        s = _common.stimulus("none", 0, 0, 0.0, 1, synaptic.SynParams())
        assert two._leading_eigenvalue(P, s) < 0
        monkeypatch.setenv(_fast.MODE_ENV, "exact")
        with pytest.raises(AssertionError, match="numpy's"):
            two._leading_eigenvalue(P, s)
        with pytest.raises(AssertionError, match="numpy's"):
            _rest(RESTS[0])


EPSG_RUN = ("EPSG", 5, 5.1, 0.0, 3, "active-full", 5.2, -68.0, 1)


def _gone(*args, **kw):
    raise AssertionError("the other right-hand side was used")


@pytest.mark.old_modes
@pytest.mark.parametrize("env", ["native", "fast", "no such mode"])
def test_an_exact_run_never_uses_the_crate(env, monkeypatch):
    # the mode given wins over MSOAXON_MODE from the stability check on
    mem = multi.membrane(-68.0, rebalance_rest=True)
    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(_fast, "_build", _gone)
    monkeypatch.setattr(_fast, "_build_two", _gone)
    monkeypatch.setenv(_fast.MODE_ENV, env)
    two.two_cpt(*EPSG_RUN, mode="exact")
    multi.mso_axon(*EPSG_RUN, mode="exact")
    multi.mso_axon(*EPSG_RUN, mem=mem, mode="exact")


@pytest.mark.old_modes
@needs_ext
@pytest.mark.parametrize("env", ["exact", "no such mode"])
@pytest.mark.parametrize("mode", ["native", "fast"])
def test_a_rust_run_never_uses_numpys_right_hand_side(env, mode, monkeypatch):
    mem = multi.membrane(-68.0, rebalance_rest=True)
    monkeypatch.setattr(two, "_STABILITY", {})
    for flag in _fast._STATE:  # the drift check calls numpy's on purpose
        monkeypatch.setitem(_fast._STATE, flag, True)
    for module in (multi, two):
        monkeypatch.setattr(module, "_rhs", _gone)
        monkeypatch.setattr(module, "_dv", _gone)
    monkeypatch.setenv(_fast.MODE_ENV, env)
    two.two_cpt(*EPSG_RUN, mode=mode)
    multi.mso_axon(*EPSG_RUN, mode=mode)
    multi.mso_axon(*EPSG_RUN, mem=mem, mode=mode)


@pytest.mark.old_modes
@needs_ext
@pytest.mark.parametrize("run", [multi.mso_axon, two.two_cpt])
def test_a_first_fast_runs_self_check_ignores_the_environment(run, monkeypatch):
    # the check builds a rebalanced membrane, which has no mode of its own
    monkeypatch.setitem(_fast._STATE, "warned", False)
    monkeypatch.setenv(_fast.MODE_ENV, "no such mode")
    with pytest.warns(_fast.DriftWarning, match="self-check"):
        run(*EPSG_RUN, mode="fast")
    assert _fast._REST_MODE.get() is None


BOTH_WAYS = pytest.mark.parametrize(
    "modes",
    [("exact", "native", "exact"), ("native", "exact", "fast")],
    ids="-".join,
)


@pytest.mark.old_modes
@needs_ext
@BOTH_WAYS
def test_two_cpts_verdicts_are_kept_by_right_hand_side(modes, monkeypatch):
    lead = {"numpy": 1.0, "rust": 2.0}  # told apart by the message
    calls = []

    def leading(params, s, mode=None):
        calls.append(_fast.backend(mode))
        return lead[calls[-1]]

    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(two, "_leading_eigenvalue", leading)
    for mode in modes:
        match = rf"is \+{lead[_fast.backend(mode)]:.3f} /ms"
        with pytest.warns(multi.UnstableRestWarning, match=match):
            two.two_cpt(*EPSG_RUN, mode=mode)
    assert sorted(calls) == ["numpy", "rust"]  # fast and native share one


@pytest.mark.old_modes
@needs_ext
@BOTH_WAYS
def test_membranes_verdicts_are_kept_by_right_hand_side(modes, monkeypatch):
    monkeypatch.setattr(multi, "_STABILITY", {})
    monkeypatch.setattr(multi, "_STABILITY_OF", {})
    monkeypatch.setattr(multi, "_instability", lambda *_: _fast.backend())
    for mode in modes:
        monkeypatch.setenv(_fast.MODE_ENV, mode)
        with pytest.warns(multi.UnstableRestWarning, match=_fast.backend(mode)):
            multi.membrane(-60.0, rebalance_rest=True)


@pytest.mark.old_modes
@needs_ext
@BOTH_WAYS
def test_a_cells_membrane_is_kept_by_right_hand_side(modes, monkeypatch):
    models._membrane.cache_clear()
    cell = models.Multi(v0=-60.0, membrane={"rebalance_rest": True})
    built = {}
    for mode in modes:
        monkeypatch.setenv(_fast.MODE_ENV, mode)
        mem = models._args(cell)[3]["mem"]
        assert built.setdefault(_fast.backend(), mem) is mem
    assert built["numpy"] is not built["rust"]


# an unstable Multi: its nodes of Ranvier fire with no input
UNSTABLE = models.Multi(
    v0=-58.0, membrane={"rebalance_rest": True, "soma_klt_scale": 0.0}
)
USES = {
    "run": lambda cell: msoaxon.run(cell, "EPSG", 1, 2, 1.0, 3),
    "run-again": lambda cell: msoaxon.run(cell, "EPSG", 1, 2, 2.0, 3),
    "passive": lambda cell: measure.passive_response(cell, n_grid=2001),
}


def _warnings_of(use, cell):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        use(cell)
    return [w for w in record if w.category is multi.UnstableRestWarning]


def test_an_unstable_multi_warns_at_every_use(monkeypatch):
    """It warned at the first only, at a line of models.py (#317)."""
    solved = []
    instability = multi._instability
    monkeypatch.setattr(
        multi,
        "_instability",
        lambda *args: solved.append(args) or instability(*args),
    )
    monkeypatch.setattr(multi, "_STABILITY", {})
    models._membrane.cache_clear()
    for use in USES.values():
        (w,) = _warnings_of(use, UNSTABLE)
        assert w.filename == __file__
        assert w.lineno == use.__code__.co_firstlineno
        assert "soma -58.0 mV, axon -68.0 mV" in str(w.message)
    assert len(solved) == 1


def test_an_unstable_multi_is_an_error_at_every_use():
    """Not if the cell had been used before the filter was set (#317)."""
    _warnings_of(USES["run"], UNSTABLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        for use in USES.values():
            with pytest.raises(multi.UnstableRestWarning, match="soma -58"):
                use(UNSTABLE)


def test_a_search_on_an_unstable_multi_warns_once(monkeypatch):
    """Not once per run. The verdict is made up, so that the search ends."""
    monkeypatch.setattr(multi, "_instability", lambda *args: "unstable")
    monkeypatch.setattr(multi, "_STABILITY", {})
    models._membrane.cache_clear()
    cell = models.Multi(membrane={"rebalance_rest": True})
    for workers in (1, 1, 2):
        (w,) = _warnings_of(
            lambda cell, n=workers: coincidence.coincident_threshold_curve(
                cell, [0.0, 0.1], rel_tol=0.01, workers=n
            ),
            cell,
        )
        assert w.filename == __file__
    models._membrane.cache_clear()  # holds the made-up verdict


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("fn", "kw"),
    [
        (resonance.soma_impedance, {"cycles": 1, "settle": 1.0}),
        # six searches with a scan each
        pytest.param(
            resonance.sine_threshold_current,
            {"dur": 5.0, "rel_tol": 0.1},
            marks=pytest.mark.slow,
        ),
        pytest.param(
            resonance.epsg_train_threshold_conductance,
            {"dur": 5.0, "rel_tol": 0.1},
            marks=pytest.mark.slow,
        ),
    ],
)
def test_best_frequency_warns_once(monkeypatch, fn, kw, workers):
    """Once a frequency, and with workers only in them, on stderr."""
    monkeypatch.setattr(multi, "_instability", lambda *args: "unstable")
    monkeypatch.setattr(multi, "_STABILITY", {})
    models._membrane.cache_clear()
    cell = models.Multi(membrane={"rebalance_rest": True})
    freqs = (500.0, 600.0, 700.0)
    found = []
    (w,) = _warnings_of(
        lambda cell: found.append(
            resonance.best_frequency(
                fn,
                cell,
                freqs,
                maximum=True,
                key=abs,
                kw=kw,
                workers=workers,
                n_fine=0,
            )
        ),
        cell,
    )
    assert w.filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", multi.UnstableRestWarning)
        assert found[0].values == [fn(cell, f, **kw) for f in freqs]
    models._membrane.cache_clear()  # holds the made-up verdict


def test_best_frequency_still_takes_any_function():
    got = resonance.best_frequency(
        _peak_at_600, UNSTABLE, (500.0, 600.0, 700.0), maximum=True, workers=1
    )
    assert got.f_best == pytest.approx(600.0)
    with pytest.raises(TypeError, match="v0"):
        resonance.best_frequency(
            resonance.soma_impedance,
            models.Two(),
            (500.0,),
            maximum=True,
            kw={"v0": -60.0},
        )


def _peak_at_600(cell, f):
    assert cell is UNSTABLE
    return -((f - 600.0) ** 2)


def test_batch_fails_each_row_of_an_unstable_multi():
    """None did in-process if the cell had been used before (#317)."""
    _warnings_of(USES["run"], UNSTABLE)
    with warnings.catch_warnings():
        warnings.simplefilter("error", multi.UnstableRestWarning)
        for workers in (1, 2):
            rows = msoaxon.batch(
                measure.passive_response, [UNSTABLE] * 4, workers=workers
            )
            assert [r["error"][:19] for r in rows] == [
                "UnstableRestWarning"
            ] * 4


def test_a_stable_multi_does_not_warn():
    cell = models.Multi(v0=-58.0, membrane={"rebalance_rest": True})
    for use in USES.values():
        assert not _warnings_of(use, cell)


def test_membrane_warns_at_its_caller():
    with pytest.warns(multi.UnstableRestWarning) as record:
        multi.membrane(-58.0, rebalance_rest=True, axon_rest=-58.0)
    assert [w.filename for w in record] == [__file__]


def test_a_cached_spike_height_still_warns(monkeypatch):
    """A Two's height came from the cache without its runs' warning (#317)."""
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(two, "_leading_eigenvalue", lambda *args: 1.0)
    cell = models.Two(params={"gNa2": 200.0, "ih_vhalf": -81.0})
    for _ in range(2):
        with pytest.warns(multi.UnstableRestWarning, match="node 3, is"):
            coincidence.axon_spike_height(cell)
    assert len(two._STABILITY) == 1  # a run's own parameters


@pytest.mark.old_modes
@needs_ext
@pytest.mark.parametrize(
    "env, mode",
    [("native", "exact"), ("exact", "native"), ("no such mode", "exact")],
)
def test_a_cached_spike_height_warns_for_the_runs_own_mode(
    env, mode, monkeypatch
):
    # the mode given to the runs wins over MSOAXON_MODE in the repeat too
    lead = {"numpy": 1.0, "rust": 2.0}  # told apart by the message
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(
        two, "_leading_eigenvalue", lambda p, s, mode: lead[_fast.backend(mode)]
    )
    monkeypatch.setenv(_fast.MODE_ENV, env)
    match = rf"is \+{lead[_fast.backend(mode)]:.3f} /ms"
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            coincidence.spike_height("two", model_kw={"mode": mode})
        unstable = [
            str(w.message)
            for w in caught
            if issubclass(w.category, multi.UnstableRestWarning)
        ]
        assert unstable
        assert all(re.search(match, m) for m in unstable)
    assert len(two._STABILITY) == 1


def test_a_cached_spike_height_still_names_the_proximal_ais(monkeypatch):
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    cell = models.Multi(morph=multi.with_axon(ais_start=10.0))
    for _ in range(2):
        with pytest.warns(UserWarning, match="node 3 is the proximal AIS"):
            coincidence.axon_spike_height(cell)


@pytest.mark.parametrize("workers", [1, 2])
def test_an_old_and_unstable_multi_gives_both_warnings_once(workers):
    """A morphology from an old pickle (#304) in an unstable cell (#317)."""
    old = dataclasses.replace(multi.LUMPED, applied=None)
    cell = dataclasses.replace(UNSTABLE, morph=old)
    for _ in range(2):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            resonance.best_frequency(
                resonance.soma_impedance,
                cell,
                (500.0, 600.0, 700.0),
                maximum=True,
                key=abs,
                kw={"cycles": 1, "settle": 1.0},
                workers=workers,
                n_fine=0,
            )
        assert [(w.category, w.filename) for w in record] == [
            (multi.UnstableRestWarning, __file__),
            (UserWarning, __file__),
        ]
