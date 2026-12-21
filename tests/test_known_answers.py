"""Answers known without the code: chain, matrix and voltage (#342, T2).

Each expected value comes from the equations written here or in the model's
right-hand side, never from measure.py or a second run of the code under test.
"""

import numpy as np
import pytest
import reference.inputs
import reference.models
import scipy.linalg as la

from msoaxon import (
    Event,
    Multi,
    SynParams,
    _common,
    _fast,
    measure,
    multi,
    resonance,
    run,
    synaptic,
)

pytestmark = [
    pytest.mark.usefixtures("native"),
    pytest.mark.filterwarnings("error::DeprecationWarning"),
]
REST = {"rebalance_rest": True}


def uniform(n=45, g_leak=0.01, cap=0.01, area=100.0, g_axial=2e-9):
    """A passive chain of n equal compartments, sealed at both ends."""
    zero = np.zeros(n)
    return multi.Morphology(
        key=("uniform", n, g_leak, cap, area, g_axial),
        n=n,
        sa=np.full(n, area),
        cap=np.full(n, cap),
        g_na=zero,
        g_kht=zero,
        g_klt=zero,
        g_h=zero,
        g_lk=np.full(n, g_leak),
        parent=np.arange(n - 1),
        child=np.arange(1, n),
        g_ax=np.full(n - 1, g_axial),
        chain=True,
        jac=multi.LUMPED.jac,
        labels=multi.LUMPED.labels,
    )


def chain_solution(
    t, amp, n=45, g_leak=0.01, cap=0.01, area=100.0, g_axial=2e-9
):
    """Voltage above rest of the chain [mV], amp [pA] into compartment 1.

    A sum of cosine modes, each decaying at its own rate. The model's units:
    a density times the area is nS, and an axial conductance is in S.
    """
    g_m, g_a, c_m = g_leak * area, g_axial * 1e9, cap * area
    j = np.arange(1, n + 1)
    v = np.zeros((len(t), n))
    for k in range(n):
        rate = (g_m + 2 * g_a * (1 - np.cos(k * np.pi / n))) / c_m
        weight = (1 if k == 0 else 2) / n
        shape = np.cos(k * np.pi * (j - 0.5) / n)
        step = np.outer((1 - np.exp(-rate * t)) / rate, shape)
        v += weight * np.cos(k * np.pi * 0.5 / n) * step * amp / c_m
    return v


def test_a_passive_chain_follows_its_exact_solution():
    t, x = run(
        Multi(morph=uniform(), model_type="passive"),
        "step",
        5.0,
        15.0,
        20.0,
        20.0,
    )
    during = (t >= 5.0) & (t <= 15.0)
    want = chain_solution(t[during] - 5.0, 20.0)
    assert want.max() > 9.9  # a response of 10 mV
    assert (
        np.abs(x[during, :45] + 68.0 - want).max() < 2e-5
    )  # mV; golden traces: 0.01


@pytest.mark.parametrize(
    "kw",
    [REST, {**REST, "soma_na_vhalf": -77.0}, {**REST, "temperature": 30.0}],
    ids=["default", "scott", "30C"],
)
def test_resistance_and_impedance_follow_the_linearised_equations(kw):
    """From the Jacobian at rest: resistances, and Z with its phase."""
    mem = multi.membrane(-68.0, **kw)
    # the numpy equations of tests/reference, not the package's own
    ref = reference.models.Multi(
        mem, reference.inputs.Input("none", 0, 0, 0, 1, None)
    )
    x0 = ref.start(-68.0)

    def rhs(x):
        return ref(0.0, x)

    assert np.abs(rhs(x0)).max() < 1e-6  # a rest
    n = len(x0)
    jac = np.empty((n, n))
    for k in range(n):
        h = 1e-6 * max(1.0, abs(x0[k]))
        e = np.zeros(n)
        e[k] = h
        jac[:, k] = (rhs(x0 + e) - rhs(x0 - e)) / (2 * h)
    drive = np.zeros(n)
    drive[0] = 1 / (
        mem.morph.sa[0] * mem.morph.cap[0]
    )  # mV/ms per pA into the soma
    steady = -np.linalg.solve(jac, drive)
    grid = np.arange(0, 3.0, 0.002)  # the peak is early
    step = la.expm(jac * 0.002)
    soma = np.empty(len(grid))
    y = steady.copy()
    for i in range(len(grid)):  # x(t) = steady - exp(J t) steady
        soma[i] = steady[0] - y[0]
        y = step @ y
    cell = Multi(membrane=kw)
    got = measure.passive_response(cell, n_grid=20001)
    after_40_ms = steady - la.expm(40 * jac) @ steady
    assert got.rin_steady == pytest.approx(after_40_ms[0] * 1e3, rel=2e-3)
    assert got.rin_peak == pytest.approx(soma.max() * 1e3, rel=5e-3)
    for f in (100.0, 350.0, 800.0):
        want = (
            np.linalg.solve(2j * np.pi * f / 1e3 * np.eye(n) - jac, drive)[0]
            * 1e3
        )
        z = resonance.soma_impedance(cell, f)
        assert abs(z / want - 1) < 0.01
        assert abs(np.angle(z / want)) < 0.01  # the phase, in rad


@pytest.mark.parametrize(
    "morph", [multi.LUMPED, multi.with_dendrites()], ids=["lumped", "tree"]
)
def test_an_input_uses_the_voltage_of_its_own_compartment(morph):
    """dV_k/dt gains g * wave * (E - V_k) / (area * cap); nothing else."""
    mem = multi.membrane(-68.0, morph=morph)
    active = (True,) * 6
    rng = np.random.default_rng(1)
    x = np.concatenate(
        [rng.uniform(-85.0, -20.0, morph.n), rng.uniform(0.1, 0.9, 6 * morph.n)]
    )
    t_now, onset, g, e_rev = 6.0, 5.0, 3.0, -10.0
    wave = synaptic.epsg_unitary(t_now - onset)
    none = _common.stimulus("none", 0.0, 0.0, 1.0, 20.0, SynParams(t_end=20.0))
    base = _fast.build_native("none", none, 1, active, mem, morph)(t_now, x)
    for k in range(morph.n):
        events = (Event(onset, k + 1, g, e_rev=e_rev),)
        stim = _common.stimulus(
            "Events", 0.0, 0.0, 1.0, 20.0, SynParams(t_end=20.0, events=events)
        )
        got = (
            _fast.build_native("Events", stim, 1, active, mem, morph)(t_now, x)
            - base
        )
        want = np.zeros_like(x)
        want[k] = g * wave * (e_rev - x[k]) / (morph.sa[k] * morph.cap[k])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
