"""KHURANA_2011_H (#248) against the paper's own equations and cells.

The equations below are typed from Khurana et al 2011 (J Neurosci 31:8936),
Methods, "Computational modeling", as printed, and share nothing with
msoaxon's. The clamp is a real run of each model and solver: the capacitance
is so large that V stays at the test potential while the gates move.
"""

import dataclasses

import numpy as np
import pytest

from msoaxon import _common, _fast, constants as C, multi, synaptic, two

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon._fast.DriftWarning")

HOLD, STEP, T_END = -62.0, -100.0, 1000.0
MODES = [
    pytest.param(
        mode,
        marks=pytest.mark.skipif(
            mode != "exact" and not _fast.available(),
            reason="needs the msoaxon-fast extension",
        ),
    )
    for mode in ("exact", "fast", "native")
]


def r_inf(v):
    return 1 / (1 + np.exp((v + 60.3) / 7.3))


def tau_fast(v):
    a = -7.4 * (v + 60) / (np.exp(-(v + 60) / 0.8) - 1)
    return 1e4 / (a + 65 * np.exp(-(v + 56) / 23))


def tau_slow(v):
    a = -56 * (v + 59) / (np.exp(-(v + 59) / 0.8) - 1)
    return 1e6 / (a + 0.24 * np.exp(-(v - 68) / 16))


def paper(t, hold=HOLD, step=STEP):
    """The open fraction after a step of the clamp from hold to step."""
    left = 0.65 * np.exp(-t / tau_fast(step))
    left = left + 0.35 * np.exp(-t / tau_slow(step))
    return r_inf(step) + (r_inf(hold) - r_inf(step)) * left


def clamp_multi(mode, preset, step):
    mem = multi.membrane(HOLD, **preset)
    n = mem.morph.n
    held = multi._gates_at(
        np.full(n, HOLD), mem.na_vhalf, ih_vhalf=mem.ih_vhalf, fits=mem.fits
    )
    mem = dataclasses.replace(
        mem,
        morph=dataclasses.replace(mem.morph, cap=np.full(n, 1e15)),
        y0_gates=tuple(np.array(g) for g in held),
        v_rest=np.full(n, step),
    )
    t, y = multi.mso_axon(
        "step", 0, 1, 0.0, 3, "active-full", T_END, step, 1,
        mem=mem, mode=mode, max_step=20.0,
    )  # fmt: skip
    return t, y[:, 0], y[:, 6 * n], y[:, -n]


def clamp_two(mode, preset, step, monkeypatch):
    P = two.get_params(HOLD, 3, 1, "active-full", **preset)
    P = dataclasses.replace(P, cap1=1e15, cap2=1e15)
    x0 = two.initial_state(P)
    x0[:2] = step
    for first in ("warned", "warned_native"):  # its self-check builds cells
        monkeypatch.setitem(_fast._STATE, first, True)
    monkeypatch.setattr(two, "get_params", lambda *a, **k: P)
    monkeypatch.setattr(two, "initial_state", lambda _: x0)
    monkeypatch.setattr(two, "_warn_if_unstable", lambda *a: None)
    t, y = two.two_cpt(
        "step", 0, 1, 0.0, 3, "active-full", T_END, HOLD, 1,
        mode=mode, max_step=20.0,
    )  # fmt: skip
    return t, y[:, 0], y[:, 9], y[:, -2]


def clamp(model, mode, monkeypatch, step=STEP):
    if model == "multi":
        out = clamp_multi(mode, multi.KHURANA_2011_H, step)
    else:
        out = clamp_two(mode, two.KHURANA_2011_H, step, monkeypatch)
    t, v, a, b = out
    assert np.abs(v - step).max() < 1e-6  # it is a clamp
    return t, 0.65 * a + 0.35 * b


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", ["multi", "two"])
def test_the_voltage_clamp_is_the_papers_equations(
    model, mode, monkeypatch, fresh_quiet_cache
):
    # on (-100) and off (-40) steps
    for step in (STEP, -40.0):
        with monkeypatch.context() as m:
            t, got = clamp(model, mode, m, step)
        assert t[-1] == T_END and t.size > 20
        np.testing.assert_allclose(got, paper(t, step=step), atol=1e-6)


def test_it_activates_as_the_2012_cells_did_and_the_single_gate_does_not(
    monkeypatch, fresh_quiet_cache
):
    """Khurana et al 2012, Fig 1E, 5C: 26.3 ms (74%) and 190 ms at -100 mV.

    Another study's cells, so independent of the 2011 numbers: the preset
    stays within 3.1% of full activation of them; the single gate that
    KHURANA_2012_H keeps does not come closer than 31%.
    """
    t, got = clamp("multi", "exact", monkeypatch)
    cells = 1 - 0.74 * np.exp(-t / 26.3) - 0.26 * np.exp(-t / 190)

    def gap(open_fraction):
        done = (open_fraction - r_inf(HOLD)) / (r_inf(STEP) - r_inf(HOLD))
        return np.abs(done - cells).max()

    assert gap(got) == pytest.approx(0.030, abs=1e-3)
    one = r_inf(STEP) + (r_inf(HOLD) - r_inf(STEP)) * np.exp(-t / C.taua(STEP))
    assert gap(one) > 0.30


def test_the_numbers_and_the_conductance():
    for module in (multi, two):
        preset = module.KHURANA_2011_H
        assert (preset["ih_vhalf"], preset["ih_slope"]) == (-60.3, 7.3)
    V = np.arange(-120.5, 40.0)
    share, fast, slow = C.IH_TWO_GATE_KHURANA_2011
    assert share == 0.65
    np.testing.assert_allclose(C.tau_ih(V, 1.0, fast), tau_fast(V), rtol=1e-12)
    np.testing.assert_allclose(C.tau_ih(V, 1.0, slow), tau_slow(V), rtol=1e-12)
    for v0 in (-68.0, -58.0):
        for morph in (multi.LUMPED, multi.with_dendrites()):
            mem = multi.membrane(v0, morph=morph, **multi.KHURANA_2011_H)
            g = mem.morph.g_h * mem.morph.sa
            assert g[0] + g[multi.N :].sum() == pytest.approx(70.0, rel=1e-12)
        P = two.get_params(v0, 3, 1, "active-full", **two.KHURANA_2011_H)
        assert P.gh1 + P.gh2 == pytest.approx(70.0, rel=1e-12)


def test_the_documented_leak_reversals():
    got = [
        round(multi.membrane(v0, **multi.KHURANA_2011_H).vlk[0])
        for v0 in (-68.0, -58.0)
    ]
    assert got == [-158, 1986]  # PYTHON.md, "Whole-cell h presets"


def test_both_models_rest_at_v0():
    none = _common.stimulus("none", 0, 0, 0, 1, synaptic.SynParams())
    for v0 in (-68.0, -60.0, -59.0, -58.0):
        mem = multi.membrane(v0, **multi.KHURANA_2011_H)
        x = multi.initial_state(mem.morph, mem, v0)
        d = multi._rhs(0, x, "none", none, 1, (True,) * 6, mem, mem.morph)
        assert x[0] == v0 and np.abs(d).max() < 1e-9
        P = two.get_params(v0, 3, 1, "active-full", **two.KHURANA_2011_H)
        x = two.initial_state(P)
        assert np.abs(two._rhs(0, x, P, "none", none)).max() < 1e-12
