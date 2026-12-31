"""Tests for msoaxon.measure.passive_response (issue #68)."""

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, measure, models, multi

N_GRID = 20001  # coarser than the default; plenty for these tolerances
DEFAULT_RTOL = 1e-2  # the steps move rin_peak by ~1e-3 (test_analysis)


def _step(model="multi", v0=-68.0, node=3, amp=-2.0, **kw):
    """passive_response of the arguments themselves, as a dict."""
    cell = models._Resolved(model, v0, node, kw)
    return measure.passive_response(cell, amp=amp, n_grid=N_GRID)._asdict()


def test_default_membrane_matches_the_rebalanced_values():
    # Before the fix: 61.4 / 68.7 MOhm and tau 0.0, because the baseline was
    # v0 and the membrane drifts by more than the step's response (microvolts).
    # At the tol of test_analysis: at the default one the solver's steps move
    # rin_peak by ~1e-3
    reb = _step(mem=multi.membrane(-68.0, rebalance_rest=True), tol=1e-12)
    r = _step(tol=1e-12)
    assert 2.4 <= reb["rin_steady"] < 2.5 and 4.6 <= reb["rin_peak"] < 4.7
    # The default membrane rests ~0.13 mV below v0 where the conductances
    # differ a little, so it reads ~2% higher: 2.5 / 4.8 at one decimal.
    assert np.isclose(r["rin_steady"], reb["rin_steady"], rtol=0.03)
    assert np.isclose(r["rin_peak"], reb["rin_peak"], rtol=0.03)
    assert np.isclose(r["tau"], reb["tau"], atol=0.005)
    assert np.isclose(r["rin_steady"], 2.4826, rtol=1e-3)
    assert np.isclose(r["rin_peak"], 4.7619, rtol=1e-3)
    assert np.isclose(r["tau"], 0.1217, atol=1e-3)


def test_default_membrane_at_the_default_tol():
    r = _step()
    for key, want in (("rin_steady", 2.4826), ("rin_peak", 4.7619)):
        assert np.isclose(r[key], want, rtol=DEFAULT_RTOL)
    # tau is a first crossing on the grid, so it moves in whole grid steps
    # (2 us here, past rtol 1e-2): the atol above plus one step
    step = (44.9 - 5) / (N_GRID - 1)
    assert abs(r["tau"] - 0.1217) <= 1e-3 + step


def test_rebalanced_membrane_is_unchanged():
    # The dendrites table values (see test_analysis) on the coarse grid.
    r = _step(mem=multi.membrane(-68.0, rebalance_rest=True), tol=1e-12)
    assert np.isclose(r["rin_steady"], 2.4309, rtol=1e-4)
    assert np.isclose(r["rin_peak"], 4.6867, rtol=1e-4)
    assert np.isclose(r["tau"], 0.1197, atol=1e-4)


def test_rebalanced_membrane_at_the_default_tol():
    r = _step(mem=multi.membrane(-68.0, rebalance_rest=True))
    for key, want in (
        ("rin_steady", 2.4307),
        ("rin_peak", 4.6814),
        ("tau", 0.1197),
    ):
        assert np.isclose(r[key], want, rtol=DEFAULT_RTOL)


def test_rebalancing_at_the_settled_voltage_explains_the_default_offset():
    # The default membrane's ~2% excess is its operating point, not drift:
    # rebalancing at the voltage it settles to reproduces it.
    v = -68.1286
    r = _step(v0=v, mem=multi.membrane(v, rebalance_rest=True))
    assert np.isclose(r["rin_steady"], _step()["rin_steady"], rtol=2e-3)


@pytest.mark.parametrize(
    "kw",
    [
        {"model": "multi", "model_type": "passive"},
        {"model": "two", "model_type": "passive"},
        {"model": "two", "model_type": "passive", "v0": -60.0},
    ],
)
def test_positive_step_matches_negative_for_a_passive_cell(kw):
    neg = _step(amp=-2.0, **kw)
    pos = _step(amp=2.0, **kw)
    for k in ("rin_steady", "rin_peak"):
        assert neg[k] > 0
        assert np.isclose(pos[k], neg[k], rtol=1e-4)
    assert np.isclose(pos["tau"], neg["tau"], atol=1e-4)


def test_positive_step_matches_negative_with_active_channels():
    # Rectification makes the two signs differ slightly (~0.1%).
    neg = _step(amp=-2.0)
    pos = _step(amp=2.0)
    assert np.isclose(pos["rin_steady"], neg["rin_steady"], rtol=5e-3)
    assert np.isclose(pos["rin_peak"], neg["rin_peak"], rtol=5e-3)
    assert np.isclose(pos["tau"], neg["tau"], atol=0.005)


def test_passive_membrane_gives_a_positive_resistance():
    # Before the fix: -384.8 MOhm.
    r = _step(model_type="passive")
    assert np.isclose(r["rin_steady"], 9.9707, rtol=1e-3)
    assert np.isclose(r["tau"], 0.706, atol=0.005)


def test_two_compartment_positive_step_has_a_peak():
    # Before the fix: peak 0.09 MOhm and tau 0.0 for I = +2.
    r = _step("two", amp=2.0)
    assert np.isclose(r["rin_steady"], 2.4158, rtol=1e-3)
    assert np.isclose(r["rin_peak"], 4.8669, rtol=1e-3)
    assert np.isclose(r["tau"], 0.1197, atol=1e-3)


def test_response_does_not_depend_on_the_initial_potential():
    # A passive cell started 8 mV off rest relaxes during the run; the
    # control subtraction removes that.
    a = _step("two", v0=-68.0, model_type="passive")
    b = _step("two", v0=-60.0, model_type="passive")
    assert np.isclose(a["rin_steady"], b["rin_steady"], rtol=1e-4)


def test_zero_current_is_rejected():
    with pytest.raises(ValueError, match="nonzero"):
        measure.passive_response(Multi(), amp=0.0)


def test_rin_steady_is_the_end_of_the_40_ms_step_not_steady():
    """The docstring called it a monotone relaxation's steady value (B4)."""
    doc = measure.passive_response.__doc__
    assert "monotone" not in doc
    assert "39.9 ms into the" in doc and "not the steady" in doc
    cell = models.Two()
    rin = measure.passive_response(cell).rin_steady

    def soma(amp):
        t, x = msoaxon.run(
            cell, "step", 5.0, 3005.0, amp, 3005.0, input_node=1, max_step=1.0
        )
        return np.interp(3004.0, t, x[:, 0])

    held = (soma(-2.0) - soma(0.0)) / -2.0 * 1e3
    # as the docstring prints them: the h current sags it for seconds
    assert round(rin, 3) == 2.418 and round(held, 3) == 2.009
    assert 0.15 < rin / held - 1 < 0.25


def test_peak_resistance_is_stable_when_the_solver_steps_move():
    # Perturb the last bits of the initial voltage, as on another platform.
    voltages = -68.0 + np.arange(-6, 7) * np.spacing(-68.0)
    peaks = [
        measure.passive_response(models.Two(v0=v)).rin_peak
        for v in voltages.tolist()
    ]
    assert np.ptp(peaks) / np.mean(peaks) < 1e-5


def test_multi_peak_matches_a_run_with_short_steps():
    # A spline through switch-off can overshoot on the last long step.
    fine = measure.passive_response(Multi(tol=1e-11), max_step=0.01)
    assert measure.passive_response(Multi()).rin_peak == pytest.approx(
        fine.rin_peak, rel=1e-4
    )


@pytest.mark.parametrize("amp", [-2.0, 2.0])
def test_a_response_that_only_rises_has_no_peak_above_its_end(amp):
    # The solver's step that ends at switch-off has the current off already:
    # a spline through it overshot by 1.2e-3 here.
    r = measure.passive_response(
        models.Two(tol=1e-6, model_type="passive"), amp=amp
    )
    assert r.rin_peak == pytest.approx(r.rin_steady, rel=1e-6)


PEAK_CELLS = {
    "two": (models.Two, {}),
    "multi": (Multi, {}),
    "rebalanced": (Multi, {"membrane": {"rebalance_rest": True}}),
    "dendrites": (Multi, {"morph": multi.with_dendrites()}),
    "soma density": (
        Multi,
        {"morph": multi.with_dendrites(conserve_totals=False)},
    ),
}


@pytest.mark.parametrize("name", PEAK_CELLS)
def test_peak_resistance_at_loose_tolerances(name):
    """The bounds are the solver's error, not the reading's (#570).

    Measured on both signs: 1.5e-2, 4.4e-3 and 1.5e-4 at most. A linear
    reading can be closer at 1e-6 and 1e-7, where its own error happens to
    cancel the solver's; at 1e-8 it is up to 2.2e-3 off.
    """
    cls, kw = PEAK_CELLS[name]
    for amp in (-2.0, 2.0):
        fine = measure.passive_response(
            cls(tol=1e-11, **kw), amp=amp, max_step=0.02
        ).rin_peak
        for tol, bound in ((1e-6, 2e-2), (1e-7, 6e-3), (1e-8, 3e-4)):
            got = measure.passive_response(cls(tol=tol, **kw), amp=amp)
            assert got.rin_peak == pytest.approx(fine, rel=bound), (tol, amp)


@pytest.mark.parametrize(("tol", "bound"), [(1e-6, 3e-4), (1e-7, 5e-5)])
def test_the_reading_adds_little_to_the_solver_error(tol, bound, monkeypatch):
    """Exact voltages at a loose run's own long steps give the exact peak."""
    run = measure._dispatch._run
    fine = Multi(tol=1e-11)
    want = measure.passive_response(fine, max_step=0.02).rin_peak

    def exact(cell, *args, max_step=None, **kw):
        t, x = run(cell, *args, **kw)
        t_fine, x_fine = run(models._resolve(fine), *args, max_step=0.02, **kw)
        x = x.copy()
        for a, b in ((0, 5), (5, 45), (45, 50)):  # smooth between switches
            part, at = (t_fine >= a) & (t_fine <= b), (t >= a) & (t <= b)
            (x[at, 0],) = measure._fast._ext.cubic_spline(
                t_fine[part], x_fine[part, 0], t[at], [0]
            )
        return t, x

    monkeypatch.setattr(measure._dispatch, "_run", exact)
    got = measure.passive_response(Multi(tol=tol)).rin_peak
    assert got == pytest.approx(want, rel=bound)
