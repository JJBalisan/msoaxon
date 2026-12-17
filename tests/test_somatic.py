"""Membrane overrides and the somatic-spike measurement.

The measurement follows Scott et al 2005's protocol.
"""

import numpy as np
import pytest

import msoaxon
from msoaxon import _fast, _solve, multi, somatic

DTX = {"soma_klt_scale": 0, "ais_klt_scale": 0, "rebalance_rest": True}
ARGS = ("EPSGpair", 5, 5.2, 60, 3, "active-full", 12, -68.0, 1)


def test_default_membrane_is_msoaxon_m():
    t1, y1 = msoaxon.mso_axon(*ARGS)
    t2, y2 = msoaxon.mso_axon(*ARGS, mem=multi.membrane(-68.0))
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(y1, y2)


@pytest.mark.parametrize(
    "knobs",
    [
        {"rebalance_rest": True},
        DTX,
        {"soma_klt_scale": 3, "soma_na_vhalf": -77, "rebalance_rest": True},
    ],
)
def test_rebalanced_rest_holds(knobs):
    _, y = msoaxon.mso_axon(
        "step",
        5,
        10,
        0.0,
        3,
        "active-full",
        30,
        -68.0,
        1,
        mem=multi.membrane(-68.0, **knobs),
    )
    assert np.abs(y[:, :45] + 68).max() < 1e-6


def test_unbalanced_klt_block_fires_on_its_own():
    # why rebalancing matters: without it the soma depolarises and fires with no
    # input
    mem = multi.membrane(-68.0, soma_klt_scale=0, ais_klt_scale=0)
    _, y = msoaxon.mso_axon(
        "step", 5, 10, 0.0, 3, "active-full", 20, -68.0, 1, mem=mem
    )
    assert (y[:, 2] > -20).any()


def test_prestimulus_cache_separates_membranes(fresh_quiet_cache):
    msoaxon.mso_axon(*ARGS)
    t1, y1 = msoaxon.mso_axon(*ARGS, mem=multi.membrane(-68.0, **DTX))
    _solve.clear_quiet_cache()
    t2, y2 = msoaxon.mso_axon(*ARGS, mem=multi.membrane(-68.0, **DTX))
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(y1, y2)


def test_somatic_spike_is_mature_and_klt_sets_it():
    rb = somatic.rheobase(
        "multi", rel_tol=1e-2
    )  # the margins below are far wider than 1%
    control = somatic.spike_amplitude("multi", 2 * rb)["amplitude"]
    assert (
        10 < control < 19
    )  # Scott et al 2005: 17 +/- 2 mV mature, 5-15 near threshold

    mem = multi.membrane(-68.0, **DTX)
    rb_dtx = somatic.rheobase("multi", mem=mem, rel_tol=1e-2)
    blocked = somatic.spike_amplitude("multi", 2 * rb_dtx, mem=mem)["amplitude"]
    assert blocked > 1.8 * control  # dendrotoxin: 15 -> 37 mV
    assert rb_dtx < rb / 5


# rheobases at rel_tol 1e-4 (CHANGELOG 1.2.0), so the multiples are exact
RHEOBASE = {"multi": 3784.1, "two": 3850.9}
# PYTHON.md "Somatic spike" table: mV at 1.5x, 2x and 3x rheobase
TABLE = {
    "multi": {1.5: 7.4, 2.0: 13.3, 3.0: 18.0},
    "two": {1.5: 6.3, 2.0: 12.9, 3.0: 17.4},
}
# Per-point tolerance [mV], from rerunning each point with the fine rerun's
# max_step at 0.003, 0.004, 0.006 and 0.007 instead of 0.005. The spread is at
# most 0.0001 mV in exact mode and 0.0004 mV in native (multi: 7.423, 13.311
# and 18.046; two: 6.348, 12.882 and 17.443); the tolerance is mostly the
# table's rounding.
TOLERANCE = {
    "multi": {1.5: 0.06, 2.0: 0.06, 3.0: 0.06},
    "two": {1.5: 0.06, 2.0: 0.06, 3.0: 0.06},
}


@pytest.mark.parametrize(
    "model,k",
    [(m, k) for m in TABLE for k in TABLE[m]],
)
def test_somatic_spike_table_points_are_distinct(model, k):
    r = somatic.spike_amplitude(model, k * RHEOBASE[model])
    assert r["distinct"]
    assert r["amplitude"] == pytest.approx(
        TABLE[model][k], abs=TOLERANCE[model][k]
    )
    assert r["t_inflection"] is not None and r["v_inflection"] is not None


@pytest.mark.parametrize("model", ["multi", "two"])
def test_somatic_spike_at_10x_has_no_distinct_inflection(model):
    # the axon crosses the criterion before the search window opens, and the
    # old picker returned ~0 mV from the upstroke next to the peak
    r = somatic.spike_amplitude(model, 10 * RHEOBASE[model])
    assert not r["distinct"]
    assert r["amplitude"] is None
    assert r["t_inflection"] is None and r["v_inflection"] is None
    assert r["t_spike"] <= somatic.START + somatic.CHARGING
    assert r["peak_above_rest"] > 60  # it did spike
    assert len(r["trace"][0]) > 0


@pytest.mark.parametrize("model", ["multi", "two"])
def test_somatic_spike_near_threshold_is_a_smooth_hump(model):
    # 1.05x used to return 8.8-9.3 mV, bigger than 1.5x
    r = somatic.spike_amplitude(model, 1.05 * RHEOBASE[model])
    assert not r["distinct"]
    assert r["amplitude"] is None
    assert r["peak_above_rest"] > 10


def test_somatic_spike_without_a_step_spike_is_none():
    assert somatic.spike_amplitude("multi", 0.5 * RHEOBASE["multi"]) is None


# PYTHON.md dendrotoxin row (KLT removed): mV at 1.5x and 3x its rheobase
DTX_TABLE = {1.5: 25.4, 3.0: 31.7}


@pytest.mark.parametrize("k", DTX_TABLE)
def test_somatic_spike_with_klt_removed_stays_distinct(k):
    # the sharp takeoff keeps its inflection at every step size, unlike the
    # control membrane. Pinned to 0.1 mV: the pick is stable to that (issue #56,
    # where the old argmax moved this row by ~0.9 mV between platforms)
    mem = multi.membrane(-68.0, **DTX)
    r = somatic.spike_amplitude("multi", k * 199.524, mem=mem)
    assert r["distinct"]
    assert r["amplitude"] == pytest.approx(DTX_TABLE[k], abs=0.1)


@pytest.mark.parametrize("k", DTX_TABLE)
def test_somatic_spike_does_not_depend_on_solver_steps(monkeypatch, k):
    # a different max_step moves every solver knot of the fine rerun, as a
    # different platform's last-bit differences do. The old argmax of a
    # linearly interpolated d2V/dt2 followed the knots and moved this row by
    # 0.6-1.9 mV; the spline pick moves it by less than 0.1 mV
    mem = multi.membrane(-68.0, **DTX)
    run_model = somatic._dispatch.run_model
    amps = []
    for max_step in (0.004, 0.006):

        def stepped(*args, max_step=max_step, **kw):
            if kw.get("max_step") == 0.005:
                kw["max_step"] = max_step
            return run_model(*args, **kw)

        monkeypatch.setattr(somatic._dispatch, "run_model", stepped)
        r = somatic.spike_amplitude("multi", k * 199.524, mem=mem)
        assert r["distinct"]
        amps.append(r["amplitude"])
    assert amps[0] == pytest.approx(amps[1], abs=0.1)


@pytest.mark.parametrize("shift", [0.0, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("step", [0.0004, 0.0012, 0.004])
def test_the_spikes_start_lies_between_the_samples(step, shift):
    """On a curve whose d2V/dt2 peaks at a known time, however sampled."""
    tau, peak = 0.03, 5.3665  # ms; midway between two 1 us grid points
    # V' is a logistic's rise, so V'' peaks at its middle
    t = 5.0 + step * (shift + np.arange(2000))
    t = t[t < 6.0] + 0.2 * step * np.sin(np.arange(np.sum(t < 6.0)))

    def volts(t):
        return 600 * tau * np.logaddexp(0, (t - peak) / tau)

    u = (t - peak) / tau
    d2 = 600 / tau / (2 + np.exp(u) + np.exp(-u))
    for near in (5.366, 5.367):
        at, v = somatic._sharpest(t, volts(t), d2, near, (5.15, 5.5))
        assert at == pytest.approx(peak, abs=2e-6)
        assert v == pytest.approx(volts(peak), abs=1e-3)


@pytest.mark.parametrize(
    "mode, tol",
    [("native", t) for t in (1e-8, 1e-9, 1e-10)]
    + [("exact", 1e-8), ("exact", 1e-9), ("fast", 1e-8)],
)
def test_a_spike_start_between_two_grid_points_has_one_amplitude(mode, tol):
    """Dendrites at the soma's density, 2x rheobase: 26.1 or 25.8 mV before.

    d2V/dt2 peaks midway between two points of the 1 us grid, 0.31 mV apart.
    25.936 mV is the value at a tolerance of 1e-11 and steps of 0.5 us.
    """
    if mode != "exact" and not _fast.available():
        pytest.skip("needs the msoaxon-fast extension")
    kw = {
        "morph": multi.with_dendrites(conserve_totals=False),
        "mode": mode,
        "tol": tol,
    }
    r = somatic.spike_amplitude("multi", 2 * 2057.3684, model_kw=kw)
    assert r["amplitude"] == pytest.approx(25.936, abs=0.002)


@pytest.mark.parametrize("mode", ["native", "exact"])
@pytest.mark.parametrize(
    "model, tol, amp", [("multi", 1e-5, 18164.0), ("two", 1e-4, 18002.3965)]
)
def test_a_spike_starts_inside_the_search_window(
    monkeypatch, model, tol, amp, mode
):
    """At these tolerances the polynomial peaks before it, by under 1 us."""
    if mode == "native" and not _fast.available():
        pytest.skip("needs the msoaxon-fast extension")
    placed = []
    real = somatic._sharpest

    def spy(*args):
        near, window = args[3:]
        placed.append((near, window[0], real(*args[:4], (0.0, 10.0))[0]))
        return real(*args)

    monkeypatch.setattr(somatic, "_sharpest", spy)
    kw = {"tol": tol, "mode": mode}
    r = somatic.spike_amplitude(model, amp, model_kw=kw)
    ((near, opens, at),) = placed
    assert at < opens == pytest.approx(5.15)  # else this tests nothing
    assert r["distinct"]
    assert r["t_inflection"] == near
    t, x = r["trace"]
    v = somatic.interpolate.CubicSpline(*_after_onset(t, x[:, 0]))(near)
    assert r["v_inflection"] == pytest.approx(v, abs=1e-9)
    peak = r["peak_above_rest"] - 68.0
    assert r["amplitude"] == pytest.approx(peak - v, abs=1e-9)


def _after_onset(t, v):
    """The samples that spike_amplitude's spline goes through."""
    keep = (t > somatic.START) & np.r_[True, np.diff(t) > 0]
    return t[keep], v[keep]


def _samples(t, peak=5.3665, tau=0.03):
    """V with its sharpest bend at peak, and its d2V/dt2, at times t."""
    u = (t - peak) / tau
    d2 = 600 / tau / (2 + np.exp(u) + np.exp(-u))
    return t, 600 * tau * np.logaddexp(0, u), d2


def test_the_spikes_start_falls_back_to_the_grid():
    """None, so the grid's pick, wherever the polynomial does not settle it."""
    wide = (5.15, 5.5)
    even = 5.0 + 0.002 * np.arange(400)
    near = 5.366

    def start(t, window=wide, near=near, v=None):
        t, volts, d2 = _samples(t)
        return somatic._sharpest(t, volts if v is None else v, d2, near, window)

    assert start(even)[0] == pytest.approx(5.3665, abs=1e-5)
    # a peak outside the window, on either side
    assert start(even, (5.3666, 5.5)) is None
    assert start(even, (5.15, 5.3664)) is None
    # two samples at almost the same time, as where a run restarts
    assert start(np.sort(np.append(even, even[184] + 1e-9))) is None
    # fewer than three samples on one side
    k = int(np.argmax(_samples(even)[2]))
    for cut in (even[k - 2 :], even[: k + 3]):
        assert start(cut) is None
    assert start(even[k - 3 :]) is not None
    assert start(even[: k + 4]) is not None
    # no sample near the grid's pick
    assert start(even, near=6.5) is None
    # several roots of d3V/dt3 between the neighbours: V is t**6 - 5/2 b t**4
    # there, with d3V/dt3 = 60 t (2 t**2 - b), so at 0 and +-0.7 of a step
    x = (even - even[k]) / 0.002
    assert start(even, v=x**6 - 2.5 * 0.98 * x**4) is None


@pytest.mark.parametrize("at", [somatic.START, somatic.STOP])
def test_no_polynomial_across_the_steps_onset_or_end(at):
    """dV/dt jumps there, so the seven samples may touch it but not span it."""
    t = at + 0.002 * np.arange(-50, 51)
    for k, spans in ((-4, False), (-3, False), (-2, True), (2, True)):
        peak = at + 0.002 * k + 0.0003
        s = _samples(t, peak)
        got = somatic._sharpest(*s, peak, (at - 1, at + 1))
        assert (got is None) == spans
