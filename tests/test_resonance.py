"""Resonance protocol (#83) and the KLT-to-leak substitution of membrane()."""

import against_reference
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    _bisect,
    _dispatch,
    _fast,
    measure,
    models,
    multi,
    resonance as R,
    synaptic,
)

REBALANCED = {"rebalance_rest": True}
# a coarse grid: the two-compartment model peaks at ~350 Hz
COARSE = (20.0, 200.0, 350.0, 500.0, 700.0)


# --- the measurement ---------------------------------------------------------


def _production_phase(f=350.0):
    g = R.sample_times(f)
    return 2 * np.pi * f * (g - R.START) / 1000.0


def test_sample_times_hold_whole_cycles_at_every_frequency():
    for f in (*R.IMPEDANCE_FREQS, *np.arange(20.0, 800.0, 3.7)):
        g = R.sample_times(f)
        assert len(g) == R.CYCLES * R.STEPS_PER_CYCLE  # not one more
        assert g[0] == R.START + R.SETTLE
        assert g[-1] < g[0] + R.CYCLES * 1000.0 / f


def test_fundamental_recovers_amplitude_and_phase_through_a_drift():
    phase = _production_phase()
    x = np.linspace(-1, 1, len(phase))
    y = 3 * np.sin(phase + 0.4) + 1.5 + 0.7 * x - 0.4 * x**2
    c = R._fundamental(phase, y)
    assert abs(c) == pytest.approx(3.0, rel=1e-9)
    assert np.angle(c) == pytest.approx(0.4, abs=1e-9)


def test_half_wave_sine_has_a_fundamental_of_half_its_peak():
    for f in (20.0, 350.0, 799.0):
        phase = _production_phase(f)
        c = R._fundamental(phase, 20 * np.maximum(np.sin(phase), 0))
        assert c == pytest.approx(10.0, abs=0.02)  # the detrend leaks a little


def test_vertex_of_a_parabola():
    f = np.linspace(100, 200, 11)
    y = -((f - 137.0) ** 2) + 5
    assert R._vertex(f, y, int(np.argmax(y))) == pytest.approx(137.0)
    assert R._vertex(f, -y, int(np.argmin(-y))) == pytest.approx(137.0)
    # five points at the end see a vertex they do not contain: the grid point
    assert R._vertex(f, y, 0) == f[0]


def test_passive_impedance_is_low_pass_and_matches_the_step_resistance():
    kw = {"model_type": "passive"}
    r = R.subthreshold("two", COARSE, kw, workers=1, n_fine=3)
    assert not r["resonant"]
    assert np.isnan(r["f_res"])
    assert r["q"] == pytest.approx(1.0)
    assert np.all(np.diff(r["z"]) < 0)
    rin = measure.passive_step("two", model_type="passive")["rin_steady"]
    assert r["z_low"] == pytest.approx(rin, rel=0.03)


def test_impedance_is_linear_in_the_amplitude():
    z20 = R.impedance("two", 350.0, amp=20.0)
    z40 = R.impedance("two", 350.0, amp=40.0)
    assert abs(z40) == pytest.approx(abs(z20), rel=0.02)


def test_impedance_checks_its_arguments():
    with pytest.raises(ValueError, match="f"):
        R.impedance("two", 0.0)
    with pytest.raises(ValueError, match="cycles"):
        R.impedance("two", 100.0, cycles=0)


def test_two_compartment_model_resonates_in_the_subthreshold_range():
    r = R.subthreshold("two", COARSE, workers=1, n_fine=3)
    assert r["resonant"]
    assert 250 < r["f_res"] < 450
    assert r["q"] > 1.5
    assert r["z_peak"] == pytest.approx(max(r["z"]), rel=0.02)
    assert r["f_low"] == COARSE[0]


def test_multi_compartment_model_resonates_too():
    f = np.array([20.0, 350.0, 800.0])
    z = [abs(R.impedance("multi", x)) for x in f]
    assert z[1] > 1.5 * z[0]
    assert z[1] > 1.5 * z[2]


# --- thresholds --------------------------------------------------------------


def test_epsg_train_has_one_event_per_period():
    ev = R.epsg_train(250.0, dur=100.0)
    assert len(ev) == 25
    assert [e.t for e in ev[:3]] == pytest.approx(
        [R.START, R.START + 4.0, R.START + 8.0]
    )
    assert len(R.epsg_train(10.0, dur=20.0)) == 1  # at least one
    assert {e.node for e in R.epsg_train(100.0, node=2)} == {2}


def test_epsg_train_lasts_up_to_dur_whatever_the_rate():
    for rate in np.arange(100.0, 801.0, 12.5):
        ev = R.epsg_train(rate)
        last = ev[-1].t - R.START
        assert last < R.DUR  # every event that starts before dur is in
        assert last + 1000.0 / rate >= R.DUR  # and no later one would be
    assert len(R.epsg_train(450.0)) == 23  # 22.5 events: not rounded down


@pytest.mark.slow  # it was over 30 s (#305)
def test_sine_threshold_is_a_minimum_in_the_middle_of_the_range():
    kw = {"rel_tol": 1e-2, "dur": 40.0}
    th = [R.sine_threshold("two", f, **kw) for f in (100.0, 350.0, 800.0)]
    assert np.all(np.isfinite(th))
    assert th[1] < th[0]
    assert th[1] < th[2]


@pytest.mark.slow  # it was over 30 s (#305)
def test_epsg_train_threshold_dips_where_the_period_matches_the_ring():
    kw = {"rel_tol": 1e-2}
    one = R.epsg_train_threshold("two", 400.0, dur=1.0, **kw)  # one event
    ring = R.epsg_train_threshold("two", 400.0, dur=20.0, **kw)
    off = R.epsg_train_threshold("two", 300.0, dur=20.0, **kw)
    assert ring < 0.95 * one
    assert off == pytest.approx(one, rel=0.01)  # no summation at 300 Hz


def test_threshold_functions_check_their_arguments():
    with pytest.raises(ValueError, match="dur"):
        R.sine_threshold("two", 300.0, dur=0.0)
    with pytest.raises(ValueError, match="rate"):
        R.epsg_train_threshold("two", -1.0)


def test_a_curve_that_never_fires_is_not_resonant():
    freqs = (1.0, 2.0, 3.0)
    never = R.scan(
        lambda model, f: float("inf"), "two", freqs, False, workers=1
    )
    assert never["at_edge"]
    assert np.isnan(never["f_best"])
    assert not R._dip(never)["resonant"]
    # nothing fires at the lowest frequency up to the ceiling: no reference
    th = [float("inf"), 5.0, 9.0]
    r = R.scan(lambda model, f: th[int(f) - 1], "two", freqs, False, workers=1)
    assert r["f_best"] == 2.0
    assert not R._dip(r)["resonant"]


@pytest.mark.slow  # it was over 30 s (#305)
def test_scan_reports_an_extremum_at_the_edge():
    r = R.spike_resonance(
        "two",
        (400.0, 600.0, 800.0),  # beyond the minimum, which is ~350
        workers=1,
        dur=40.0,
        rel_tol=2e-2,
    )
    assert r["at_edge"]
    assert r["f_best"] == 400.0
    assert r["freqs"] == [400.0, 600.0, 800.0]  # no second pass
    assert not r["resonant"]
    assert r["dip"] == 1.0  # the lowest frequency is the minimum


@pytest.mark.slow  # it was over 30 s (#305)
@pytest.mark.parametrize(
    ("scan", "freqs", "highest"),
    [
        (R.spike_resonance, (200.0, 500.0, 800.0), 700),
        (R.epsg_resonance, (300.0, 400.0, 600.0), 450),
    ],
    ids=["sine", "epsg"],
)
def test_spike_and_epsg_resonance_find_an_interior_minimum(
    scan, freqs, highest
):
    r = scan("two", freqs, workers=1, n_fine=3, dur=20.0, rel_tol=1e-2)
    assert not r["at_edge"]
    assert r["resonant"]
    assert r["dip"] > R.MIN_RATIO
    assert r["threshold"] == pytest.approx(min(r["thresholds"]))
    assert r["freqs"] == sorted(r["freqs"])
    assert 350 < r["f_best"] < highest


# --- membrane(klt_to_leak=...) ----------------------------------------------


def test_default_membrane_is_untouched_by_the_option():
    m = multi.membrane(-68.0)
    assert m.morph is multi.LUMPED
    assert m.key == multi.membrane(-68.0, klt_to_leak=None).key
    assert m.g_klt.sum() > 0


@pytest.mark.parametrize("kind", ["chord", "slope"])
def test_klt_to_leak_moves_the_conductance_into_the_leak(kind):
    m = multi.membrane(-68.0, klt_to_leak=kind, **REBALANCED)
    ref = multi.membrane(-68.0, **REBALANCED)
    assert not m.g_klt.any()
    # the leak grew exactly where KLT was, and nowhere else
    grew = m.morph.g_lk > multi.LUMPED.g_lk
    np.testing.assert_array_equal(grew, ref.g_klt > 0)
    np.testing.assert_array_equal(m.morph.g_lk[~grew], multi.LUMPED.g_lk[~grew])
    assert m.morph_key != multi.LUMPED.key
    assert m.morph.key != ref.morph.key
    assert np.isfinite(m.vlk).all()
    # everything else in the morphology is shared, not copied
    assert m.morph.g_klt is multi.LUMPED.g_klt
    assert m.morph.jac is multi.LUMPED.jac


def test_chord_leak_is_the_klt_conductance_at_rest():
    m = multi.membrane(-68.0, klt_to_leak="chord")
    v = np.full(multi.N, -68.0)
    g_rest = multi.LUMPED.g_klt * multi.C.winf(v) ** 4 * multi.C.zinf(v)
    np.testing.assert_allclose(
        m.morph.g_lk - multi.LUMPED.g_lk, g_rest, rtol=1e-12
    )


@pytest.mark.parametrize("kind", ["chord", "slope"])
def test_klt_to_leak_keeps_the_rest_potential(kind):
    m = multi.membrane(-68.0, klt_to_leak=kind, **REBALANCED)
    _, y = multi.mso_axon(
        "step", 5, 10, 0.0, 3, "active-full", 60, -68.0, 1, mem=m
    )
    assert np.abs(y[:, 0] + 68.0).max() < 1e-4


def test_the_tangent_leak_keeps_the_input_resistance_the_frozen_one_does_not():
    rin = {
        kind: measure.passive_step(
            "multi", mem=multi.membrane(-68.0, klt_to_leak=kind, **REBALANCED)
        )
        for kind in (None, "chord", "slope")
    }
    assert rin["chord"]["rin_steady"] > 3 * rin[None]["rin_steady"]
    assert rin["slope"]["rin_steady"] == pytest.approx(
        rin[None]["rin_steady"], rel=0.15
    )
    assert (
        rin["slope"]["rin_peak"] < 1.1 * rin["slope"]["rin_steady"]
    )  # no hump
    assert rin[None]["rin_peak"] > 1.5 * rin[None]["rin_steady"]


def test_klt_scales_carry_into_the_substitution():
    base = multi.membrane(-68.0, klt_to_leak="chord", **REBALANCED)
    soma = multi.membrane(
        -68.0, soma_klt_scale=2.0, klt_to_leak="chord", **REBALANCED
    )
    assert soma.morph.key != base.morph.key
    extra = base.morph.g_lk[0] - multi.LUMPED.g_lk[0]
    assert soma.morph.g_lk[0] - multi.LUMPED.g_lk[0] == pytest.approx(2 * extra)
    assert soma.morph.g_lk[1] == base.morph.g_lk[1]


def test_klt_to_leak_with_dendrites():
    d = multi.with_dendrites()
    m = multi.membrane(-68.0, morph=d, klt_to_leak="slope", **REBALANCED)
    assert m.morph.n == d.n
    assert not m.g_klt.any()
    assert (m.morph.g_lk[multi.N :] > d.g_lk[multi.N :]).all()


def test_the_slope_leak_needs_a_positive_slope_conductance():
    multi.membrane(-90.0, klt_to_leak="slope")  # at E_K: still positive
    with pytest.raises(ValueError, match="slope conductance"):
        multi.membrane(-100.0, klt_to_leak="slope")
    multi.membrane(-100.0, klt_to_leak="chord")  # the chord has no such limit


def test_klt_to_leak_rejects_unknown_kinds():
    with pytest.raises(ValueError, match="klt_to_leak"):
        multi.membrane(-68.0, klt_to_leak="frozen")
    with pytest.raises(ValueError, match="klt_to_leak"):
        multi.membrane(-68.0, klt_to_leak=True)


def test_mem_with_the_leak_replaces_the_morphology_of_the_run():
    m = multi.membrane(-68.0, klt_to_leak="chord", **REBALANCED)
    args = ("step", 5, 10, 0.0, 3, "active-full", 20, -68.0, 1)
    multi.mso_axon(*args, mem=m)  # morph comes from mem
    with pytest.raises(ValueError, match="different morphology"):
        multi.mso_axon(*args, mem=m, morph=multi.LUMPED)


def test_the_leak_substitution_removes_the_subthreshold_resonance():
    mem = multi.membrane(-68.0, klt_to_leak="slope", **REBALANCED)
    r = R.subthreshold("multi", COARSE, {"mem": mem}, workers=1, n_fine=3)
    assert not r["resonant"]  # flat to 1%, then falling: Q 1.001, no peak
    assert r["q"] < R.MIN_RATIO
    assert r["z"][-1] < 0.8 * r["z"][0]


def test_the_leak_substitution_removes_the_two_compartment_resonance_too():
    kw = {"klt_to_leak": "slope"}
    r = R.subthreshold("two", COARSE, kw, workers=1, n_fine=3)
    assert not r["resonant"]  # a leak is low-pass
    assert r["z"][-1] < 0.8 * r["z"][0]


def test_the_script_has_both_substitutions_for_both_models_not_in_quick(
    load_script,
):
    script = load_script("resonance")
    arms = {
        (model, knobs["klt_to_leak"]): name
        for name, (model, knobs) in script.ARMS.items()
        if knobs and "klt_to_leak" in knobs
    }
    assert set(arms) == {
        ("multi", "chord"),
        ("multi", "slope"),
        ("two", "chord"),
        ("two", "slope"),
    }
    # each takes minutes in --quick, so only the 45-compartment slope arm
    # of the substitutions is in it
    assert set(script.QUICK_ARMS) & set(arms.values()) == {
        arms["multi", "slope"]
    }


@pytest.mark.parametrize(
    "mode", ["native", pytest.param("exact", marks=pytest.mark.old_modes)]
)
def test_the_scripts_searches_find_finite_thresholds(
    mode, monkeypatch, load_script
):
    """One arm with trains of 1 ms: both of its train searches."""
    script = load_script("resonance")
    monkeypatch.setenv("MSOAXON_MODE", mode)
    short = {"freqs": (300.0, 500.0), "n_fine": 1}
    monkeypatch.setattr(
        script,
        "QUICK",
        {
            **{"zap": {"freqs": (200.0, 350.0, 500.0), "n_fine": 1}},
            **{"sine": short, "epsg": short, "thresholds": {"dur": 1.0}},
        },
    )
    with msoaxon.process_pool(1) as pool:
        arm = script.measure_arm("two", None, True, pool)
    assert "2-compartment: Rin" in script.summary("2-compartment", arm)
    for kind in ("spike", "epsg"):
        assert np.all(np.isfinite(arm[kind]["thresholds"]))


def test_the_script_hands_two_compartment_knobs_to_the_model_not_membrane(
    monkeypatch, load_script
):
    script = load_script("resonance")
    seen = []

    def spy(name):
        def f(cell, **kw):
            model, _, _, model_kw = models._args(cell)
            seen.append((name, model, model_kw))
            return measure.Passive(1.0, 1.0, 1.0)

        return f

    monkeypatch.setattr(script.measure, "passive_response", spy("rin"))
    for name in (
        "subthreshold_resonance_scan",
        "spike_resonance_scan",
        "epsg_resonance_scan",
    ):
        monkeypatch.setattr(script.resonance, name, spy(name))
    script.measure_arm("two", {"klt_to_leak": "chord"}, True, None)
    script.measure_arm("multi", {"klt_to_leak": "chord"}, True, None)
    two_kw = [kw for _, model, kw in seen if model == "two"]
    multi_kw = [kw for _, model, kw in seen if model == "multi"]
    assert len(two_kw) == len(multi_kw) == 4
    assert all(
        kw["klt_to_leak"] == "chord" and "mem" not in kw for kw in two_kw
    )
    assert all("mem" in kw and "klt_to_leak" not in kw for kw in multi_kw)


def test_a_flat_response_is_not_called_resonant():
    flat = {"at_edge": False, "value": 1.0, "values": [1.02, 1.0, 1.02]}
    assert not R._dip({**flat, "freqs": [1, 2, 3], "f_best": 2.0})["resonant"]


# --- the ceiling -------------------------------------------------------------


def test_a_threshold_just_below_the_ceiling_is_found():
    # #299: the step up from the guess is past the ceiling
    kw = {"rel_tol": 1e-2, "ceiling": 105.0}
    got = R.epsg_train_threshold_conductance(models.Two(), 200, guess=80, **kw)
    assert got == pytest.approx(95.5, rel=1.1e-2)


# --- several firing ranges (#305) ---------------------------------------------


def _rebalanced():
    return {"mem": multi.membrane(-68.0, rebalance_rest=True)}


def _fires(g, f, kw):
    """Whether the rebalanced cell fires to an EPSG train of g nS at f Hz."""
    ev = R.epsg_train(f)
    t_end = ev[-1].t + R.TAIL
    syn = synaptic.SynParams(t_end=t_end, events=ev)
    run = ("multi", "Events", R.START, t_end, g, 3, t_end, -68.0, 1, syn)
    return bool(_dispatch.spikes(*run, factor=R.FACTOR, **kw))


# the rebalanced cell's threshold [nS], an amplitude in a narrower range
# below it and one between the two (0: none), native mode, mapped at steps of
# 0.01% (#305)
TRAINS = {
    420.0: (83.4246, 82.320, 82.40),
    425.0: (83.3286, 82.101, 82.20),
    430.0: (82.2283, 0.0, 82.20),
}


@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
@pytest.mark.parametrize(
    "f", [420.0, pytest.param(425.0, marks=pytest.mark.slow), 430.0]
)
def test_a_trains_threshold_is_its_lowest_wide_firing_range(f, monkeypatch):
    """420, 425: narrow ranges are left out. 430: a wide one is kept."""
    monkeypatch.setenv("MSOAXON_MODE", "native")
    kw = _rebalanced()
    want, narrow, silent = TRAINS[f]
    th = R.epsg_train_threshold("multi", f, model_kw=kw)
    assert th == pytest.approx(want, rel=2e-4)
    width = th * _bisect.MIN_WIDTH
    assert all(_fires(th + j / 5 * width, f, kw) for j in range(6))
    assert not _fires(th * (1 - 1.1 * _bisect.EDGE_TOL), f, kw)
    assert not _fires(silent, f, kw)
    if narrow:
        assert _fires(narrow, f, kw)


@pytest.mark.slow
@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
def test_neither_rel_tol_nor_guess_picks_a_trains_range(monkeypatch):
    """rel_tol=1e-4 gave 82.99 nS, the default 82.53, guess=82.33 that."""
    monkeypatch.setenv("MSOAXON_MODE", "native")
    for kw in ({"rel_tol": 1e-4}, {"guess": 82.33}, {"rel_tol": 1e-2}):
        th = R.epsg_train_threshold(
            "multi", 420.0, model_kw=_rebalanced(), **kw
        )
        assert th == pytest.approx(TRAINS[420.0][0], rel=2e-4), kw


@pytest.mark.slow
@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
def test_a_strict_threshold_passes_the_width_test_itself(monkeypatch):
    """It gave 83.284 nS, which fires, but 0.04% above it the cell is silent."""
    monkeypatch.setenv("MSOAXON_MODE", "native")
    kw = _rebalanced()
    th = R.epsg_train_threshold(
        "multi", 425.0, model_kw=kw, guess=83.32861797371534, rel_tol=1e-6
    )
    assert th == pytest.approx(TRAINS[425.0][0], rel=2e-4)
    width = th * _bisect.MIN_WIDTH
    assert all(_fires(th + j / 5 * width, 425.0, kw) for j in range(6))


@pytest.mark.slow
def test_the_reference_has_the_same_ranges_of_a_train():
    """Scipy's solver over numpy's equations, around the edges at 425 Hz."""
    mem = _rebalanced()["mem"]
    ev = R.epsg_train(425.0)
    t_end = ev[-1].t + R.TAIL
    syn = synaptic.SynParams(t_end=t_end, events=ev)

    def fires(g):
        run = (models.Multi(), "Events", R.START, t_end, g, t_end)
        kw = {"syn": syn, "mem": mem, "above": R.FACTOR}
        return bool(against_reference.run(*run, **kw)[0][-1] < t_end)

    th, narrow, silent = TRAINS[425.0]
    assert not fires(th * (1 - 2e-4))
    width = th * _bisect.MIN_WIDTH
    assert all(fires(th + j / 5 * width) for j in range(1, 6))
    assert fires(narrow) and not fires(silent)


@pytest.mark.old_modes
@pytest.mark.slow
@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
def test_fast_has_the_same_range_of_a_train(monkeypatch):
    """Around native's edge, not a whole search, which takes 5 minutes.

    The search gave 82.10 nS here in fast mode and 82.32 in native.
    """
    monkeypatch.setenv("MSOAXON_MODE", "fast")
    th, kw = TRAINS[425.0][0], _rebalanced()
    assert not _fires(th * (1 - 2e-4), 425.0, kw)
    width = th * _bisect.MIN_WIDTH
    assert all(_fires(th + j / 5 * width, 425.0, kw) for j in range(1, 6))


@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
@pytest.mark.parametrize(
    ("model", "threshold", "f"),
    [
        ("two", R.epsg_train_threshold, 430.0),
        ("two", R.sine_threshold, 430.0),
        # 26 s alone, too near CI's limit of 30
        pytest.param(
            *("multi", R.epsg_train_threshold, 430.0), marks=pytest.mark.slow
        ),
        pytest.param(
            *("multi", R.epsg_train_threshold, 425.0), marks=pytest.mark.slow
        ),
    ],
)
def test_the_rust_scan_gives_the_python_one_to_the_bit(
    model, threshold, f, monkeypatch
):
    """On "multi" the plain smallest_crossing gives another value."""
    monkeypatch.setenv("MSOAXON_MODE", "native")
    kw = _rebalanced() if model == "multi" else {}
    whole = threshold(model, f, model_kw=kw)
    monkeypatch.setattr(_dispatch, "search", lambda *a, **kw: None)
    assert threshold(model, f, model_kw=kw) == whole
    if model == "multi":
        plain = _bisect.smallest_crossing
        monkeypatch.setattr(_bisect, "lowest_crossing", plain)
        assert threshold(model, f, model_kw=kw) != pytest.approx(
            whole, rel=2e-4
        )
