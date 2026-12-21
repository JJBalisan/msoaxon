"""One direct test for each planted fault that no earlier test saw (#342, T5).

The faults were planted one at a time on 6a429bb; the names P02 to R12 are
those of the test review. Each test asserts what the setting promises, not
that two modes or two calls agree.
"""

import dataclasses
import warnings

import numpy as np
import pytest

from msoaxon import (
    Multi,
    SynParams,
    Two,
    UnstableRestWarning,
    _common,
    _fast,
    _parallel,
    _solve,
    coincidence,
    measure,
    multi,
    resonance,
    run,
    somatic,
    synaptic,
)

pytestmark = [
    pytest.mark.usefixtures("native"),
    pytest.mark.filterwarnings("error::DeprecationWarning"),
]
REST = {"rebalance_rest": True}
GOLD = Two(v0=-58.0, params={"r1": 8.5, "tau_est": 0.34, "gKHT": 0.0})


def gap(cell, *args, **kw):
    """The largest axon - soma of a run [mV]."""
    t, x = run(cell, *args, **kw)
    return (
        x[:, cell.node - 1 if isinstance(cell, Multi) else 1] - x[:, 0]
    ).max()


@pytest.mark.parametrize("scale", ["dendrite", "soma", "ais"])
def test_a_density_scale_reaches_every_compartment_of_its_part(scale):  # P02
    tree = multi.with_dendrites()
    plain = multi.membrane(-68.0, morph=tree).g_klt
    scaled = multi.membrane(
        -68.0, morph=tree, **{f"{scale}_klt_scale": 0.5}
    ).g_klt
    hit = np.array([scale in label.lower() for label in tree.labels])
    assert hit.any()
    np.testing.assert_allclose(
        scaled, np.where(hit, 0.5, 1.0) * plain, rtol=1e-12
    )


def test_a_rest_warns_exactly_when_a_small_push_leaves_it():  # P05
    # leading eigenvalue: +0.043 /ms at (-55 mV, 0.1), +0.22 at (-55, 0.05)
    # and +0.33 at (-60, 0), slow runaways; +1.3 at (-55, 0) is fast
    for v0 in (-68.0, -60.0, -55.0):
        for scale in (1.0, 0.2, 0.15, 0.1, 0.05, 0.0):
            kw = {**REST, "soma_klt_scale": scale, "ais_klt_scale": scale}
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                multi.membrane(v0, **kw)
            warned = any(
                issubclass(w.category, UnstableRestWarning) for w in seen
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t, x = run(
                    Multi(v0=v0, membrane=kw), "step", 5.0, 6.0, 2.0, 80.0
                )
            y = (
                x[:, 0] - x[0, 0]
            )  # a rest that holds is back within 0.1 mV of itself by 65 ms
            assert warned == (np.abs(y[t > 65]).max() > 0.1), (v0, scale)


def test_the_best_delay_is_found_to_the_delay_tolerance(monkeypatch):  # P12
    asked = []
    real = coincidence.optimize.minimize_scalar

    def spy(fun, **kw):
        asked.append(kw["options"]["xatol"])
        return real(fun, **kw)

    monkeypatch.setattr(coincidence.optimize, "minimize_scalar", spy)
    found = coincidence.lowest_threshold(Two(), delay_tol=1e-6)
    assert asked == [1e-6]  # the search is told the tolerance
    assert abs(found.delay) < 0.5 and np.isfinite(found.threshold)


def test_the_probe_of_a_train_peaks_in_the_middle_of_the_train(
    monkeypatch,
):  # P13
    made = []
    real = synaptic.current_event

    def spy(*args, **kw):
        made.append(real(*args, **kw))
        return made[-1]

    monkeypatch.setattr(synaptic, "current_event", spy)
    rate, n, tau = 300.0, 10, (2.0, 4.0)
    measure.train_resistance(Two(), rate=rate, n=n, probe_tau=tau)
    (probe,) = [e for e in made if e.tau == tau]
    peak = probe.t + np.log(tau[1] / tau[0]) * tau[0] * tau[1] / (
        tau[1] - tau[0]
    )
    middle = (
        synaptic.T0 + (n - 1) * (1000.0 / rate) / 2
    )  # of the train's onsets
    assert peak == pytest.approx(middle, abs=1e-9)


def test_the_train_threshold_is_that_of_whole_runs_that_go_on():  # P15
    # a cell with no KLT fires 1.16 ms after a single EPSG, after the last one
    cell = Multi(model_type="active-sodium")
    got = resonance.epsg_train_threshold_conductance(cell, 100.0, dur=5.0)
    events = resonance.epsg_train_events(100.0, dur=5.0)
    assert len(events) == 1
    t_end = events[-1].t + 30.0  # long after the last EPSG

    def fires(scale):
        syn = SynParams(
            t_end=t_end,
            events=tuple(dataclasses.replace(e, g=e.g * scale) for e in events),
        )
        return gap(cell, "Events", 0.0, 0.0, 1.0, t_end, syn=syn) >= 10.0

    assert fires(1.003 * got) and not fires(0.997 * got)


def test_the_two_sides_of_a_bilateral_trial_draw_their_own_noise():  # P16
    rng = np.random.default_rng(0)
    first, second = [], []
    for _ in range(300):
        events = synaptic.bilateral_events(
            0.0, rng, n=5, nodes=(1, 2), jitter=0.1
        )
        first.append(np.mean([e.t for e in events if e.node == 1]))
        second.append(np.mean([e.t for e in events if e.node == 2]))
    assert (
        abs(np.corrcoef(first, second)[0, 1]) < 0.25
    )  # chance gives about 0.06


def fail(task):
    raise RuntimeError("failed on purpose")


def test_a_task_that_fails_in_a_pool_raises_its_own_error():  # P18
    with pytest.raises(RuntimeError, match="on purpose"):
        _parallel.map_tasks(fail, [1, 2, 3, 4], workers=2)


@pytest.mark.parametrize("cell", [Two, Multi])
def test_a_run_does_not_depend_on_what_ran_before(
    cell, fresh_quiet_cache
):  # R11
    def one(tol, max_step):
        kw = {} if max_step is None else {"max_step": max_step}
        return run(cell(tol=tol), "step", 5.0, 6.0, 1000.0, 10.0, **kw)[1]

    cases = [
        (1e-5, None),
        (1e-9, None),
        (1e-9, 0.05),
        (1e-5, 0.05),
    ]  # two tolerances, two steps
    alone = []
    for case in cases:
        _solve.clear_quiet_cache()
        alone.append(one(*case))
    for order in (cases, cases[::-1]):
        _solve.clear_quiet_cache()
        for case in order:
            assert np.array_equal(one(*case), alone[cases.index(case)]), case


@pytest.mark.parametrize("setting", ["rtol", "atol", "max_step"])
def test_the_quiet_prefix_cache_is_keyed_by_each_solver_setting(
    setting, fresh_quiet_cache
):  # P19, R11, R12
    """Native mode's cache, in Rust. `tol` sets rtol and atol together."""
    mem, stim = (
        multi.membrane(-68.0),
        _common.stimulus("none", 0.0, 0.0, 1.0, 20.0, SynParams()),
    )
    rhs = _fast.build_native("none", stim, 1, (True,) * 6, mem, multi.LUMPED)
    y0 = multi.initial_state(
        multi.LUMPED, mem, -68.0
    )  # not quite at rest: a prefix with a transient
    base = {"rtol": 1e-6, "atol": 1e-6, "max_step": 1.0}

    def prefix(**change):
        s = {**base, **change}
        return _solve._quiet_prefix(
            "key", rhs, 5.0, y0, s["rtol"], s["atol"], s["max_step"], None
        )

    other = {"rtol": 1e-9, "atol": 1e-9, "max_step": 0.05}[setting]
    _solve.clear_quiet_cache()
    alone = prefix(**{setting: other})
    _solve.clear_quiet_cache()
    prefix()  # fills the cache with the base settings
    t, y = prefix(**{setting: other})
    assert np.array_equal(t, alone[0]) and np.array_equal(y, alone[1])


def test_the_peak_above_rest_is_the_traces_own_peak_from_rest():  # P20
    r = somatic.rheobase_current(GOLD)
    got = somatic.ap_amplitude(GOLD, 2 * r)
    t, x = run(GOLD, "step", 5.0, 105.0, 2 * r, 105.0)
    peak = x[t < got.t_spike + 1.0, 0].max()
    assert got.peak_above_rest == pytest.approx(
        peak + 58.0, abs=0.1
    )  # rest is -58 mV


def test_the_resonance_peak_averages_five_points_of_a_noisy_curve():  # P21
    """Noise moves a three-point vertex 2.4 times as far as a five-point one."""

    def noisy(seed):
        def curve(
            model, f
        ):  # a smooth peak at 321 Hz, and 1e-4 of noise fixed by f and seed
            noise = np.random.default_rng(
                [seed, int(f * 1e3)]
            ).standard_normal()
            return 1 / (1 + ((f - 321.0) / 150.0) ** 2) + 1e-4 * noise

        return curve

    freqs = np.arange(100.0, 801.0, 50.0)
    off = [
        resonance.best_frequency(
            noisy(s), Two(), freqs, maximum=True, workers=1
        ).f_best
        - 321.0
        for s in range(40)
    ]
    assert (
        np.sqrt(np.mean(np.square(off))) < 0.06
    )  # Hz; five points 0.04, three 0.09


@pytest.mark.parametrize(
    "cell", [Two(), Multi(v0=-58.0, membrane=REST)], ids=["two", "multi"]
)
def test_a_relative_criterion_uses_the_inputs_own_kinetics(cell):  # P23
    tau, delay = (
        (1.0, 5.0),
        0.1,
    )  # 90% of the height: 16% apart with the default kinetics' height
    height = coincidence.axon_spike_height(cell, epsg_tau=tau)
    want = coincidence.coincident_threshold(
        cell, delay=delay, criterion=0.9 * height, epsg_tau=tau
    )
    curve = coincidence.coincident_threshold_curve(
        cell,
        [delay],
        criterion=coincidence.Relative(0.9),
        epsg_tau=tau,
        workers=1,
    )
    assert curve[0] == pytest.approx(want, rel=2e-3)
