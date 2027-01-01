"""The Rust right-hand sides against tests/reference, and the dispatch.

The Rust integrator over the same right-hand side is tested at the end: its
plumbing, its segment contract and its events.

Equivalence: the Rust port must match the reference to rtol 1e-12 on every
configuration it covers, and bit for bit on darwin-arm64, where it was
written and where numpy and Rust call the same libm.
"""

import dataclasses
import multiprocessing
import pathlib
import platform
import re
import sys
from concurrent import futures

import against_reference
import numpy as np
import pytest
import python_searches
from against_reference import assert_same_run, multi_reference, two_reference
from reference import gates, models

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    _checks,
    _common,
    _dispatch,
    _fast,
    _parallel,
    _removed,
    _solve,
    coincidence,
    constants,
    initiation,
    multi,
    resonance,
    synaptic,
    threshold,
    two,
)

BITWISE = sys.platform == "darwin" and platform.machine() == "arm64"

D = multi.with_dendrites()
D_RA = multi.with_dendrites(conserve_totals=False, dendrite_ra=200.0)
LAT, MED = int(D.lateral[2]), int(D.medial[2])
DTX = {"soma_klt_scale": 0, "ais_klt_scale": 0, "rebalance_rest": True}
MYOGA = (0.1, 0.3)
IPSG = (0.28, 1.5)  # Roberts et al 2013 rise, Myoga et al 2014 decay
# the "Events" lists: mixed kinetics, reversals and compartments, then
# events that share a compartment and an onset (np.bincount adds them in
# list order, so the sum's last bits depend on it)
EVENTS = (
    synaptic.Event(5.0, 1, 60.0),
    synaptic.Event(5.2, 3, 40.0, MYOGA),
    synaptic.Event(4.8, 1, 30.0, IPSG, -80.0),
)
NEAR = (0.1, 0.1000000000000001)
FAST_RISE = (0.001, 0.2)
EVENTS_NEAR = (
    synaptic.Event(5.0, 1, 30.0, NEAR),
    synaptic.Event(5.2, 2, 20.0, FAST_RISE),
    synaptic.Event(5.4, 1, 10.0, (1.0, 1.2)),
)
EVENTS_SHARED = (
    synaptic.Event(5.0, 1, 30.0),
    synaptic.Event(5.0, 1, 20.0, MYOGA, -20.0),
    synaptic.Event(5.0, 2, 10.0),
    synaptic.Event(5.1, 1, 25.0),
    synaptic.Event(5.0, 1, 0.1),
)

# (stim, start, stop, I, input_node, input_node2, SynParams keywords); ints
# where the scripts and goldens pass ints
STIMULI = {
    "none": ("none", 5, 10, 0, 1, None, {}),
    "step": ("step", 5, 10, 8500, 3, None, {}),
    "ramp": ("ramp", 5, 5.5, 8500, 1, None, {}),
    "ramp-long": ("ramp", 5.0, 5.3, 12000.0, 3, None, {}),
    "ramp2": ("ramp2", 5, 5.5, 8500, 1, None, {}),
    "ramp2-down": ("ramp2", 5, 5.5, -3000, 1, None, {}),  # holds at -3000
    "sine": ("sine", 5, 7.5, 8500, 1, None, {}),
    "sine-int-f": ("sine", 5.0, 6.25, 9000.0, 3, None, {"sine_freq": 400}),
    "Synaptic": ("Synaptic", 5, 15, 0, 1, None, {"random_in": 1396}),
    "SynapticPair": ("SynapticPair", 5, 15, 0, 3, None, {"diff": 1.0}),
    "EPSG": ("EPSG", 5, 10, 108, 1, None, {}),
    "EPSG-myoga": ("EPSG", 5.0, 10.0, 60.0, 3, None, {"epsg_tau": MYOGA}),
    "EPSGpair": ("EPSGpair", 5, 5.2, 100, 1, None, {}),
    "EPSGpair-myoga": (
        "EPSGpair",
        5.0,
        5.3,
        49.0,
        1,
        None,
        {"epsg_tau": MYOGA},
    ),
    "EPSGbilateral": ("EPSGbilateral", 5.0, 5.2, 60.0, 1, 3, {}),
    "EPSGbilateral-same": ("EPSGbilateral", 5.0, 5.1, 60.0, 2, 2, {}),
    # start and stop are derived from the onsets, input_node is ignored; the
    # run's I (the amplitude) scales every peak
    "Events": ("Events", 0.0, 0.0, 1.0, 1, None, {"events": EVENTS}),
    "Events-scaled": ("Events", 0.0, 0.0, 1.7, 1, None, {"events": EVENTS}),
    "Events-shared": (
        "Events",
        0.0,
        0.0,
        1.0,
        1,
        None,
        {"events": EVENTS_SHARED},
    ),
    # A5: time constants 1 ulp apart (the plain difference of exponentials
    # cancels to nothing), and a rise of 1 us (exp(-t / rise) overflowed 1 ms
    # before onset, and 0 * inf gave NaN)
    "EPSGpair-near": ("EPSGpair", 5.0, 5.3, 60.0, 1, None, {"epsg_tau": NEAR}),
    "EPSG-fast-rise": (
        "EPSG",
        5.0,
        10.0,
        60.0,
        3,
        None,
        {"epsg_tau": FAST_RISE},
    ),
    "Events-near": ("Events", 0.0, 0.0, 1.0, 1, None, {"events": EVENTS_NEAR}),
}


def configs():
    """name -> (stim settings, model_type, mem, morph)."""
    out = {}
    for name, stim in STIMULI.items():
        out[name] = (stim, "active-full", None, multi.LUMPED)
    for mt in multi.ACTIVE_GATES:
        out[f"type/{mt}"] = (STIMULI["EPSGpair"], mt, None, multi.LUMPED)
    out["mem/dendrotoxin"] = (
        STIMULI["step"],
        "active-full",
        multi.membrane(-68.0, **DTX),
        multi.LUMPED,
    )
    out["mem/soma-na-vhalf"] = (
        STIMULI["EPSGpair"],
        "active-full",
        multi.membrane(
            -60.0, soma_klt_scale=3, soma_na_vhalf=-77, rebalance_rest=True
        ),
        multi.LUMPED,
    )
    bilateral = ("EPSGbilateral", 5.0, 5.1, 60.0, LAT, MED, {})
    for label, morph in (("dendrites", D), ("dendrites-ra200", D_RA)):
        for name in ("step", "sine", "Synaptic", "EPSG", "EPSGpair"):
            stim, start, stop, amp, _, k2, syn_kw = STIMULI[name]
            out[f"{label}/{name}"] = (
                (stim, start, stop, amp, LAT, k2, syn_kw),
                "active-full",
                None,
                morph,
            )
        out[f"{label}/EPSGbilateral"] = (bilateral, "active-full", None, morph)
        # one event on each dendrite, one on the soma and one in the axon
        events = (
            synaptic.Event(5.0, LAT, 60.0),
            synaptic.Event(5.1, MED, 60.0),
            synaptic.Event(5.1, 1, 20.0, IPSG, -80.0),
            synaptic.Event(5.3, 3, 10.0),
        )
        out[f"{label}/Events"] = (
            ("Events", 0.0, 0.0, 1.0, 1, None, {"events": events}),
            "active-full",
            None,
            morph,
        )
    # the gate knobs (#82): every one off its default, in Python and in Rust
    knobs = {
        "ih_density_scale": 2.5,
        "ih_vhalf": -72.0,
        "ih_tau_scale": 0.6,
        "na_act_vhalf": -52.0,
        "na_act_slope": 8.5,
        "temperature": 27.0,
        "q10": 2.4,
        "q10_conductance": 1.3,
    }
    lumped_knobbed = multi.membrane(
        -60.0, soma_klt_scale=3, rebalance_rest=True, **knobs
    )
    out["mem/gate-knobs"] = (
        STIMULI["EPSGpair"],
        "active-full",
        lumped_knobbed,
        lumped_knobbed.morph,
    )
    dendrite_knobbed = multi.membrane(
        -68.0, morph=D, dendrite_kht_scale=0.7, **knobs
    )
    out["dendrites/gate-knobs"] = (
        bilateral,
        "active-full",
        dendrite_knobbed,
        dendrite_knobbed.morph,
    )
    out["dendrites/mem"] = (
        bilateral,
        "active-KLT+H",
        multi.membrane(
            -68.0, morph=D, dendrite_klt_scale=2.0, rebalance_rest=True
        ),
        D,
    )
    return out


CONFIGS = configs()


def setup(name):
    """Returns (rhs args after t, x; the times worth sampling)."""
    (stim, start, stop, amp, k, k2, syn_kw), mt, mem, morph = CONFIGS[name]
    syn = synaptic.SynParams(t_end=20.0, **syn_kw)
    s = _common.stimulus(stim, start, stop, amp, 20.0, syn)
    mem = mem or multi.membrane(-68.0, morph=morph)
    active = tuple(bool(g) for g in multi.ACTIVE_GATES[mt])
    # the window edges, both sides, and the ramp's own breakpoints
    edges = [start, stop, 5.0, stop + 5.0, 0.0]
    if stim in ("ramp", "ramp2"):
        slope = 1 / (stop - start)
        edges.append(start + 1 / slope)
    times = [e + d for e in edges for d in (0.0, -1e-9, 1e-9)]
    if s.events is not None:  # every onset, both sides
        times += [t + d for t in s.events["t"] for d in (0.0, -1e-9, 1e-9)]
    times += list(np.random.default_rng(len(name)).uniform(0, 20, 12))
    if stim in ("Synaptic", "SynapticPair"):
        times += list(s.t_syn[500:1500:97])  # exactly on table points
    return (stim, s, k, active, mem, morph, k2), times


def by_reference(name, args):
    """The reference's right-hand side of a configuration; args: setup's."""
    (stim, start, stop, amp, k, k2, syn_kw), mt, _, _ = CONFIGS[name]
    syn = synaptic.SynParams(t_end=20.0, **syn_kw)
    given = (stim, start, stop, amp, 20.0, syn)
    return multi_reference(given, args[4], mt, k, k2)


def states(n, rng, count):
    """Random states: V in -90..40 mV, gates in 0..1, plus rest."""
    out = [np.concatenate([np.full(n, -68.0), np.full(6 * n, 0.3)])]
    for _ in range(count):
        out.append(np.concatenate([rng.uniform(-90, 40, n), rng.random(6 * n)]))
    return out


def assert_same(got, want, n, bitwise=BITWISE):
    if bitwise:
        np.testing.assert_array_equal(got, want)
        return
    for block in range(7):
        g, w = (
            got[block * n : (block + 1) * n],
            want[block * n : (block + 1) * n],
        )
        np.testing.assert_allclose(
            g, w, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(w)))
        )


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_multis_rates_are_the_references(name):
    args, times = setup(name)
    fast, reference = _fast._build(*args), by_reference(name, args)
    morph = args[5]
    rng = np.random.default_rng(12)
    for t in times:
        for x in states(morph.n, rng, 3):
            want = reference(float(t), x)
            # near pairs take expm1, whose last digit differs on macOS
            bitwise = BITWISE and not name.endswith("-near")
            assert_same(fast(float(t), x), want, morph.n, bitwise)


def test_rust_rhs_reads_strided_states():
    # scipy's num_jac passes columns of a 2-D array
    args, _ = setup("EPSGpair")
    fast = _fast._build(*args)
    X = np.stack(states(multi.N, np.random.default_rng(3), 4), axis=1)
    for j in range(X.shape[1]):
        col = X[:, j]
        assert not col.flags.c_contiguous
        np.testing.assert_array_equal(
            fast(5.1, col), fast(5.1, np.ascontiguousarray(col))
        )


def test_rust_epsg_pair_is_finite_far_before_the_second_onset():
    # the second EPSG starts 80 ms after the first: the exponentials of its
    # waveform overflow at te - td < -71 unless clamped (as in the Python)
    syn = synaptic.SynParams(t_end=20.0)
    s = _common.stimulus("EPSGpair", 5.0, 85.0, 100.0, 20.0, syn)
    active = (True,) * 6
    mem = multi.membrane(-68.0)
    fast = _fast._build("EPSGpair", s, 1, active, mem, multi.LUMPED, None)
    x = states(multi.N, np.random.default_rng(8), 1)[1]
    assert np.all(np.isfinite(fast(5.1, x)))


def test_rust_rhs_rejects_a_wrong_state_length():
    args, _ = setup("EPSGpair")
    with pytest.raises(ValueError, match="315"):
        _fast._build(*args)(5.0, np.zeros(10))


# the constants the Rust side takes from Python: (module, name, new value,
# the reference's own)
PASSED_CONSTANTS = [
    (multi, "V_NA", multi.V_NA + 1.0, (models, "E_NA")),
    (multi, "V_K", multi.V_K + 1.0, (models, "E_K")),
    (multi, "V_H", multi.V_H + 1.0, (models, "E_H")),
    (constants, "_P_TEMP", constants._P_TEMP * 1.5, (gates, "P_TEMP")),
    (constants, "_A_TEMP", constants._A_TEMP * 1.5, (gates, "A_TEMP")),
]


@pytest.mark.parametrize(
    ("module", "name", "value", "same"),
    PASSED_CONSTANTS,
    ids=[f"{m.__name__}.{n}" for m, n, *_ in PASSED_CONSTANTS],
)
def test_rust_rhs_follows_a_changed_python_constant(
    monkeypatch, module, name, value, same
):
    # the Rust side has no numbers of its own: move one in Python and its
    # right-hand side must move exactly as the reference's does, so a change
    # to the model can't be mistaken for hardware drift
    args, _ = setup("EPSGpair")
    n = args[5].n
    x = states(n, np.random.default_rng(5), 1)[1]
    before = by_reference("EPSGpair", args)(5.1, x)
    with monkeypatch.context() as mp:
        mp.setattr(module, name, value)
        mp.setattr(*same, value)
        want = by_reference("EPSGpair", args)(5.1, x)
        assert not np.array_equal(want, before)
        assert_same(_fast._build(*args)(5.1, x), want, n)
    # and back to the original once the patch is undone
    assert_same(_fast._build(*args)(5.1, x), before, n)


@pytest.mark.parametrize("model", ["multi", "two"])
@pytest.mark.parametrize(
    ("module", "name", "value"),
    [case[:3] for case in PASSED_CONSTANTS],
    ids=[f"{m.__name__}.{n}" for m, n, *_ in PASSED_CONSTANTS],
)
def test_a_changed_constant_does_not_reuse_the_old_quiet_prefix(
    monkeypatch, fresh_quiet_cache, module, name, value, model
):
    # the constants are read at each run, but the stored start of a run was
    # keyed by the cell alone
    def run():
        if model == "two":
            return two.two_cpt(*args)
        # built under the constants of the run: an older one is refused
        return multi.mso_axon(*args, mem=multi.membrane(-68.0))

    args = ("EPSGpair", 5.0, 5.0, 60.0, 3, "active-full", 7.0, -66.0, 1)
    before = run()
    monkeypatch.setattr(module, name, value)
    got = run()
    _solve.clear_quiet_cache()
    want = run()
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    if model == "multi":  # Two has its reversal potentials in its parameters
        assert not np.array_equal(want[1], before[1])


@pytest.mark.parametrize("model", ["multi", "two"])
def test_a_quiet_prefix_is_kept_under_the_constants_it_was_built_with(
    monkeypatch, fresh_quiet_cache, model
):
    # as a change by another thread, between the build and the first segment
    build = f"build_{'native' if model == 'multi' else 'two_native'}"
    real = getattr(_fast, build)

    def run():
        args = ("EPSGpair", 5.0, 5.0, 60.0, 3, "active-full", 7.0, -66.0, 1)
        if model == "two":
            return two.two_cpt(*args)
        return multi.mso_axon(*args, mem=mem)

    def then_change(*args):
        built = real(*args)
        if args[0] == "none":  # the prefix's own equations
            monkeypatch.setattr(constants, "_P_TEMP", 0.5)
        return built

    def spy(key, gating):
        keyed.append(gating["taup_temp"])
        return real_key(key, gating)

    mem = multi.membrane(-68.0)
    keyed, real_key, built_with = [], _fast._prefix_key, constants._P_TEMP
    with monkeypatch.context() as m:
        m.setattr(_fast, build, then_change)
        m.setattr(_fast, "_prefix_key", spy)
        run()
    # the key itself: two_cpt's start is at rest, the same for any _P_TEMP
    assert set(keyed) == {built_with} != {constants._P_TEMP}
    got = run()
    _solve.clear_quiet_cache()
    want = run()
    np.testing.assert_array_equal(got[1], want[1])


@pytest.mark.parametrize("change", ["unknown", "missing"])
def test_rust_rhs_rejects_a_mismatched_gating_dict(
    unlocked, monkeypatch, change
):
    args, _ = setup("EPSGpair")
    gating = dict(_fast._GATING)
    if change == "unknown":
        gating["tauq_c"] = 1.0
        match = 'unknown gating constant "tauq_c"'
    else:
        del gating["tauz_c"]
        match = 'missing gating constant "tauz_c"'
    monkeypatch.setattr(_fast, "_GATING", gating)
    with pytest.raises(ValueError, match=match):
        _fast._build(*args)


# --- Table::interp against np.interp -----------------------------------------


def interp_g_like(xs, ys, x):
    """synaptic.interp_g's call: zero outside the table."""
    return float(np.interp(x, xs, ys, left=0.0, right=0.0))


def assert_interp_same(got, want):
    if np.isnan(want):
        assert np.isnan(got)
    elif BITWISE:
        # np.interp's fused multiply-add on arm64 is reproduced in Rust
        assert np.float64(got).tobytes() == np.float64(want).tobytes()
    else:
        # Rust fuses slope * dx + y on every aarch64 target; numpy's build
        # need not (linux-aarch64 differs): one rounding against two, so
        # they can be an ulp of the operands apart. A relative tolerance
        # alone fails when the sum cancels (got -0.04247429203836899, want
        # -0.042474292038368944); the largest gap over these tables is
        # 4.4e-16 absolute.
        np.testing.assert_allclose(got, want, rtol=1e-15, atol=1e-15)


def test_rust_interp_matches_numpy_on_the_edges():
    xs = np.array([0.0, 0.3, 1.0, 2.5, 2.5000000000000004])
    ys = np.array([0.0, 2.0, 1.5, -1.0, 4.0])
    ulp = np.nextafter
    points = [*xs, -1e-300, -0.1, 2.6, 9e99, -9e99, np.nan]
    points += [ulp(x, np.inf) for x in xs] + [ulp(x, -np.inf) for x in xs]
    points += [-np.inf, np.inf, 0.1, 0.65, 1.7, 2.0]
    for x in points:
        want = interp_g_like(xs, ys, float(x))
        assert_interp_same(_ext_interp(xs, ys, x), want)


@pytest.mark.parametrize("x", [1.4, 1.5, 1.6, np.nan, -np.inf, np.inf])
def test_rust_interp_on_a_one_point_table(x):
    xs, ys = np.array([1.5]), np.array([7.0])
    assert_interp_same(_ext_interp(xs, ys, x), interp_g_like(xs, ys, x))


def test_rust_interp_matches_numpy_on_random_tables():
    rng = np.random.default_rng(2610)
    for _ in range(40):
        n = int(rng.integers(2, 60))
        xs = np.cumsum(rng.uniform(1e-3, 1.0, n))
        ys = rng.normal(size=n)
        ys[rng.integers(0, n, 2)] = ys[0]  # some flat spans
        for x in rng.uniform(xs[0] - 0.2, xs[-1] + 0.2, 60):
            assert_interp_same(
                _ext_interp(xs, ys, float(x)), interp_g_like(xs, ys, float(x))
            )


def test_rust_interp_matches_a_synaptic_table():
    t_syn, g_syn = synaptic.synaptic(synaptic.SynParams(t_end=20.0))
    rng = np.random.default_rng(14)
    for x in [-0.5, 0.0, 20.0, 20.5, *rng.uniform(0.0, 20.0, 300)]:
        want = synaptic.interp_g(t_syn, g_syn, float(x))
        assert_interp_same(_ext_interp(t_syn, g_syn, float(x)), want)


def test_rust_interp_rejects_empty_and_ragged_tables():
    with pytest.raises(ValueError, match="non-empty"):
        _ext_interp(np.array([]), np.array([]), 0.0)
    with pytest.raises(ValueError, match="same length"):
        _ext_interp(np.array([0.0, 1.0]), np.array([0.0]), 0.5)


def _ext_interp(xs, ys, x):
    return _fast._ext.interp(xs, ys, float(x))


# --- coincidence.half_width (#28, PR 14d) -----------------------------------

# numpy's linux-aarch64 build may not fuse np.interp's line (see above)
FUSES_ALIKE = not (sys.platform == "linux" and platform.machine() == "aarch64")


def numpys_half_width(delays, thresholds, margin):
    """Twice the delay where the curve first crosses 1 + margin times its
    start, by numpy."""
    level = (1 + margin) * thresholds[0]
    above = np.nonzero(thresholds > level)[0]
    if len(above) == 0:
        return np.nan
    j = above[0]
    around = thresholds[j - 1 : j + 1]
    d = np.interp(level, around, delays[j - 1 : j + 1])
    # towards inf the line is flat and would give the last finite delay (#277)
    return np.nan if np.isinf(around).any() else 2 * d


def refused(delays, thresholds, margin):
    """The start of half_width's message for a curve it does not take."""
    if not margin >= 0:
        return "margin must be >= 0"
    if not np.isfinite(delays).all():
        return "delays must "
    if len(delays) == 0 or np.any(np.diff(delays) < 0):
        return "delays must "
    return "thresholds must " if len(delays) != len(thresholds) else None


def same_half_width(delays, thresholds, margin):
    """The same width as numpy's to the bit, or the right error."""
    message = refused(delays, thresholds, margin)
    if message:
        with pytest.raises(ValueError, match=f"^{message}"):
            coincidence._half_width(
                delays, thresholds, margin, zero_based=False
            )
        return None
    delays, thresholds = (
        np.asarray(delays, float),
        np.asarray(thresholds, float),
    )
    try:
        want = numpys_half_width(delays, thresholds, margin)
    except ValueError as e:
        with pytest.raises(ValueError, match=f"^{re.escape(str(e))}$"):
            coincidence._half_width(
                delays, thresholds, margin, zero_based=False
            )
        return None
    got = coincidence._half_width(delays, thresholds, margin, zero_based=False)
    if FUSES_ALIKE or np.isnan(want):
        assert np.float64(got).tobytes() == np.float64(want).tobytes()
    else:
        assert_interp_same(got, want)
    return got


def test_rust_half_width_matches_numpy_on_random_curves():
    rng = np.random.default_rng(1414)
    for _ in range(3000):
        n = int(rng.integers(1, 12))
        delays = np.cumsum(rng.choice([0.0, 0.02, rng.uniform(0, 0.1)], n))
        thresholds = 50 + np.round(rng.normal(0, 3, n).cumsum(), 1)
        bad = rng.random(n) < 0.05
        thresholds[bad] = rng.choice([np.nan, np.inf, -np.inf, -1.0])
        delays[rng.random(n) < 0.03] = np.nan
        margin = float(rng.choice([0.0, 0.03, rng.uniform(0, 0.3), 5.0]))
        k = int(rng.integers(-1, 2))  # sometimes too few or extra delays
        same_half_width(delays[: max(n + k, 0)], thresholds, margin)


MARGINS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]


@pytest.mark.parametrize("model", ["two", "multi"])
def test_rust_half_width_matches_numpy_on_threshold_curves(model):
    delays = np.round(np.arange(0, 0.3001, 0.05), 4)
    for curve in (
        coincidence._threshold_curve(
            msoaxon.models._Resolved(model, -68.0, 3, {}), delays
        ),
        coincidence._threshold_curve(
            msoaxon.models._Resolved(model, -68.0, 3, {}),
            delays,
            epsg_tau=(0.2, 0.5),
        ),
    ):
        widths = [same_half_width(delays, curve, m) for m in MARGINS]
        assert 0.1 < widths[2] < 0.4  # the 3% width, ~200 us


@pytest.mark.parametrize(
    "delays, thresholds",
    [
        ([], []),  # IndexError on thresholds[0]
        ([0.0], [80.0]),
        ([0.0, 0.1, 0.2], [80.0, 90.0, 120.0]),
        ([0.0, 0.1, 0.2], [np.nan, 90.0, 120.0]),
        ([0.0, 0.1, 0.1], [80.0, np.nan, 120.0]),  # NaN at j - 1
        ([0.0, 0.1, 0.2], [80.0, np.nan, 120.0]),
        ([0.0, 0.1, 0.2], [80.0, 80.0, 120.0]),  # equal thresholds
        ([0.0, 0.1, 0.1], [80.0, 82.0, 120.0]),  # equal delays
        ([0.0, 0.1, 0.2, 0.3], [80.0, 79.0, 81.0, 120.0]),  # a dip first
        ([0.0, 0.1, 0.2], [80.0, 82.4, 120.0]),  # 1.03 * 80 on a knot
        ([0.25], [-1.0]),  # a negative start: j = 0, slice [-1:1]
        ([0.0, 0.1], [-1.0, 5.0]),
        ([0.0, 0.1], [-1.0]),
        ([0.0, 0.1], [80.0, 90.0, 120.0]),  # too few delays
        ([0.0], [80.0, 90.0]),
        ([0.0, 0.1, 0.2, 0.3], [80.0, 120.0]),  # extra delays
        ([0.0, 0.1], [80.0, np.inf]),
        ([0.0, 0.1], [-np.inf, 5.0]),
    ],
)
@pytest.mark.parametrize("margin", [0.0, 0.03, 0.5, np.inf])
def test_rust_half_width_edge_cases(delays, thresholds, margin):
    same_half_width(np.array(delays), np.array(thresholds), margin)


@pytest.mark.parametrize("margin", [-0.1, -0.0, np.nan])
def test_rust_half_width_margin_check(margin):
    same_half_width([0.0, 0.1], [80.0, 90.0], margin)
    if not margin >= 0:  # the Rust check, past the Python one
        msg = f"^margin must be >= 0, got {re.escape(repr(margin))}$"
        with pytest.raises(ValueError, match=msg):
            _fast._ext.half_width(np.zeros(2), np.ones(2), margin)


# --- the shared constants (#28, PR 3) ----------------------------------------

RUST = pathlib.Path(__file__).resolve().parents[1] / "rust"


SHARED = {
    "_common": _common,
    "_solve": _solve,
    "_bisect": _bisect,
    "python_searches": python_searches,
    "initiation": initiation,
    "synaptic": synaptic,
}


def test_rust_consts_equal_python():
    modules = SHARED
    got = _fast._ext.consts()
    want = {
        name: float(getattr(modules[name.split(".")[0]], name.split(".")[1]))
        for name in got
    }
    assert got == want
    assert len(got) == 28
    assert (
        got["python_searches.BELOW_STEPS"] == python_searches.BELOW_STEPS
    )  # #449


@pytest.mark.repository("rust/")
def test_every_constant_python_has_too_is_in_the_list():
    """consts.rs's ALL is what the test above reads (#449: BELOW_STEPS was
    in the file and not in the list, so nothing held it against Python's).

    The constants outside the list are those that only Rust has.
    """
    text = (RUST / "msoaxon-engine" / "src" / "consts.rs").read_text()
    above, listed = text.split("pub const ALL", 1)
    names = set(re.findall(r"^pub const (\w+):", above, re.M))
    in_list = set(re.findall(r", (\w+)(?: as f64)?\),", listed))
    assert len(in_list) == 28
    assert names - in_list == {
        "ONSET_STEP",
        "ONSET_DECAY",
        "ONSET_LEAST",
        "SINE_STEPS",
        # the detector's: Python's copies were removed (#438)
        "LAG",
        "PEAK_FRAC",
        "PAD",
        "STAND_OUT",
        "SPACING",
    }
    for name in names - in_list:  # none of them is Python's under any module
        assert not any(hasattr(m, name) for m in SHARED.values()), name


@pytest.mark.repository("rust/")
def test_the_detectors_own_numbers_are_what_they_were():
    """The five that only Rust has since #438: no equality test reads them.

    Python's copies held them equal through consts(); the tests of the
    detector hold its results, and this holds the numbers themselves.
    """
    text = (RUST / "msoaxon-engine" / "src" / "consts.rs").read_text()
    found = re.findall(
        r"^pub const (LAG|PEAK_FRAC|PAD|STAND_OUT|SPACING): (\w+) = ([^;]+);",
        text,
        re.M,
    )
    assert {name: (kind, float(value)) for name, kind, value in found} == {
        "LAG": ("f64", 0.1),
        "PEAK_FRAC": ("f64", 0.5),
        "PAD": ("usize", 8.0),
        "STAND_OUT": ("f64", 1e-7),
        "SPACING": ("f64", 1e-5),
    }
    assert len(found) == 5  # each declared once


@pytest.mark.repository("rust/")
def test_no_shared_constant_literal_outside_consts():
    """The plan's grep check: the crates' code (not tests, not comments)
    spells none of the shared constants' values outside consts.rs, except
    integrate.rs's unrelated PIVOT_FLOOR (1e-3) and searches.rs's
    MATLAB_HALF (0.5)."""
    literal = re.compile(
        r"(?<![\w.])(5\.0|20\.0|10\.0|0\.5|0\.75|0\.25|0\.4|1\.01|6\.0|1e-3|50\.0)(?![\w.])"
    )
    found = []
    for path in sorted(RUST.glob("**/src/*.rs")):
        if path.name == "consts.rs":
            continue
        code = path.read_text().split("#[cfg(test)]")[0]
        for n, line in enumerate(code.splitlines(), 1):
            text = line.split("//")[0]
            unrelated = ("PIVOT_FLOOR", "MATLAB_HALF")
            if literal.search(text) and not any(u in text for u in unrelated):
                found.append(f"{path.relative_to(RUST)}:{n}: {text.strip()}")
    assert not found, "\n".join(found)


# --- the mode= argument and MSOAXON_MODE of msoaxon 1.x ----------------------

STEP = ("step", 5.0, 5.5, 100.0, 3, "active-full", 6.0, -68.0, 1)
CELL_KW = {"rel_tol": 1e-2}
ONE_SPIKE = (np.array([0.0, 1.0]), np.zeros((2, 315)))
# every function still here that took mode= in 1.x, itself or through its
# model keywords
TAKES_MODE = {
    "mso_axon": lambda **kw: multi.mso_axon(*STEP, **kw),
    "two_cpt": lambda **kw: two.two_cpt(*STEP, **kw),
    "run": lambda **kw: msoaxon.run(msoaxon.Two(), *STEP[:4], 6.0, **kw),
    "_run": lambda **kw: _dispatch._run(
        msoaxon.models._Resolved("two", -68.0, 3, {}), *STEP[:4], 6.0, **kw
    ),
    "subthreshold_resonance_scan": lambda **kw: (
        resonance.subthreshold_resonance_scan(
            Two(), freqs=(500.0,), workers=1, **kw
        )
    ),
    "halving_threshold": lambda **kw: threshold.halving_threshold(
        "EPSGpair", 1, 3, 10.0, 10.0, workers=1, model_kw=kw
    ),
    # the new names that take further keywords: refused before any run
    "bilateral_spike_probability": lambda **kw: (
        coincidence.bilateral_spike_probability(Two(), [0.0], **kw)
    ),
    "fibre_window": lambda **kw: coincidence.fibre_window(Two(), [0.0], **kw),
    "itd_tuning": lambda **kw: coincidence.itd_tuning(Two(), **kw),
    # this answers without a run
    "batch": lambda **kw: msoaxon.batch(
        coincidence.axon_spike_height, [Two()], workers=1, **kw
    ),
}


@pytest.mark.parametrize("mode", ["exact", "fast", "native", None])
@pytest.mark.parametrize("name", TAKES_MODE)
def test_a_mode_argument_is_an_error_that_says_what_to_do(name, mode):
    message = (
        "mode= was removed in msoaxon 2.0; leave it out: native is the only "
        f"mode (see {_removed.GUIDE})."
    )
    with pytest.raises(TypeError, match=f"^{re.escape(message)}$"):
        TAKES_MODE[name](mode=mode)


def own_quantity(cell, mode):
    return mode


def test_a_quantity_of_ones_own_may_have_a_mode():
    (row,) = msoaxon.batch(own_quantity, [Two()], workers=1, mode="mine")
    assert (row["value"], row["error"]) == ("mine", None)


# what reaches the crate by itself: a model's run, its rest, and the readouts
READS_MODE = {
    "run multi": lambda: msoaxon.run(Multi(), *STEP[:4], 6.0),
    "run two": lambda: msoaxon.run(Two(), *STEP[:4], 6.0),
    "a rebalanced rest": lambda: multi.membrane(-57.5, rebalance_rest=True),
    "a search": lambda: coincidence.coincident_threshold(Two(), **CELL_KW),
    "a half-width": lambda: coincidence.threshold_curve_width(
        [0.0, 0.4], [50.0, 60.0], 0.1
    ),
    "a readout": lambda: initiation.spike_sites(*ONE_SPIKE),
    "a pool": lambda: _parallel.process_pool(1),
    # these answer without a run
    "a low ceiling": lambda: coincidence.coincident_threshold(
        Two(), 0.0, ceiling=1.0
    ),
    "a stored height": lambda: coincidence.axon_spike_height(Two()),
    "sample times": lambda: resonance.impedance_times(350.0),
    "a train": lambda: resonance.epsg_train_events(300.0),
    "a low train ceiling": lambda: resonance.epsg_train_threshold_conductance(
        Two(), 300.0, guess=10.0, ceiling=1.0
    ),
    "a sweep of no points": lambda: threshold.halving_threshold(
        "step", 0, 3, 30.0, 15000.0, workers=1
    ),
    "a scan's bad frequencies": lambda: resonance.spike_resonance_scan(
        Two(), freqs=(3.0, 1.0)
    ),
    # one error for the call, not one in each row
    "batch": lambda: msoaxon.batch(
        coincidence.axon_spike_height, [Two()], workers=1
    ),
    "batch on a pool of one's own": lambda: msoaxon.batch(
        coincidence.axon_spike_height, [Two()], executor=NoWork()
    ),
}


class NoWork(futures.Executor):
    """A pool that must not get any work."""

    def map(self, *args, **kw):
        raise AssertionError("work was sent")


@pytest.mark.parametrize("value", ["exact", "fast", "turbo"])
@pytest.mark.parametrize("name", READS_MODE)
def test_an_old_mode_in_the_environment_is_an_error(name, value, monkeypatch):
    if name == "a stored height":
        coincidence.axon_spike_height(Two())  # it is in the cache from here
    monkeypatch.setenv(_checks.MODE_ENV, value)
    message = (
        f"MSOAXON_MODE={value}: native is the only mode since msoaxon 2.0.0. "
        "Unset MSOAXON_MODE"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        READS_MODE[name]()


@pytest.mark.parametrize("value", ["", "native"])
def test_the_environment_may_still_ask_for_native(value, monkeypatch):
    want = READS_MODE["run two"]()
    monkeypatch.setenv(_checks.MODE_ENV, value)
    np.testing.assert_array_equal(READS_MODE["run two"]()[1], want[1])


@pytest.mark.parametrize("stim", ["EPSGpair", "Events"])
@pytest.mark.parametrize("model", ["multi", "two"])
def test_a_default_run_and_its_quiet_prefix_are_native(
    model, stim, monkeypatch, fresh_quiet_cache
):
    # the prefix is a run without the input, shared by the runs that follow
    name = "build_native" if model == "multi" else "build_two_native"
    built, build = [], getattr(_fast, name)

    def spy(stim_type, *args, **kw):
        built.append(stim_type)
        return build(stim_type, *args, **kw)

    monkeypatch.setattr(_fast, name, spy)
    events = (synaptic.Event(5.0, 1, 30.0),)
    syn = synaptic.SynParams(t_end=8, events=events)
    run = multi.mso_axon if model == "multi" else two.two_cpt
    run(stim, 5, 5.1, 1.0, 3, "active-full", 8, -68.0, 1, syn)
    assert built == [stim, "none"]


def test_the_drift_warning_says_that_it_is_gone():
    # 1.x told users to add a filter that names it
    with pytest.raises(AttributeError, match="Remove the warnings filter"):
        msoaxon.DriftWarning  # noqa: B018
    with pytest.raises(AttributeError, match="has no attribute 'nothing'"):
        msoaxon.nothing  # noqa: B018


@pytest.mark.parametrize("stim", ["ramp", "ramp2"])
@pytest.mark.parametrize("stop", [5.0, 4.0, float("nan")])
def test_ramp_needs_stop_after_start_before_any_dispatch(stim, stop):
    with pytest.raises(ValueError, match="ramp needs stop > start"):
        multi.mso_axon(stim, 5.0, stop, 30, 3, "active-full", 8, -68.0, 1)
    with pytest.raises(ValueError, match="ramp needs stop > start"):
        two.two_cpt(stim, 5.0, stop, 30, 3, "active-full", 8, -68.0, 1)


@pytest.mark.skipif(
    "forkserver" not in multiprocessing.get_all_start_methods(),
    reason="no forkserver start method (Windows); the spawn path is covered",
)
def test_pool_workers_inherit_the_settled_stop(monkeypatch):
    ctx = multiprocessing.get_context("forkserver")
    monkeypatch.setattr(_parallel, "pool_context", lambda: ctx)
    for value in (False, True):
        monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", value)
        with _parallel.process_pool(1) as pool:
            assert pool.submit(_dispatch.settled_stop).result() is value


def test_epsg_constants_follow_synaptic():
    assert _fast._epsg(synaptic.EPSG_TAU) == (1 / 0.21317, 0.18, 0.1)
    inv_peak, decay, rise = _fast._epsg(MYOGA)
    assert (decay, rise) == (0.3, 0.1)
    t = np.linspace(0.01, 3, 50)
    np.testing.assert_array_equal(
        inv_peak * (np.exp(-t / decay) - np.exp(-t / rise)),
        synaptic.epsg_unitary(t, MYOGA),
    )


# --- a run on the crate ------------------------------------------------------

EPSG8 = ("EPSGpair", 5, 5.1, 30, 3, "active-full", 8, -68.0, 1)
SPIKING = ("EPSGpair", 5, 5.1, 100, 3, "active-full", 20, -68.0, 1)


def test_events_carry_their_spec():
    assert _solve.spike_event(2, 20.0) == (2, 20.0)
    half = 20.0 * _solve.SETTLED_FRACTION
    assert _solve.settled_event(7.5, 2, 20.0) == (7.5, 2, half)


def _native_rhs(stim="EPSGpair", amp=30.0, t_end=8.0):
    syn = synaptic.SynParams(t_end=t_end)
    s = _common.stimulus(stim, 5.0, 5.1, amp, t_end, syn)
    mem = multi.membrane(-68.0)
    active = (True,) * 6
    args = (stim, s, 1, active, mem, multi.LUMPED)
    return _fast._build(*args), _fast.Native(_fast._build(*args)), mem


def test_native_calls_the_rust_rhs():
    fast, native, mem = _native_rhs()
    x = multi.initial_state(multi.LUMPED, mem, -60.0)
    np.testing.assert_array_equal(native(5.05, x), fast(5.05, x))


def test_native_segment_contract():
    _, native, mem = _native_rhs()
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    t, y, stopped = native.segment(0.25, 5.0, y0, 1e-8, 1e-8, 0.8)
    assert not stopped
    assert t[0] == 0.25 and t[-1] == 5.0  # exactly
    assert np.all(np.diff(t) > 0) and np.all(np.diff(t) <= 0.8)
    assert y.shape == (7 * multi.LUMPED.n, len(t))  # solve_ivp's (n, n_t)
    np.testing.assert_array_equal(y[:, 0], y0)
    # the same integrator serves the next segment, from where this ended
    t2, y2, _ = native.segment(5.0, 8.0, y[:, -1], 1e-8, 1e-8, 0.8)
    assert t2[0] == 5.0 and t2[-1] == 8.0
    np.testing.assert_array_equal(y2[:, 0], y[:, -1])


def test_native_rejects_an_event_it_cannot_run():
    _, native, mem = _native_rhs()
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    with pytest.raises(ValueError, match="spike_event"):
        native.segment(0.0, 1.0, y0, 1e-8, 1e-8, 0.8, [lambda t, x: 1.0])


def test_a_solver_failure_is_a_runtime_error():
    # an EPSG pair of 1e30 nS: diffsol's step size underflows
    with pytest.raises(RuntimeError, match=r"integration failed on \[5") as e:
        multi.mso_axon(*EPSG8[:3], 1e30, *EPSG8[4:])
    # diffsol's own message, kept; Rust's run_segments raises it, with the
    # segment's ends as floats
    assert "diffsol: " in str(e.value) and "[5.0, 5.1]" in str(e.value)


def test_native_argument_errors_stay_value_errors():
    _, native, mem = _native_rhs()
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    with pytest.raises(ValueError, match="need t0 < t1"):
        native.segment(1.0, 1.0, y0, 1e-8, 1e-8, 0.8)


def _build_error(text):
    error = _fast._ext.SolverBuildError(text)
    error.from_solver = True  # as lib.rs marks what it makes
    return error


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (_build_error("diffsol: Sparsity error"), RuntimeError),
        (ValueError("the pattern indexes 3 of its 4 entries"), ValueError),
    ],
)
def test_building_the_integrator_maps_diffsol_errors_too(error, raised):
    # the first segment builds the integrator; diffsol failing there is a
    # solver failure like one during the run, a check of ours is not
    class Rhs:
        def integrator(self):
            raise error

    with pytest.raises(raised, match=str(error)) as e:
        _fast.Native(Rhs()).segment(0.0, 1.0, np.zeros(7), 1e-8, 1e-8, 0.8)
    if raised is RuntimeError:
        assert str(e.value).startswith("integration failed on [0.0, 1.0]")
        assert isinstance(e.value.__cause__, ValueError)


def test_native_spike_stop_agrees_with_scipys_event():
    pair = (*SPIKING[:4], 20)
    t_f, x_f = against_reference.run(Multi(-68.0, 3), *pair, above=20.0)
    t_n, x_n = multi.mso_axon(*SPIKING, stop_on_spike=20.0)
    assert t_f[-1] < 20 and t_n[-1] < 20
    assert abs(t_n[-1] - t_f[-1]) < 1e-6
    np.testing.assert_allclose(x_n[-1], x_f[-1], rtol=0, atol=1e-4)
    assert abs(x_n[-1, 2] - x_n[-1, 0] - 20.0) < 1e-6


def test_native_settled_stop_ends_a_subthreshold_run():
    kw = {"stop_on_spike": 20.0, "stop_when_settled": True}
    t, x = multi.mso_axon(*EPSG8[:6], 40, *EPSG8[7:], **kw)
    t_off = 5.1 + _solve.EPSG_TAIL * max(synaptic.EPSG_TAU)
    assert t_off <= t[-1] < 40
    assert x[-1, 2] - x[-1, 0] < 20.0 * _solve.SETTLED_FRACTION


def test_native_max_step_bounds_every_step():
    t, _ = multi.mso_axon(*EPSG8[:6], 2, *EPSG8[7:], max_step=0.005)
    assert t[-1] == 2
    assert np.max(np.diff(t)) <= 0.005 + 1e-12


def test_a_synaptic_input_off_the_soma_matches_the_reference():
    # the synaptic input drives its own compartment, off the soma
    noise = (Multi(morph=D), "Synaptic", 5, 15, 0, 15)
    got = msoaxon.run(*noise, input_node=LAT)
    want = against_reference.run(*noise, input_node=LAT)
    assert got[0][-1] == want[0][-1] == 15
    assert_same_run(got, want, (0, 2, LAT - 1), np.linspace(0, 15, 151))


def test_native_honours_the_gate_knobs():
    # #82: the knobs reach the Rust right-hand side through the gating
    # constants; a run at 27 C with shifted Na activation and a slower, more
    # depolarised h must agree with the reference, and differ from the
    # default membrane (it does not silently ignore them)
    knobs = {
        "ih_density_scale": 2.0,
        "ih_vhalf": -72.0,
        "na_act_vhalf": -50.0,
        "temperature": 27.0,
    }
    pair, times = ("EPSGpair", 5, 5.1, 30, 8), np.linspace(0, 8, 81)
    want = against_reference.run(Multi(membrane=knobs), *pair)
    got = msoaxon.run(Multi(membrane=knobs), *pair)
    assert_same_run(got, want, (0, 2, 9), times)
    with pytest.raises(AssertionError):
        plain = against_reference.run(Multi(), *pair)
        assert_same_run(plain, want, (0,), times)


# --- the two-compartment model ------------------------------------------------

# more than 8 events on each compartment, so i[soma].sum() is numpy's
# pairwise sum rather than a plain loop
EVENTS_MANY = tuple(
    synaptic.Event(4.5 + 0.05 * i, 1 if i % 3 else 3 + i % 2, 4.0 + i)
    for i in range(30)
)
# (stim, start, stop, I, SynParams keywords)
TWO_STIMULI = {
    "step": ("step", 5, 10, 3000, {}),
    "ramp": ("ramp", 5, 5.5, 3000, {}),
    "ramp2": ("ramp2", 4, 5.5, 3000, {}),  # starts at 5 whatever start is
    "ramp2-down": ("ramp2", 4, 5.5, -3000, {}),
    "sine": ("sine", 5, 7.5, 3000, {}),
    "Synaptic": ("Synaptic", 5, 15, 0, {"random_in": 1396}),
    "SynapticPair": ("SynapticPair", 5, 15, 0, {"diff": 1.0}),
    "EPSG": ("EPSG", 5, 10, 108, {}),
    "EPSGpair": ("EPSGpair", 5, 5.2, 100, {}),
    "Events": ("Events", 0, 0, 1.0, {"events": EVENTS}),
    "Events/many": ("Events", 0, 0, 1.0, {"events": EVENTS_MANY}),
}
# (node, model_type, get_params keywords): the quirks get_params settles
TWO_PARAMS = {
    "default": (3, "active-full", {}),
    "Active-sodium": (5, "Active-sodium", {}),  # TwoCpt.m's spelling
    "active-sodium": (3, "active-sodium", {}),  # so: no Na here
    "klt-to-leak": (4, "active-KLT+H", {"klt_to_leak": "slope"}),
    "na-vhalf/goldwyn": (
        3,
        "active-full",
        {"soma_na_vhalf": -77, "r1": 8.5, "tau_est": 0.34},
    ),
}


def two_setup(stim_name, params_name, input_node):
    """Returns (rhs args after t, x; the times worth sampling)."""
    stim, start, stop, amp, syn_kw = TWO_STIMULI[stim_name]
    node, mt, kw = TWO_PARAMS[params_name]
    syn = synaptic.SynParams(t_end=20.0, **syn_kw)
    s = _common.stimulus(stim, start, stop, amp, 20.0, syn)
    P = two.get_params(-68.0, node, input_node, mt, **kw)
    edges = [start, stop, 5.0, 0.0, start + 1 / (s.slope or 1)]
    times = [e + d for e in edges for d in (0.0, -1e-9, 1e-9)]
    if s.events is not None:
        times += [t + d for t in s.events["t"] for d in (0.0, -1e-9, 1e-9)]
    times += list(np.random.default_rng(len(stim_name)).uniform(0, 20, 12))
    if stim in ("Synaptic", "SynapticPair"):
        times += list(s.t_syn[500:1500:97])
    return (P, stim, s), times


def two_by_reference(stim_name, params):
    stim, start, stop, amp, syn_kw = TWO_STIMULI[stim_name]
    syn = synaptic.SynParams(t_end=20.0, **syn_kw)
    return two_reference((stim, start, stop, amp, 20.0, syn), params)


def two_states(rng, count):
    """Random two_cpt states: V in -90..40 mV, gates in 0..1, plus rest."""
    out = [np.concatenate([[-68.0, -68.0], np.full(9, 0.3)])]
    for _ in range(count):
        out.append(np.concatenate([rng.uniform(-90, 40, 2), rng.random(9)]))
    return out


def assert_two_same(got, want):
    if BITWISE:
        np.testing.assert_array_equal(got, want)
        return
    for block in (slice(0, 2), slice(2, 11)):
        g, w = got[block], want[block]
        np.testing.assert_allclose(
            g, w, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(w)))
        )


@pytest.mark.parametrize("input_node", [1, 3])
@pytest.mark.parametrize("params_name", sorted(TWO_PARAMS))
@pytest.mark.parametrize("stim_name", sorted(TWO_STIMULI))
def test_twos_rates_are_the_references(stim_name, params_name, input_node):
    (P, stim, s), times = two_setup(stim_name, params_name, input_node)
    fast = _fast._build_two(stim, s, P)
    reference = two_by_reference(stim_name, P)
    rng = np.random.default_rng(13)
    for t in times:
        for x in two_states(rng, 3):
            want = reference(float(t), x)
            assert_two_same(fast(float(t), x), want)


def test_twos_voltage_derivatives_are_the_references():
    """Each to a relative 1e-12, however far below its block's largest."""
    (P, stim, s), times = two_setup("EPSGpair", "default", 3)
    fast = _fast._build_two(stim, s, P)
    reference = two_by_reference("EPSGpair", P)
    for t in times:
        for x in two_states(np.random.default_rng(5), 3):
            want = reference.voltage(float(t), x)
            got = fast(float(t), x)[:2]
            if BITWISE:
                np.testing.assert_array_equal(got, want)
            else:
                np.testing.assert_allclose(got, want, rtol=1e-12)


def test_rust_two_rhs_rejects_a_wrong_state_or_parameter():
    (P, stim, s), _ = two_setup("EPSG", "default", 1)
    fast = _fast._build_two(stim, s, P)
    with pytest.raises(ValueError, match="x has 12 entries, expected 11"):
        fast(5.0, np.zeros(12))
    with pytest.raises(ValueError, match='unknown two_cpt parameter "new"'):
        _fast._ext.TwoCptRhs(
            params={**dataclasses.asdict(P), "new": 1.0},
            gating=_fast._gating(),
            stim_type="none",
        )


TWO_RUNS = [
    (name, 1) for name in sorted(TWO_STIMULI) if not name.startswith("Ev")
] + [("EPSG", 3), ("EPSGpair", 3), ("Synaptic", 3), ("Events/many", 1)]


@pytest.mark.parametrize(("stim_name", "input_node"), TWO_RUNS)
def test_two_native_matches_the_reference(stim_name, input_node):
    # the golden traces' tolerance (tests/test_golden.py), as multi's
    # integrator is held to
    stim, start, stop, amp, syn_kw = TWO_STIMULI[stim_name]
    given = (stim, start, stop, amp, 15.0)
    kw = {"input_node": input_node}
    kw["syn"] = synaptic.SynParams(t_end=15.0, **syn_kw)
    want = against_reference.run(Two(), *given, **kw)
    got = msoaxon.run(Two(), *given, **kw)
    assert got[0][-1] == want[0][-1] == 15
    assert np.max(np.diff(got[0])) <= two.MAX_STEP + 1e-12
    assert_same_run(got, want, (0, 1), np.linspace(0, 15, 151))


def test_two_native_spike_stop_agrees_with_scipys_event():
    pair = ("EPSGpair", 5, 5.2, 100)
    args = (*pair, 3, "active-full", 20, -68.0, 1)
    t_f, x_f = against_reference.run(Two(-68.0, 3), *pair, 20, above=20.0)
    t_n, x_n = two.two_cpt(*args, stop_on_spike=20.0)
    assert t_f[-1] < 20 and t_n[-1] < 20
    np.testing.assert_allclose(x_n[-1], x_f[-1], rtol=0, atol=1e-4)
    assert abs(x_n[-1, 1] - x_n[-1, 0] - 20.0) < 1e-6


def test_two_native_spike_time_within_multis_bound():
    pair = ("EPSGpair", 5, 5.2, 100)
    args = (*pair, 3, "active-full", 20, -68.0, 1)
    t_f, _ = against_reference.run(Two(-68.0, 3), *pair, 20, above=20.0)
    t_n, _ = two.two_cpt(*args, stop_on_spike=20.0)
    assert abs(t_n[-1] - t_f[-1]) < 1e-6


def test_two_native_settled_stop_ends_a_subthreshold_run():
    kw = {"stop_on_spike": 20.0, "stop_when_settled": True}
    args = ("EPSGpair", 5, 5.2, 30, 3, "active-full", 40, -68.0, 1)
    t, x = two.two_cpt(*args, **kw)
    t_off = 5.2 + _solve.EPSG_TAIL * max(synaptic.EPSG_TAU)
    assert t_off <= t[-1] < 40
    assert x[-1, 1] - x[-1, 0] < 20.0 * _solve.SETTLED_FRACTION


def test_two_native_spikes_at_an_axonal_epsg_from_rest():
    args = ("EPSG", 5, 10, 108, 3, "active-full", 15, -68.0, 3)
    t, x = two.two_cpt(*args)
    assert np.max(np.diff(t)) <= two.MAX_STEP + 1e-12
    # With local drive the peak stays below reversal but fires by the
    # same axon-minus-soma criterion as the threshold search (#583).
    assert x[:, 1].max() == pytest.approx(-6.861896, abs=5e-3)
    assert (x[:, 1] - x[:, 0]).max() > coincidence.FACTOR


def test_two_native_caps_the_first_step_from_rest():
    # diffsol's initial-step heuristic picks about 1e-4 ms here, whatever
    # h0 asks for, so a smaller max_step has to bound the first step too
    args = ("EPSG", 5, 10, 0.0, 3, "active-full", 0.002, -68.0, 1)
    t, _ = two.two_cpt(*args, max_step=5e-5)
    assert np.diff(t)[0] <= 5e-5 + 1e-12


def test_two_sine_without_a_frequency_raises():
    syn = synaptic.SynParams(sine_freq=None)
    with pytest.raises(TypeError):
        two.two_cpt("sine", 5, 7.5, 8500, 3, "active-full", 8, -68.0, 1, syn)


class FakeTwoExt:
    """Stands in for msoaxon_core, keeping what _build_two hands it."""

    def TwoCptRhs(self, **kw):  # noqa: N802
        self.kw = kw
        return "rhs"


@pytest.mark.parametrize("stim_name", sorted(TWO_STIMULI))
def test_two_build_sends_the_fields_of_its_stimulus(stim_name, monkeypatch):
    # what Rust does with them: test_twos_rates_are_the_references
    (P, stim, s), _ = two_setup(stim_name, "default", 3)
    ext = FakeTwoExt()
    monkeypatch.setattr(_fast, "_ext", ext)
    assert _fast._build_two(stim, s, P) == "rhs"
    kw = ext.kw
    params = kw.pop("params")
    assert params == dataclasses.asdict(P)
    assert all(type(v) is float for v in params.values())
    assert kw.pop("gating") == _fast._gating()
    rise, decay = s.epsg_tau
    want = {
        "stim_type": stim,
        "start": s.start,
        "stop": s.stop,
        "amp": s.I,
        "t_end": s.t_end,
        "epsg": (s.inv_peak, decay, rise),
    }
    for name in ("slope", "t_top", "two_pi_f"):
        if getattr(s, name) is not None:
            want[name] = getattr(s, name)
    if stim in ("Synaptic", "SynapticPair"):
        np.testing.assert_array_equal(kw.pop("t_syn"), s.t_syn)
        np.testing.assert_array_equal(kw.pop("g_syn"), s.g_syn)
        want.update(vsyn=s.VsynE, diff=s.diff)
    if stim == "Events":
        for name, a in s.events.items():
            got = kw.pop(f"ev_{name}")
            np.testing.assert_array_equal(got, a)
            assert got.dtype == (np.int64 if name == "k" else np.float64)
    assert kw == want


def test_two_build_refuses_a_sine_without_a_frequency(monkeypatch):
    syn = synaptic.SynParams(t_end=20.0, sine_freq=None)
    s = _common.stimulus("sine", 5, 7.5, 3000, 20.0, syn)
    monkeypatch.setattr(_fast, "_ext", FakeTwoExt())
    with pytest.raises(TypeError, match="SynParams.sine_freq"):
        _fast._build_two("sine", s, two.get_params(-68.0, 3, 1, "active-full"))


class _OldIntegrator:
    """An extension built before the train scan: no `scan` keyword (#305)."""

    def smallest_crossing(self, *args, descent=1.25):
        return descent


def _old_search():
    return _fast.NativeSearch(
        _OldIntegrator(),
        np.zeros(1),
        [0.0, 1.0],
        (1e-6, 1e-6, 0.1),
        (),
        None,
        0.0,
    )


def test_an_older_extension_still_runs_the_other_searches():
    assert _old_search()(1.0, 2.0, 1e-3, descent=2.0) == 2.0


def test_an_older_extension_is_named_when_a_train_needs_the_scan():
    with pytest.raises(RuntimeError, match="older than this.*--reinstall"):
        _old_search()(1.0, 2.0, 1e-3, scan=True)


def test_solver_classification_ignores_the_message():
    class Rhs:
        def integrator(self):
            raise ValueError("diffsol: unrelated")

    with pytest.raises(ValueError, match="diffsol: unrelated"):
        _fast.Native(Rhs())._integrator_for([0.0, 1.0])

    def other():
        raise RuntimeError("integration failed on [0.0, 1.0]: diffsol: x")

    with pytest.raises(RuntimeError) as caught:
        _fast._solver(other)
    assert not getattr(caught.value, "from_solver", False)


def test_native_solver_error_keeps_its_type():
    with pytest.raises(RuntimeError) as caught:
        multi.mso_axon(*EPSG8[:3], 1e30, *EPSG8[4:])
    # The model adds the stimulus to the message, keeping the typed cause.
    assert type(caught.value) is RuntimeError
    assert type(caught.value.__cause__) is _fast._ext.SolverError
