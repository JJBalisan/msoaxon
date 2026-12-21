"""The initiation-site readout (issue #80): where each spike starts.

Most tests run on synthetic traces whose answer is known; two run the model
(an EPSG pair, and a short run of sustained Synaptic input).
"""

import math
import platform
import sys

import numpy as np
import pytest
from scipy import special

from msoaxon import Multi, _fast, initiation, multi, synaptic

LABELS = multi.LUMPED.labels
NODES = [i + 1 for i, name in enumerate(LABELS) if name == "node"]
AIS = [i + 1 for i, name in enumerate(LABELS) if name == "AIS"]


def synthetic(onsets, v0=-68.0, rise=100.0, width=0.02, t=None):
    """Builds a trace in which compartment c's steepest rise is at onsets[c].

    A compartment rises along a logistic centred on its onset; the soma
    (column 0) gets a gentle EPSP-like ramp 0.5 ms before each spike.
    Compartments with no onset stay at rest.

    Args:
        onsets: Per spike, a dict {1-indexed compartment: time [ms]}.
        v0: The resting potential [mV].
        rise: The height of each logistic [mV].
        width: The logistic's time constant [ms].
        t: The sample times [ms]; None is every 2 us for 20 ms.

    Returns:
        (t, x) with x shaped (n_times, 45).
    """
    t = np.arange(0.0, 20.0, 0.002) if t is None else t
    x = np.full((len(t), multi.LUMPED.n), v0)
    for spike in onsets:
        for c, t0 in spike.items():
            x[:, c - 1] += rise * special.expit((t - t0) / width)
            # and back down again
            x[:, c - 1] -= rise * special.expit((t - t0 - 0.5) / width)
        epsp = min(spike.values()) - 0.5
        x[:, 0] += 15 * special.expit((t - epsp) / 0.3)
        x[:, 0] -= 15 * special.expit((t - epsp - 1) / width)
    return t, x


def chain(first, t0):
    """Returns one spike's onsets: `first` leads, the rest follow by 10 us."""
    return {c: t0 + 0.01 * abs(c - first) for c in AIS + NODES}


def pair_run():
    """Runs a coincident EPSG pair, 60 nS (1.25x threshold), into the soma."""
    return multi.mso_axon(
        "EPSGpair", 5.0, 5.0, 60.0, 3, "active-full", 8.0, -68.0, 1
    )


@pytest.fixture(scope="module")
def pair():
    return pair_run()


def test_pair_initiates_in_the_ais(pair):
    (spike,) = initiation.find_spikes(*pair)
    assert spike.compartment in AIS
    assert 5.0 < spike.time < 6.0
    # the whole profile is returned, and it climbs the axon
    assert spike.times.shape == (multi.LUMPED.n,)
    assert spike.times[NODES[0] - 1] > spike.time
    assert spike.times[NODES[1] - 1] > spike.times[NODES[0] - 1]


def test_readout_is_deterministic(pair):
    a, b = initiation.find_spikes(*pair), initiation.find_spikes(*pair)
    assert [s.compartment for s in a] == [s.compartment for s in b]
    assert [s.time for s in a] == [s.time for s in b]
    np.testing.assert_array_equal(a[0].times, b[0].times)


@pytest.mark.parametrize("first", [AIS[1], NODES[0], NODES[1], NODES[5]])
def test_synthetic_first_site_is_recovered(first):
    t, x = synthetic([chain(first, 8.0)])
    (spike,) = initiation.find_spikes(t, x)
    assert spike.compartment == first
    assert spike.time == pytest.approx(8.0, abs=2e-3)
    # the profile matches the construction
    assert spike.times[NODES[2] - 1] == pytest.approx(
        8.0 + 0.01 * abs(NODES[2] - first), abs=2e-3
    )


def test_the_soma_and_internodes_never_win():
    # the soma's EPSP is the earliest event and the internodes' rises are
    # sandwiched by their nodes', but only AIS and nodes compete
    t, x = synthetic([chain(AIS[0], 8.0)])
    x[:, 3] = x[:, 4]  # compartment 4, an internode, rises with node 1
    (spike,) = initiation.find_spikes(t, x)
    assert spike.compartment == AIS[0]


def test_a_compartment_slower_than_the_soma_is_not_firing():
    # the earliest rise is in AIS compartment 2, but gentler than the EPSP
    t, x = synthetic([chain(AIS[1], 8.0)])
    x[:, AIS[0] - 1] = -68.0 + 4 * special.expit((t - 7.9) / 0.3)
    (spike,) = initiation.find_spikes(t, x)
    assert spike.compartment == AIS[1]
    assert spike.times[AIS[0] - 1] == pytest.approx(7.9, abs=0.05)


def test_each_spike_gets_its_own_window():
    t, x = synthetic([chain(AIS[1], 6.0), chain(NODES[1], 10.0)])
    first, second = initiation.find_spikes(t, x)
    assert (first.compartment, second.compartment) == (AIS[1], NODES[1])
    assert second.time == pytest.approx(10.0, abs=2e-3)


def test_no_spike_gives_no_spikes_and_nan_fractions():
    t, x = synthetic([])
    assert initiation.find_spikes(t, x) == []
    fractions = initiation.group_fractions([])
    assert fractions.n_spikes == 0
    assert math.isnan(fractions.ais)


def test_a_spike_without_an_axon_to_fire_is_skipped():
    # the reference is the soma, the only thing that rises
    t, x = synthetic([{1: 8.0}])
    assert initiation.find_spikes(t, x, reference=1) == []


def test_a_trace_too_sparse_to_slope_is_skipped():
    n = multi.LUMPED.n
    last = n - 1  # the most distal node, the default reference
    for t, ref in (
        (np.array([0.0, 1.0]), [-68.0, 100.0]),  # two samples
        (np.arange(0.0, 2.4, 0.4), [-68, -68, -68, 100, 100, 100]),  # sparse
    ):
        x = np.full((len(t), n), -68.0)
        x[:, last] = ref
        assert initiation.find_spikes(t, x) == []


def test_a_repeated_time_is_tolerated():
    # the solver repeats a time at a restart
    t, x = synthetic([chain(NODES[0], 8.0)])
    t = np.insert(t, 100, t[100])
    x = np.insert(x, 100, x[100], axis=0)
    assert initiation.find_spikes(t, x)[0].compartment == NODES[0]


def test_a_spike_at_the_end_of_a_window_still_reads():
    # the steepest point is the last sample: the parabola through the three,
    # 1.5 t^2 - 0.5 t, has slope 5.5 there
    t = np.array([0.0, 1.0, 2.0])
    steepest = initiation._steepest(t, np.array([0.0, 1.0, 5.0]))
    assert steepest == pytest.approx((2.0, 5.5), rel=1e-12)


def test_the_last_peak_skips_what_is_still_climbing():
    t = np.arange(0.0, 2.0, 0.01)
    v = 100 * special.expit((t - 1.0) / 0.02) + 300 * t  # a ramp and a rise
    assert initiation._steepest(t, v, last=True)[0] == pytest.approx(
        1.0, abs=2e-3
    )
    ramp = np.cumsum(t)  # steepening to the end, no interior peak
    time, slope = initiation._steepest(t, ramp, last=True)
    assert math.isnan(time)
    assert slope == -math.inf


def test_an_earlier_epsp_peak_does_not_hide_the_upstroke():
    # AIS compartment 2 has an EPSP-like rise, steeper than its spike, that
    # comes 0.3 ms before node 1 fires; node 1 still leads the spike
    t, x = synthetic([chain(NODES[0], 8.0)])
    x[:, AIS[0] - 1] += 60 * special.expit((t - 7.8) / 0.01)
    x[:, AIS[0] - 1] -= 60 * special.expit((t - 8.3) / 0.01)
    (spike,) = initiation.find_spikes(t, x)
    assert spike.compartment == NODES[0]
    assert spike.times[AIS[0] - 1] == pytest.approx(8.03, abs=2e-3)


def test_a_rise_at_the_start_is_reported_where_it_is():
    t = np.arange(5.0)
    v = 2 * t - t**2 / 4  # slope 2 at the start, and falling
    assert initiation._steepest(t, v) == pytest.approx((0.0, 2.0), abs=1e-12)


def test_unknown_reference_or_labels_are_rejected():
    t, x = synthetic([])
    with pytest.raises(ValueError, match="reference"):
        initiation.find_spikes(t, x, reference=99)
    with pytest.raises(ValueError, match="labelled"):
        initiation.find_spikes(t, x, labels=("dendrite",))


def test_fractions_are_by_label():
    spikes = [
        initiation.Spike(c, 0.0, np.zeros(multi.LUMPED.n))
        for c in (2, 3, 3, 5, 7, 9, 4, 5)
    ]
    f = initiation.group_fractions(spikes)
    assert f.n_spikes == 8
    assert (f.ais, f.node1, f.node2, f.other) == (3 / 8, 2 / 8, 1 / 8, 2 / 8)
    assert f.ais + f.node1 + f.node2 + f.other == pytest.approx(1.0)
    assert f.distal == f.node1 + f.node2


def test_sustained_input_fractions_sum_to_one():
    f = initiation.sustained_input(freq=350.0, g_e=1.04e8, t_end=20.0)
    assert f.n_spikes >= 1
    assert f.ais + f.node1 + f.node2 + f.other == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in (f.ais, f.node1, f.node2, f.other))


def test_sustained_input_without_spikes():
    f = initiation.sustained_input(g_e=1.0e5, t_end=8.0)
    assert f.n_spikes == 0
    assert math.isnan(f.other)


def test_the_cells_node_reaches_the_sustained_run():
    # #219: node moves no step of this run (nothing stops on a spike), but
    # mso_axon still checks its range
    with pytest.raises(ValueError, match=r"node must be 1\.\.45 .*got 99"):
        initiation.initiation_fractions(Multi(node=99), t_end=8.0)


@pytest.mark.parametrize("step", [0.004, 0.008, 0.012])
@pytest.mark.parametrize(
    "inside, site", [(0.003, AIS[1]), (-0.003, NODES[0])], ids=["in", "out"]
)
def test_the_site_holds_with_samples_further_apart_or_shifted(
    inside, site, step
):
    # #314: the AIS rises 3 us inside the search window's opening, or 3 us
    # before it, and node 1 later. Samples further apart, or shifted, must not
    # change which of them is the site.
    opens = 8.0 - initiation.LEAD
    spike = {AIS[1]: opens + inside, NODES[0]: 7.7, NODES[-1]: 8.0}
    for shift in np.arange(0.0, step, 0.001):
        t, x = synthetic([spike], t=np.arange(shift, 20.0, step))
        (found,) = initiation.find_spikes(t, x)
        assert found.compartment == site, shift


@pytest.mark.parametrize(
    "mode",
    [
        "exact",
        pytest.param(
            "native",
            marks=pytest.mark.skipif(
                not _fast.available(),
                reason="needs the fast extra (msoaxon_core)",
            ),
        ),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        lambda s: 16 * s,
        lambda s: 16 * s + 1e-3 * s**2,
        lambda s: 16 * s - 1e-3 * s**2,
        lambda s: 16 * s + 1e-6 * np.sin(20 * s),
        lambda s: 0 * s,
        lambda s: 1e-13 * np.sin(1e3 * s),
    ],
    ids=["straight", "steepening", "easing", "wavy", "flat", "flat, rounded"],
)
def test_a_rise_without_a_real_peak_is_not_the_site(shape, mode):
    # #314: rounding in the spline gave the AIS's straight rise a slope peak,
    # and it won the spike from the upstroke of node 1
    t = np.arange(18) / 32
    x = np.full((18, multi.LUMPED.n), -68.0)
    x[:, AIS[1] - 1] += shape(t)
    for c, t0 in ((NODES[0], 0.4375), (NODES[-1], 0.5)):
        x[:, c - 1] += 100 * special.expit(100 * (t - t0))
    (spike,) = initiation.find_spikes(t, x, mode=mode)
    assert spike.compartment == NODES[0]
    assert spike.time == pytest.approx(0.4375, abs=1e-3)
    assert math.isnan(spike.times[AIS[1] - 1])


@pytest.mark.parametrize("mode", ["exact", "native"])
def test_only_voltages_a_slope_is_read_from_must_be_finite(mode):
    if mode == "native" and not _fast.available():
        pytest.skip("needs the fast extra (msoaxon_core)")
    t = np.arange(18) / 32
    x = np.full((18, multi.LUMPED.n), -68.0)
    assert initiation.find_spikes(t, x * math.nan, mode=mode) == []
    x[:, -1] += 100 * special.expit(100 * (t - 0.5))
    x[9, AIS[1] - 1] = math.nan
    with pytest.raises(ValueError, match="finite"):
        initiation.find_spikes(t, x, mode=mode)


@pytest.mark.parametrize("mode", ["exact", "native"])
def test_close_samples_give_a_straight_rise_no_peak(mode):
    # #314: rounding, over a step this short, is a slope of its own; at either
    # end of the run the spline carries it over the long step there
    if mode == "native" and not _fast.available():
        pytest.skip("needs the fast extra (msoaxon_core)")
    grid = np.arange(18) / 32
    for gap in (1e-15, 1e-12, 1e-9, 1e-7, 1e-6, 9e-6, 2e-5):
        for close in (gap * np.arange(1, 2), gap * np.arange(1, 6)):
            for k in (0, 1, 8, 12, 14, 16, 17):
                t = np.unique(np.r_[grid, grid[k] + close, grid[k] - close])
                t = t[t >= 0]
                x = np.full((len(t), multi.LUMPED.n), -68.0)
                x[:, AIS[1] - 1] += 16 * t
                for c, t0 in ((NODES[0], 0.4375), (NODES[-1], 0.5)):
                    x[:, c - 1] += 100 * special.expit(100 * (t - t0))
                (spike,) = initiation.find_spikes(t, x, mode=mode)
                where = (gap, len(close), k)
                assert spike.compartment == NODES[0], where
                assert spike.time == pytest.approx(0.4375, abs=2e-3), where
                assert math.isnan(spike.times[AIS[1] - 1]), where


@pytest.mark.parametrize("mode", ["exact", "native"])
def test_a_spike_found_by_a_close_last_sample_counts(mode):
    # #314: the last sample, 5e-6 ms after the one before, is the first above
    # the level; a spline leaves it out, the search for spikes may not
    if mode == "native" and not _fast.available():
        pytest.skip("needs the fast extra (msoaxon_core)")
    t, x = synthetic([chain(AIS[1], 5.0)], t=np.arange(0.0, 6.0, 0.002))
    level = x[0, -1] + initiation.RISE
    i = np.flatnonzero(x[:, -1] >= level)[0]
    t, x = np.r_[t[:i], t[i - 1] + 5e-6], x[: i + 1]
    (spike,) = initiation.find_spikes(t, x, mode=mode)
    assert spike.compartment == AIS[1]
    assert spike.time == pytest.approx(5.0, abs=1e-4)


@pytest.mark.parametrize("mode", ["exact", "native"])
def test_a_close_sample_counts_towards_the_three_in_a_window(mode):
    # #314: without the one 5e-6 ms after another, the window has only two
    if mode == "native" and not _fast.available():
        pytest.skip("needs the fast extra (msoaxon_core)")
    t = np.array([0.0, 0.7, 0.75, 0.750005, 0.95, 1.1])
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    x[:, -1] = [-68.0, 22.0, -68.0, -68.0, -8.0, 22.0]
    (spike,) = initiation.find_spikes(t, x, mode=mode)
    assert spike.compartment == NODES[-1]
    assert spike.time == pytest.approx(0.929146, abs=1e-6)
    few = np.delete(np.arange(len(t)), 3)
    assert initiation.find_spikes(t[few], x[few], mode=mode) == []


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)
@pytest.mark.parametrize("detector", ["exact", "native"])
@pytest.mark.parametrize("solver", ["exact", "native"])
def test_a_run_that_ends_as_it_reaches_the_level_has_its_spike(
    solver, detector
):
    # #314: native mode's last two samples are 6e-6 ms apart, one on each side
    # of -8 mV
    t, x = multi.mso_axon(
        "Synaptic",
        5.0,
        18.0,
        0.0,
        3,
        "active-full",
        16.827970,
        -68.0,
        1,
        syn=synaptic.SynParams(t_end=18, freq=350, gE=2.6e7),
        tol=3.944206059437648e-10,
        mode=solver,
    )
    (spike,) = initiation.find_spikes(t, x, mode=detector)
    assert spike.compartment == NODES[0]
    assert spike.time == pytest.approx(16.504237, abs=1e-5)


@pytest.mark.parametrize("mode", ["exact", "native"])
def test_the_soma_is_never_the_site(mode):
    # its slope in the two windows is one slope, read from two splines: their
    # last digits made it faster than itself
    if mode == "native" and not _fast.available():
        pytest.skip("needs the fast extra (msoaxon_core)")
    labels = (*initiation.SITE_LABELS, "soma")
    for onset in np.arange(2.0, 2.6, 0.05):
        t = np.arange(0.0, 5.0, 0.03)
        x = np.full((len(t), multi.LUMPED.n), -68.0)
        x[:, 0] += 50 * special.expit(20 * (t - onset))
        x[:, -1] += 100 * special.expit(20 * (t - 2.6))
        (spike,) = initiation.find_spikes(t, x, labels=labels, mode=mode)
        assert spike.compartment == NODES[-1], onset


def test_the_samples_read_are_spaced():
    # repeated, close, and a run of close ones that adds up
    t = np.array([0.0, 0.0, 1e-12, 1.0, 1 + 6e-6, 1 + 12e-6, 1 + 18e-6, 2.0])
    assert initiation._spaced(t) == [0, 3, 5, 7]


def test_a_wiggle_on_top_of_an_upstroke_does_not_hide_it():
    # the slope's peak has two tops: the lower one does not stand out, the
    # higher one does
    slope = np.array([0.0, 4.0, 9.0, 10.0, 9.999, 9.9995, 5.0, 0.0])
    assert initiation._prominence(slope, 2, 10.0) == 10.0
    assert initiation._prominence(slope, 4, 9.9995) == pytest.approx(5e-4)


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)
def test_the_modes_agree_on_a_rise_at_the_windows_edge():
    # #314: the AIS rises just after the window opens. The slope between
    # samples put this spike at node 1 (5) in native mode and in the AIS (3)
    # in the others, and at a finer tolerance.
    syn = synaptic.SynParams(t_end=18.0, freq=350.0, gE=2.6e7)
    runs = [
        ("native", 1e-8),
        ("fast", 1e-8),
        ("exact", 1e-8),
        ("native", 1e-10),
    ]
    for mode, tol in runs:
        t, x = multi.mso_axon(
            *("Synaptic", 5.0, 18.0, 0.0, 3, "active-full", 18.0, -68.0, 1),
            syn=syn,
            tol=tol,
            mode=mode,
        )
        for detector in ("native", "exact"):
            (spike,) = initiation.find_spikes(t, x, lead=0.7, mode=detector)
            assert spike.compartment == AIS[1], (mode, tol, detector)


# where the crate's spline is scipy's to the bit; elsewhere scipy's LAPACK
# rounds differently (tests/test_spline.py)
SAME_BITS = sys.platform != "darwin" and platform.machine() in (
    "x86_64",
    "AMD64",
)


def same_spikes(t, x, **kw):
    """Holds the Rust readout to numpy's and returns it: the same sites, and
    times equal to the bit, or to 1e-9 ms where SAME_BITS is False."""
    got = initiation.find_spikes(t, x, mode="native", **kw)
    want = initiation.find_spikes(t, x, mode="exact", **kw)
    assert [s.compartment for s in got] == [s.compartment for s in want]
    atol = 0.0 if SAME_BITS else 1e-9
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g.time, w.time, rtol=0.0, atol=atol)
        np.testing.assert_allclose(g.times, w.times, rtol=0.0, atol=atol)
    return got


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)
@pytest.mark.parametrize(
    "freq, g_e, seed",
    [(350.0, 1.3e7, 1396), (600.0, 1.04e8, 7), (200.0, 1.04e8, 42)],
)
def test_the_rust_readout_is_numpys_to_the_bit(freq, g_e, seed):
    # PR 14a: sustained input, at the defaults and with every argument moved
    syn = synaptic.SynParams(t_end=60.0, freq=freq, gE=g_e, random_in=seed)
    t, x = multi.mso_axon(
        "Synaptic", 5.0, 60.0, 0.0, 3, "active-full", 60.0, -68.0, 1, syn=syn
    )
    assert len(same_spikes(t, x)) >= 5
    same_spikes(t, x, lead=0.3, rise=40.0)
    same_spikes(t, x, reference=NODES[0], labels=("AIS", "node", "soma"))
    for spikes in ([], [(1.0, 1.0)]):  # synthetic edge cases too
        t, x = synthetic([chain(NODES[0], 5.0)]) if spikes else synthetic([])
        same_spikes(t, x)


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)
def test_the_rust_readout_is_numpys_on_noisy_uneven_traces():
    # ~200 spikes on uneven, noisy steps: windows and slope peaks the
    # smooth runs above do not reach
    rng = np.random.default_rng(80)
    for _ in range(10):
        onsets = [
            chain(int(rng.choice(AIS + NODES)), t0)
            for t0 in np.arange(1.0, 19.0, 0.8) + rng.uniform(0, 0.2, 23)
        ]
        t, x = synthetic(onsets, width=0.03)
        keep = np.sort(rng.choice(len(t), len(t) // 2, replace=False))
        x = x[keep] + rng.normal(0.0, 0.05, (len(keep), x.shape[1]))
        assert len(same_spikes(t[keep], x)) > 15
