"""The initiation-site readout (issue #80): where each spike starts.

Most tests run on synthetic traces whose answer is known; two run the model
(an EPSG pair, and a short run of sustained Synaptic input).
"""

import dataclasses
import math
import platform
import sys
import warnings

import against_reference
import numpy as np
import pytest
from reference.sites import spike_sites, spikes
from scipy import special

import msoaxon
from msoaxon import Multi, initiation, multi, synaptic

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
    (spike,) = initiation.spike_sites(*pair)
    assert spike.compartment in AIS
    assert 5.0 < spike.time < 6.0
    # the whole profile is returned, and it climbs the axon
    assert spike.times.shape == (multi.LUMPED.n,)
    assert spike.times[NODES[0] - 1] > spike.time
    assert spike.times[NODES[1] - 1] > spike.times[NODES[0] - 1]


def test_readout_is_deterministic(pair):
    a, b = initiation.spike_sites(*pair), initiation.spike_sites(*pair)
    assert [s.compartment for s in a] == [s.compartment for s in b]
    assert [s.time for s in a] == [s.time for s in b]
    np.testing.assert_array_equal(a[0].times, b[0].times)


@pytest.mark.parametrize("first", [AIS[1], NODES[0], NODES[1], NODES[5]])
def test_synthetic_first_site_is_recovered(first):
    t, x = synthetic([chain(first, 8.0)])
    (spike,) = initiation.spike_sites(t, x)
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
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == AIS[0]


def test_a_compartment_slower_than_the_soma_is_not_firing():
    # the earliest rise is in AIS compartment 2, but gentler than the EPSP
    t, x = synthetic([chain(AIS[1], 8.0)])
    x[:, AIS[0] - 1] = -68.0 + 4 * special.expit((t - 7.9) / 0.3)
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == AIS[1]
    assert spike.times[AIS[0] - 1] == pytest.approx(7.9, abs=0.05)


def test_each_spike_gets_its_own_window():
    t, x = synthetic([chain(AIS[1], 6.0), chain(NODES[1], 10.0)])
    first, second = initiation.spike_sites(t, x)
    assert (first.compartment, second.compartment) == (AIS[1], NODES[1])
    assert second.time == pytest.approx(10.0, abs=2e-3)


def test_no_spike_gives_no_spikes_and_nan_fractions():
    t, x = synthetic([])
    assert initiation.spike_sites(t, x) == []
    fractions = initiation.site_fractions([])
    assert fractions.n_spikes == 0
    assert math.isnan(fractions.ais)


def test_a_spike_without_an_axon_to_fire_is_skipped():
    # the reference is the soma, the only thing that rises
    t, x = synthetic([{1: 8.0}])
    assert initiation.spike_sites(t, x, reference=1) == []


def test_a_trace_too_sparse_to_slope_is_skipped():
    n = multi.LUMPED.n
    last = n - 1  # the most distal node, the default reference
    for t, ref in (
        (np.array([0.0, 1.0]), [-68.0, 100.0]),  # two samples
        (np.arange(0.0, 2.4, 0.4), [-68, -68, -68, 100, 100, 100]),  # sparse
    ):
        x = np.full((len(t), n), -68.0)
        x[:, last] = ref
        assert initiation.spike_sites(t, x) == []


def test_a_repeated_time_is_tolerated():
    # the solver repeats a time at a restart
    t, x = synthetic([chain(NODES[0], 8.0)])
    t = np.insert(t, 100, t[100])
    x = np.insert(x, 100, x[100], axis=0)
    assert initiation.spike_sites(t, x)[0].compartment == NODES[0]


def test_an_earlier_epsp_peak_does_not_hide_the_upstroke():
    # AIS compartment 2 has an EPSP-like rise, steeper than its spike, that
    # comes 0.3 ms before node 1 fires; node 1 still leads the spike
    t, x = synthetic([chain(NODES[0], 8.0)])
    x[:, AIS[0] - 1] += 60 * special.expit((t - 7.8) / 0.01)
    x[:, AIS[0] - 1] -= 60 * special.expit((t - 8.3) / 0.01)
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == NODES[0]
    assert spike.times[AIS[0] - 1] == pytest.approx(8.03, abs=2e-3)


def test_unknown_reference_or_labels_are_rejected():
    t, x = synthetic([])
    with pytest.raises(ValueError, match="reference"):
        initiation.spike_sites(t, x, reference=99)
    with pytest.raises(ValueError, match="labelled"):
        initiation.spike_sites(t, x, labels=("dendrite",))


def test_fractions_are_by_label():
    found = [
        initiation.Spike(c, 0.0, np.zeros(multi.LUMPED.n))
        for c in (2, 3, 3, 5, 7, 9, 4, 5)
    ]
    f = initiation.site_fractions(found)
    assert f.n_spikes == 8
    assert (f.ais, f.node1, f.node2, f.other) == (3 / 8, 2 / 8, 1 / 8, 2 / 8)
    assert f.ais + f.node1 + f.node2 + f.other == pytest.approx(1.0)
    assert f.distal == f.node1 + f.node2


@pytest.mark.parametrize("nodes", [0, 1, 2])
def test_fractions_with_fewer_nodes(nodes):
    """A morphology names its own compartments: fewer than two gave an error."""
    labels = list(multi.LUMPED.labels)
    every = [i for i, name in enumerate(labels) if name == "node"]
    for i in every[nodes:]:
        labels[i] = "distal node"
    morph = dataclasses.replace(multi.LUMPED, labels=tuple(labels))
    none = initiation.site_fractions([], morph)
    assert none.n_spikes == 0 and math.isnan(none.node1 + none.other)
    found = [
        initiation.Spike(c, 0.0, np.zeros(morph.n))
        for c in (3, every[0] + 1, every[1] + 1, every[2] + 1)
    ]
    f = initiation.site_fractions(found, morph)
    want = (1 / 4, (nodes > 0) / 4, (nodes > 1) / 4, (3 - nodes) / 4)
    assert (f.ais, f.node1, f.node2, f.other) == want


def test_initiation_fractions_fractions_sum_to_one():
    f = initiation.initiation_fractions(
        Multi(), freq=350.0, g_e=1.04e8, t_end=20.0
    )
    assert f.n_spikes >= 1
    assert f.ais + f.node1 + f.node2 + f.other == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in (f.ais, f.node1, f.node2, f.other))


def test_initiation_fractions_without_spikes():
    f = initiation.initiation_fractions(Multi(), g_e=1.0e5, t_end=8.0)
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
        (found,) = initiation.spike_sites(t, x)
        assert found.compartment == site, shift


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
def test_a_rise_without_a_real_peak_is_not_the_site(shape):
    # #314: rounding in the spline gave the AIS's straight rise a slope peak,
    # and it won the spike from the upstroke of node 1
    t = np.arange(18) / 32
    x = np.full((18, multi.LUMPED.n), -68.0)
    x[:, AIS[1] - 1] += shape(t)
    for c, t0 in ((NODES[0], 0.4375), (NODES[-1], 0.5)):
        x[:, c - 1] += 100 * special.expit(100 * (t - t0))
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == NODES[0]
    assert spike.time == pytest.approx(0.4375, abs=1e-3)
    assert math.isnan(spike.times[AIS[1] - 1])


def test_only_voltages_a_slope_is_read_from_must_be_finite():
    t = np.arange(18) / 32
    x = np.full((18, multi.LUMPED.n), -68.0)
    assert initiation.spike_sites(t, x * math.nan) == []
    x[:, -1] += 100 * special.expit(100 * (t - 0.5))
    x[9, AIS[1] - 1] = math.nan
    with pytest.raises(ValueError, match="finite"):
        initiation.spike_sites(t, x)


def test_close_samples_give_a_straight_rise_no_peak():
    # #314: rounding, over a step this short, is a slope of its own; at either
    # end of the run the spline carries it over the long step there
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
                (spike,) = initiation.spike_sites(t, x)
                where = (gap, len(close), k)
                assert spike.compartment == NODES[0], where
                assert spike.time == pytest.approx(0.4375, abs=2e-3), where
                assert math.isnan(spike.times[AIS[1] - 1]), where


def test_a_spike_found_by_a_close_last_sample_counts():
    # #314: the last sample, 5e-6 ms after the one before, is the first above
    # the level; a spline leaves it out, the search for spikes may not
    t, x = synthetic([chain(AIS[1], 5.0)], t=np.arange(0.0, 6.0, 0.002))
    level = x[0, -1] + initiation.RISE
    i = np.flatnonzero(x[:, -1] >= level)[0]
    t, x = np.r_[t[:i], t[i - 1] + 5e-6], x[: i + 1]
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == AIS[1]
    assert spike.time == pytest.approx(5.0, abs=1e-4)


def test_a_close_sample_counts_towards_the_three_in_a_window():
    # #314: without the one 5e-6 ms after another, the window has only two
    t = np.array([0.0, 0.7, 0.75, 0.750005, 0.95, 1.1])
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    x[:, -1] = [-68.0, 22.0, -68.0, -68.0, -8.0, 22.0]
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == NODES[-1]
    assert spike.time == pytest.approx(0.929146, abs=1e-6)
    few = np.delete(np.arange(len(t)), 3)
    assert initiation.spike_sites(t[few], x[few]) == []


def test_a_run_that_ends_as_it_reaches_the_level_has_its_spike():
    # #314: the last two samples are 6e-6 ms apart, one on each side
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
    )
    (spike,) = initiation.spike_sites(t, x)
    assert spike.compartment == NODES[0]
    assert spike.time == pytest.approx(16.504237, abs=1e-5)


def test_the_soma_is_never_the_site():
    # its slope in the two windows is one slope, read from two splines: their
    # last digits made it faster than itself
    labels = (*initiation.SITE_LABELS, "soma")
    for onset in np.arange(2.0, 2.6, 0.05):
        t = np.arange(0.0, 5.0, 0.03)
        x = np.full((len(t), multi.LUMPED.n), -68.0)
        x[:, 0] += 50 * special.expit(20 * (t - onset))
        x[:, -1] += 100 * special.expit(20 * (t - 2.6))
        (spike,) = initiation.spike_sites(t, x, labels=labels)
        assert spike.compartment == NODES[-1], onset


def test_the_solvers_agree_on_a_rise_at_the_windows_edge():
    # #314: the AIS rises just after the window opens. The slope between
    # samples put this spike at node 1 (5) in the package's run and in the AIS
    # (3) with scipy's solver, and at a finer tolerance.
    syn = synaptic.SynParams(t_end=18.0, freq=350.0, gE=2.6e7)
    noise = ("Synaptic", 5.0, 18.0, 0.0, 18.0)
    runs = {
        "native": msoaxon.run(Multi(), *noise, syn=syn),
        "native, 1e-10": msoaxon.run(Multi(tol=1e-10), *noise, syn=syn),
        "the reference": against_reference.run(Multi(), *noise, syn=syn),
    }
    for name, (t, x) in runs.items():
        (spike,) = initiation.spike_sites(t, x, lead=0.7)
        assert spike.compartment == AIS[1], name
        ((site, _),) = spike_sites(t, x, LABELS, lead=0.7)
        assert site == AIS[1], name


# where the crate's spline is scipy's to the bit; elsewhere scipy's LAPACK
# rounds differently (tests/test_spline.py)
SAME_BITS = sys.platform != "darwin" and platform.machine() in (
    "x86_64",
    "AMD64",
)


def same_spikes(t, x, labels=("AIS", "node"), **kw):
    """Holds the readout to the reference's and returns it: the same sites,
    and times equal to the bit, or to 1e-9 ms where SAME_BITS is False."""
    got = initiation.spike_sites(t, x, labels=labels, **kw)
    want = spikes(t, x, LABELS, labels, **kw)
    assert [s.compartment for s in got] == [site for site, _, _ in want]
    atol = 0.0 if SAME_BITS else 1e-9
    for g, (_, time, times) in zip(got, want, strict=True):
        np.testing.assert_allclose(g.time, time, rtol=0.0, atol=atol)
        np.testing.assert_allclose(g.times, times, rtol=0.0, atol=atol)
    return got


@pytest.mark.parametrize(
    "freq, g_e, seed",
    [(350.0, 1.3e7, 1396), (600.0, 1.04e8, 7), (200.0, 1.04e8, 42)],
)
def test_the_readout_is_the_references_to_the_bit(freq, g_e, seed):
    # PR 14a: sustained input, at the defaults and with every argument moved
    syn = synaptic.SynParams(t_end=60.0, freq=freq, gE=g_e, random_in=seed)
    t, x = multi.mso_axon(
        "Synaptic", 5.0, 60.0, 0.0, 3, "active-full", 60.0, -68.0, 1, syn=syn
    )
    assert len(same_spikes(t, x)) >= 5
    same_spikes(t, x, lead=0.3, rise=40.0)
    labels = ("AIS", "node", "soma")
    same_spikes(t, x, labels, reference=NODES[0])
    for onsets in ([], [chain(NODES[0], 5.0)]):  # synthetic edge cases too
        same_spikes(*synthetic(onsets))


def test_the_readout_is_the_references_on_noisy_uneven_traces():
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


SLOW = {
    150: (0.32, 0.68, 0.0, 0.0),
    200: (0.0, 0.0, 0.0, 1.0),
}


def fractions(morph=None, **kw):
    """initiation_fractions' result and the ShortLeadWarnings it issued."""
    cell = Multi() if morph is None else Multi(morph=morph)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = initiation.initiation_fractions(cell, **kw)
    assert {w.category for w in caught} <= {msoaxon.ShortLeadWarning}
    return f, caught


@pytest.mark.parametrize("internode", [150, 200])
def test_a_slow_axon_warns_that_the_lead_is_too_short(internode):
    # 444: the true start is before the 0.6 ms window, so a later
    # compartment is named, and nothing said so
    morph = multi.with_axon(internode_length=internode)
    short, caught = fractions(morph)
    assert (short.ais, short.node1, short.node2, short.other) == SLOW[internode]
    (one,) = caught  # once a call, not once a spike
    text = str(one.message)
    assert "lead=0.6 ms" in text and "conduction time" in text
    assert "msoaxon.ShortLeadWarning" in text
    assert one.filename == __file__
    long, caught = fractions(morph, lead=1.5)
    assert not caught
    assert (long.n_spikes, long.ais) == (short.n_spikes, 1.0)


@pytest.mark.parametrize(
    "morph",
    [None, multi.with_dendrites(), multi.with_axon(ais_length=24)],
    ids=["default", "dendrites", "ais24"],
)
def test_an_axon_the_default_lead_covers_does_not_warn(morph):
    f, caught = fractions(morph)
    assert f.n_spikes >= 20 and not caught


def test_the_default_lead_is_spike_sites_and_changes_nothing():
    # 444: the new keyword at its default is the old call, to the bit
    assert initiation.LEAD == 0.6
    kw = {"t_end": 40.0, "g_e": 1.04e8}
    syn = synaptic.SynParams(t_end=40.0, freq=350.0, gE=1.04e8, random_in=1396)
    t, x = multi.mso_axon(
        "Synaptic", 5.0, 40.0, 0.0, 3, "active-full", 40.0, -68.0, 1, syn=syn
    )
    old = initiation.site_fractions(initiation.spike_sites(t, x))
    assert old.n_spikes >= 5
    assert initiation.initiation_fractions(Multi(), **kw) == old
    assert initiation.initiation_fractions(Multi(), lead=0.6, **kw) == old
    short = initiation.site_fractions(initiation.spike_sites(t, x, lead=0.3))
    assert fractions(lead=0.3, **kw)[0] == short


@pytest.mark.parametrize(
    "kw",
    [
        {"g_e": 5e6, "random_in": 7},  # 3 of 10 spikes start at a node
        {"random_in": 7},  # 1 of 28 does, with no rise in the AIS
        {"g_e": 5e6},  # 1 of 3 spikes has its AIS rise at the window's start
        {"g_e": 1.04e8, "freq": 600.0},  # 41 spikes, the closest at 0.07 ms
    ],
    ids=["nodes", "one node", "one edge", "fast"],
)
def test_starts_at_a_node_and_single_spikes_do_not_warn(kw):
    f, caught = fractions(**kw)
    assert f.n_spikes >= 3 and not caught


@pytest.mark.parametrize(
    "kw",
    [{"freq": 200.0}, {"g_e": 5e6, "freq": 200.0}, {"g_e": 1.04e8}],
    ids=["200 Hz", "weak", "strong"],
)
def test_the_slowest_axon_warns_on_other_inputs_too(kw):
    # the site named there is a node in mid-axon, 0.03 ms into the window
    f, caught = fractions(multi.with_axon(internode_length=200), **kw)
    assert f.n_spikes >= 10 and f.ais == 0.0 and len(caught) == 1
    f, caught = fractions(multi.with_axon(internode_length=200), lead=1.5, **kw)
    assert f.ais >= 0.95 and not caught


@pytest.mark.parametrize("lead", [-0.1, float("nan")])
def test_a_bad_lead_is_refused_before_the_run(lead, monkeypatch):
    monkeypatch.setattr(multi, "mso_axon", None)  # a run would fail on it
    with pytest.raises(ValueError, match="lead"):
        initiation.initiation_fractions(Multi(), lead=lead)


def test_what_counts_as_cut_off_by_the_window():
    # the site's rise within EDGE of the window's start, which is lead
    # before the last node's rise
    def spike(site, **at):
        times = np.full(multi.LUMPED.n, np.nan)
        times[NODES[-1] - 1] = 10.0
        for c, when in at.items():
            times[int(c[1:]) - 1] = when
        return initiation.Spike(site, times[site - 1], times)

    a, b = AIS
    count = initiation._cut_off
    inside = spike(b, **{f"c{a}": 9.62, f"c{b}": 9.6})
    assert count([inside], multi.LUMPED, 0.6) == 0
    assert count([inside], multi.LUMPED, 0.42) == 1  # 0.02 from the start
    assert count([inside], multi.LUMPED, 0.46) == 0  # 0.06
    # a start at a node, the AIS without a rise: not the window's doing
    no_ais = spike(NODES[0], **{f"c{NODES[0]}": 9.65})
    assert count([no_ais, inside, no_ais], multi.LUMPED, 0.6) == 0
    assert count([no_ais, inside, no_ais], multi.LUMPED, 0.42) == 1
    assert count([], multi.LUMPED, 0.6) == 0
    assert count([inside], multi.LUMPED, math.inf) == 0
