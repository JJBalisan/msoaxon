"""The initiation-site readout (issue #80): where each spike starts.

Most tests run on synthetic traces whose answer is known; two run the model
(an EPSG pair, and a short run of sustained Synaptic input).
"""

import dataclasses
import decimal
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
from msoaxon import Multi, _parallel, initiation, multi, synaptic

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
        syn=synaptic.SynParams(t_end=18, syn_freq=350, gE=2.6e7),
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
    syn = synaptic.SynParams(t_end=18.0, syn_freq=350.0, gE=2.6e7)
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
    syn = synaptic.SynParams(t_end=60.0, syn_freq=freq, gE=g_e, random_in=seed)
    t, x = multi.mso_axon(
        "Synaptic", 5.0, 60.0, 0.0, 3, "active-full", 60.0, -68.0, 1, syn=syn
    )
    assert len(same_spikes(t, x)) >= 5
    same_spikes(t, x, lead=0.3, rise=40.0)
    labels = ("AIS", "node", "soma")
    same_spikes(t, x, labels, reference=NODES[0])
    for onsets in ([], [chain(NODES[0], 5.0)]):  # synthetic edge cases too
        same_spikes(*synthetic(onsets))


NOISY_PARTS = 5  # the ten traces are shared out: each test stays short


@pytest.mark.parametrize("part", range(NOISY_PARTS))
def test_the_readout_is_the_references_on_noisy_uneven_traces(part):
    # ~200 spikes on uneven, noisy steps: windows and slope peaks the
    # smooth runs above do not reach. Every part draws all ten traces,
    # so that each is the trace it was, and reads its own two
    rng = np.random.default_rng(80)
    for k in range(10):
        onsets = [
            chain(int(rng.choice(AIS + NODES)), t0)
            for t0 in np.arange(1.0, 19.0, 0.8) + rng.uniform(0, 0.2, 23)
        ]
        t, x = synthetic(onsets, width=0.03)
        keep = np.sort(rng.choice(len(t), len(t) // 2, replace=False))
        x = x[keep] + rng.normal(0.0, 0.05, (len(keep), x.shape[1]))
        if k % NOISY_PARTS == part:
            assert len(same_spikes(t[keep], x)) > 15


# (AIS, node 1, node 2, other) at the default lead. At 150 um the count of
# AIS starts climbs from about 4 to more than 20 of 25 between leads 0.59
# and 0.61, and at 0.6 it is 0.0006 ms from a change on either side (8 of
# 25 on the machines tried), so None stands for "some": both the AIS and
# node 1 are named, and nothing else. At 200 um no count changes within
# 0.06 ms of 0.6 on the five platforms measured
SLOW = {
    150: (None, None, 0.0, 0.0),
    200: (0.0, 0.0, 0.0, 1.0),
}
SHORT, CUT = "pass a longer lead", "a longer lead will probably not help"


def fractions(morph=None, **kw):
    """initiation_fractions' result and the ShortLeadWarnings it issued."""
    cell = Multi() if morph is None else Multi(morph=morph)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f = initiation.initiation_fractions(cell, **kw)
    assert {w.category for w in caught} <= {msoaxon.ShortLeadWarning}
    return f, caught


def kinds(caught):
    """Which of the two reasons the call's one warning gives, in order."""
    assert len(caught) <= 1  # once a call, whatever it found
    return [k for w in caught for k in (SHORT, CUT) if k in str(w.message)]


def run_of(morph=None, **kw):
    """initiation_fractions' run by the public route: (t, x, morph)."""
    given = {"freq": 350.0, "g_e": 1.3e7, "random_in": 1396, "t_end": 100.0}
    freq, g_e, random_in, t_end = ({**given, **kw}[k] for k in given)
    syn = msoaxon.SynParams(
        t_end=t_end, syn_freq=freq, gE=g_e, random_in=random_in
    )
    cell = Multi() if morph is None else Multi(morph=morph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, x = msoaxon.run(cell, "Synaptic", 5.0, t_end, 0.0, t_end, syn=syn)
    return t, x, morph or multi.LUMPED


def read(run, lead):
    """What initiation_fractions gives for that run at `lead`.

    Its own steps after the run, so that many leads cost one run:
    (AIS starts, spikes, the reasons its warning would give).
    """
    t, x, morph = run
    found = initiation.spike_sites(t, x, morph, lead=lead)
    short, cut = initiation._doubts(t, x, morph, found, lead)
    f = initiation.site_fractions(found, morph)
    ais = round(f.ais * f.n_spikes) if f.n_spikes else 0
    return ais, f.n_spikes, [k for k, n in ((SHORT, short), (CUT, cut)) if n]


@pytest.mark.parametrize("internode", [150, 200])
def test_a_slow_axon_warns_that_the_lead_is_too_short(internode):
    # 444: the true start is before the 0.6 ms window, so a later
    # compartment is named, and nothing said so
    morph = multi.with_axon(internode_length=internode)
    short, caught = fractions(morph)
    got = (short.ais, short.node1, short.node2, short.other)
    for share, want in zip(got, SLOW[internode], strict=True):
        assert (0.0 < share < 1.0) if want is None else share == want
    assert sum(got) == pytest.approx(1.0)
    (one,) = caught  # once a call, not once a spike
    text = str(one.message)
    assert "lead=0.6 ms" in text and "conduction time" in text
    assert kinds(caught) == [SHORT]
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
    syn = synaptic.SynParams(
        t_end=40.0, syn_freq=350.0, gE=1.04e8, random_in=1396
    )
    t, x = multi.mso_axon(
        "Synaptic", 5.0, 40.0, 0.0, 3, "active-full", 40.0, -68.0, 1, syn=syn
    )
    old = initiation.site_fractions(initiation.spike_sites(t, x))
    assert old.n_spikes >= 5
    assert initiation.initiation_fractions(Multi(), **kw) == old
    assert initiation.initiation_fractions(Multi(), lead=0.6, **kw) == old
    short = initiation.site_fractions(initiation.spike_sites(t, x, lead=0.3))
    assert fractions(lead=0.3, **kw)[0] == short


def sustained(morph=None, **kw):
    """initiation_fractions' run, and its spikes at the default lead."""
    given = {"t_end": 100.0, "syn_freq": 350.0, "gE": 1.3e7, "random_in": 1396}
    syn = synaptic.SynParams(**{**given, **kw})
    cell = Multi() if morph is None else Multi(morph=morph)
    t, x = msoaxon.run(cell, "Synaptic", 5.0, 100.0, 0.0, 100.0, syn=syn)
    morph = morph or multi.LUMPED
    return t, x, morph, initiation.spike_sites(t, x, morph)


@pytest.mark.parametrize(
    ("kw", "without_ais"),
    [({"gE": 5e6, "random_in": 7}, 3), ({"random_in": 7}, 1)],
    ids=["three", "one"],
)
def test_a_start_at_a_node_without_an_ais_rise_does_not_warn(kw, without_ais):
    # the issue asked for a warning here; a start at a node looks like this
    t, x, morph, spikes = sustained(**kw)
    ais = np.array(AIS) - 1
    bare = [s for s in spikes if np.isnan(s.times[ais]).all()]
    assert len(bare) == without_ais
    assert all(s.compartment in NODES for s in bare)
    assert initiation._doubts(t, x, morph, spikes, 0.6) == (0, 0)
    call = {"g_e": kw.get("gE", 1.3e7), "random_in": 7}
    f, caught = fractions(**call)
    assert f.n_spikes == len(spikes) and not caught


@pytest.mark.parametrize(
    "kw",
    [
        {"g_e": 5e6},  # 1 of 3 spikes has its AIS rise at the window's start
        {"g_e": 1.04e8, "freq": 600.0},  # 41 spikes, the closest at 0.07 ms
    ],
    ids=["one edge", "fast"],
)
def test_a_tight_window_that_is_enough_does_not_warn(kw):
    f, caught = fractions(**kw)
    assert f.n_spikes >= 3 and not caught


def test_the_sparse_example_of_the_migration_page_does_not_warn():
    # docs/migration-2.0.md: one of its two spikes is 0.02 ms from the
    # window's start, and both are AIS starts with any longer lead
    cell = Multi(tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = initiation.initiation_fractions(cell, g_e=5e6, t_end=40)
        again = initiation.initiation_fractions(
            cell, g_e=5e6, t_end=40, lead=0.7
        )
    assert (f.n_spikes, f.ais) == (2, 1.0) and again == f


def test_many_rises_at_the_edge_with_the_same_sites_do_not_warn():
    # internodes of 140 um: most rises are within 0.05 ms of the window's
    # start, and every spike is an AIS start at lead 0.8 and 1.5 too
    morph = multi.with_axon(internode_length=140)
    t, x, _, spikes = sustained(morph)
    starts = initiation._window_starts(t, x, morph, spikes, 0.6)
    near = [
        initiation._at_start(s, start, morph)
        for s, (_, start, _) in zip(spikes, starts, strict=True)
    ]
    assert sum(near) > len(spikes) / 2
    for lead in (0.6, 0.8, 1.5):
        f, caught = fractions(morph, lead=lead)
        assert (f.n_spikes, f.ais) == (25, 1.0) and not caught


@pytest.mark.parametrize(
    "kw",
    [{"freq": 200.0}, {"g_e": 5e6, "freq": 200.0}, {"g_e": 1.04e8}],
    ids=["200 Hz", "weak", "strong"],
)
def test_the_slowest_axon_warns_on_other_inputs_too(kw):
    # the site named there is a node in mid-axon, 0.03 ms into the window
    f, caught = fractions(multi.with_axon(internode_length=200), **kw)
    assert f.n_spikes >= 10 and f.ais == 0.0 and kinds(caught) == [SHORT]
    f, caught = fractions(multi.with_axon(internode_length=200), lead=1.5, **kw)
    assert f.ais >= 0.95 and not caught


def test_spikes_too_close_for_any_lead_warn_of_the_cut_window():
    """The review's case: a longer lead silenced the warning, wrongly.

    Internodes of 200 um at 600 Hz: the midpoint to the previous spike
    cuts the window before the start, whatever the lead. A nearer
    reference node shows every spike starting in the AIS.
    """
    morph = multi.with_axon(internode_length=200)
    kw = {"freq": 600.0, "g_e": 1.04e8}
    f, caught = fractions(morph, lead=1.5, **kw)
    assert (f.n_spikes, round(f.ais * f.n_spikes)) == (41, 7)
    assert kinds(caught) == [CUT]
    text = str(caught[0].message)
    assert "nearer reference" in text and "input rate" in text
    assert "lead=1.5 ms" in text and caught[0].filename == __file__
    assert "will probably not help" in text  # a heuristic: no "cannot"
    # at the default lead both hold: some spikes a longer lead would move.
    # Still one warning, with both reasons and the lead that was given
    (both,) = fractions(morph, **kw)[1]
    assert kinds([both]) == [SHORT, CUT] and "lead=0.6 ms" in str(both.message)
    t, x, _, _ = sustained(morph, syn_freq=600.0, gE=1.04e8)
    near = initiation.spike_sites(t, x, morph, reference=17, lead=1.5)
    assert len(near) == 41
    assert initiation.site_fractions(near, morph).ais == 1.0


@pytest.mark.parametrize("lead", [0.6, 0.9, 1.5, 2.0, math.inf])
def test_an_axon_slower_than_the_reach_warns_at_these_leads(lead):
    # internodes of 400 um: the start is more than REACH before the last
    # node's spike, so each of these leads names a node in mid-axon
    morph = multi.with_axon(internode_length=400)
    f, caught = fractions(morph, lead=lead)
    assert (f.n_spikes, f.other) == (25, 1.0)
    assert kinds(caught) == [CUT]
    assert f"lead={lead!r} ms" in str(caught[0].message)


def test_a_nearer_reference_finds_the_starts_of_the_slowest_axon():
    morph = multi.with_axon(internode_length=400)
    t, x, _, far = sustained(morph)
    assert initiation.site_fractions(far, morph).other == 1.0
    # with a lead for the conduction time to that node, not much longer
    near = initiation.spike_sites(t, x, morph, reference=NODES[5], lead=1.0)
    assert len(near) == len(far) == 25
    assert initiation.site_fractions(near, morph).ais == 1.0
    # docs/geometry.md: a nearer reference's lead matters as much
    for reference, lead, ais in (
        (21, 0.6, 0),
        (21, 1.0, 25),
        (9, 0.6, 25),
        (9, 1.5, 3),
    ):
        near = initiation.spike_sites(
            t, x, morph, reference=reference, lead=lead
        )
        f = initiation.site_fractions(near, morph)
        assert (round(f.ais * 25), f.n_spikes) == (ais, 25), (reference, lead)


@pytest.mark.parametrize(
    ("counts", "texts"),
    [
        ((0, 0), []),
        ((1, 0), [SHORT]),
        ((0, 1), [CUT]),
        ((3, 2), [SHORT, CUT]),
    ],
)
def test_one_doubted_spike_is_enough_and_none_is_quiet(
    counts, texts, monkeypatch
):
    monkeypatch.setattr(initiation, "_doubts", lambda *_: counts)
    f, caught = fractions(t_end=20.0, g_e=1.04e8)
    assert f.n_spikes >= 1 and kinds(caught) == texts


def spike(site, **at):
    """A Spike at `site` with the given times ("c5": compartment 5)."""
    times = np.full(multi.LUMPED.n, np.nan)
    for c, when in at.items():
        times[int(c[1:]) - 1] = when
    return initiation.Spike(site, times[site - 1], times)


def test_the_very_start_of_a_window_ends_at_the_edge_exactly():
    edge, at = initiation.EDGE, initiation._at_start
    assert edge == 0.05
    a, b = AIS
    # the rise at 0.05 ms, the window from 0: the difference is the edge
    one = spike(b, **{f"c{a}": 0.25, f"c{b}": edge, f"c{NODES[0]}": 0.5})
    assert one.time - 0.0 == edge
    assert at(one, 0.0, multi.LUMPED)
    assert not at(one, -1e-9, multi.LUMPED)
    assert not at(one, -0.2, multi.LUMPED)  # an AIS site: the edge alone
    assert not at(one, math.nan, multi.LUMPED)


def test_a_node_is_at_the_start_within_its_delay_to_the_next_node():
    at = initiation._at_start
    n1, n2, n3 = NODES[:3]
    slow = spike(n1, **{f"c{n1}": 4.0, f"c{n2}": 4.25, f"c{n3}": 4.5})
    assert at(slow, 3.75, multi.LUMPED)  # 0.25 in, and 0.25 to the next
    assert not at(slow, np.nextafter(3.75, -np.inf), multi.LUMPED)
    quick = spike(n1, **{f"c{n1}": 4.0, f"c{n2}": 4.01})
    assert at(quick, 3.95, multi.LUMPED)  # never less than the edge
    assert not at(quick, 3.9, multi.LUMPED)
    alone = spike(n1, **{f"c{n1}": 4.0})  # the next node has no rise
    assert at(alone, 3.95, multi.LUMPED) and not at(alone, 3.9, multi.LUMPED)
    back = spike(n2, **{f"c{n2}": 4.0, f"c{n3}": 3.5})  # it rose before
    assert at(back, 3.95, multi.LUMPED) and not at(back, 3.9, multi.LUMPED)
    last = spike(NODES[-1], **{f"c{NODES[-1]}": 4.0})
    assert at(last, 3.95, multi.LUMPED) and not at(last, 3.9, multi.LUMPED)


def slow_pair(gap=1.0):
    """Two spikes of a slow axon: the AIS, then a node every 0.04 ms.

    The last node rises 0.85 ms after the AIS, the second spike `gap`
    after the first.
    """
    onsets = [
        {
            **dict.fromkeys(AIS, t0),
            **{c: t0 + 0.05 + 0.04 * k for k, c in enumerate(NODES)},
        }
        for t0 in (5.0, 5.0 + gap)
    ]
    return synthetic(onsets)


def test_the_windows_starts_are_the_detectors():
    t, x = slow_pair()
    spikes = initiation.spike_sites(t, x, lead=0.59)
    (k1, s1, by1), (k2, s2, by2) = initiation._window_starts(
        t, x, multi.LUMPED, spikes, 0.59
    )
    assert (k1, k2) == (0, 1)
    # the lead sets the first: 0.59 ms before the last node's rise at 5.85
    assert by1 and s1 == pytest.approx(5.26, abs=2e-3)
    # the midpoint of the two rises through +60 mV sets the second
    assert not by2 and s2 == pytest.approx(6.358, abs=2e-3)
    wide = initiation._window_starts(t, x, multi.LUMPED, spikes, math.inf)
    assert [by for _, _, by in wide] == [False, False]
    assert wide[0][1] == pytest.approx(5.858 - initiation.REACH, abs=2e-3)
    assert wide[1][1] == s2
    # the detector's own windows: the first node to rise inside each
    assert [s.compartment for s in spikes] == [NODES[6], NODES[8]]
    assert s1 < spikes[0].time == pytest.approx(5.29, abs=2e-3)
    assert s2 < spikes[1].time == pytest.approx(6.37, abs=2e-3)


def test_short_and_cut_are_told_apart_on_known_traces():
    t, x = slow_pair()
    doubts = initiation._doubts
    # 0.59 ms: the first spike's site is a node 0.03 ms into its window,
    # and the widest window finds the AIS: short. The second spike's
    # window starts at the midpoint, after its AIS rose: cut
    spikes = initiation.spike_sites(t, x, lead=0.59)
    assert doubts(t, x, multi.LUMPED, spikes, 0.59) == (1, 1)
    # a lead that covers the 0.85 ms: only the cut one is left
    for lead in (1.0, math.inf):
        spikes = initiation.spike_sites(t, x, lead=lead)
        assert [s.compartment for s in spikes][0] in AIS
        assert doubts(t, x, multi.LUMPED, spikes, lead) == (0, 1)
    # far enough apart, the second window holds its AIS too
    t, x = slow_pair(gap=4.0)
    spikes = initiation.spike_sites(t, x, lead=1.0)
    assert [s.compartment in AIS for s in spikes] == [True, True]
    assert doubts(t, x, multi.LUMPED, spikes, 1.0) == (0, 0)
    # spikes that a lead loses, and the widest window finds, are short
    assert doubts(t, x, multi.LUMPED, spikes[:1], 1.0) == (1, 0)
    assert doubts(t, x, multi.LUMPED, [], 1.0) == (2, 0)
    flat = np.full_like(x, -68.0)  # no spike at all: nothing was lost
    assert doubts(t, flat, multi.LUMPED, [], 1.0) == (0, 0)


@pytest.mark.parametrize(
    ("internode", "kw", "reads"),
    [
        # the 1.5 ms reach: the node is 0.0746 ms into the widest window,
        # the next hop takes 0.0739 ms
        (
            360,
            {"freq": 300.0, "t_end": 10.0},
            {1.5: (0, 1), 1.51: (0, 1), 2.0: (0, 1), math.inf: (0, 1)},
        ),
        # the midpoint to the previous spike: 0.0695 ms against 0.0653 ms
        (
            277.5,
            {"freq": 350.0, "random_in": 7, "t_end": 9.15},
            {0.6: (0, 2), 1.5: (1, 2), 2.0: (1, 2), math.inf: (1, 2)},
        ),
    ],
    ids=["360 um", "277.5 um"],
)
def test_a_node_near_the_widest_windows_start_is_cut_at_every_lead(
    internode, kw, reads
):
    """The fourth review's cases: quiet from lead 1.51 on, and wrong.

    A node site that had not moved, and was more than one hop's delay
    into its window, was let go before the widest window was asked.
    Nearer references find every one of these spikes in the AIS.
    """
    morph = multi.with_axon(internode_length=internode)
    for lead, (ais, n) in reads.items():
        f, caught = fractions(morph, g_e=1.04e8, lead=lead, **kw)
        assert (round(f.ais * f.n_spikes), f.n_spikes) == (ais, n)
        assert CUT in kinds(caught), lead
        assert (SHORT in kinds(caught)) == (lead == 0.6)


def test_a_run_that_ends_inside_its_last_spike_still_warns():
    """The fourth review's case: the last node has no steepest rise yet.

    It rises through +60 mV at 6.2409 ms and the run ends at 6.245 ms.
    The spike was left out of the check, and reported in "other".
    """
    morph = multi.with_axon(internode_length=200)
    kw = {"freq": 200.0, "g_e": 1.04e8}
    for t_end in (6.245, 6.25):
        f, caught = fractions(morph, t_end=t_end, **kw)
        assert (f.n_spikes, f.other) == (1, 1.0)
        assert kinds(caught) == [SHORT]
        f, caught = fractions(morph, t_end=t_end, lead=0.8, **kw)
        assert (f.n_spikes, f.ais, caught) == (1, 1.0, [])


def test_a_spike_without_a_rise_at_the_last_node_has_its_window():
    # two spikes of a slow axon; the second as a run would give it that
    # ends before the last node's slope has its peak
    t, x = slow_pair(gap=4.0)
    spikes = initiation.spike_sites(t, x, lead=0.59)
    last = NODES[-1] - 1
    times = spikes[1].times.copy()
    times[last] = np.nan
    cut_short = [
        spikes[0],
        initiation.Spike(spikes[1].compartment, spikes[1].time, times),
    ]
    whole = initiation._window_starts(t, x, multi.LUMPED, spikes, 0.59)
    part = initiation._window_starts(t, x, multi.LUMPED, cut_short, 0.59)
    assert part[0] == whole[0]
    # found by its site's time; its window is counted from the last
    # node's rise through +60 mV, here 0.008 ms after the steepest rise
    v = x[:, last]
    cross = initiation._crossings(t, v, v[0] + initiation.RISE)
    assert (part[1][0], part[1][2]) == (whole[1][0], whole[1][2]) == (1, True)
    assert part[1][1] == cross[1] - 0.59
    assert 0 < part[1][1] - whole[1][1] < 0.02
    # and it is doubted as the whole spike is
    doubts = initiation._doubts
    assert doubts(t, x, multi.LUMPED, cut_short, 0.59) == (2, 0)
    assert doubts(t, x, multi.LUMPED, spikes, 0.59) == (2, 0)


def test_the_ais_before_node_1_may_lead_by_more_hops():
    led, hops = initiation._ais_led, initiation.AIS_HOPS
    assert hops == 9.0
    a, b = AIS
    n1, n2, n3 = NODES[:3]
    late = {f"c{n1}": 5.0, f"c{n2}": 5.125}  # a hop of 0.125 ms

    def both(site, narrow, wide_site, **wide):
        return spike(site, **narrow), spike(wide_site, **wide), multi.LUMPED

    # the last AIS compartment leads node 1 by 9 hops: 1.125 ms
    for lag, said in ((1.125, True), (1.126, False), (0.5, True)):
        wide = {f"c{b}": 5.0 - lag, **late}
        assert led(*both(n1, late, b, **wide)) is said
    wide = {f"c{b}": 4.5, **late}
    # not if the given read had that rise, or the AIS did not lead
    assert not led(*both(n1, {f"c{b}": 4.5, **late}, b, **wide))
    assert not led(*both(n1, late, b, **{f"c{b}": 5.0, **late}))
    assert not led(*both(n1, late, b, **{f"c{b}": 5.5, **late}))
    # only for node 1, and only if the widest read names the AIS
    assert not led(*both(n1, late, n1, **wide))
    two = {f"c{n2}": 5.125, f"c{n3}": 5.25}
    assert not led(*both(n2, two, b, **{f"c{b}": 4.5, **late, **two}))
    # node 2 without a rise, or before node 1: no hop to measure by
    alone = {f"c{n1}": 5.0}
    assert not led(*both(n1, alone, b, **{f"c{b}": 4.5, **alone}))
    back = {f"c{n1}": 5.0, f"c{n2}": 4.9}
    assert not led(*both(n1, back, b, **{f"c{b}": 4.5, **back}))


A = multi.with_axon
STRONG = {"freq": 200.0, "g_e": 1.04e8, "t_end": 40.0}
# (axon, input, spikes, (from, to)): nearer references give every one of
# these spikes to the AIS. At the lead `from` some are named at a node, at
# `to` none. The lead at which the last one reaches the AIS was found to
# 0.001 ms on one machine, and other machines put it elsewhere (their
# solver steps differ), so no single lead is pinned: every lead from
# `from` to `to` in steps of 0.001 ms is read.
EDGES = {
    # the second review: at 0.795 one start was wrong, in silence. The
    # widest window finds that spike's AIS rise at its very start
    "151 um at 600 Hz": (
        A(internode_length=151),
        {"freq": 600.0, "g_e": 1.04e8, "t_end": 40.0},
        13,
        (0.74, 0.84),
    ),
    # the third review: quiet at 1.036 with 7 of 8. Node 1 was named
    # 0.0538 ms into its window, and the delay to node 2 is 0.0534 ms
    "250 um": (A(internode_length=250), STRONG, 8, (1.0, 1.07)),
    "310 um": (A(internode_length=310), STRONG, 8, (1.27, 1.36)),
    # the fifth review, caught by the AIS rule. The first internode 2.5
    # times as long: 3.75 to 4.64 hop delays
    "unequal internodes": (
        A(internode_length=140, internode_scale=np.r_[2.5, np.ones(20)]),
        {"freq": 200.0, "g_e": 1.04e8, "t_end": 20.0},
        3,
        (0.57, 0.64),
    ),
    "strong input": (
        A(internode_length=230),
        {"freq": 650.0, "g_e": 1.04e8, "random_in": 73, "t_end": 30.0},
        2,
        (1.04, 1.11),
    ),
    "a later AIS": (
        A(internode_length=150, ais_start=8),
        {"freq": 550.0, "g_e": 2.6e7, "random_in": 17, "t_end": 30.0},
        3,
        (0.68, 0.86),
    ),
    "a short AIS": (A(ais_length=5), STRONG, 8, (0.39, 0.46)),
}


LEAD_PARTS = 3  # the leads are shared out: each test stays short


def leads_across(lo, hi):
    """Every lead from lo to hi in steps of 0.001 ms."""
    return [
        round(lo + 0.001 * k, 3) for k in range(round((hi - lo) / 0.001) + 1)
    ]


@pytest.mark.parametrize("part", range(LEAD_PARTS))
@pytest.mark.parametrize("case", EDGES.values(), ids=EDGES)
def test_no_lead_lies_between_a_wrong_count_and_its_warning(case, part):
    """Across the change: fewer AIS starts than there are warn, all do not.

    The reviews found leads just below the change that were wrong in
    silence. Wherever the change falls on this machine, each lead on
    either side of it is read: every third lead by each part.
    """
    morph, kw, n, (lo, hi) = case
    run = run_of(morph, **kw)
    for lead in leads_across(lo, hi)[part::LEAD_PARTS]:
        ais, found, said = read(run, lead)
        assert found == n, lead
        assert said == ([SHORT] if ais < n else []), (lead, ais)


@pytest.mark.parametrize("case", EDGES.values(), ids=EDGES)
def test_the_function_warns_as_the_reads_across_the_change(case):
    """The ends of the leads above, and the change as this machine has it."""
    morph, kw, n, (lo, hi) = case
    run = run_of(morph, **kw)
    leads = leads_across(lo, hi)
    top = len(leads) - 1
    got = {k: read(run, leads[k]) for k in (0, top)}
    assert got[0][0] < n == got[top][0]
    # the function itself says the same at both ends, and on either side
    # of the change as this machine has it: the last lead with too few
    # AIS starts, where it must warn, and the next, where it must not.
    # Read from the top down, the first lead with too few is the last
    last = top
    while got[last][0] >= n:  # (ends at the first lead at the latest)
        last -= 1
        got[last] = read(run, leads[last])
    assert got[last][2] == [SHORT] and got[last + 1][::2] == (n, [])
    for k in (0, last, last + 1, top):
        ais, _, said = got[k]
        f, caught = fractions(morph, lead=leads[k], **kw)
        assert (round(f.ais * n), f.n_spikes, kinds(caught)) == (ais, n, said)


# LIMITS. These reads are wrong by nearer references, or differ from a
# longer lead, and give no warning. docs/geometry.md and ShortLeadWarning's
# docstring state them: when a change makes one of these warn, or changes
# its numbers, change those texts too. Each lead here is 0.01 ms or more
# from the nearest change of its count or of its warning, as measured on
# Windows, Linux and macOS (the leads of the changes differ between them).
SILENT_TODAY = {
    "weak input, 135 um": (
        A(internode_length=135),
        {"freq": 450.0, "t_end": 40.0},
        {
            0.62: (2, 5, True),
            0.75: (3, 5, False),
            0.822: (4, 5, False),
            0.9: (5, 5, False),
        },
    ),
    "weak input, 135 um, 300 Hz": (
        A(internode_length=135),
        {"freq": 300.0, "random_in": 1, "t_end": 40.0},
        {0.5: (0, 9, True), 0.7: (8, 9, False), 1.0: (9, 9, False)},
    ),
    # references 9, 13 and 17 give 15 of 15
    "a node at many leads": (
        A(internode_length=165),
        {"freq": 450.0, "g_e": 1.04e8, "random_in": 1, "t_end": 40.0},
        {
            0.65: (0, 15, True),
            0.9: (14, 15, False),
            2.0: (14, 15, False),
            math.inf: (14, 15, False),
        },
    ),
    "a short AIS": (
        A(ais_length=10),
        {"t_end": 40.0},
        {
            0.2: (0, 7, True),
            0.45: (4, 7, False),
            0.55: (5, 7, False),
            1.0: (7, 7, False),
        },
    ),
    "an EPSP's peak, default cell": (
        multi.LUMPED,
        {"freq": 450.0, "g_e": 1.04e8, "t_end": 30.0},
        {0.6: (9, 10, False), 0.8: (10, 10, False)},
    ),
    # references 9, 13 and 17 give 3 of 3
    "unequal internodes": (
        A(internode_length=80, internode_scale=np.r_[5.0, np.ones(20)]),
        {"freq": 200.0, "g_e": 1.04e8, "t_end": 20.0},
        {0.38: (0, 3, False), 0.45: (3, 3, False), math.inf: (3, 3, False)},
    ),
    # references 10, 14 and 18 give 6 of 6
    "a later, shorter AIS": (
        A(ais_length=16, ais_start=2),
        {"freq": 475.0, "g_e": 1.04e8, "random_in": 31, "t_end": 16.75},
        {0.58: (5, 6, False), 0.65: (6, 6, False)},
    ),
    # references 9, 13 and 17 give 2 of 2
    "a high rate": (
        A(internode_length=151, ais_length=24),
        {"freq": 650.0, "g_e": 1.04e8, "random_in": 73, "t_end": 9.4},
        {0.96: (1, 2, False), 1.03: (2, 2, False)},
    ),
    # references 7, 11 and 15 give 32 of 32: a longer lead does not settle it
    "the default cell, unchanged by a longer lead": (
        multi.LUMPED,
        {"freq": 550.0, "g_e": 4e7},
        {
            0.55: (27, 32, True),
            0.9: (31, 32, False),
            math.inf: (31, 32, False),
        },
    ),
}


@pytest.mark.parametrize("case", SILENT_TODAY.values(), ids=SILENT_TODAY)
def test_what_the_warning_does_not_see(case):
    morph, kw, reads = case
    for lead, (ais, n, warns) in reads.items():
        f, caught = fractions(morph, lead=lead, **kw)
        assert (round(f.ais * f.n_spikes), f.n_spikes) == (ais, n), lead
        assert bool(caught) is warns, lead


def public_reading(
    morph, reference, lead, freq, g_e, random_in=1396, t_end=100.0
):
    """A nearer reference, read as docs/geometry.md says: public calls only."""
    syn = msoaxon.SynParams(
        t_end=t_end, syn_freq=freq, gE=g_e, random_in=random_in
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, x = msoaxon.run(
            Multi(morph=morph), "Synaptic", 5.0, t_end, 0.0, t_end, syn=syn
        )
    spikes = initiation.spike_sites(t, x, morph, reference=reference, lead=lead)
    f = initiation.site_fractions(spikes, morph)
    return round(f.ais * f.n_spikes), f.n_spikes


def test_fractions_that_no_longer_change_can_differ_from_nearer_references():
    """The default cell at 550 Hz, g_e=4e7: 31 of 32 from lead 0.9 to inf.

    No warning, and the fractions no longer change with the lead. The
    references the docs name give 32 of 32, by the public route they give.
    """
    kw = {"freq": 550.0, "g_e": 4e7}
    for lead in (1.0, 1.2):
        f, caught = fractions(lead=lead, **kw)
        assert (round(f.ais * f.n_spikes), f.n_spikes, caught) == (31, 32, [])
    for reference in (7, 11, 15):
        assert multi.LUMPED.labels[reference - 1] == "node"
        for lead in (0.6, 1.0):
            assert public_reading(multi.LUMPED, reference, lead, **kw) == (
                32,
                32,
            )


def test_the_public_route_reads_the_run_that_initiation_fractions_reads():
    """Unequal internodes: 0 of 3 at lead=0.38 in silence, references 3 of 3."""
    morph = A(internode_length=80, internode_scale=np.r_[5.0, np.ones(20)])
    kw = {"freq": 200.0, "g_e": 1.04e8, "t_end": 20.0}
    f, caught = fractions(morph, lead=0.38, **kw)
    last = max(i + 1 for i, label in enumerate(morph.labels) if label == "node")
    assert (
        public_reading(morph, last, 0.38, **kw)
        == (0, 3)
        == (round(f.ais * 3), f.n_spikes)
    )
    assert caught == []
    for reference in (9, 13, 17):
        assert morph.labels[reference - 1] == "node"
        for lead in (0.6, 1.0):
            assert public_reading(morph, reference, lead, **kw) == (3, 3)


def test_the_short_message_does_not_say_that_settled_fractions_are_right():
    _, caught = fractions(A(internode_length=150))
    (text,) = (str(w.message) for w in caught)
    assert SHORT in text and "do not establish that the sites are right" in text
    assert "initiation.spike_sites and a nearer reference" in text
    assert "to see that" not in text and "to be sure" not in text.lower()


def test_a_default_cell_can_warn_where_nearer_references_agree():
    """With the default lead: 600 Hz and g_e=3e7 give 1 of 4 to the AIS.

    References 7, 11 and 15 give 3 of 4 at leads 0.6 and 1.0. In the
    third spike the AIS leads node 1 by 0.18 ms, 8 hop delays.
    """
    f, caught = fractions(freq=600.0, g_e=3e7)
    assert (f.n_spikes, f.ais) == (4, 0.25) and kinds(caught) == [SHORT]
    t, x, morph, _ = sustained(syn_freq=600.0, gE=3e7)
    for reference in (7, 11, 15):
        near = initiation.spike_sites(t, x, morph, reference=reference)
        assert initiation.site_fractions(near, morph).ais == 0.75
    f, caught = fractions(freq=600.0, g_e=3e7, lead=1.0)
    assert (f.ais, caught) == (0.75, [])


def test_a_spike_is_followed_up_the_axon_in_the_widest_read():
    came, hops = initiation._travelled_from, initiation.HOPS
    assert hops == 3.0
    a, b = AIS
    n1, n2, n3 = NODES[:3]

    def both(narrow, **wide):
        return spike(n2, **narrow), spike(a, **wide), multi.LUMPED

    late = {f"c{n2}": 5.0, f"c{n3}": 5.125}  # the given lead read these
    # node 1 and the AIS rose before the window, a hop of 0.125 ms apart
    wide = {f"c{b}": 4.75, f"c{n1}": 4.875, **late}
    assert came(*both(late, **wide)) == b
    # as far as the pace holds: HOPS times the hop before, and no more
    for lag, site in ((0.375, b), (0.376, n1), (2.0, n1)):
        far = {f"c{b}": 4.875 - lag, f"c{n1}": 4.875, **late}
        assert came(*both(late, **far)) == site
    # a compartment without a rise is passed over
    assert came(*both(late, **{f"c{b}": 4.75, **late})) == b
    assert came(*both(late, **{f"c{b}": 4.5, **late})) == n2
    # a rise that the given lead read too was judged there: no step
    seen = {f"c{n1}": 4.875, **late}
    assert came(*both(seen, **wide)) == n2
    assert came(*both({f"c{n1}": 4.9375, **late}, **wide)) == b  # another rise
    # up the axon nothing rose first, or nothing rose after the site
    assert came(*both(late, **{f"c{n1}": 5.0625, **late})) == n2
    assert came(*both(late, **{f"c{n1}": 5.0, **late})) == n2
    alone = {f"c{n2}": 5.0}
    assert came(*both(alone, **{f"c{n1}": 4.875, **alone})) == n2
    assert (
        came(spike(n2, **late), spike(a, **{f"c{a}": 4.0}), multi.LUMPED) == n2
    )


@pytest.mark.parametrize(
    ("morph", "kw", "ais", "wider"),
    [
        # a compartment that follows the soma is not a site: the given
        # window read the AIS's rise and did not take it
        (multi.with_dendrites(), {"g_e": 8e6, "random_in": 7}, 17, 19),
        # a known limit, in docs/geometry.md: 3 of 14 starts change
        # between the leads, and neither read is known to be right
        (
            multi.with_axon(internode_length=150),
            {"freq": 200.0, "g_e": 5e6},
            11,
            14,
        ),
    ],
    ids=["dendrites", "150 um"],
)
def test_with_weak_input_a_wider_window_names_more_ais_starts_in_silence(
    morph, kw, ais, wider
):
    f, caught = fractions(morph, **kw)
    assert (round(f.ais * f.n_spikes), caught) == (ais, [])
    f, caught = fractions(morph, lead=1.5, **kw)
    assert (round(f.ais * f.n_spikes), caught) == (wider, [])


def test_a_first_spike_at_the_start_of_the_trace_is_doubted_too():
    # the AIS rises 0.01 ms into the trace, the last node 0.85 ms later:
    # the widest window starts with the trace, so the AIS is at its edge
    onsets = {
        **dict.fromkeys(AIS, 0.01),
        **{c: 0.06 + 0.04 * k for k, c in enumerate(NODES)},
    }
    t, x = synthetic([onsets])
    spikes = initiation.spike_sites(t, x, lead=0.59)
    assert [s.compartment in NODES for s in spikes] == [True]
    (wide,) = initiation.spike_sites(t, x, lead=math.inf)
    assert wide.compartment in AIS
    assert initiation._at_start(wide, t[0], multi.LUMPED)
    # the run may have begun inside the spike: no lead settles its start
    assert initiation._doubts(t, x, multi.LUMPED, spikes, 0.59) == (0, 1)
    assert initiation._doubts(t, x, multi.LUMPED, [wide], math.inf) == (0, 0)


def test_a_lead_that_loses_every_spike_warns_and_silence_does_not():
    # lead=0: the search starts at the last node's rise (it can extend
    # LAG after it), so spikes are lost: all four on three of the five
    # platforms measured, three of four on the others. The default lead
    # finds four, all in the AIS
    kw = {"t_end": 20.0, "g_e": 1.04e8}
    f, caught = fractions(**kw)
    assert (f.n_spikes, f.ais, caught) == (4, 1.0, [])
    f, caught = fractions(lead=0.0, **kw)
    assert f.n_spikes < 4 and f.ais != 1.0 and kinds(caught) == [SHORT]
    text = str(caught[0].message)
    assert "lead=0.0 ms" in text and "finds spikes that this one loses" in text
    # a trace without a spike stays quiet, at any lead
    for lead in (0.0, 0.6):
        f, caught = fractions(lead=lead, t_end=20.0, g_e=1e3)
        assert (f.n_spikes, caught) == (0, [])


def test_a_tight_window_with_the_same_site_is_not_doubted():
    # the AIS leads the last node by 0.42 ms: at lead 0.43 it is 0.01 ms
    # into the window, and no wider window names another group
    t, x = synthetic([chain(AIS[1], 8.0)])
    spikes = initiation.spike_sites(t, x, lead=0.43)
    ((_, start, by_lead),) = initiation._window_starts(
        t, x, multi.LUMPED, spikes, 0.43
    )
    assert by_lead and spikes[0].compartment == AIS[1]
    assert initiation._at_start(spikes[0], start, multi.LUMPED)
    assert initiation._doubts(t, x, multi.LUMPED, spikes, 0.43) == (0, 0)


def _fractions_task(internode):
    morph = multi.with_axon(internode_length=internode)
    return initiation.initiation_fractions(Multi(morph=morph), t_end=40.0).ais


def test_the_warning_is_exported_and_reaches_pool_workers():
    assert "ShortLeadWarning" in msoaxon.__all__
    assert msoaxon.ShortLeadWarning in _parallel._OURS


@pytest.mark.parametrize("workers", [1, 2])
def test_as_an_error_it_fails_its_own_row_of_a_batch_only(workers):
    """It was not in the pool's list: with two workers the batch raised."""
    cells = [Multi(), Multi(morph=multi.with_axon(internode_length=200))]
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.ShortLeadWarning)
        good, bad = msoaxon.batch(
            initiation.initiation_fractions, cells, workers=workers, t_end=40.0
        )
    assert good["error"] is None and good["n_spikes"] >= 5
    assert "ShortLeadWarning" in bad["error"] and SHORT in bad["error"]


@pytest.mark.parametrize("workers", [1, 2])
def test_from_a_pool_it_is_issued_once_in_the_parent(workers):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        got = _parallel.map_tasks(
            _fractions_task, [200, 200, 100], workers=workers
        )
    assert len(got) == 3
    ours = [w for w in caught if w.category is msoaxon.ShortLeadWarning]
    assert kinds(ours) == [SHORT] and ours[0].filename == __file__


def test_the_warning_prints_the_lead_in_full():
    """The fifth review's case: the lead as printed was another read.

    There a lead of 1.0368065844364467 warned, and 1.03681, as "%g"
    prints it, was a read of another count without a warning. The text
    gives the lead's repr, which is that float and no other.
    """
    morph = multi.with_axon(internode_length=250)
    lead = 1.0168065844364467  # some starts at node 1, on any machine
    assert f"{lead:g}" == "1.01681" != repr(lead)
    f, (one,) = fractions(morph, lead=lead, **STRONG)
    assert f.ais < 1.0 and kinds([one]) == [SHORT]
    assert "lead=1.0168065844364467 ms" in str(one.message)
    assert float(str(one.message).split("lead=")[1].split(" ms")[0]) == lead
    assert "lead=inf ms" in initiation._doubt_text(math.inf, 1, 0)
    assert "lead=0.1 ms" in initiation._doubt_text(0.1, 1, 0)


@pytest.mark.parametrize("nan", ["NaN", "sNaN"])
def test_a_decimal_nan_is_a_value_error_in_both_functions(nan, monkeypatch):
    monkeypatch.setattr(multi, "mso_axon", None)  # refused before the run
    lead = decimal.Decimal(nan)
    said = "lead must be a number|signaling NaN"  # float()'s own words
    with pytest.raises(ValueError, match=said):
        initiation.initiation_fractions(Multi(), lead=lead)
    t, x = synthetic([chain(AIS[1], 8.0)])
    with pytest.raises(ValueError, match=said):
        initiation.spike_sites(t, x, lead=lead)


def test_a_lead_too_large_for_a_float_is_not_taken_for_inf():
    with pytest.raises(ValueError, match="fits a float"):
        initiation._lead(10**400)
    for lead in (math.inf, np.float64("inf")):
        assert initiation._lead(lead) == math.inf
    # a Decimal is no plain number (#431), whatever it holds
    for lead in (decimal.Decimal("1e999"), decimal.Decimal("Infinity")):
        with pytest.raises(TypeError, match="^lead must be a number"):
            initiation._lead(lead)


@pytest.mark.parametrize(
    "lead",
    [-0.1, float("nan"), 10**400, "0.6", None, decimal.Decimal("1e999")],
)
def test_a_bad_lead_is_refused_before_the_run(lead, monkeypatch):
    monkeypatch.setattr(multi, "mso_axon", None)  # a run would fail on it
    with pytest.raises(ValueError, match="lead"):
        initiation.initiation_fractions(Multi(), lead=lead)
    t, x = synthetic([chain(AIS[1], 8.0)])
    with pytest.raises(ValueError, match="lead"):
        initiation.spike_sites(t, x, lead=lead)


def test_a_lead_that_is_no_plain_number_is_refused_by_name(monkeypatch):
    # since #431 a Decimal is refused: float(...) of it is what to pass
    monkeypatch.setattr(multi, "mso_axon", None)  # a run would fail on it
    lead = decimal.Decimal("0.6")
    said = r"^lead must be a number.*Pass float\(\.\.\.\) of it"
    with pytest.raises(TypeError, match=said):
        initiation.initiation_fractions(Multi(), lead=lead)
    t, x = synthetic([chain(AIS[1], 8.0)])
    with pytest.raises(TypeError, match=said):
        initiation.spike_sites(t, x, lead=lead)


@pytest.mark.parametrize("lead", [np.float32(0.6), np.array(0.6), 10**30])
def test_a_lead_of_another_number_type_is_its_float(lead):
    kw = {"t_end": 20.0, "g_e": 1.04e8}
    want = initiation.initiation_fractions(Multi(), lead=float(lead), **kw)
    assert want.n_spikes >= 1
    assert initiation.initiation_fractions(Multi(), lead=lead, **kw) == want


def test_an_ais_start_at_a_cut_windows_edge_is_not_doubted():
    # 150 um at 600 Hz: four AIS starts are at the midpoint to the spike
    # before. Nothing earlier could be named, so they do not warn
    morph = multi.with_axon(internode_length=150)
    t, x, _, _ = sustained(morph, syn_freq=600.0, gE=1.04e8)
    spikes = initiation.spike_sites(t, x, morph, lead=1.5)
    starts = initiation._window_starts(t, x, morph, spikes, 1.5)
    at_cut = [
        s.compartment
        for s, (_, start, by_lead) in zip(spikes, starts, strict=True)
        if not by_lead and initiation._at_start(s, start, morph)
    ]
    assert len(at_cut) == 4 and set(at_cut) <= set(AIS)
    f, caught = fractions(morph, freq=600.0, g_e=1.04e8, lead=1.5)
    assert (f.n_spikes, f.ais) == (41, 1.0) and not caught
