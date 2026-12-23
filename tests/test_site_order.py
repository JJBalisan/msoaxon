"""spike_probability with two input sites keeps each EPSG at its own (#443).

The earlier EPSG was always at input_node, whatever the sign of the
delay, and jitter exchanged the sites in about half of the trials near
delay 0. For one site that made no difference. For mirror-image sites and
float64 delays it made none beyond rounding (a trial within about 1e-10 nS
of its threshold can fall the other way now). For other sites it did. A
delay of a narrower type at two different sites is read in double
precision now, which moves its result at mirror-image sites too.
"""

import numpy as np
import pytest

from msoaxon import Multi, Two, coincidence, multi, synaptic

CELL = Multi(morph=multi.with_dendrites())
# the far end of one dendrite and the near end of the other: no mirror images
SITES = {"input_node": 50, "input_node2": 51}
SOURCE = synaptic.PairSource(node=50, node2=51)
NO_NOISE = {"n_trials": 1, "amp_cv": 0.0, "jitter": 0.0, "workers": 1}


def test_a_negative_delay_is_not_the_positive_one():
    """The thresholds are 72.7 nS at -0.2 ms and 57.9 at +0.2: 65 is between."""
    got = coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, **SITES, **NO_NOISE
    )
    assert got.tolist() == [0.0, 1.0]  # was [1, 1]
    same = coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, events=SOURCE, **NO_NOISE
    )
    assert np.array_equal(got, same)


@pytest.mark.parametrize("delay", [-0.2, 0.2])
def test_it_agrees_with_the_threshold_at_that_delay(delay):
    th = coincidence.coincident_threshold(CELL, delay, **SITES, rel_tol=1e-3)
    assert th == pytest.approx(72.7 if delay < 0 else 57.9, rel=2e-3)
    for factor, spikes in ((0.99, 0.0), (1.01, 1.0)):
        got = coincidence.spike_probability(
            CELL, [delay], factor * th, **SITES, **NO_NOISE
        )
        assert got.tolist() == [spikes]


def test_exchanged_sites_mirror_the_delay():
    there = coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, input_node=51, input_node2=50, **NO_NOISE
    )
    assert there.tolist() == [1.0, 0.0]


def test_jitter_that_changes_the_order_keeps_the_sites():
    """The draws are the PairSource's, in its order: the same trials."""
    kw = {"n_trials": 40, "jitter": 0.15, "seed": 3, "workers": 1}
    delays = [-0.2, 0.0, 0.2]
    got = coincidence.spike_probability(CELL, delays, 65.0, **SITES, **kw)
    same = coincidence.spike_probability(
        CELL, delays, 65.0, events=SOURCE, **kw
    )
    assert np.array_equal(got, same)
    assert 0 < got[0] < got[2] < 1  # the later delay needs less


@pytest.fixture
def runs(monkeypatch):
    """Stands in for the runs; returns each one's (site, start, delay)."""
    seen = []

    def respond(
        _model, _amp, delay, _node, _v0, _tau, site, _kw, start=5.0, **kw
    ):
        if kw.get("search"):
            return None  # each trial is then run alone
        seen.append((site, start, round(delay, 9)))
        return site[1] == 50, 0.0

    monkeypatch.setattr(coincidence, "_respond", respond)
    return seen


def chunk(site, trials):
    run = (3, -68.0, synaptic.EPSG_TAU, site, {}, 10.0)
    return coincidence._trial_chunk(("multi", trials, *run))


def test_a_chunk_runs_each_order_with_its_own_sites(runs):
    there, back = ("EPSGbilateral", 50, 51), ("EPSGbilateral", 51, 50)
    trials = [
        (1.0, 5.0, 5.2),
        (1.0, 5.2, 5.0),
        (1.0, 5.1, 5.1),
        (1.0, 4.9, 4.8),
    ]
    hits = chunk(there, trials)
    # in the trials' order, whichever call ran them
    assert hits == [True, False, True, False]
    assert sorted(runs) == sorted(
        [
            (there, 5.0, 0.2),
            (back, 5.0, 0.2),
            (there, 5.1, 0.0),
            (back, 4.8, 0.1),
        ]
    )
    assert hits == [
        coincidence._trial(
            ("multi", *t, 3, -68.0, synaptic.EPSG_TAU, there, {}, 10.0)
        )
        for t in trials
    ]


@pytest.mark.parametrize(
    "site", [("EPSGpair", 1, None), ("EPSGbilateral", 50, 50)]
)
def test_one_site_is_run_as_before(runs, site):
    chunk(site, [(1.0, 5.0, 5.2), (1.0, 5.2, 5.0)])
    assert runs == [(site, 5.0, 0.2), (site, 5.0, 0.2)]


def test_two_orders_are_two_native_calls(monkeypatch):
    calls = []
    real = coincidence._respond

    def spy(*args, **kw):
        if kw.get("search") == "pairs":
            calls.append(args[6])
        return real(*args, **kw)

    monkeypatch.setattr(coincidence, "_respond", spy)
    kw = {"amp_cv": 0.0, "jitter": 0.0, "workers": 1}
    coincidence.spike_probability(CELL, [0.2], 65.0, n_trials=3, **SITES, **kw)
    assert calls == [("EPSGbilateral", 50, 51)]
    calls.clear()
    coincidence.spike_probability(
        CELL, [-0.2, 0.2], 65.0, n_trials=1, **SITES, **kw
    )
    assert calls == [("EPSGbilateral", 50, 51), ("EPSGbilateral", 51, 50)]
    calls.clear()
    coincidence.spike_probability(Two(), [-0.2, 0.2], 50.0, n_trials=1, **kw)
    assert calls == [("EPSGpair", 1, None)]


# --- the order by value, whatever the delays' type (review of #454) ----------

MIRROR = {"input_node": 46, "input_node2": 51}


@pytest.mark.parametrize(
    ("delays", "want"),
    [
        (np.array([-0.2, 0.2]), [0.0, 1.0]),
        (np.array([0.2]), [1.0]),  # was [0]: no trial was run at all
        ([0.2, np.float64(0.2), 0.2], [1.0, 1.0, 1.0]),
        ([np.float64(-0.2), -0.2, np.float32(0.2)], [0.0, 0.0, 1.0]),
        ((-0.2, 0.2), [0.0, 1.0]),
    ],
)
def test_numpy_delays_are_the_delays_of_a_list(delays, want):
    """A NumPy bool is neither True nor False itself: compare by value."""
    got = coincidence.spike_probability(CELL, delays, 65.0, **SITES, **NO_NOISE)
    assert got.tolist() == want


@pytest.mark.parametrize("amplitude", [50.0, 56.0])
def test_mirror_sites_take_numpy_delays_too(amplitude):
    """46 and 51: 52.99 nS at +-0.2 ms and 46.26 at 0."""
    delays = [-0.2, 0.0, 0.2]
    want = [0.0, 1.0, 0.0] if amplitude < 52.0 else [1.0, 1.0, 1.0]
    for given in (delays, np.array(delays), [np.float64(d) for d in delays]):
        got = coincidence.spike_probability(
            CELL, given, amplitude, **MIRROR, **NO_NOISE
        )
        assert got.tolist() == want


def test_a_seeded_call_does_not_depend_on_the_delays_type():
    kw = {"n_trials": 20, "jitter": 0.15, "seed": 3, "workers": 1}
    delays = [-0.2, 0.0, 0.2]
    want = coincidence.spike_probability(CELL, delays, 65.0, **SITES, **kw)
    got = coincidence.spike_probability(
        CELL, np.array(delays), 65.0, **SITES, **kw
    )
    assert np.array_equal(got, want)
    assert 0 < want[0] < 1


def test_a_chunk_runs_every_trial_whatever_its_numbers_are(runs):
    there, back = ("EPSGbilateral", 50, 51), ("EPSGbilateral", 51, 50)
    five, later = np.float64(5.0), np.float64(5.2)
    trials = [(1.0, five, later), (1.0, later, five), (1.0, 5.0, later)]
    assert chunk(there, trials) == [True, False, True]
    assert len(runs) == len(trials)
    assert [site for site, _, _ in runs] == [there, there, back]


@pytest.mark.parametrize(
    "delays", [[0.2], [-0.2], np.array([-0.2]), [-0.2, 0.2]]
)
def test_a_wrong_site_is_named_as_the_caller_gave_it(delays):
    """The exchanged run would call input_node2 the input_node."""
    with pytest.raises(ValueError, match="input_node2 in 1..45, got 99"):
        coincidence.spike_probability(
            Multi(), delays, 40.0, input_node2=99, **NO_NOISE
        )
    with pytest.raises(ValueError, match=r"input_node must be 1..45 .*got 99"):
        coincidence.spike_probability(
            Multi(), delays, 40.0, input_node=99, input_node2=2, **NO_NOISE
        )


@pytest.mark.parametrize("delays", [[0.2], [-0.2], np.array([0.2, -0.2])])
def test_two_refuses_a_second_site_at_any_delay(delays):
    with pytest.raises(ValueError, match="multi-compartment model"):
        coincidence.spike_probability(
            Two(), delays, 50.0, input_node2=2, **NO_NOISE
        )


def test_another_error_of_the_exchanged_run_stays_its_own(monkeypatch):
    def ordered(_model, _trials, run):
        if run[3][1] == 51:
            raise ValueError("the exchanged run's own")
        return [True]

    monkeypatch.setattr(coincidence, "_ordered_trials", ordered)
    with pytest.raises(ValueError, match="the exchanged run's own"):
        chunk(("EPSGbilateral", 50, 51), [(1.0, 5.2, 5.0)])


# --- narrow NumPy delays (second review of #454) -----------------------------

NARROW = [
    (np.float32, 1e-7, 55.520789),
    (np.float16, 0.001, 55.52),
]


@pytest.mark.parametrize(("kind", "jitter", "amplitude"), NARROW)
def test_a_narrow_delay_keeps_each_epsg_at_its_site(kind, jitter, amplitude):
    """In float32, 5.0 is not before 5.00000003: Rust compares doubles."""
    kw = {"n_trials": 1, "amp_cv": 0, "jitter": jitter, "seed": 7, "workers": 1}
    want = coincidence.spike_probability(CELL, [0.0], amplitude, **SITES, **kw)
    assert want.tolist() == [0.0]
    back = coincidence.spike_probability(
        CELL, [0.0], amplitude, input_node=51, input_node2=50, **kw
    )
    assert back.tolist() == [1.0]  # so the sites decide this trial
    for delays in (
        np.array([0], dtype=kind),
        [kind(0)],
        np.array([-0.0], kind),
    ):
        got = coincidence.spike_probability(
            CELL, delays, amplitude, **SITES, **kw
        )
        assert got.tolist() == [0.0]
    by_source = coincidence.spike_probability(
        CELL, np.array([0], dtype=kind), amplitude, events=SOURCE, **kw
    )
    assert by_source.tolist() == [0.0]


def test_the_run_gets_the_onsets_that_chose_its_sites(monkeypatch):
    """Narrow onsets become doubles once, for the order and for the run."""
    seen = []

    def ordered(_model, trials, run):
        seen.append((run[3], trials))
        return [True] * len(trials)

    monkeypatch.setattr(coincidence, "_ordered_trials", ordered)
    there, back = ("EPSGbilateral", 50, 51), ("EPSGbilateral", 51, 50)
    early, late = 5.0, 5.0000000298745535
    trials = [(1.0, late, np.float32(early)), (1.0, np.float32(late), early)]
    assert np.float32(late) == np.float32(early)  # the trap
    chunk(there, trials)
    assert seen == [
        (there, [(1.0, float(np.float32(late)), early)]),
        (back, [(1.0, late, early)]),
    ]
    assert all(type(t) is float for _, ts in seen for _, *on in ts for t in on)


def test_one_site_passes_its_trials_on_untouched(monkeypatch):
    """One site's arithmetic is as before #443, for narrow delays too."""
    seen = []

    def ordered(_model, trials, _run):
        seen.append(trials)
        return [True] * len(trials)

    monkeypatch.setattr(coincidence, "_ordered_trials", ordered)
    trials = [(1.0, 5.1, np.float32(5.0))]
    for site in (("EPSGpair", 1, None), ("EPSGbilateral", 3, 3)):
        chunk(site, trials)
    assert seen[0] is trials
    assert seen[1] is trials


def test_a_narrow_positive_delay_at_mirror_sites_is_read_in_double():
    """float16(0.2) is 0.19995: its threshold is 52.981 nS, not 52.925.

    Before #443 the delay was added to the onset in float16, which rounded
    the onset; 52.95 nS fired there. The pair as events never did.
    """
    mirror = {"input_node": 46, "input_node2": 51}
    narrow = np.array([0.2], dtype=np.float16)
    got = coincidence.spike_probability(
        CELL, narrow, 52.95, **mirror, **NO_NOISE
    )
    assert got.tolist() == [0.0]  # was [1]
    wide = coincidence.spike_probability(
        CELL, [float(narrow[0])], 52.95, **mirror, **NO_NOISE
    )
    assert np.array_equal(got, wide)
    same = coincidence.spike_probability(
        CELL,
        narrow,
        52.95,
        events=synaptic.PairSource(node=46, node2=51),
        **NO_NOISE,
    )
    assert np.array_equal(got, same)
