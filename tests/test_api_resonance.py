"""resonance's functions on cells (#323): what reaches the run, and how the
scans build on best_frequency.

Their old names (impedance, sine_threshold, epsg_train_threshold, scan,
subthreshold, spike_resonance, epsg_resonance, sample_times, epsg_train) are
gone in 2.0.0; before they went, the new names gave their results to the bit.
"""

import inspect

import numpy as np
import pytest

from msoaxon import Multi, Two, _fast, models, multi, resonance as R, threshold

SCOTT = {"soma_na_vhalf": -77.0, "rebalance_rest": True}
COARSE = (20.0, 200.0, 350.0, 500.0)
FAST = {"dur": 20.0, "rel_tol": 1e-2}  # short trains, coarse thresholds
MULTI_FAST = {**FAST, "dur": 5.0}  # 45 compartments: CI's 30 s a test


def test_two_node_reaches_the_model():
    assert R.soma_impedance(Two(node=5), 350.0) != R.soma_impedance(Two(), 350)
    assert R.soma_impedance(Two(node=R.NODE), 350.0) == R.soma_impedance(
        Two(), 350.0
    )


def test_the_cells_fields_reach_the_run():
    """A Multi's membrane is built at its v0, once, and runs as given."""
    cell = Multi(v0=-58.0, membrane=SCOTT)
    built = models._Resolved(
        "multi",
        -58.0,
        3,
        {
            "model_type": "active-full",
            "tol": 1e-8,
            "mem": multi.membrane(-58.0, **SCOTT),
        },
    )
    assert R.soma_impedance(cell, 350.0) == R.soma_impedance(built, 350.0)
    assert R.soma_impedance(cell, 350.0) != R.soma_impedance(Multi(), 350.0)
    for c in (Two(v0=-65.0), Two(params={"gC": 56.4}), Two(tol=1e-6)):
        assert R.soma_impedance(c, 350.0) != R.soma_impedance(Two(), 350.0)


def test_helpers():
    t = R.impedance_times(350.0, settle=10.0, cycles=3)
    assert len(t) == 3 * R.STEPS_PER_CYCLE
    assert t[0] == R.START + 10.0
    assert t[1] - t[0] == pytest.approx(1000.0 / 350.0 / R.STEPS_PER_CYCLE)
    ev = R.epsg_train_events(300.0, dur=10.0, input_node=4)
    assert len(ev) == 3
    assert {(e.node, e.g) for e in ev} == {(4, 1.0)}


def test_best_frequency_runs_its_function_at_every_frequency():
    got = R.best_frequency(
        R.soma_impedance,
        Two(),
        COARSE,
        maximum=True,
        kw={"amp": 10.0},
        workers=1,
        key=abs,
        n_fine=3,
    )
    assert type(got) is R.Scan
    assert not got.at_edge
    assert len(got.freqs) == len(COARSE) + 2  # the middle one is known
    assert got.values == [
        R.soma_impedance(Two(), f, amp=10.0) for f in got.freqs
    ]
    best = int(np.argmax(np.abs(got.values)))
    assert got.value == got.values[best]
    assert got.freqs[best - 1] < got.f_best < got.freqs[best + 1]


def test_subthreshold_resonance_is_the_impedance_scan():
    cell, kw = Multi(v0=-60.0), {"amp": 10.0}
    scan = R.best_frequency(
        R.soma_impedance,
        cell,
        COARSE,
        maximum=True,
        kw=kw,
        workers=1,
        key=abs,
        n_fine=3,
    )
    got = R.subthreshold_resonance_scan(
        cell, freqs=COARSE, workers=1, n_fine=3, **kw
    )
    assert type(got) is R.SubthresholdResonance
    assert got.freqs == scan.freqs
    assert got.z == [abs(v) for v in scan.values]
    assert got.phase == [float(np.degrees(np.angle(v))) for v in scan.values]
    assert got.q == max(got.z) / got.z[0]
    assert got.resonant
    assert (got.f_res, got.z_peak) == (scan.f_best, abs(scan.value))


@pytest.mark.parametrize(
    ("cell", "kind"),
    [
        (Two(), "spike"),
        (Two(), "epsg"),
        (Two(node=5), "epsg"),
        (Multi(v0=-58.0, membrane=SCOTT), "epsg"),
    ],
    ids=["two-spike", "two-epsg", "two-node5-epsg", "multi-scott-epsg"],
)
def test_threshold_scans_are_the_threshold_scan(cell, kind):
    fn, scan_fn = {
        "spike": (R.sine_threshold_current, R.spike_resonance_scan),
        "epsg": (R.epsg_train_threshold_conductance, R.epsg_resonance_scan),
    }[kind]
    kw = FAST if isinstance(cell, Two) else MULTI_FAST
    freqs = (100.0, 300.0, 500.0)
    scan = R.best_frequency(
        fn, cell, freqs, maximum=False, kw=kw, workers=1, n_fine=3
    )
    got = scan_fn(cell, freqs=freqs, workers=1, n_fine=3, **kw)
    assert type(got) is R.ThresholdResonance
    assert got.thresholds == scan.values
    assert (got.f_best, got.threshold, got.at_edge, got.freqs) == (
        scan.f_best,
        scan.value,
        scan.at_edge,
        scan.freqs,
    )
    assert got.dip == scan.values[0] / scan.value


@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
def test_a_threshold_scan_with_a_second_pass():
    """The short trains above have their minimum at an end of the scan."""
    freqs, kw = (300.0, 420.0, 600.0), {"dur": 50.0}
    got = R.epsg_resonance_scan(Two(), freqs=freqs, workers=1, n_fine=3, **kw)
    assert not got.at_edge and len(got.freqs) == 6
    one = R.epsg_train_threshold_conductance
    assert got.thresholds == [one(Two(), f, **kw) for f in got.freqs]


def test_the_scans_refuse_a_mode():
    for scan in (
        R.subthreshold_resonance_scan,
        R.spike_resonance_scan,
        R.epsg_resonance_scan,
    ):
        with pytest.raises(TypeError, match="^mode='exact': native is the"):
            scan(Two(), freqs=(3.0, 1.0), mode="exact")
    with pytest.raises(TypeError, match="^mode='fast': native is the"):
        R.best_frequency(
            R.soma_impedance,
            Two(),
            (100.0,),
            maximum=True,
            kw={"mode": "fast"},
            workers=1,
        )
    with pytest.raises(TypeError, match="^mode='exact': native is the"):
        threshold.halving_threshold(
            "step", 0, 3, 30.0, 15000.0, model_kw={"mode": "exact"}
        )


# the signatures 2.0.0 has; the old names' arguments reached the same runs
SIGNATURES = {
    R.impedance_times: "f * settle cycles",
    R.soma_impedance: "cell f * amp settle cycles",
    R.sine_threshold_current: "cell f * dur rel_tol guess ceiling",
    R.epsg_train_events: "rate * dur input_node",
    R.epsg_train_threshold_conductance: "cell rate * dur rel_tol guess ceiling",
    R.best_frequency: "fn cell freqs * maximum kw workers executor key n_fine",
    R.subthreshold_resonance_scan: "cell * freqs workers executor n_fine **",
    R.spike_resonance_scan: "cell * freqs workers executor n_fine **",
    R.epsg_resonance_scan: "cell * freqs workers executor n_fine **",
    threshold.halving_threshold: "stim_type n_points node factor max_I zoom "
    "epsg_pair_dt rounded workers executor * model_kw",
}
DEFAULTS = {
    "settle": R.SETTLE,
    "cycles": R.CYCLES,
    "amp": R.AMP,
    "dur": R.DUR,
    "rel_tol": R.REL_TOL,
    "input_node": 1,
    "kw": None,
    "workers": None,
    "executor": None,
    "key": float,
    "n_fine": R.N_FINE,
    "freqs": None,
    "zoom": 1.0,
    "epsg_pair_dt": 1 / 25,
    "rounded": True,
    "model_kw": None,
}


@pytest.mark.parametrize("fn", SIGNATURES, ids=lambda f: f.__name__)
def test_signature(fn):
    ps = list(inspect.signature(fn).parameters.values())
    words = [p.name for p in ps if p.kind is p.POSITIONAL_OR_KEYWORD]
    only = [p.name for p in ps if p.kind is p.KEYWORD_ONLY]
    words += ["*", *only] if only else []
    words += ["**"] * any(p.kind is p.VAR_KEYWORD for p in ps)
    assert " ".join(words) == SIGNATURES[fn]
    guesses = {
        R.sine_threshold_current: (R.SINE_GUESS, R.SINE_CEILING),
        R.epsg_train_threshold_conductance: (R.EPSG_GUESS, R.EPSG_CEILING),
    }
    for p in ps:
        if p.name in ("guess", "ceiling"):
            want = guesses[fn][p.name == "ceiling"]
        elif p.default is p.empty or p.kind is p.VAR_KEYWORD:
            continue
        else:
            want = DEFAULTS[p.name]
        assert p.default == want, p.name


@pytest.mark.parametrize(
    "scan",
    [
        R.subthreshold_resonance_scan,
        R.spike_resonance_scan,
        R.epsg_resonance_scan,
    ],
)
def test_no_scan_takes_a_seed_its_signature_hides(scan):
    # batch passes a seed only to a quantity whose signature has one
    with pytest.raises(TypeError, match="seed"):
        scan(Two(), freqs=(500.0,), workers=1, seed=1)
