"""The old API names' deprecation (plan row 15c; D2b).

Each old name still works, warns DeprecationWarning naming its new name,
and returns exactly what the new name returns; msoaxon's own calls (the new
names run the old bodies) do not warn, and no script calls an old name.
The names 2.0.0 has removed (#323) are gone, in GONE.
"""

import ast
import collections
import pathlib
import runpy
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _deprecate,
    _dispatch,
    coincidence as co,
    initiation,
    measure,
    multi,
    somatic,
    synaptic,
)

SCRIPTS = pathlib.Path(__file__).parents[1] / "scripts"
TWO, GC = Two(), Two(v0=-65.0, params={"gC": 56.4})
LOOSE = {"rel_tol": 1e-2}
TRIALS = {"n_trials": 2, "seed": 1, "workers": 1}
DELAYS = [-0.2, 0.0, 0.2]
SWEEP = ("EPSGpair", 2, 3, 10.0, 150.0)
PAIRS = [synaptic.PairSource()(0.0, g) for g in (60.0, 74.0)]
X, P = np.array([0.0, 0.1, 0.2, 0.3, 0.4]), [0.0, 0.4, 1.0, 0.6, 0.1]
T = np.linspace(0.0, 2.0, 21)
STATE = np.column_stack([np.sin(T), np.cos(T)])
SYN = msoaxon.SynParams(t_end=20.0, freq=350.0, gE=1.04e8, random_in=1396)


def synaptic_run():
    return msoaxon.run(Multi(), "Synaptic", 5.0, 20.0, 0.0, 20.0, syn=SYN)


# old name -> its new name, for the names 2.0.0 has removed (#323)
GONE = {
    "_dispatch.run_model": "msoaxon.run",
    "resonance.sample_times": "resonance.impedance_times",
    "resonance.impedance": "resonance.soma_impedance",
    "resonance.sine_threshold": "resonance.sine_threshold_current",
    "resonance.epsg_train": "resonance.epsg_train_events",
    "resonance.epsg_train_threshold": (
        "resonance.epsg_train_threshold_conductance"
    ),
    "resonance.scan": "resonance.best_frequency",
    "resonance.subthreshold": "resonance.subthreshold_resonance_scan",
    "resonance.spike_resonance": "resonance.spike_resonance_scan",
    "resonance.epsg_resonance": "resonance.epsg_resonance_scan",
    "threshold.binary_search": "threshold.halving_threshold",
    "somatic.fires": "somatic.step_fires",
    "somatic.response": "somatic.step_response",
    "somatic.rheobase": "somatic.rheobase_current",
    "somatic.spike_amplitude": "somatic.ap_amplitude",
    "measure.passive_step": "measure.passive_response",
    "measure.soma_on_grid": "measure.soma_voltage",
    "measure.curve_summary": "measure.tuning_summary",
    "measure.train_rin": "measure.train_resistance",
    "initiation.find_spikes": "initiation.spike_sites",
    "initiation.group_fractions": "initiation.site_fractions",
    "initiation.sustained_input": "initiation.initiation_fractions",
    "coincidence.threshold": "coincidence.coincident_threshold",
    "coincidence.calibrate_gna2": "coincidence.calibrated_gna2",
    "coincidence.threshold_curve": "coincidence.coincident_threshold_curve",
    "coincidence.half_width": "coincidence.threshold_curve_width",
    "coincidence.window": "coincidence.coincidence_window",
    "coincidence.best_delay": "coincidence.lowest_threshold",
    "coincidence.window_edges": "coincidence.coincidence_window_edges",
    "coincidence.trial_spikes": "coincidence.spiking_trials",
    "coincidence.probability_trials": "coincidence.spike_probability",
    "coincidence.spike_height": "coincidence.axon_spike_height",
    "coincidence.resolve_criterion": "coincidence.spike_criterion",
    "coincidence.bilateral_probability": (
        "coincidence.bilateral_spike_probability"
    ),
    "coincidence.fibre_window_trials": "coincidence.fibre_window",
    "coincidence.itd_sweep": "coincidence.itd_tuning",
    "coincidence.prepulse_thresholds": (
        "coincidence.prepulse_coincident_thresholds"
    ),
}


def resolve(name):
    """Returns the function a dotted name ("somatic.rheobase") names."""
    module, attr = name.rsplit(".", 1)
    if module != "msoaxon":
        module = f"msoaxon.{module}"
    return getattr(__import__(module, fromlist=[attr]), attr)


def test_no_old_name_is_left():
    for name in GONE.values():
        resolve(name)  # imports its module, which would register old names
    assert _deprecate.RENAMED == {}


def test_the_removed_names_are_all_listed():
    # resonance 9, threshold 1, coincidence 15, somatic 4, measure 4,
    # initiation 3, and msoaxon.run's old name
    assert len(GONE) == 37


# a call of each removed name's replacement
SHORT = {"dur": 5.0, "rel_tol": 1e-2}
REPLACED = {
    "coincidence.coincident_threshold": lambda f: f(TWO, 0.1, **LOOSE),
    "coincidence.coincident_threshold_curve": lambda f: f(
        TWO, [0.0, 0.4], workers=1, **LOOSE
    ),
    "coincidence.threshold_curve_width": lambda f: f(
        [0.0, 0.4], [50.0, 60.0], 0.1
    ),
    "coincidence.coincidence_window": lambda f: f(
        TWO, 0.1, delay_tol=1e-2, threshold0=50.0
    ),
    "coincidence.lowest_threshold": lambda f: f(
        GC, events=synaptic.PairSource(), **LOOSE
    ),
    "coincidence.coincidence_window_edges": lambda f: f(
        GC, 0.1, events=synaptic.PairSource(), **LOOSE
    ),
    "coincidence.axon_spike_height": lambda f: f(TWO),
    "coincidence.spike_criterion": lambda f: f(co.Relative(0.5), TWO),
    "coincidence.calibrated_gna2": lambda f: f(
        45.0, Two(node=5), samples=3, bracket=(20.0, 400.0), **LOOSE
    ),
    "coincidence.spike_probability": lambda f: f(
        TWO, DELAYS, 75.0, amp_cv=0.1, **TRIALS
    ),
    "coincidence.spiking_trials": lambda f: f(GC, PAIRS, workers=1),
    "coincidence.bilateral_spike_probability": lambda f: f(
        GC, DELAYS, g=45.0, **TRIALS
    ),
    "coincidence.fibre_window": lambda f: f(
        GC, DELAYS, g=45.0, repeats=1, **TRIALS
    ),
    "coincidence.itd_tuning": lambda f: f(GC, DELAYS, **TRIALS),
    "coincidence.prepulse_coincident_thresholds": lambda f: f(
        TWO, pre_dts=(-0.75,), workers=1, **LOOSE
    ),
    "somatic.step_fires": lambda f: f(TWO, 6000.0),
    "somatic.step_response": lambda f: f(TWO, 2000.0),
    "somatic.rheobase_current": lambda f: f(TWO, **LOOSE),
    "somatic.ap_amplitude": lambda f: f(TWO, 6000.0, with_trace=True),
    "measure.passive_response": lambda f: f(TWO, n_grid=2001),
    "measure.soma_voltage": lambda f: f(T, STATE, -1.0, 0.5, 1.5, 0.01),
    "measure.tuning_summary": lambda f: f(X, P),
    "measure.train_resistance": lambda f: f(TWO, rate=400.0, n=6, amp=300.0),
    "initiation.spike_sites": lambda f: f(*synaptic_run()),
    "initiation.site_fractions": lambda f: f(
        initiation.spike_sites(*synaptic_run())
    ),
    "initiation.initiation_fractions": lambda f: f(
        Multi(), t_end=20.0, g_e=1.04e8
    ),
    "resonance.impedance_times": lambda f: f(350.0),
    "resonance.soma_impedance": lambda f: f(TWO, 350.0, cycles=2),
    "resonance.sine_threshold_current": lambda f: f(TWO, 350.0, **SHORT),
    "resonance.epsg_train_events": lambda f: f(300.0),
    "resonance.epsg_train_threshold_conductance": lambda f: f(
        TWO, 400.0, **SHORT
    ),
    "resonance.best_frequency": lambda f: f(
        msoaxon.resonance.soma_impedance,
        TWO,
        (300.0, 400.0),
        maximum=True,
        kw={"cycles": 2},
        workers=1,
        key=abs,
    ),
    "resonance.subthreshold_resonance_scan": lambda f: f(
        TWO, freqs=(300.0, 400.0), workers=1, cycles=2
    ),
    "resonance.spike_resonance_scan": lambda f: f(
        TWO, freqs=(300.0, 400.0), workers=1, **SHORT
    ),
    "resonance.epsg_resonance_scan": lambda f: f(
        TWO, freqs=(300.0, 400.0), workers=1, **SHORT
    ),
    "threshold.halving_threshold": lambda f: f(*SWEEP, workers=1),
}


def test_every_removed_name_has_a_replacement_call():
    assert set(REPLACED) == set(GONE.values()) - {"msoaxon.run"}


@pytest.mark.parametrize("new_name", REPLACED)
def test_a_removed_names_replacement_does_not_warn(new_name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        REPLACED[new_name](resolve(new_name))


@pytest.mark.parametrize("old_name", GONE)
def test_a_removed_name_is_gone(old_name):
    with pytest.raises(AttributeError):
        resolve(old_name)
    resolve(GONE[old_name])  # what replaces it


@pytest.mark.parametrize(
    "name", ["find_spikes", "group_fractions", "sustained_input"]
)
def test_the_initiation_names_are_gone_from_the_package_too(name):
    with pytest.raises(AttributeError):
        getattr(msoaxon, name)
    assert name not in msoaxon.__all__


def test_the_new_names_of_the_removed_ones_do_not_warn():
    # the old names warned; what replaces them must not, called from here
    two, multi = Two(), Multi()
    t, x = np.linspace(0.0, 1.0, 5), np.zeros((5, 45))
    calls = {
        "somatic.step_fires": lambda: somatic.step_fires(two, 3000.0),
        "somatic.step_response": lambda: somatic.step_response(two, 3000.0),
        "somatic.rheobase_current": lambda: somatic.rheobase_current(
            two, rel_tol=1e-2
        ),
        "somatic.ap_amplitude": lambda: somatic.ap_amplitude(two, 6000.0),
        "measure.passive_response": lambda: measure.passive_response(
            two, n_grid=2001
        ),
        "measure.soma_voltage": lambda: measure.soma_voltage(
            t, x, -68.0, 0.0, 1.0
        ),
        "measure.tuning_summary": lambda: measure.tuning_summary(
            [0, 1, 2], [0.1, 0.9, 0.2]
        ),
        "measure.train_resistance": lambda: measure.train_resistance(two, n=2),
        "initiation.spike_sites": lambda: initiation.spike_sites(t, x),
        "initiation.site_fractions": lambda: initiation.site_fractions([]),
        "initiation.initiation_fractions": lambda: (
            initiation.initiation_fractions(multi, t_end=20.0)
        ),
    }
    assert set(calls) <= set(GONE.values())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for call in calls.values():
            call()


def removed_calls(path):
    """Returns the removed names (GONE) a script reaches in msoaxon.

    By syntax: every import and every dotted name whose root is msoaxon or
    an import of it, spelled out (`msoaxon.resonance.impedance`).
    """
    tree = ast.parse(path.read_text())
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.partition(".")[0]] = (
                    a.name if a.asname else a.name.partition(".")[0]
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    aliases = {
        k: v
        for k, v in aliases.items()
        if v == "msoaxon" or v.startswith("msoaxon.")
    }

    def spelled(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id)
        if isinstance(node, ast.Attribute):
            base = spelled(node.value)
            return base and f"{base}.{node.attr}"
        return None

    def removed(dotted):
        name = dotted.removeprefix("msoaxon.")
        return name in GONE or dotted in GONE

    found = [full for full in aliases.values() if removed(full)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            full = spelled(node)
            if full and removed(full):
                found.append(full)
    return found


@pytest.mark.parametrize(
    "path", sorted(SCRIPTS.glob("*.py")), ids=lambda p: p.name
)
def test_no_script_calls_a_removed_name(path):
    assert removed_calls(path) == []


def test_the_script_check_sees_removed_names(tmp_path):
    script = tmp_path / "s.py"
    script.write_text(
        "import msoaxon\n"
        "import msoaxon.somatic\n"
        "from msoaxon import coincidence as co, resonance as r, threshold\n"
        "from msoaxon.threshold import binary_search\n"
        "co.coincident_threshold(msoaxon.Multi())\n"
        "r.impedance('two', 350)\n"
        "msoaxon.somatic.rheobase('two')\n"
        "msoaxon.resonance.soma_impedance(msoaxon.Two(), 350)\n"
        "threshold.halving_threshold('step', 1, 3, 30, 15000)\n"
    )
    assert sorted(removed_calls(script)) == [
        "msoaxon.resonance.impedance",
        "msoaxon.somatic.rheobase",
        "msoaxon.threshold.binary_search",
    ]


def test_searches_under_a_run_stand_in_do_not_warn(monkeypatch):
    # msoaxon calls the stand-in, which calls the run, as
    # scripts/benchmark_search.py's counter does; a whole
    # searches see it has no search to give and run from Python
    body, runs = _dispatch._run, []

    def stand_in(*args, _decide=False, **kw):
        runs.append(args[0])
        return body(*args, **kw)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        whole = co.coincident_threshold(TWO, 0.1, **LOOSE)
        monkeypatch.setattr(_dispatch, "_run", stand_in)
        counted = co.coincident_threshold(TWO, 0.1, **LOOSE)
    assert len(runs) > 1
    assert counted == pytest.approx(whole, rel=2e-2)


def test_the_benchmarks_counter_does_not_warn(monkeypatch):
    bench = runpy.run_path(str(SCRIPTS / "benchmark_search.py"))
    for name in ("_run", "spikes", "response", "search"):  # put back
        monkeypatch.setattr(_dispatch, name, getattr(_dispatch, name))
    stats = collections.defaultdict(float)
    bench["instrument"](stats, True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        co.coincident_threshold(TWO, 0.1, **LOOSE)
    assert stats["runs"] > 1
    assert stats["mismatches"] == 0


def test_pool_workers_calls_do_not_warn():
    new = resolve("threshold.halving_threshold")
    with msoaxon.process_pool(1) as pool:  # one worker, so it has the filter
        pool.submit(warnings.simplefilter, "error", DeprecationWarning).result()
        assert new(*SWEEP, executor=pool) == new(*SWEEP, workers=1)


def test_the_proximal_ais_warning_names_the_callers_line():
    """The first line outside msoaxon, however deep the run (#323)."""
    cell = Multi(morph=multi.with_axon(ais_start=4.0))
    with pytest.warns(UserWarning, match="proximal AIS") as record:
        msoaxon.run(cell, "step", 2.0, 4.0, 0.0, 3.0)
    assert {w.filename for w in record} == {__file__}
    with pytest.warns(UserWarning, match="proximal AIS") as record:
        msoaxon.somatic.step_fires(cell, 100.0)
    assert {w.filename for w in record} == {__file__}


@pytest.mark.repository("PYTHON.md")
def test_python_md_does_not_say_an_old_name_still_works():
    page = (SCRIPTS.parent / "PYTHON.md").read_text(encoding="utf-8")
    text = " ".join(page.split())
    for claim in (
        "sit beside the old ones",
        "old names still work",
        "a call from outside msoaxon warns",
        "returns exactly what its old function returns",
    ):
        assert claim not in text
