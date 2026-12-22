"""The old API names' deprecation (plan row 15c; D2b).

Each old name still works, warns DeprecationWarning naming its new name,
and returns exactly what the new name returns; msoaxon's own calls (the new
names run the old bodies) do not warn, and no script calls an old name.
The names 2.0.0 has removed (#323) are gone, in GONE.
"""

import ast
import collections
import dataclasses
import pathlib
import re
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
    initiation as ini,
    multi,
    synaptic,
)

SCRIPTS = pathlib.Path(__file__).parents[1] / "scripts"
TWO, GC = Two(), Two(v0=-65.0, params={"gC": 56.4})
OLD_GC = {"v0": -65.0, "model_kw": {"gC": 56.4}}
LOOSE = {"rel_tol": 1e-2}
TRIALS = {"n_trials": 2, "seed": 1, "workers": 1}
DELAYS = [-0.2, 0.0, 0.2]
X, P = np.array([0.0, 0.1, 0.2, 0.3, 0.4]), [0.0, 0.4, 1.0, 0.6, 0.1]
T = np.linspace(0.0, 2.0, 21)
STATE = np.column_stack([np.sin(T), np.cos(T)])
SWEEP = ("EPSGpair", 2, 3, 10.0, 150.0)
PAIRS = [synaptic.PairSource()(0.0, g) for g in (60.0, 74.0)]
SYN = msoaxon.SynParams(t_end=20.0, freq=350.0, gE=1.04e8, random_in=1396)


def synaptic_run():
    return msoaxon.run(Multi(), "Synaptic", 5.0, 20.0, 0.0, 20.0, syn=SYN)


def spikes():
    return ini.spike_sites(*synaptic_run())


# old name -> (call of the old function, call of the new one)
CASES = {
    "coincidence.threshold": (
        lambda f: f("two", 0.1, **LOOSE),
        lambda f: f(TWO, 0.1, **LOOSE),
    ),
    "coincidence.threshold_curve": (
        lambda f: f("two", [0.0, 0.4], workers=1, **LOOSE),
        lambda f: f(TWO, [0.0, 0.4], workers=1, **LOOSE),
    ),
    "coincidence.half_width": (
        lambda f: f([0.0, 0.4], [50.0, 60.0], 0.1),
        lambda f: f([0.0, 0.4], [50.0, 60.0], 0.1),
    ),
    "coincidence.window": (
        lambda f: f("two", 0.1, delay_tol=1e-2, threshold0=50.0),
        lambda f: f(TWO, 0.1, delay_tol=1e-2, threshold0=50.0),
    ),
    "coincidence.best_delay": (
        lambda f: f("two", **OLD_GC, events=synaptic.PairSource(), **LOOSE),
        lambda f: f(GC, events=synaptic.PairSource(), **LOOSE),
    ),
    "coincidence.window_edges": (
        lambda f: f(
            "two", 0.1, **OLD_GC, events=synaptic.PairSource(), **LOOSE
        ),
        lambda f: f(GC, 0.1, events=synaptic.PairSource(), **LOOSE),
    ),
    "coincidence.spike_height": (lambda f: f("two"), lambda f: f(TWO)),
    "coincidence.resolve_criterion": (
        lambda f: f(co.Relative(0.5), "two"),
        lambda f: f(co.Relative(0.5), TWO),
    ),
    "coincidence.calibrate_gna2": (
        lambda f: f(45.0, 5, samples=3, bracket=(20.0, 400.0), **LOOSE),
        lambda f: f(
            45.0, Two(node=5), samples=3, bracket=(20.0, 400.0), **LOOSE
        ),
    ),
    "coincidence.probability_trials": (
        lambda f: f("two", DELAYS, 75.0, amp_cv=0.1, **TRIALS),
        lambda f: f(TWO, DELAYS, 75.0, amp_cv=0.1, **TRIALS),
    ),
    "coincidence.trial_spikes": (
        lambda f: f("two", PAIRS, **OLD_GC, workers=1),
        lambda f: f(GC, PAIRS, workers=1),
    ),
    "coincidence.bilateral_probability": (
        lambda f: f("two", DELAYS, **OLD_GC, g=45.0, **TRIALS),
        lambda f: f(GC, DELAYS, g=45.0, **TRIALS),
    ),
    "coincidence.fibre_window_trials": (
        lambda f: f("two", DELAYS, **OLD_GC, g=45.0, repeats=1, **TRIALS),
        lambda f: f(GC, DELAYS, g=45.0, repeats=1, **TRIALS),
    ),
    "coincidence.itd_sweep": (
        lambda f: f("two", DELAYS, **OLD_GC, **TRIALS),
        lambda f: f(GC, DELAYS, **TRIALS),
    ),
    "coincidence.prepulse_thresholds": (
        lambda f: f("two", pre_dts=(-0.75,), workers=1, **LOOSE),
        lambda f: f(TWO, pre_dts=(-0.75,), workers=1, **LOOSE),
    ),
    "somatic.fires": (lambda f: f("two", 6000.0), lambda f: f(TWO, 6000.0)),
    "somatic.response": (
        lambda f: f("two", 2000.0),
        lambda f: f(TWO, 2000.0),
    ),
    "somatic.rheobase": (
        lambda f: f("two", **LOOSE),
        lambda f: f(TWO, **LOOSE),
    ),
    "somatic.spike_amplitude": (
        lambda f: f("two", 6000.0),
        lambda f: f(TWO, 6000.0, with_trace=True),
    ),
    "measure.passive_step": (
        lambda f: f("two", n_grid=2001),
        lambda f: f(TWO, n_grid=2001),
    ),
    "measure.soma_on_grid": (
        lambda f: f(T, STATE, -1.0, 0.5, 1.5, 0.01),
        lambda f: f(T, STATE, -1.0, 0.5, 1.5, 0.01),
    ),
    "measure.curve_summary": (lambda f: f(X, P), lambda f: f(X, P)),
    "measure.train_rin": (
        lambda f: f("two", rate=400.0, n=6, amp=300.0),
        lambda f: f(TWO, rate=400.0, n=6, amp=300.0),
    ),
    "initiation.find_spikes": (
        lambda f: f(*synaptic_run()),
        lambda f: f(*synaptic_run()),
    ),
    "initiation.group_fractions": (
        lambda f: f(spikes()),
        lambda f: f(spikes()),
    ),
    "initiation.sustained_input": (
        lambda f: f(t_end=20.0, g_e=1.04e8),
        lambda f: f(Multi(), t_end=20.0, g_e=1.04e8),
    ),
}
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
}


def resolve(name):
    """Returns the function a dotted name ("coincidence.threshold") names."""
    module, attr = name.rsplit(".", 1)
    if module != "msoaxon":
        module = f"msoaxon.{module}"
    return getattr(__import__(module, fromlist=[attr]), attr)


def same(new, old):
    """new == old, a NamedTuple against a dict field by field, nan == nan."""
    if dataclasses.is_dataclass(old):
        same(dataclasses.asdict(new), dataclasses.asdict(old))
    elif isinstance(old, dict):
        keys = new._fields if hasattr(new, "_fields") else tuple(new)
        assert tuple(keys) == tuple(old)
        for k in old:
            same(getattr(new, k) if hasattr(new, "_fields") else new[k], old[k])
    elif isinstance(old, tuple | list):
        assert len(new) == len(old)
        for a, b in zip(new, old, strict=True):
            same(a, b)
    elif old is None:
        assert new is None
    else:
        assert np.array_equal(new, old, equal_nan=True)


def test_every_renamed_name_has_a_case():
    for name in CASES:
        resolve(name)  # imports its module, which registers its old names
    assert set(_deprecate.RENAMED) == set(CASES)


@pytest.mark.parametrize("old_name", GONE)
def test_a_removed_name_is_gone(old_name):
    with pytest.raises(AttributeError):
        resolve(old_name)
    resolve(GONE[old_name])  # what replaces it
    assert old_name not in CASES


# a cheap call of each new name whose old name 2.0.0 has removed (#323)
SHORT = {"dur": 5.0, "rel_tol": 1e-2}
REPLACED = {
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


def test_every_replacement_has_a_call():
    gone = {new for old, new in GONE.items() if old != "_dispatch.run_model"}
    assert set(REPLACED) == gone


@pytest.mark.parametrize("new_name", REPLACED)
def test_a_new_name_does_not_warn(new_name):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        REPLACED[new_name](resolve(new_name))


@pytest.mark.parametrize("old_name", CASES)
def test_old_name_warns_and_returns_what_the_new_name_does(old_name):
    call_old, call_new = CASES[old_name]
    old_fn = resolve(old_name)
    new_name = _deprecate.RENAMED[old_name]
    message = rf"^{re.escape(old_name)} is deprecated .* use {new_name} "
    with pytest.warns(DeprecationWarning, match=message) as record:
        old = call_old(old_fn)
    ours = [w for w in record if w.category is DeprecationWarning]
    assert {w.filename for w in ours} == {__file__}  # the caller's line
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        new = call_new(resolve(new_name))
    same(new, old)


def test_old_names_keep_their_signature_and_docstring():
    for name in CASES:
        fn = resolve(name)
        assert fn.__wrapped__.__doc__ == fn.__doc__
        assert fn.__name__ == name.rsplit(".", 1)[1]
    assert msoaxon.find_spikes is ini.find_spikes  # the re-export warns too


def deprecated_calls(path):
    """Returns the old names a script reaches in msoaxon."""
    tree = ast.parse(path.read_text())
    aliases, found = {}, []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    aliases = {k: v for k, v in aliases.items() if v.startswith("msoaxon")}
    old = {id(resolve(n)) for n in CASES}

    def target(dotted):
        module, _, attr = dotted.rpartition(".")
        try:
            obj = __import__(module, fromlist=[attr]) if module else None
            return getattr(obj, attr) if obj else __import__(dotted)
        except (ImportError, AttributeError):
            return None

    for full in aliases.values():
        if id(target(full)) in old:
            found.append(full)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = aliases.get(node.value.id)
            if base and id(target(f"{base}.{node.attr}")) in old:
                found.append(f"{base}.{node.attr}")
    return found


@pytest.mark.parametrize(
    "path", sorted(SCRIPTS.glob("*.py")), ids=lambda p: p.name
)
def test_no_script_calls_an_old_name(path):
    assert deprecated_calls(path) == []


def test_the_script_check_sees_old_names(tmp_path):
    script = tmp_path / "s.py"
    script.write_text(
        "import msoaxon\n"
        "from msoaxon import coincidence as co, measure, threshold\n"
        "from msoaxon.initiation import find_spikes\n"
        "co.threshold('multi', 0.0)\n"
        "co.coincident_threshold(msoaxon.Multi())\n"
        "measure.passive_step('two')\n"
        "threshold.halving_threshold('step', 1, 3, 30, 15000)\n"
        "msoaxon.sustained_input()\n"
    )
    assert sorted(deprecated_calls(script)) == [
        "msoaxon.coincidence.threshold",
        "msoaxon.initiation.find_spikes",
        "msoaxon.measure.passive_step",
        "msoaxon.sustained_input",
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
