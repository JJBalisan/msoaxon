"""The names 2.0.0 has removed (#323) are gone, and nothing reaches them.

Each removed name fails as any unknown name does: Python's own
AttributeError, ImportError or TypeError, with no word of what replaced it
(the migration guide has that). What replaces it works and warns nothing,
called from outside msoaxon; no script calls a removed name. GONE lists
them here, with the new name of each.
"""

import ast
import collections
import copy
import dataclasses
import importlib
import inspect
import pathlib
import pickle
import re
import runpy
import tomllib
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _common,
    _dispatch,
    _pages,
    coincidence as co,
    initiation,
    multi,
    somatic,
    synaptic,
)

# old name, as "module.name" -> its new name, as a user calls it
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
# other names 1.x's modules had, without a new function
HELPERS = [
    "multi.axial_current",
    "multi.external_current",
    "multi.bilateral_current",
    "multi.events_current",
    "two.event_currents",
    "synaptic.event_currents",
    "constants.h_open",
    "initiation.LAG",
    "initiation.PEAK_FRAC",
    "initiation.PAD",
    "initiation.STAND_OUT",
    "initiation.SPACING",
    "multi.Applied",
    "multi.warn_if_unknown",
    "msoaxon.DriftWarning",
]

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
SYN = msoaxon.SynParams(t_end=20.0, syn_freq=350.0, gE=1.04e8, random_in=1396)


def synaptic_run():
    return msoaxon.run(Multi(), "Synaptic", 5.0, 20.0, 0.0, 20.0, syn=SYN)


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
        TWO, 0.1, delay_tol=1e-2, threshold=50.0
    ),
    "coincidence.lowest_threshold": lambda f: f(
        GC, events=synaptic.PairSource(), **LOOSE
    ),
    "coincidence.coincidence_window_edges": lambda f: f(
        GC, 0.1, events=synaptic.PairSource(), **LOOSE
    ),
    "coincidence.axon_spike_height": lambda f: f(TWO),
    "coincidence.spike_criterion": lambda f: f(TWO, co.Relative(0.5)),
    "coincidence.calibrated_gna2": lambda f: f(
        Two(node=5), 45.0, samples=3, bracket=(20.0, 400.0), **LOOSE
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
    "measure.train_resistance": lambda f: f(TWO, freq=400.0, n=6, amp=300.0),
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


# the modules that had such names
STAR = (
    "_dispatch",
    "coincidence",
    "constants",
    "initiation",
    "measure",
    "multi",
    "resonance",
    "somatic",
    "synaptic",
    "threshold",
    "two",
)


def resolve(name):
    """Returns the function a dotted name ("somatic.rheobase") names."""
    module, attr = name.rsplit(".", 1)
    if module != "msoaxon":
        module = f"msoaxon.{module}"
    return getattr(__import__(module, fromlist=[attr]), attr)


GUIDE = pathlib.Path(__file__).parents[1] / "docs" / "migration-2.0.md"


def test_a_named_page_has_an_address_for_each_kind_of_version():
    # the wheel and the source package hold no docs/ (the final review of
    # 2.0.0rc1): a message gives the file in the repository too
    root = pathlib.Path(__file__).parents[1]
    with open(root / "pyproject.toml", "rb") as f:
        urls = tomllib.load(f)["project"]["urls"]
    assert urls["Repository"] == _pages.REPOSITORY
    blob = "https://github.com/JJBalisan/msoaxon/blob"
    # a release: its tag, as the README links
    assert _pages.url("models.md", "2.0.0rc1") == (
        f"{blob}/v2.0.0rc1/docs/models.md"
    )
    assert _pages.named("models.md", "2.0.0") == (
        f"docs/models.md, online at {blob}/v2.0.0/docs/models.md"
    )
    # a local build of a release: the release's tag
    assert _pages.released("2.0.0rc1+local") == "2.0.0rc1"
    assert _pages.url("models.md", "2.0.0rc1+local") == (
        f"{blob}/v2.0.0rc1/docs/models.md"
    )
    # a development version has no tag: main, and the message says so
    for version in ("2.0.0rc2.dev0", "1.15.0.dev0", "2.0.0rc2.dev0+local"):
        assert _pages.released(version) is None
        assert _pages.url("models.md", version) == (
            f"{blob}/main/docs/models.md"
        )
        assert _pages.named("models.md", version) == (
            "docs/models.md, development documentation on main at "
            f"{blob}/main/docs/models.md"
        )
    # this source
    version = msoaxon.__version__
    assert _pages.url("quickstart.md") == _pages.url("quickstart.md", version)
    assert _pages.named("quickstart.md") == (
        _pages.named("quickstart.md", version)
    )
    # only a release is held to the README's pinned links
    if _pages.released() is not None:
        readme = (root / "README.md").read_text(encoding="utf-8")
        assert f"]({_pages.url('quickstart.md')})" in readme


@pytest.mark.repository("docs/models.md")
@pytest.mark.parametrize(
    "page", ["migration-2.0.md", "models.md", "quickstart.md"]
)
def test_a_page_that_a_message_names_exists(page):
    assert (pathlib.Path(__file__).parents[1] / "docs" / page).is_file()


def guide_rows() -> list[str]:
    """The table rows of the migration guide."""
    text = GUIDE.read_text(encoding="utf-8")
    return [line for line in text.splitlines() if line.startswith("| `")]


@pytest.mark.repository("docs/migration-2.0.md")
@pytest.mark.parametrize("old_name", GONE)
def test_the_migration_guide_has_a_row_for_each_removed_name(old_name):
    # its 1.x column, as code: `module.name(...)` or `module.name`
    found = re.compile(rf"^\| `{re.escape(old_name)}[(`]")
    rows = [row for row in guide_rows() if found.search(row)]
    assert rows, old_name
    new = GONE[old_name].rsplit(".", 1)[1]
    assert any(new in row.split(" | ", 1)[1] for row in rows), old_name


def test_every_removed_name_has_a_replacement_call():
    assert set(REPLACED) == set(GONE.values()) - {"msoaxon.run"}


@pytest.mark.parametrize("new_name", REPLACED)
def test_a_removed_names_replacement_does_not_warn(new_name):
    # no warning of any category, called from outside msoaxon
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        REPLACED[new_name](resolve(new_name))


def gone_as_any_unknown_name(path, name):
    """A name a module lacks: Python's own two errors, and no hint."""
    mod = importlib.import_module(path)
    text = f"module {path!r} has no attribute {name!r}"
    with pytest.raises(AttributeError, match=f"^{re.escape(text)}$") as error:
        getattr(mod, name)
    assert not isinstance(error.value, ImportError)
    with pytest.raises(
        ImportError, match=f"^cannot import name {name!r} from {path!r}"
    ):
        exec(f"from {path} import {name}", {})  # noqa: S102
    assert not hasattr(mod, name)
    assert name not in dir(mod)
    assert "__getattr__" not in vars(mod)


@pytest.mark.parametrize("old_name", GONE)
def test_a_removed_name_is_gone_as_any_unknown_name(old_name):
    module, name = old_name.rsplit(".", 1)
    gone_as_any_unknown_name(f"msoaxon.{module}", name)
    resolve(GONE[old_name])  # what replaces it


@pytest.mark.parametrize("old_name", HELPERS)
def test_a_removed_helper_is_gone_as_any_unknown_name(old_name):
    module, name = old_name.rsplit(".", 1)
    path = "msoaxon" if module == "msoaxon" else f"msoaxon.{module}"
    gone_as_any_unknown_name(path, name)


@pytest.mark.parametrize(
    "old_name",
    [
        "Membrane.key",
        "Membrane.morph_key",
        "Morphology.applied",
        "Stimulus.t_end_local",
    ],
)
def test_a_removed_field_is_gone_as_any_unknown_one(old_name):
    owner, name = old_name.split(".")
    thing = {
        "Membrane": multi.membrane(-68.0),
        "Morphology": multi.LUMPED,
        "Stimulus": _common.stimulus(
            "ramp", 5.0, 8.0, 60.0, 20.0, synaptic.SynParams()
        ),
    }[owner]
    for missing in (name, "nothing"):
        text = f"^'{owner}' object has no attribute {missing!r}$"
        with pytest.raises(AttributeError, match=text):
            getattr(thing, missing)
    assert not hasattr(thing, name)
    assert not hasattr(type(thing), name)
    # a copy is made, and pickled, without its fields at first
    assert not hasattr(copy.deepcopy(thing), name)
    with pytest.raises(
        TypeError, match=f"unexpected keyword argument '{name}'"
    ):
        dataclasses.replace(thing, **{name: 1.0})


@pytest.mark.repository("docs/migration-2.0.md")
@pytest.mark.parametrize("old_name", HELPERS)
def test_the_migration_guide_names_each_removed_helper(old_name):
    assert f"`{old_name}" in GUIDE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "name", ["find_spikes", "group_fractions", "sustained_input"]
)
def test_the_initiation_names_are_gone_from_the_package_too(name):
    gone_as_any_unknown_name("msoaxon", name)
    assert name not in msoaxon.__all__


@pytest.mark.parametrize(
    "module", ["msoaxon", *(f"msoaxon.{name}" for name in STAR)]
)
def test_any_other_missing_name_gets_pythons_own_message(module):
    mod = __import__(module, fromlist=["x"])
    text = f"module {module!r} has no attribute 'no_such_name'"
    with pytest.raises(AttributeError, match=f"^{re.escape(text)}$"):
        mod.no_such_name  # noqa: B018
    with pytest.raises(ImportError, match="^cannot import name 'no_such_name'"):
        exec(f"from {module} import no_such_name", {})  # noqa: S102
    assert getattr(mod, "no_such_name", None) is None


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


def test_a_search_under_a_run_stand_in_gives_the_whole_ones(monkeypatch):
    # msoaxon calls the stand-in, which calls the run, as
    # scripts/benchmark_search.py's counter does; a whole
    # searches see it has no search to give and run from Python
    body, runs = _dispatch._run, []

    def stand_in(*args, _decide=False, **kw):
        runs.append(args[0])
        return body(*args, **kw)

    whole = co.coincident_threshold(TWO, 0.1, **LOOSE)
    monkeypatch.setattr(_dispatch, "_run", stand_in)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        counted = co.coincident_threshold(TWO, 0.1, **LOOSE)
    assert len(runs) > 1
    assert counted == pytest.approx(whole, rel=2e-2)


def test_the_benchmarks_counter_counts_without_a_mismatch(monkeypatch):
    bench = runpy.run_path(str(SCRIPTS / "benchmark_search.py"))
    for name in ("_run", "spikes", "response", "search"):  # put back
        monkeypatch.setattr(_dispatch, name, getattr(_dispatch, name))
    stats = collections.defaultdict(float)
    bench["instrument"](stats, True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        co.coincident_threshold(TWO, 0.1, **LOOSE)
    assert stats["runs"] > 1
    assert stats["mismatches"] == 0


def test_a_replacement_warns_nothing_in_a_pools_worker():
    new = resolve("threshold.halving_threshold")
    with msoaxon.process_pool(1) as pool:  # one worker, so it has the filter
        pool.submit(warnings.simplefilter, "error").result()
        assert new(*SWEEP, executor=pool) == new(*SWEEP, workers=1)


def test_the_proximal_ais_warning_names_the_callers_line():
    """The first line outside msoaxon, however deep the run (#323)."""
    cell = Multi(morph=multi.with_axon(ais_start=4.0))
    with pytest.warns(UserWarning, match="proximal AIS") as record:
        msoaxon.run(cell, "step", 2.0, 4.0, 0.0, 3.0)
    assert {w.filename for w in record} == {__file__}
    with pytest.warns(UserWarning, match="proximal AIS") as record:
        somatic.step_fires(cell, 100.0)
    assert {w.filename for w in record} == {__file__}


@pytest.mark.repository("docs/")
def test_the_pages_do_not_say_an_old_name_still_works():
    # PYTHON.md's old text, in the pages of docs/ since #324
    manual = runpy.run_path(str(SCRIPTS / "manual.py"))
    page = manual["text"](SCRIPTS.parent)
    text = " ".join(page.split())
    for claim in (
        "sit beside the old ones",
        "old names still work",
        "a call from outside msoaxon warns",
        "returns exactly what its old function returns",
    ):
        assert claim not in text


# --- a removed field of a run's stimulus, by every way to it (#438) -----------


def ramp():
    return _common.stimulus("ramp", 5.0, 8.0, 60.0, 20.0, synaptic.SynParams())


def as_before_the_removal():
    """A ramp's settings as an older msoaxon made them: with the field."""
    old = object.__new__(_common.Stimulus)
    vars(old).update({**vars(ramp()), "t_end_local": 13.0})
    return old


@pytest.mark.parametrize(
    "load",
    [lambda s: pickle.loads(pickle.dumps(s)), copy.copy, copy.deepcopy],  # noqa: S301
    ids=["pickle", "copy", "deepcopy"],
)
def test_an_old_stimulus_loads_with_the_fields_that_stay(load):
    # the removed field stays on the object, where nothing reads it
    new = load(as_before_the_removal())
    now = ramp()
    assert [k for k in vars(new) if k != "t_end_local"] == list(vars(now))
    assert (new.start, new.stop, new.I, new.t_end, new.slope, new.t_top) == (
        (now.start, now.stop, now.I, now.t_end, now.slope, now.t_top)
    )
    assert not hasattr(_common.Stimulus, "t_end_local")
    assert "t_end_local" not in {
        f.name for f in dataclasses.fields(_common.Stimulus)
    }


def test_no_field_takes_the_removed_fields_position():
    """It was the 14th: two_pi_f and events after it are given by name."""
    now = ramp()
    values = list(vars(now).values())
    assert list(vars(now))[12:] == ["t_top", "two_pi_f", "events"]
    made = _common.Stimulus(*values[:13], two_pi_f=1.5, events=None)
    assert (made.t_top, made.two_pi_f, made.events) == (now.t_top, 1.5, None)
    for more in ([13.0], [13.0, 100.0], [13.0, 100.0, None]):
        with pytest.raises(TypeError, match="positional arguments but"):
            _common.Stimulus(*values[:13], *more)


def test_the_constructors_signature_is_its_fields():
    sig = inspect.signature(_common.Stimulus)
    fields = dataclasses.fields(_common.Stimulus)
    assert list(sig.parameters) == [f.name for f in fields]
    kind = inspect.Parameter
    assert [p.kind for p in sig.parameters.values()] == (
        [kind.POSITIONAL_OR_KEYWORD] * 13 + [kind.KEYWORD_ONLY] * 2
    )
    assert [p.default for p in sig.parameters.values()] == (
        [kind.empty] * 5 + [None] * 10
    )
    assert [f.default for f in fields[5:]] == [None] * 10
    values = list(vars(ramp()).values())
    sig.bind(*values[:13], two_pi_f=1.5)
    with pytest.raises(TypeError, match="too many positional arguments"):
        sig.bind(*values[:14])
