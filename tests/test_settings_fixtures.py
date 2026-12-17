"""Every setting against values recorded from mode="exact" (#28, A2).

The cases are tests/settings_cases.py's. Native mode has to give the values in
tests/settings_fixtures.json within the tolerances approved for the same
quantities in test_parity.py (D8): P1's for a trace, P3a's and P3c's for a
threshold; CROSSING_MS is for a spike's time. Until the
"parity fixtures" workflow has made that file, and for as long as mode="exact"
exists, the same cases are also compared with a live exact run; that half
takes a minute or two and runs nightly.
"""

import copy
import dataclasses
import inspect
import itertools
import json
import pathlib

import numpy as np
import pytest
import settings_cases
import test_parity

from msoaxon import _fast, models, multi, synaptic, two

FIXTURES = pathlib.Path(__file__).with_name("settings_fixtures.json")
CASES, SEARCHES = settings_cases.CASES, settings_cases.SEARCHES
TRACE = test_parity.TOLERANCES["P1"]  # mV
THRESHOLD = test_parity.TOLERANCES["P3a"]
# When a spike begins or ends [ms]: approved by JJ, 17 Dec 2026. Native and
# exact differ by 0.02 us at most over the crossings of these cases
CROSSING_MS = 1e-4
COMMAND = "uv run scripts/parity_settings.py --out settings_fixtures.json"

NEEDS_EXT = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
NEEDS_FIXTURES = pytest.mark.skipif(
    settings_cases.BOOTSTRAP,
    reason="no fixtures yet: run the parity fixtures workflow, commit its "
    "file and set BOOTSTRAP to False",
)


@pytest.fixture(scope="module")
def fixtures():
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv(_fast.MODE_ENV, "native")


def compare(name, got, want):
    """Assert that two samples of one case agree."""
    # a run that stops on a spike ends at that crossing, every other at t_end
    stops = "stop_on_spike" in CASES[name].run
    off = abs(got["t_last"] - want["t_last"])
    assert off <= (CROSSING_MS if stops else 0), f"{name}: t_last"
    assert got["v"].keys() == want["v"].keys()
    for key, v in want["v"].items():
        np.testing.assert_allclose(
            got["v"][key], v, **TRACE, err_msg=f"{name}: {key}"
        )
    assert got["crossings"].keys() == want["crossings"].keys()
    for key, way in itertools.product(want["crossings"], ("up", "down")):
        new, old = (x["crossings"][key][way] for x in (got, want))
        what = f"{name}: {key}, going {way}: {new}, not {old}"
        assert len(new) == len(old), what
        assert all(
            abs(a - b) <= CROSSING_MS for a, b in zip(new, old, strict=True)
        ), what


# --- what the cases cover --------------------------------------------------


def used(of):
    """The keywords given at least once, for each function with settings."""
    if of is synaptic.Event:
        events = [e for c in CASES.values() for e in c.syn.get("events", ())]
        default = synaptic.Event(0.0)
        return {
            f
            for f in synaptic.Event.__dataclass_fields__
            if any(getattr(e, f) != getattr(default, f) for e in events)
        }
    keywords = {
        multi.membrane: [c.knobs for c in CASES.values() if c.model == "multi"],
        two.get_params: [c.knobs for c in CASES.values() if c.model == "two"],
        synaptic.SynParams: [c.syn for c in CASES.values()],
        multi.with_dendrites: [
            c.morph[1]
            for c in CASES.values()
            if c.morph and c.morph[0] == "with_dendrites"
        ],
        multi.with_axon: [
            c.morph[1]
            for c in CASES.values()
            if c.morph and c.morph[0] == "with_axon"
        ],
    }
    return {k for kw in keywords[of] for k in kw}


@pytest.mark.parametrize(
    "of,elsewhere",
    [
        # arguments that are no setting, or that every case passes
        (multi.membrane, {"v0", "morph"}),
        (two.get_params, {"v0", "node", "input_node", "model_type"}),
        (synaptic.SynParams, {"t_end"}),
        (synaptic.Event, set()),
        (multi.with_dendrites, set()),
        (multi.with_axon, set()),
    ],
    ids=lambda x: getattr(x, "__name__", ""),
)
def test_every_setting_has_a_case(of, elsewhere):
    missing = set(inspect.signature(of).parameters) - elsewhere - used(of)
    assert not missing, (
        f"{of.__name__}: no case in settings_cases.py sets {sorted(missing)}; "
        "add one, and its name to AWAITING"
    )


def numbers(case):
    """The keywords a case sets to one number; not an event's or a run's."""
    given = {
        **{f"knobs/{k}": v for k, v in case.knobs.items()},
        **{f"syn/{k}": v for k, v in case.syn.items() if k != "events"},
        **{f"morph/{k}": v for k, v in (case.morph or ("", {}))[1].items()},
    }
    return {
        k: float(v)
        for k, v in given.items()
        if isinstance(v, int | float) and not isinstance(v, bool)
    }


def test_no_case_gives_two_keywords_the_same_number():
    # or swapping the two would change nothing. Only the keywords that are one
    # number each, of the model, the morphology and SynParams: not an event's
    # fields, a run's settings, or pairs and lists of numbers
    twice = {}
    for name, case in CASES.items():
        given = numbers(case)
        same = [
            (a, b)
            for a, b in itertools.combinations(given, 2)
            if given[a] == given[b]
        ]
        if same:
            twice[name] = same
    assert twice == {}


def less(case):
    """Yields (what, the case without it) for everything a case sets.

    what is a keyword, a field of an event, or one whole event of the list.
    tol and max_step change a result by less than any tolerance: they have
    test_the_solver_settings_reach_the_solver.
    """

    def put(where, **kw):
        return dataclasses.replace(case, **{where: kw})

    for where in ("knobs", "syn", "run"):
        given = getattr(case, where)
        for key in given.keys() - {"events", "tol", "max_step"}:
            rest = {k: v for k, v in given.items() if k != key}
            if key == "input_node2":  # its stimulus needs one: the soma
                rest[key] = 1
            yield (where, key), put(where, **rest)
    if case.morph:
        builder, given = case.morph
        for key in given:
            rest = {k: v for k, v in given.items() if k != key}
            yield (
                (builder, key),
                dataclasses.replace(case, morph=(builder, rest)),
            )
    events = case.syn.get("events", ())
    for i, event in enumerate(events):
        others = events[:i] + events[i + 1 :]
        if others:  # the stimulus needs one
            yield ("event", i, events), put("syn", events=others)
        # t has no default: 0.5 ms later instead
        default = synaptic.Event(event.t + 0.5)
        for f in synaptic.Event.__dataclass_fields__:
            if getattr(event, f) != getattr(default, f):
                new = dataclasses.replace(event, **{f: getattr(default, f)})
                one = (*events[:i], new, *events[i + 1 :])
                yield ("Event", f), put("syn", events=one)


def differs(a, b):
    """Whether two samples are clearly apart, at ten times each tolerance."""
    if a["v"].keys() != b["v"].keys():
        return True
    if abs(a["t_last"] - b["t_last"]) > 10 * CROSSING_MS:
        return True
    return any(
        not np.allclose(a["v"][k], b["v"][k], rtol=1e-3, atol=5e-2)
        for k in a["v"]
    )


@NEEDS_EXT
def test_everything_a_case_sets_changes_its_result(native):
    # a case whose trace is the same without its setting checks nothing. One
    # case is enough for a keyword; every event has to count in its own list
    silent = {}
    for case in CASES.values():
        full = None
        for what, reduced in less(case):
            key = (case.model, *what)
            if not silent.setdefault(key, True):
                continue
            fn, args, kw = settings_cases.build(case)
            full = full or fn(*args, **kw)
            try:
                fn, args, kw = settings_cases.build(reduced)
                run = fn(*args, **kw)
            except ValueError:  # another keyword needs this one
                continue
            # both at the full case's times
            silent[key] = run[0][-1] == full[0][-1] and not differs(
                settings_cases.summary(case, *full),
                settings_cases.summary(
                    dataclasses.replace(case, run=reduced.run), *run
                ),
            )
    assert [k for k, v in silent.items() if v] == []


@NEEDS_EXT
@pytest.mark.parametrize("model", ["multi", "two"])
def test_the_solver_settings_reach_the_solver(model, native):
    def run(**kw):
        case = dataclasses.replace(CASES[f"{model}/run/tolerance"], run=kw)
        fn, args, kw = settings_cases.build(case)
        return fn(*args, **kw)[0]

    def given(name):
        return CASES[f"{model}/run/{name}"].run

    t = run()
    assert len(run(**given("tolerance"))) > 1.2 * len(t)
    step = given("max-step")["max_step"]
    assert np.diff(t).max() > 2 * step
    assert np.diff(run(**given("max-step"))).max() <= step * (1 + 1e-9)


# --- against mode="exact" --------------------------------------------------


@NEEDS_EXT
@pytest.mark.exact_equivalence
@pytest.mark.parametrize("name", CASES)
def test_native_matches_exact(name):
    compare(
        name,
        settings_cases.sample(name, "native"),
        settings_cases.sample(name, "exact"),
    )


@NEEDS_EXT
@pytest.mark.exact_equivalence
@pytest.mark.parametrize("name", SEARCHES)
def test_native_search_matches_exact(name, monkeypatch):
    got = {}
    for mode in ("native", "exact"):
        monkeypatch.setenv(_fast.MODE_ENV, mode)
        got[mode] = SEARCHES[name]()
    np.testing.assert_allclose(got["native"], got["exact"], **THRESHOLD)


# --- against what it gave --------------------------------------------------


def check(fixtures):
    """Assert that the file is complete, sound and the workflow's.

    Runs no model, so it holds with and without the extension.
    """
    values = {**fixtures["traces"], **fixtures["searches"]}
    names = {*CASES, *SEARCHES}
    assert set(fixtures["traces"]) <= set(CASES)
    assert set(fixtures["searches"]) <= set(SEARCHES)
    assert names - set(values) == settings_cases.AWAITING
    batches = fixtures["provenance"]
    assert sorted(x for b in batches for x in b["added"]) == sorted(values)
    for batch in batches:
        test_parity.check_provenance(batch, COMMAND)
    wrong = [
        p for k, v in values.items() for p in settings_cases.problems(k, v)
    ]
    assert wrong == []
    assert fixtures["definitions"].keys() == values.keys()
    changed = [
        k
        for k, v in fixtures["definitions"].items()
        if v != settings_cases.fingerprint(k)
    ]
    assert changed == [], "recorded for another definition: use a new name"


def test_the_file_is_there_once_it_was_recorded():
    # no skip: deleting the file has to fail
    assert FIXTURES.exists() != settings_cases.BOOTSTRAP


def test_exact_mode_is_there_until_everything_is_recorded():
    left = settings_cases.BOOTSTRAP or settings_cases.AWAITING
    assert "exact" in _fast.MODES or not left


@NEEDS_FIXTURES
def test_the_fixtures_are_complete_and_from_the_workflow(fixtures):
    check(fixtures)


@NEEDS_FIXTURES
@NEEDS_EXT
def test_native_matches_the_fixtures(fixtures, native):
    for name, want in fixtures["traces"].items():
        compare(name, settings_cases.sample(name), want)


@NEEDS_FIXTURES
@NEEDS_EXT
def test_native_searches_match_the_fixtures(fixtures, native):
    for name, want in fixtures["searches"].items():
        np.testing.assert_allclose(
            SEARCHES[name](), want, **THRESHOLD, err_msg=name
        )


# --- faults that must not pass ----------------------------------------------


def blank(name):
    """A value of the right form for a name, from no run."""
    if name in SEARCHES:
        return 100.0
    case = CASES[name]
    last = 5.5 if "stop_on_spike" in case.run else settings_cases.T_END
    cols = settings_cases.columns(case)
    count = sum(s <= last for s in settings_cases.times(case))
    kinds = ["spike", "terminal"] if "end" in cols else ["spike"]
    return {
        "t_last": last,
        "v": {k: [-60.0] * count for k in cols},
        "crossings": {k: {"up": [5.3], "down": [5.4]} for k in kinds},
    }


@pytest.fixture(scope="module")
def made_up():
    """A file with a made-up value for every name."""
    parity = json.loads(test_parity.FIXTURES.read_text(encoding="utf-8"))
    names = [*CASES, *SEARCHES]
    prov = {**parity["provenance"]["P1"], "command": COMMAND, "added": names}
    return {
        "provenance": [prov],
        "definitions": {k: settings_cases.fingerprint(k) for k in names},
        "traces": {k: blank(k) for k in CASES},
        "searches": {k: blank(k) for k in SEARCHES},
    }


@pytest.fixture
def form(made_up, monkeypatch):
    """A file that check() accepts: it holds every name, so none is awaited.

    The names in AWAITING today do not count here, so that adding one does not
    change what the tests of the faults below see.
    """
    monkeypatch.setattr(settings_cases, "AWAITING", frozenset())
    return copy.deepcopy(made_up)


TRACE_CASE = "multi/events/one"
INHIBITED = "two/scott-2010-na/inhibited pair [nS]"
NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    "path,value",
    [
        (("traces", TRACE_CASE, "v", "soma", 3), NAN),
        (("traces", TRACE_CASE, "v", "end", 0), INF),
        (("traces", TRACE_CASE, "v", "end", 0), None),
        (("traces", TRACE_CASE, "v", "axon"), [-60.0]),
        (("traces", TRACE_CASE, "v", "axon"), None),
        (("traces", TRACE_CASE, "v"), {"soma": [-60.0]}),
        (("traces", TRACE_CASE, "t_last"), NAN),
        (("traces", TRACE_CASE, "t_last"), 14.9),
        (("traces", "multi/run/stops on the spike", "t_last"), 15.0),
        (("traces", TRACE_CASE, "crossings"), {}),
        (("traces", TRACE_CASE, "crossings", "spike", "up", 0), NAN),
        (("traces", TRACE_CASE, "crossings", "spike", "up", 0), 5.5),
        (("traces", TRACE_CASE, "crossings", "spike", "up"), []),
        (("traces", TRACE_CASE, "crossings", "terminal"), {"up": []}),
        (("traces", TRACE_CASE), None),
        (("searches", "multi/25 C/pair [nS]"), None),
        (("searches", "multi/25 C/pair [nS]"), INF),
        (("searches", "multi/25 C/pair [nS]"), "20"),
        (("definitions", TRACE_CASE), "0" * 16),
        (("provenance", 0, "commit"), "0" * 40),
        (("provenance", 0, "commit"), None),
        (("provenance", 0, "tree"), None),
        (("provenance", 0, "github_run"), None),
        (("provenance", 0, "command"), "uv run scripts/parity.py"),
        (("provenance", 0, "added"), []),
    ],
)
def test_a_fault_in_the_file_is_refused(path, value, form):
    check(form)
    *to, last = path
    at = form
    for key in to:
        at = at[key]
    at[last] = value
    with pytest.raises(AssertionError):
        check(form)


@pytest.mark.parametrize("key", ["definitions", "traces"])
def test_a_missing_case_is_refused(key, form):
    del form[key][TRACE_CASE]
    with pytest.raises(AssertionError):
        check(form)


def test_only_an_awaited_name_may_be_missing(form, monkeypatch):
    monkeypatch.setattr(settings_cases, "AWAITING", frozenset({TRACE_CASE}))
    with pytest.raises(AssertionError):
        check(form)  # recorded, and still awaited
    del form["traces"][TRACE_CASE], form["definitions"][TRACE_CASE]
    form["provenance"][0]["added"].remove(TRACE_CASE)
    check(form)
    monkeypatch.setattr(settings_cases, "AWAITING", frozenset())
    with pytest.raises(AssertionError):
        check(form)


@pytest.mark.parametrize(
    "name,change",
    [
        (TRACE_CASE, {"stim": ("Events", 0.0, 0.0, 1.1)}),
        (TRACE_CASE, {"v0": -67.0}),
        (TRACE_CASE, {"syn": {"events": (synaptic.Event(5.0, 1, 111.0),)}}),
        ("two/params/gkht/pair", {"knobs": {"gKHT": 301.0}}),
        ("multi/axon/diameter", {"morph": ("with_axon", {"diameter": 1.6})}),
        ("two/run/tolerance", {"run": {}}),
    ],
)
def test_a_changed_case_under_an_old_name_is_refused(
    name, change, form, monkeypatch
):
    new = dataclasses.replace(CASES[name], **change)
    monkeypatch.setitem(CASES, name, new)
    with pytest.raises(AssertionError, match="another definition"):
        check(form)


def test_a_changed_sampling_search_or_preset_is_refused(form, monkeypatch):
    old = settings_cases.fingerprint("two/params/scott-2010-na/pair")
    with monkeypatch.context() as m:
        m.setattr(settings_cases, "SPIKE_MV", 11.0)
        with pytest.raises(AssertionError, match="another definition"):
            check(form)
    with monkeypatch.context() as m:
        search = settings_cases.SEARCHES["two/gm/pair [nS]"]
        m.setitem(SEARCHES, "two/gkht2/pair [nS]", search)
        with pytest.raises(AssertionError, match="another definition"):
            check(form)
    case = CASES["two/params/scott-2010-na/pair"]
    preset = {k: v + 1 for k, v in case.knobs.items() if v is not True}
    new = dataclasses.replace(case, knobs={**case.knobs, **preset})
    monkeypatch.setitem(CASES, "two/params/scott-2010-na/pair", new)
    assert settings_cases.fingerprint("two/params/scott-2010-na/pair") != old


@pytest.mark.parametrize(
    "of,field,value,name",
    [
        (synaptic.Event, "e_rev", -15.0, TRACE_CASE),
        (synaptic.Event, "tau", (0.1, 0.2), "two/events/one"),
        (synaptic.PairSource, "start", 6.0, INHIBITED),
        (synaptic.Inhibition, "e_rev", -70.0, INHIBITED),
        (models.Two, "tol", 1e-9, "two/gm/pair [nS]"),
        (models.Multi, "v0", -67.0, "multi/25 C/pair [nS]"),
    ],
)
def test_a_changed_default_is_refused(
    of, field, value, name, form, monkeypatch
):
    # what a case left at the default is then another value
    old = settings_cases.fingerprint(name)
    given = of.__getattribute__

    def get(self, key):
        x = given(self, key)
        if key != field or x != of.__dataclass_fields__[field].default:
            return x
        return value

    check(form)
    monkeypatch.setattr(of, "__getattribute__", get)
    assert settings_cases.fingerprint(name) != old
    with pytest.raises(AssertionError, match="another definition"):
        check(form)


def test_a_new_field_is_refused_until_its_old_meaning_is_given(
    form, monkeypatch
):
    def event(new):
        """synaptic.Event with another field, new, of this default."""
        cls = dataclasses.make_dataclass(
            "Event",
            [("new", float, new)],
            bases=(synaptic.Event,),
            frozen=True,
        )
        one = {"events": (cls(5.0, 1, 110.0),)}
        return dataclasses.replace(CASES[TRACE_CASE], syn=one)

    monkeypatch.setitem(CASES, TRACE_CASE, event(0.0))
    with pytest.raises(AssertionError, match="another definition"):
        check(form)
    added = {("Event", "new"): 0.0}
    monkeypatch.setattr(settings_cases, "ADDED_FIELDS", added)
    check(form)
    # and a default changed later shows
    monkeypatch.setitem(CASES, TRACE_CASE, event(1.0))
    with pytest.raises(AssertionError, match="another definition"):
        check(form)


@NEEDS_EXT
def test_a_spike_lost_or_moved_by_20_us_is_seen(native):
    name = "two/run/events scaled"
    fn, args, kw = settings_cases.build(CASES[name])
    t, x = fn(*args, **kw)
    want = settings_cases.summary(CASES[name], t, x)
    compare(name, want, want)
    assert len(want["crossings"]["spike"]["up"]) == 1

    def without_the_voltages(x):
        # what the crossings alone see
        return {**settings_cases.summary(CASES[name], t, x), "v": want["v"]}

    gone, moved = x.copy(), x.copy()
    gone[:, 1] = np.minimum(x[:, 1], x[:, 0] + settings_cases.SPIKE_MV - 0.01)
    for col in range(2):
        moved[:, col] = np.interp(t - 0.02, t, x[:, col])
    for bad in (gone, moved):
        with pytest.raises(AssertionError, match="spike, going up"):
            compare(name, without_the_voltages(bad), want)
        with pytest.raises(AssertionError, match="soma|axon"):
            compare(name, settings_cases.summary(CASES[name], t, bad), want)


# --- the recorder -----------------------------------------------------------


@pytest.fixture
def recorder(load_script, monkeypatch):
    """scripts/parity_settings.py with two cases and a search, and no runs."""
    script = load_script("parity_settings")
    cases = {
        "CASES": {"a": None, "b": None},
        "sample": lambda name: {"t_last": 15.0, "soma": [name]},
        "SEARCHES": {"s": lambda: 2.0},
        "fingerprint": lambda name: f"print of {name}",
        "problems": lambda name, value: [],
    }
    parity = {"provenance": lambda argv: {"commit": "new"}}
    monkeypatch.setattr(
        script.runpy,
        "run_path",
        lambda path: cases if path.endswith("settings_cases.py") else parity,
    )
    return script, cases


OLD = {
    "provenance": [{"commit": "old", "added": ["a"]}],
    "definitions": {"a": "print of a"},
    "traces": {"a": {"t_last": 15.0, "soma": ["as it was"]}},
    "searches": {},
}


def test_recording_only_adds(recorder):
    script, _ = recorder
    new = script.record(OLD, [])
    assert new["traces"]["a"] == OLD["traces"]["a"]
    assert new["traces"]["b"]["soma"] == ["b"]
    assert new["provenance"][0] == OLD["provenance"][0]
    assert new["provenance"][1]["added"] == ["b", "s"]
    assert new["definitions"] == {k: f"print of {k}" for k in "abs"}
    assert json.loads(script.dumps(new)) == new
    assert script.record(new, []) == new  # nothing left to add


def test_recording_refuses_a_changed_case(recorder):
    script, cases = recorder
    cases["fingerprint"] = lambda name: f"another print of {name}"
    with pytest.raises(SystemExit, match="'a'"):
        script.record(OLD, [])


def test_recording_refuses_a_value_that_is_not_finite(recorder):
    script, cases = recorder
    cases["problems"] = lambda name, value: [f"{name} is bad"]
    with pytest.raises(SystemExit, match="b is bad"):
        script.record(OLD, [])
    bad = {**OLD, "searches": {"s": NAN}}
    with pytest.raises(ValueError, match="JSON"):
        script.dumps(bad)
