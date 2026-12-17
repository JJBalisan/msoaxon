"""Every setting against values recorded from mode="exact" (#28, A2).

The cases are tests/settings_cases.py's. Native mode has to give the values in
tests/settings_fixtures.json within the tolerances approved for the same
quantities in test_parity.py (D8): P1's for a trace, P3a's and P3c's for a
threshold. Until the "parity fixtures" workflow has made that file, and
for as long as mode="exact" exists, the same cases are also compared with a
live exact run; that half takes a minute or two and runs nightly.
"""

import dataclasses
import inspect
import json
import pathlib

import numpy as np
import pytest
import settings_cases
import test_parity

from msoaxon import _fast, multi, synaptic, two

FIXTURES = pathlib.Path(__file__).with_name("settings_fixtures.json")
CASES, SEARCHES = settings_cases.CASES, settings_cases.SEARCHES
TRACE = test_parity.TOLERANCES["P1"]  # mV
THRESHOLD = test_parity.TOLERANCES["P3a"]
# a run that stops on a spike ends at the crossing, which P3d's 0.5 us
# covers; every other run ends at t_end exactly
STOP_MS = 5e-4

NEEDS_EXT = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
NEEDS_FIXTURES = pytest.mark.skipif(
    not FIXTURES.exists(),
    reason="no fixtures yet: run the parity fixtures workflow, commit its file",
)


@pytest.fixture(scope="module")
def fixtures():
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setenv(_fast.MODE_ENV, "native")


def compare(name, got, want):
    """Assert that two samples of one case agree."""
    stops = "stop_on_spike" in CASES[name].run
    assert abs(got["t_last"] - want["t_last"]) <= (STOP_MS if stops else 0)
    assert got.keys() == want.keys()
    for key in got.keys() - {"t_last"}:
        np.testing.assert_allclose(
            got[key], want[key], **TRACE, err_msg=f"{name}: {key}"
        )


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


def settings(case):
    """The keywords a case sets, as (where, name)."""
    given = {"knobs": case.knobs, "syn": case.syn}
    if case.morph:
        given["morph"] = case.morph[1]
    return [(w, k) for w, kw in given.items() for k in kw if k != "events"]


def without(case, where, key):
    """The case with one keyword left at its default."""
    if where == "morph":
        builder, kw = case.morph
        new = (builder, {k: v for k, v in kw.items() if k != key})
    else:
        new = {k: v for k, v in getattr(case, where).items() if k != key}
    return dataclasses.replace(case, **{where: new})


def differs(a, b):
    """Whether two samples are ten times TRACE apart anywhere."""
    if a["t_last"] != b["t_last"] or a.keys() != b.keys():
        return True
    return any(
        not np.allclose(a[k], b[k], rtol=1e-3, atol=5e-2)
        for k in a.keys() - {"t_last"}
    )


@NEEDS_EXT
def test_every_setting_changes_a_case(native, monkeypatch):
    # a case whose trace is the same without its setting checks nothing
    silent = {}
    for name, case in list(CASES.items()):
        for where, key in settings(case):
            what = (case.model, where, key)
            if silent.setdefault(what, True):
                monkeypatch.setitem(CASES, "less", without(case, where, key))
                try:
                    less = settings_cases.sample("less")
                except ValueError:  # another keyword needs this one
                    continue
                silent[what] = not differs(settings_cases.sample(name), less)
    print([k for k, v in silent.items() if v])
    assert [k for k, v in silent.items() if v] == []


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


@NEEDS_FIXTURES
def test_the_fixtures_are_complete_and_from_the_workflow(fixtures):
    recorded = [*fixtures["traces"], *fixtures["searches"]]
    assert {*CASES, *SEARCHES} - set(recorded) == settings_cases.AWAITING
    assert set(fixtures["traces"]) <= set(CASES)
    assert set(fixtures["searches"]) <= set(SEARCHES)
    batches = fixtures["provenance"]
    assert sorted(x for b in batches for x in b["added"]) == sorted(recorded)
    for batch in batches:
        test_parity.check_provenance(batch)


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


def test_recording_only_adds(load_script, monkeypatch):
    script = load_script("parity_settings")
    cases = {
        "CASES": {"a": None, "b": None},
        "sample": lambda name: {"t_last": 15.0, "soma": [name]},
        "SEARCHES": {"s": lambda: 2.0},
    }
    parity = {"provenance": lambda argv: {"commit": "new"}}
    monkeypatch.setattr(
        script.runpy,
        "run_path",
        lambda path: cases if path.endswith("settings_cases.py") else parity,
    )
    old = {
        "provenance": [{"commit": "old", "added": ["a"]}],
        "traces": {"a": {"t_last": 15.0, "soma": ["as it was"]}},
        "searches": {},
    }
    new = script.record(old, [])
    assert new["traces"]["a"] == old["traces"]["a"]
    assert new["traces"]["b"]["soma"] == ["b"]
    assert new["provenance"][0] == old["provenance"][0]
    assert new["provenance"][1]["added"] == ["b", "s"]
    assert json.loads(script.dumps(new)) == new
    assert script.record(new, []) == new  # nothing left to add
