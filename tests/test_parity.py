"""Parity harness skeleton for the #28 Rust port (docs/design/rust-port.md).

Runs the Python reference (mode="exact") on a golden case and compares it
with the port at the golden-trace tolerance (decision A4). The port is the
crate driving a whole run, reached through the PyO3 binding (msoaxon_fast,
Q6): since PR 5, native mode's _solve.integrate makes one call to the
crate's whole-run driver, msoaxon_fast.Integrator.run_segments, per run.

PR 2 (Q2) adds checks P1-P4 against the reference fixtures that
scripts/parity.py writes (tests/parity_fixtures.json, generated only by the
"parity fixtures" workflow on ubuntu-24.04, Q4). The run checked against
them is native mode, the port; TOLERANCES is D8's table. They are
slow, need the fast extra, and skip while no fixtures are committed.

The port test needs the fast extra:

    uv sync --extra fast
    uv run pytest tests/test_parity.py -n 0 -rxXs
"""

import json
import math
import os
import pathlib
import re
import runpy
import types

import numpy as np
import pytest
import test_golden

from msoaxon import _fast, multi, two

HERE = pathlib.Path(__file__).resolve().parent
FIXTURES = HERE / "parity_fixtures.json"
PARITY = HERE.parent / "scripts" / "parity.py"
# D8 (docs/design/rust-port.md, section 3), approved 30 Nov 2026: per check,
# assert_allclose's rtol and atol in the check's own unit. P1 also needs
# t_last equal exactly; P4 is exact. P3g's reference is publish_tables.py's
# native run, not these fixtures.
TOLERANCES = {
    "P1": {"rtol": 1e-4, "atol": 5e-3},  # mV
    "P2": {"rtol": 2e-4, "atol": 0.0},  # each search value
    "P3a": {"rtol": 2e-4, "atol": 0.0},  # rheobase, 10 mV [pA]
    "P3b": {"rtol": 2e-4, "atol": 0.0},  # rheobase, 50% [pA]
    "P3c": {"rtol": 2e-4, "atol": 0.0},  # coincident threshold [nS]
    "P3d": {"rtol": 0.0, "atol": 0.5},  # 3% window [us]
    "P3e": {"rtol": 0.0, "atol": 0.06},  # spike amplitude [mV]
    "P3f": {"rtol": 1e-3, "atol": 0.0},  # passive step: rin_peak, tau
    "P4": {"rtol": 0.0, "atol": 0.0},  # halving outputs / Q
}

CASE = "multi/EPSG"


class PortMismatchError(AssertionError):
    """The port's trace is missing or differs from the reference."""


class ParityError(AssertionError):
    """A value differs from its reference fixture beyond its tolerance."""


def tolerance(check, key):
    """The D8 row for a fixture key: P3's keys start with their sub-check."""
    return TOLERANCES[key.split("/")[0] if check == "P3" else check]


RECORDER = "uv run scripts/parity.py --out parity_fixtures.json"


def check_provenance(prov, command=RECORDER):
    """Assert that one check's fixtures come from the parity-fixtures job.

    A pull_request run checks out a merge ref, so the event must be
    workflow_dispatch and the ref main's, recorded in the `github` key. The
    commit must be the one that GitHub ran, and command the workflow's.
    """
    assert prov["mode"] == "exact"
    assert prov["tree_clean"]
    assert prov["runner_image"]["ImageOS"] == "ubuntu24"
    assert prov["python"].startswith("3.13.")
    event, ref = (
        prov["github"][k] for k in ("GITHUB_EVENT_NAME", "GITHUB_REF")
    )
    assert event == "workflow_dispatch", f"event {event}, not workflow_dispatch"
    assert ref == "refs/heads/main", f"ref {ref}, not refs/heads/main"
    for key in ("commit", "tree"):
        sha = str(prov[key])
        assert re.fullmatch("[0-9a-f]{40}", sha), f"{key} {sha}, no full SHA"
    sha = prov["github"]["GITHUB_SHA"]
    assert prov["commit"] == sha, f"commit {prov['commit']}, not {sha}"
    run = str(prov["github_run"])
    assert re.fullmatch("[1-9][0-9]*", run), f"github_run {run}, no run id"
    assert prov["command"] == command, f"command {prov['command']}"


def compare_check(check, got, want):
    """Raise ParityError unless every value of a check is within tolerance."""
    if sorted(got) != sorted(want):
        raise ParityError(f"{check}: keys {sorted(set(got) ^ set(want))}")
    for key, ref in want.items():
        tol, value = tolerance(check, key), got[key]
        try:
            if check == "P1":
                compare(value, ref, tol)
            elif ref is None or value is None:
                assert value is ref, f"{value} vs {ref}"
            else:
                np.testing.assert_allclose(value, ref, equal_nan=True, **tol)
        except AssertionError as e:
            raise ParityError(f"{check} {key}: {e}") from None


def compare(got, want, tol=None):
    """Raise PortMismatchError unless got agrees with want (check P1).

    tol is assert_allclose's rtol and atol, the golden traces' by default
    (compare_check passes TOLERANCES["P1"]).
    """
    tol = test_golden.TOLERANCE if tol is None else tol
    if got is None:
        raise PortMismatchError("the port produced no trace")
    if got["t_last"] != want["t_last"]:
        raise PortMismatchError(f"t_last {got['t_last']} != {want['t_last']}")
    for key in ("soma", "axon"):
        try:
            np.testing.assert_allclose(got[key], want[key], **tol)
        except AssertionError as e:
            raise PortMismatchError(f"{key}: {e}") from None


def port_trace(case, monkeypatch):
    """The port's trace for case: native mode, through the whole-run driver."""
    calls = []
    real = _fast.Native.run_segments

    def spy(self, *args):
        calls.append(args)
        return real(self, *args)

    monkeypatch.setattr(_fast.Native, "run_segments", spy)
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    trace = test_golden.sample(case, mode="native")
    assert len(calls) == 1, "the run did not go through run_segments once"
    return trace


@pytest.fixture(scope="module")
def golden():
    return json.loads(test_golden.GOLDEN.read_text())


def test_compare_accepts_the_reference_itself(golden):
    compare(golden[CASE], golden[CASE])


def test_compare_rejects_a_perturbed_trace(golden):
    bad = dict(golden[CASE], soma=[v + 0.1 for v in golden[CASE]["soma"]])
    with pytest.raises(PortMismatchError, match="soma"):
        compare(bad, golden[CASE])
    with pytest.raises(PortMismatchError, match="t_last"):
        compare(dict(golden[CASE], t_last=19.0), golden[CASE])
    with pytest.raises(PortMismatchError, match="no trace"):
        compare(None, golden[CASE])


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
def test_port_matches_python_reference(golden, monkeypatch):
    want = test_golden.sample(CASE, mode="exact")
    # the reference still matches the committed golden trace; a failure
    # here is a real one, not the expected PortMismatch
    try:
        compare(want, golden[CASE])
    except PortMismatchError as e:
        pytest.fail(f"reference drifted from the golden trace: {e}")
    compare(port_trace(CASE, monkeypatch), want)


def test_tolerance_table_covers_p1_to_p4():
    assert set(TOLERANCES) == {"P1", "P2", "P4"} | {f"P3{c}" for c in "abcdef"}


def test_a_tighter_tolerance_fails(monkeypatch):
    want = {"P3c/multi/10mV": 48.01, "P3d/multi/model_us": 201.2}
    got = {"P3c/multi/10mV": 48.01 * (1 + 1.5e-4), "P3d/multi/model_us": 201.6}
    compare_check("P3", got, want)
    monkeypatch.setitem(TOLERANCES, "P3c", {"rtol": 1e-4, "atol": 0.0})
    with pytest.raises(ParityError, match="P3c/multi/10mV"):
        compare_check("P3", got, want)
    monkeypatch.setitem(TOLERANCES, "P3d", {"rtol": 0.0, "atol": 0.3})
    with pytest.raises(ParityError, match="P3"):
        compare_check("P3", want | {"P3d/multi/model_us": 201.6}, want)


def test_the_p1_row_is_the_one_used(golden, monkeypatch):
    # a 4 uV shift is inside the golden tolerance (atol 5e-3 mV); tightening
    # TOLERANCES["P1"] alone must make it fail
    case = sorted(golden)[0]
    want = {case: golden[case]}
    got = {
        case: dict(golden[case], soma=[v + 0.004 for v in golden[case]["soma"]])
    }
    compare_check("P1", got, want)
    monkeypatch.setitem(TOLERANCES, "P1", {"rtol": 0.0, "atol": 0.0})
    with pytest.raises(ParityError, match=f"P1 {case}: soma"):
        compare_check("P1", got, want)


def test_compare_check_rejects_missing_keys_and_none():
    with pytest.raises(ParityError, match="keys"):
        compare_check("P2", {}, {"a": [1.0]})
    with pytest.raises(ParityError, match="P3e"):
        compare_check("P3", {"P3e/two/2.0x": None}, {"P3e/two/2.0x": 12.9})


def _parity_main(monkeypatch, run_id):
    """scripts/parity.py's main with each check stubbed to {name: run_id}."""
    script = runpy.run_path(str(PARITY))
    for name in script["CHECKS"]:
        monkeypatch.setitem(
            script["CHECKS"], name, lambda name=name: {name: run_id}
        )
    monkeypatch.setenv("GITHUB_RUN_ID", run_id)
    # main() sets MSOAXON_MODE itself; setting it here first makes
    # monkeypatch put back what was there when the test ends
    monkeypatch.setenv(_fast.MODE_ENV, script["MODE"])
    return script["main"]


def test_only_keeps_the_provenance_of_the_checks_it_keeps(
    tmp_path, monkeypatch
):
    out = tmp_path / "fixtures.json"
    _parity_main(monkeypatch, "first")(["--out", str(out)])
    _parity_main(monkeypatch, "second")(["--out", str(out), "--only", "P2"])
    data = json.loads(out.read_text())
    prov = data["provenance"]
    assert sorted(prov) == ["P1", "P2", "P3", "P4"]
    for name in ("P1", "P3", "P4"):
        assert data[name] == {name: "first"}
        assert prov[name]["github_run"] == "first"
        assert "--only" not in prov[name]["command"]
    assert data["P2"] == {"P2": "second"}
    assert prov["P2"]["github_run"] == "second"
    assert prov["P2"]["command"].endswith("--only P2")
    assert all(isinstance(p["wall_time_s"], float) for p in prov.values())


@pytest.mark.parametrize("before", [None, "native"])
def test_main_leaves_the_mode_env_as_it_found_it(tmp_path, monkeypatch, before):
    # main() sets MSOAXON_MODE for its pool workers; through _parity_main
    # that must not outlive the test, or the rest of the worker runs exact
    if before is None:
        monkeypatch.delenv(_fast.MODE_ENV, raising=False)
    else:
        monkeypatch.setenv(_fast.MODE_ENV, before)
    out = tmp_path / "fixtures.json"
    with pytest.MonkeyPatch.context() as mp:
        _parity_main(mp, "run")(["--out", str(out), "--only", "P4"])
    assert os.environ.get(_fast.MODE_ENV) == before


def test_provenance_records_the_github_event(tmp_path, monkeypatch):
    out = tmp_path / "fixtures.json"
    env = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": "0" * 40,
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    _parity_main(monkeypatch, "run")(["--out", str(out), "--only", "P4"])
    prov = json.loads(out.read_text())["provenance"]["P4"]
    assert prov["github"] == env


def _good_provenance():
    return {
        "commit": "0" * 40,
        "tree": "1" * 40,
        "command": RECORDER,
        "github_run": "1",
        "mode": "exact",
        "tree_clean": True,
        "runner_image": {"ImageOS": "ubuntu24"},
        "python": "3.13.9",
        "github": {
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_SHA": "0" * 40,
        },
    }


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("GITHUB_EVENT_NAME", "pull_request", "workflow_dispatch"),
        ("GITHUB_EVENT_NAME", "push", "workflow_dispatch"),
        ("GITHUB_REF", "refs/pull/184/merge", "refs/heads/main"),
        (
            "GITHUB_REF",
            "refs/heads/claude/rust-port-pr2-181",
            "refs/heads/main",
        ),
    ],
)
def test_fixtures_from_a_pull_request_or_branch_are_refused(key, value, match):
    good = _good_provenance()
    check_provenance(good)
    bad = _good_provenance()
    bad["github"][key] = value
    with pytest.raises(AssertionError, match=match):
        check_provenance(bad)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("commit", "2" * 40),
        ("commit", None),
        ("commit", "0000000"),
        ("tree", None),
        ("tree", "main"),
        ("github_run", None),
        ("github_run", ""),
        ("command", "uv run scripts/parity.py --only P1"),
        ("command", None),
    ],
)
def test_fixtures_of_another_commit_run_or_command_are_refused(key, value):
    bad = {**_good_provenance(), key: value}
    with pytest.raises(AssertionError, match=f"^{key}"):
        check_provenance(bad)


def test_fixtures_without_the_github_fields_are_refused():
    # unrecorded (off Actions) or missing (an older format) is no evidence
    # of a dispatch on main
    prov = _good_provenance()
    prov["github"] = dict.fromkeys(prov["github"])
    with pytest.raises(AssertionError, match="workflow_dispatch"):
        check_provenance(prov)
    del prov["github"]
    with pytest.raises(KeyError, match="github"):
        check_provenance(prov)


def test_p3f_runs_at_the_tighter_solver_tolerance(monkeypatch):
    # JJ, 7 Dec (#181): P3f's passive step at rtol = atol 1e-11, where exact
    # and native both give 4.7633 MOhm (4.7621 and 4.7567 at the default 1e-8)
    monkeypatch.setenv(_fast.MODE_ENV, "exact")
    got = runpy.run_path(str(PARITY))["p3f"]()
    assert got["P3f/rin_peak"] == pytest.approx(4.76332, rel=1e-5)
    assert got["P3f/tau"] == pytest.approx(0.1217, abs=1e-4)
    assert (multi.RTOL, multi.ATOL) == (1e-8, 1e-8)  # restored


@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
def test_p2_runs_the_two_compartment_model_at_the_tighter_tolerance(
    monkeypatch,
):
    # JJ, 7 Dec (#181): at two.RTOL's 1e-8, native's steps miss the grazing
    # 30 mV crossing at 11561.28 pA that exact's catch, one halving step up
    # (11563.11 pA); at 1e-11 both modes give exact's 11559.45 pA
    monkeypatch.setenv(_fast.MODE_ENV, "native")
    parity = runpy.run_path(str(PARITY))
    bench = runpy.run_path(str(PARITY.parent / "benchmark_search.py"))
    sine = [c for c in bench["cases"]() if c[0] == "BinarySearch.m sine"]
    only_sine = {**bench, "cases": lambda: sine}
    # run_path returns a copy of the globals p2 reads runpy from
    monkeypatch.setitem(
        parity["p2"].__globals__,
        "runpy",
        types.SimpleNamespace(run_path=lambda _: only_sine),
    )
    got = parity["p2"]()
    assert got == {"BinarySearch.m sine": [11054.0771484375, 11559.4482421875]}
    assert (two.RTOL, two.ATOL) == (1e-8, 1e-8)  # restored


NEEDS_FIXTURES = pytest.mark.skipif(
    not FIXTURES.exists(),
    reason="no fixtures yet: run the parity-fixtures workflow, commit its file",
)


@pytest.fixture(scope="module")
def fixtures():
    return json.loads(FIXTURES.read_text())


@NEEDS_FIXTURES
def test_fixtures_name_their_runner(fixtures):
    checks = sorted(set(fixtures) - {"provenance"})
    assert checks == ["P1", "P2", "P3", "P4"]
    assert sorted(fixtures["provenance"]) == checks
    for check in checks:
        check_provenance(fixtures["provenance"][check])
    assert sorted(fixtures["P1"]) == sorted(test_golden.CASES)
    assert len(fixtures["P4"]) == 28


@NEEDS_FIXTURES
@pytest.mark.slow
@pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
@pytest.mark.parametrize("check", ["P1", "P2", "P3", "P4"])
def test_native_matches_fixtures(fixtures, check, monkeypatch):
    # the port: native mode, each run one call to the Rust driver (PR 5)
    monkeypatch.setenv(_fast.MODE_ENV, "native")
    got = runpy.run_path(str(PARITY))["CHECKS"][check]()
    compare_check(check, got, fixtures[check])
    if check == "P3":
        assert all(math.isfinite(v) for v in got.values() if v is not None)
