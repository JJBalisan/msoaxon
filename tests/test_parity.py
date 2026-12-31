"""Parity harness skeleton for the #28 Rust port.

The plan, its checks and its decisions:
https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port.md

Compares the port with a golden trace at that trace's tolerance (decision A4).
The port is the crate driving a whole run, reached through the PyO3 binding
(msoaxon_core, Q6): since PR 5, _solve.integrate makes one call
to the crate's whole-run driver, msoaxon_core.Integrator.run_segments, per run.

PR 2 (Q2) adds checks P1-P4 against the reference fixtures that
scripts/parity.py wrote (tests/parity_fixtures.json, generated only by the
"parity fixtures" workflow on ubuntu-24.04, Q4; P2 to P4 came from msoaxon
1.x's exact mode and stay as they are, #321). The run checked against
them is the port; TOLERANCES is D8's table. They are
slow, and skip while no fixtures are committed.

The port test alone:

    uv run pytest tests/test_parity.py -n 0 -rxXs
"""

import json
import math
import pathlib
import runpy
import types

import numpy as np
import pytest
import test_golden

from msoaxon import Multi, _fast, multi, run, two

HERE = pathlib.Path(__file__).resolve().parent
FIXTURES = HERE / "parity_fixtures.json"
PARITY = HERE.parent / "scripts" / "parity.py"
# D8 (section 3 of the plan above), approved 30 Nov 2026: per check,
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


def check_provenance(prov, modes=("exact",)):
    """Assert that one check's fixtures come from the parity-fixtures job.

    A pull_request run checks out a merge ref, so the event must be
    workflow_dispatch and the ref main's, recorded in the `github` key.
    """
    # P1 comes from tests/reference, P2 to P4 from 1.x's exact mode
    assert prov["mode"] in modes
    assert prov["tree_clean"]
    assert prov["runner_image"]["ImageOS"] == "ubuntu24"
    assert prov["python"].startswith("3.13.")
    event, ref = (
        prov["github"][k] for k in ("GITHUB_EVENT_NAME", "GITHUB_REF")
    )
    assert event == "workflow_dispatch", f"event {event}, not workflow_dispatch"
    assert ref == "refs/heads/main", f"ref {ref}, not refs/heads/main"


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
    """The port's trace for case, through the whole-run driver."""
    calls = []
    real = _fast.Native.run_segments

    def spy(self, *args):
        calls.append(args)
        return real(self, *args)

    monkeypatch.setattr(_fast.Native, "run_segments", spy)
    trace = test_golden.sample(case)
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


def test_port_matches_the_reference(golden, monkeypatch):
    want = test_golden.sample(CASE, reference=True)
    try:
        compare(want, golden[CASE])
    except PortMismatchError as e:
        pytest.fail(f"reference drifted from the golden trace: {e}")
    got = port_trace(CASE, monkeypatch)
    compare(got, want)
    compare(got, golden[CASE])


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
    """scripts/parity.py's main with P1 stubbed to {"P1": run_id}."""
    script = runpy.run_path(str(PARITY))
    monkeypatch.setitem(script["CHECKS"], "P1", lambda: {"P1": run_id})
    monkeypatch.setenv("GITHUB_RUN_ID", run_id)
    return script["main"]


@pytest.mark.repository("its git history")
def test_a_new_p1_leaves_the_other_checks_as_they_are(tmp_path, monkeypatch):
    # nothing can make P2 to P4 again: they came from exact mode
    out = tmp_path / "fixtures.json"
    out.write_bytes(FIXTURES.read_bytes())
    before = json.loads(out.read_text())
    _parity_main(monkeypatch, "second")(["--out", str(out)])
    data = json.loads(out.read_text())
    assert data["P1"] == {"P1": "second"}
    prov = data["provenance"]["P1"]
    assert prov["github_run"] == "second" and prov["mode"] == "reference"
    assert prov["command"].endswith(f"--out {out}")
    assert isinstance(prov["wall_time_s"], float)
    for d in (before, data):
        del d["P1"], d["provenance"]["P1"]
    assert sorted(data) == ["P2", "P3", "P4", "provenance"]
    assert data == before


@pytest.mark.repository("its git history")
def test_provenance_records_the_github_event(tmp_path, monkeypatch):
    out = tmp_path / "fixtures.json"
    env = {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": "refs/heads/main",
        "GITHUB_SHA": "0" * 40,
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    _parity_main(monkeypatch, "run")(["--out", str(out)])
    prov = json.loads(out.read_text())["provenance"]["P1"]
    assert prov["github"] == env


def _good_provenance():
    return {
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


def test_p3f_runs_at_the_tighter_solver_tolerance():
    # JJ, 7 Dec (#181): P3f's passive step at rtol = atol 1e-11
    got = runpy.run_path(str(PARITY))["p3f"]()
    # 4.763784 at tol 1e-12 and steps of 0.005 ms, where a linear reading
    # between the steps agrees to 3e-6
    assert got["P3f/rin_peak"] == pytest.approx(4.763784, rel=1e-6)
    assert got["P3f/tau"] == pytest.approx(0.1217, abs=1e-4)
    assert (multi.RTOL, multi.ATOL) == (1e-8, 1e-8)  # restored


def test_p3f_read_linearly_is_the_stored_references():
    # Up to #570 the peak was read linearly between the solver's steps, and
    # so is the stored 4.763316: the same reading compares like with like.
    # 1.x's exact and native mode both gave 4.7633 MOhm so (#181)
    cell = Multi(tol=runpy.run_path(str(PARITY))["P3F_TOL"])
    grid = np.linspace(5, 44.9, 200001)
    step, rest = (
        np.interp(grid, t, x[:, 0])
        for t, x in (run(cell, "step", 5, 45, amp, 50) for amp in (-2.0, 0.0))
    )
    peak = np.max((step - rest) / -2.0) * 1e3
    assert peak == pytest.approx(4.76332, rel=1e-5)


def test_p2_runs_the_two_compartment_model_at_the_tighter_tolerance(
    monkeypatch,
):
    # JJ, 7 Dec (#181): at two.RTOL's 1e-8, native's steps miss the grazing
    # 30 mV crossing at 11561.28 pA that exact's catch, one halving step up
    # (11563.11 pA); at 1e-11 both modes gave exact's 11559.45 pA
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
        modes = ("reference",) if check == "P1" else ("exact",)
        check_provenance(fixtures["provenance"][check], modes)
    names = fixtures["P1"].keys() - {test_golden.AXON_PAIR}
    assert sorted(names) == test_golden.PARITY_CASES
    assert len(fixtures["P4"]) == 28


@NEEDS_FIXTURES
@pytest.mark.slow
@pytest.mark.parametrize("check", ["P1", "P2", "P3", "P4"])
def test_native_matches_fixtures(fixtures, check):
    # the port, each run one call to the Rust driver (PR 5)
    want = fixtures[check]
    if check == "P1":  # parity.py takes these from the reference
        want = dict(want)
        want.pop(test_golden.AXON_PAIR, None)  # pre-#583 archive only
        got = {n: test_golden.sample(n) for n in test_golden.PARITY_CASES}
    else:
        got = runpy.run_path(str(PARITY))["CHECKS"][check]()
    compare_check(check, got, want)
    if check == "P3":
        assert all(math.isfinite(v) for v in got.values() if v is not None)
