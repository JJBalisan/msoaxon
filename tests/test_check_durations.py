"""tests/check_durations.py fails on a test that is slow every time (#230)."""

import importlib.util
import os
import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

SCRIPT = pathlib.Path(__file__).with_name("check_durations.py")
_spec = importlib.util.spec_from_file_location("check_durations", SCRIPT)
check_durations = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_durations)

# The times of a suite's run are given (set_times). Only the second look, a
# test run alone, is timed, and a slow computer can only make that longer: so
# what must be over a limit sleeps past a short one, and what must be under
# it does nothing and has 30 s.
SLOW = "def test_long():\n    time.sleep(0.2)\n"
FAST = "def test_long():\n    pass\n"
IN_CLASSES = """
class TestOuter:
    class TestInner:
        def test_long(self):
            time.sleep(0.2)
"""


def set_times(junit, seconds):
    """Writes the given seconds of each test into pytest's report."""
    tree = ET.parse(junit)  # noqa: S314  (pytest wrote it)
    cases = {c.attrib["name"]: c for c in tree.iter("testcase")}
    for name, time in seconds.items():
        cases[name].set("time", str(time))
    tree.write(junit)


@pytest.mark.parametrize(
    ("body", "first", "limit", "test", "code", "runs_again"),
    [
        (SLOW, 0.2, 0.1, "test_long", 1, True),
        (FAST, 31.0, 30.0, "test_long", 0, True),  # a runner's hiccup
        (FAST, 1.0, 30.0, "test_long", 0, False),
        (IN_CLASSES, 0.2, 0.1, "TestOuter::TestInner::test_long", 1, True),
    ],
    ids=["always", "once", "never", "in classes"],
)
def test_only_a_test_that_is_slow_every_time_fails(
    body, first, limit, test, code, runs_again, tmp_path
):
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    source = f"import time\n\n\n{body}"
    (tmp_path / "tests" / "test_x.py").write_text(source)
    # a file skipped whole is in the report too, with no test to time
    skipped = "import pytest\n\npytest.importorskip('no_such_module')\n"
    (tmp_path / "tests" / "test_skipped.py").write_text(skipped)

    # CI's options are this suite's; the one above does not know them
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}

    def python(*args):
        return subprocess.run(
            [sys.executable, *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    suite = python("-m", "pytest", "-q", "-n", "0", "--junitxml=junit.xml")
    assert suite.returncode == 0, suite.stdout
    set_times(tmp_path / "junit.xml", {"test_long": first})
    r = python(str(SCRIPT), "junit.xml", "--limit", str(limit))
    assert r.returncode == code, r.stdout + r.stderr
    assert (f"tests/test_x.py::{test}: " in r.stdout) == runs_again
    assert ("split it, or mark it slow" in r.stdout) == bool(code)


def test_a_run_without_tests_fails(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuites><testsuite/></testsuites>")
    r = subprocess.run([sys.executable, str(SCRIPT), str(junit)], check=False)
    assert r.returncode == 1


# --- the tests near the limit are named, and pass (#341) ----------------------

NEAR = """
import pytest


@pytest.mark.parametrize("seconds", [0.0, 0.3, 0.45])
def test_takes(seconds):
    pass
"""


def run_near(tmp_path, *args, github=False, summary=None):
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "tests" / "test_x.py").write_text(NEAR)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTEST_ADDOPTS", "GITHUB_ACTIONS", "GITHUB_STEP_SUMMARY")
    }
    if github:
        env |= {
            "GITHUB_ACTIONS": "true",
            "GITHUB_STEP_SUMMARY": str(summary or tmp_path / "summary.md"),
        }

    def python(*command):
        return subprocess.run(
            [sys.executable, *command],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    suite = python("-m", "pytest", "-q", "-n", "0", "--junitxml=junit.xml")
    assert suite.returncode == 0, suite.stdout
    times = {f"test_takes[{s}]": s for s in (0.0, 0.3, 0.45)}
    set_times(tmp_path / "junit.xml", times)
    return python(str(SCRIPT), "junit.xml", *args)


def test_a_test_near_the_limit_is_named_and_passes(tmp_path):
    r = run_near(tmp_path, "--limit", "5", "--near", "0.2")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == (
        "2 test(s) over 0.2 s, near the limit of 5 s "
        "(no failure; split one before a slower runner takes it over)"
    )
    # the slowest first, each with its time; the fast one is not there
    assert [x.split("  ")[-1] for x in lines[1:3]] == [
        "tests/test_x.py::test_takes[0.45]",
        "tests/test_x.py::test_takes[0.3]",
    ]
    assert float(lines[1].split()[0]) >= float(lines[2].split()[0]) >= 0.3
    assert lines[3] == "3 tests, none over 5 s"
    assert "::warning" not in r.stdout  # a workflow command on GitHub only
    assert not (tmp_path / "summary.md").exists()


def test_on_github_the_list_is_one_warning_and_in_the_summary(tmp_path):
    r = run_near(tmp_path, "--limit", "5", "--near", "0.2", github=True)
    assert r.returncode == 0, r.stdout + r.stderr
    warnings = [x for x in r.stdout.splitlines() if x.startswith("::warning ")]
    assert len(warnings) == 1
    assert warnings[0].startswith(
        "::warning title=Tests near the 5 s limit::2 test(s) over 0.2 s"
    )
    assert warnings[0].count("%0A") == 2  # one line: the two tests after it
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert summary.count("\n- ") == 2
    assert "`tests/test_x.py::test_takes[0.45]`" in summary


def test_a_summary_that_cannot_be_written_fails_nothing(tmp_path):
    missing = tmp_path / "no-such-folder" / "summary.md"
    r = run_near(
        tmp_path, "--limit", "5", "--near", "0.2", github=True, summary=missing
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Traceback" not in r.stderr
    lines = r.stdout.splitlines()
    # the list and the warning are there as before, then one line on it
    assert lines[0].startswith("2 test(s) over 0.2 s, near the limit of 5 s")
    assert lines[3].startswith("::warning title=Tests near the 5 s limit::")
    assert lines[4].startswith("the run's summary could not be written (")
    assert lines[5:] == ["3 tests, none over 5 s"]
    assert not missing.parent.exists()


def test_no_test_near_the_limit_says_nothing_more(tmp_path):
    r = run_near(tmp_path, "--limit", "5", github=True)  # near: 20 s
    assert r.stdout.splitlines() == ["3 tests, none over 5 s"]
    assert not (tmp_path / "summary.md").exists()


def test_the_limit_is_as_it_was_and_the_margin_below_it():
    assert check_durations.LIMIT == 30.0
    assert check_durations.AGAIN == 2
    assert 0 < check_durations.NEAR < check_durations.LIMIT
    # a test over the limit fails as before, and is not listed as near
    found = check_durations.near_limit(
        {"a": 31.0, "b": 30.0, "c": 20.0, "d": 25.5}, 20.0, 30.0
    )
    assert found == [(30.0, "b"), (25.5, "d")]
