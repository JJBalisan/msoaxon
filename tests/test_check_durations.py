"""tests/check_durations.py fails on a test that is slow every time (#230)."""

import os
import pathlib
import subprocess
import sys

import pytest

SCRIPT = pathlib.Path(__file__).with_name("check_durations.py")
LIMIT = 0.5

ALWAYS = "def test_long():\n    time.sleep(0.8)\n"
# a runner's hiccup: slow the first time only
ONCE = """
def test_long():
    ran = pathlib.Path("ran")
    if not ran.exists():
        ran.touch()
        time.sleep(0.8)
"""
NEVER = "def test_long():\n    pass\n"


@pytest.mark.parametrize(
    ("body", "code", "runs_again"),
    [(ALWAYS, 1, True), (ONCE, 0, True), (NEVER, 0, False)],
    ids=["always", "once", "never"],
)
def test_only_a_test_that_is_slow_every_time_fails(
    body, code, runs_again, tmp_path
):
    (tmp_path / "tests").mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    source = f"import pathlib\nimport time\n\n\n{body}"
    (tmp_path / "tests" / "test_x.py").write_text(source)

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
    r = python(str(SCRIPT), "junit.xml", "--limit", str(LIMIT))
    assert r.returncode == code, r.stdout + r.stderr
    assert ("tests/test_x.py::test_long: " in r.stdout) == runs_again
    assert ("split it, or mark it slow" in r.stdout) == bool(code)


def test_a_run_without_tests_fails(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text("<testsuites><testsuite/></testsuites>")
    r = subprocess.run([sys.executable, str(SCRIPT), str(junit)], check=False)
    assert r.returncode == 1
