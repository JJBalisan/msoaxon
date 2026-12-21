"""Fails if a test takes too long to stay in the jobs that skip slow tests.

    python tests/check_durations.py junit.xml

junit.xml is pytest's --junitxml of a run with -m "not slow" (#230), made in
the same directory. Split a test that fails here, or mark it slow.

GitHub's runners are not equally fast, and the suite's workers share the CPUs,
so one long time proves little. A test over the limit is therefore run again,
alone, up to AGAIN times, and only its best time counts. That forgives a
passing slowdown, not a runner that is slow throughout.
"""

import argparse
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

LIMIT = 30.0  # seconds, set-up and tear-down included
AGAIN = 2


def node_id(case: ET.Element) -> str:
    """Returns a testcase's node id.

    Its classname is the module and any test classes, as in
    tests.test_x.TestY: the module is the longest part that is a file.
    """
    parts = case.attrib["classname"].split(".")
    for n in range(len(parts), 0, -1):
        path = "/".join(parts[:n]) + ".py"
        if pathlib.Path(path).is_file():
            return "::".join([path, *parts[n:], case.attrib["name"]])
    raise FileNotFoundError(f"no test file for {case.attrib['classname']}")


def durations(junit: pathlib.Path) -> dict[str, float]:
    """Returns the seconds each test of a run took.

    A file that is skipped whole is a testcase without a classname: it has
    no test to time.
    """
    cases = ET.parse(junit).iter("testcase")  # noqa: S314  (pytest wrote it)
    return {
        node_id(c): float(c.attrib["time"])
        for c in cases
        if c.attrib["classname"] or c.find("skipped") is None
    }


def alone(test: str) -> float:
    """Returns the seconds one test takes with nothing beside it."""
    with tempfile.TemporaryDirectory() as d:
        junit = pathlib.Path(d) / "junit.xml"
        cmd = ["-m", "pytest", "-q", "-n", "0", f"--junitxml={junit}", test]
        subprocess.run([sys.executable, *cmd], check=True)
        return durations(junit)[test]


def main(argv: list[str] | None = None) -> int:
    """Prints the tests over the limit; returns 1 if there is one."""
    p = argparse.ArgumentParser(description="Fail on a test that is too long.")
    p.add_argument("junit", type=pathlib.Path)
    p.add_argument("--limit", type=float, default=LIMIT, help="seconds")
    a = p.parse_args(argv)
    times = durations(a.junit)
    if not times:
        print(f"{a.junit} has no test")
        return 1
    failed = False
    for test, first in times.items():
        best, tries = first, 0
        while best > a.limit and tries < AGAIN:
            best, tries = min(best, alone(test)), tries + 1
        if tries:
            print(f"{test}: {first:.1f} s in the suite, {best:.1f} s at best")
        if best > a.limit:
            print(f"  over {a.limit:g} s: split it, or mark it slow")
            failed = True
    if not failed:
        print(f"{len(times)} tests, none over {a.limit:g} s")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
