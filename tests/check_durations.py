"""Fails if a test takes too long to stay in the jobs that skip slow tests.

    python tests/check_durations.py junit.xml

junit.xml is pytest's --junitxml of a run with -m "not slow" (#230), made in
the same directory. Split a test that fails here, or mark it slow.

GitHub's runners are not equally fast, and the suite's workers share the CPUs,
so one long time proves little. A test over the limit is therefore run again,
alone, up to AGAIN times, and only its best time counts. That forgives a
passing slowdown, not a runner that is slow throughout.

A test that passes but is near the limit is named, with its time, and that
is no failure: on a slower runner it is the next one over (#341). On GitHub
the list is also a warning of the run and a part of its summary.
"""

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

LIMIT = 30.0  # seconds, set-up and tear-down included
AGAIN = 2
NEAR = 20.0  # seconds: a test above it is named, and passes


def near_limit(
    best: dict[str, float], near: float, limit: float
) -> list[tuple[float, str]]:
    """Returns (seconds, test) of the tests in (near, limit], slowest first."""
    found = [(s, test) for test, s in best.items() if near < s <= limit]
    return sorted(found, key=lambda item: (-item[0], item[1]))


def report_near(
    found: list[tuple[float, str]], near: float, limit: float
) -> None:
    """Prints the tests near the limit; on GitHub, as a warning too."""
    if not found:
        return
    head = (
        f"{len(found)} test(s) over {near:g} s, near the limit of {limit:g} s "
        "(no failure; split one before a slower runner takes it over)"
    )
    lines = [f"  {s:.1f} s  {test}" for s, test in found]
    print("\n".join([head, *lines]))
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    # one warning, on one line (%0A is a line's end in a workflow command)
    # and a test's name is text: its own % and line ends are escaped
    listed = "%0A".join(
        f"{s:.1f} s {test}".replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        for s, test in found
    )
    print(
        f"::warning title=Tests near the {limit:g} s limit::{head}%0A{listed}"
    )
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    # the list is printed above already: a summary that cannot be written
    # is said, and fails nothing (#341)
    try:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"{head}\n\n")
            f.writelines(f"- {s:.1f} s `{test}`\n" for s, test in found)
    except OSError as e:
        print(f"the run's summary could not be written ({e})")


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
    p.add_argument(
        "--near",
        type=float,
        default=NEAR,
        help="seconds above which a passing test is named",
    )
    a = p.parse_args(argv)
    times = durations(a.junit)
    if not times:
        print(f"{a.junit} has no test")
        return 1
    failed = False
    bests = {}
    for test, first in times.items():
        best, tries = first, 0
        while best > a.limit and tries < AGAIN:
            best, tries = min(best, alone(test)), tries + 1
        if tries:
            print(f"{test}: {first:.1f} s in the suite, {best:.1f} s at best")
        if best > a.limit:
            print(f"  over {a.limit:g} s: split it, or mark it slow")
            failed = True
        bests[test] = best
    report_near(near_limit(bests, a.near, a.limit), a.near, a.limit)
    if not failed:
        print(f"{len(times)} tests, none over {a.limit:g} s")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
