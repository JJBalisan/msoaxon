"""Plants small faults in the code and sees whether a test notices.

A test suite can pass and still miss a wrong line. This script puts one
small fault at a time into a copy of the repository, runs the suite, and
counts the fault as caught when a test fails. A fault that survives marks
a line no test checks. Before 2.0.0rc1 the suite caught 52 of the 53.

The faults are in planted_faults.toml, beside this file. A Python fault is
a change of text. A Rust fault is a switch in the extension's source, off
until the environment variable MSOAXON_MUTANT names its number, so one
build serves every Rust fault.

By hand only, never in CI's path of a pull request: the control and every
surviving fault cost a whole run of the suite without its slow tests.

    planted_faults.py list
    planted_faults.py check
    planted_faults.py switches DIR
    planted_faults.py run DIR [ID ...] [--first] [--cargo]

`check` reads this checkout and writes nothing: it says which entry no
longer fits the code (tests/test_planted_faults.py runs it). The other two
change files in DIR, so DIR should be a copy made for this, for example
`git worktree add DIR`. `run` puts every file back after each fault, and
refuses to start while DIR's msoaxon/ has changes git knows of.

The whole procedure:

1. Make the copy, and write the Rust switches into it:
   `planted_faults.py switches DIR`.
2. Build that extension into an environment of its own and install the
   copy's Python package there, editable:
   `uv build --wheel DIR/rust -o WHEELS`, then
   `uv pip install WHEELS/*.whl` and `uv pip install --no-deps -e DIR`,
   with the development packages (pytest, pytest-xdist).
3. `planted_faults.py run DIR --python ENV/python --first --cargo`.

Without steps 1 and 2 the Python faults can still run (P..): `run` stops
with a message at a Rust fault whose switch is not in the copy.

With --first a run stops at the first test that fails, so a caught fault
costs seconds; without it the output lists every test that noticed. With
--tests only some test files run: a quick sample, in which "survived"
says nothing about the whole suite.

`run` writes one line per fault to results.tsv in --log, and each fault's
whole output beside it. The control (C00, no fault) runs first when no ID
is given, and the run stops if it fails. Exit status 0: every fault was
caught. 1: one survived. 2: one could not be planted or run.
"""

import argparse
import os
import pathlib
import subprocess
import sys
import time
import tomllib
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
TABLE = HERE / "planted_faults.toml"
CONTROL = "C00"
SWITCH_VARIABLE = "MSOAXON_MUTANT"
# what a run must not take from the caller: a mode or options of theirs, or
# another checkout's package
DROPPED = ("MSOAXON_MODE", "PYTEST_ADDOPTS", "PYTHONPATH", SWITCH_VARIABLE)
# tests that read the source as text. The first counts the literals of the
# Rust source, so it sees the switches themselves; the second checks the
# table below against the code, so it fails for every planted Python fault
# whatever the fault does
DESELECTED = (
    "tests/test_fast.py::test_no_shared_constant_literal_outside_consts",
    "tests/test_planted_faults_script.py",
)
# pytest's exit status with failed tests, and cargo test's
FAILED, CARGO_FAILED = 1, 101
# pytest's when a run was stopped
INTERRUPTED = 2


class PlantError(Exception):
    """A fault could not be planted or run; it is never counted."""


def table() -> dict[str, Any]:
    """Returns planted_faults.toml: the faults by id, and the switches."""
    with open(TABLE, "rb") as f:
        return tomllib.load(f)


def _read(path: pathlib.Path) -> str:
    """Returns the file's text with Unix line ends, as the table has it."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _write(path: pathlib.Path, text: str, like: bytes) -> None:
    """Writes text with the line ends that `like`, the old content, has."""
    if b"\r\n" in like:
        text = text.replace("\n", "\r\n")
    path.write_bytes(text.encode("utf-8"))


def problems(root: pathlib.Path = REPO) -> list[str]:
    """Returns what in the table no longer fits the code under root.

    A Python edit's old text has to be in its file exactly once, and a
    switch's as often as its count says. A Rust fault needs a switch of
    its number, and each switch a fault.
    """
    found = []
    data = table()
    numbers = set()
    for e in data["switch"]:
        numbers.update(_numbers(e["new"]))
        n = _read(root / e["file"]).count(e["old"])
        if n != e.get("count", 1):
            found.append(
                f"switch in {e['file']}: {n} times, not "
                f"{e.get('count', 1)}: {e['old'].strip()!r}"
            )
    used = set()
    for fid, fault in data["fault"].items():
        if "switch" in fault:
            used.add(fault["switch"])
            if fault["switch"] not in numbers:
                found.append(f"{fid}: no switch {fault['switch']}")
        if fid != CONTROL and "switch" not in fault and "edit" not in fault:
            found.append(f"{fid}: neither an edit nor a switch")
        for e in fault.get("edit", []):
            n = _read(root / e["file"]).count(e["old"])
            if n != 1:
                found.append(
                    f"{fid}: {e['file']}: {n} times, not 1: {e['old']!r}"
                )
    found += [f"switch {k}: no fault uses it" for k in sorted(numbers - used)]
    return found


def _numbers(text: str) -> list[int]:
    """Returns the switch numbers a switch's new text asks for."""
    parts = text.split("consts::mutant(")[1:]
    return [int(p.split(")")[0]) for p in parts if p[:1].isdigit()]


def write_switches(root: pathlib.Path) -> int:
    """Writes every Rust switch into root's source; returns their count.

    Raises:
        PlantError: A switch does not fit, or the switches are in already.
            Nothing is written then.
    """
    switches = table()["switch"]
    texts: dict[pathlib.Path, str] = {}
    for e in switches:
        path = root / e["file"]
        if path not in texts:
            texts[path] = _read(path)
            if (
                "consts::mutant(" in texts[path]
                or SWITCH_VARIABLE in texts[path]
            ):
                raise PlantError(f"{path} has the switches already")
        text = texts[path]
        if text.count(e["old"]) != e.get("count", 1):
            raise PlantError(
                f"{e['file']}: {text.count(e['old'])} times, not "
                f"{e.get('count', 1)}: {e['old'].strip()!r}"
            )
        texts[path] = text.replace(e["old"], e["new"])
    for path, text in texts.items():
        _write(path, text, path.read_bytes())
    return len(switches)


def switches_in(root: pathlib.Path) -> set[int]:
    """Returns the numbers of the switches that root's Rust source holds."""
    held = set()
    for e in table()["switch"]:
        if _read(root / e["file"]).count(e["new"]) == e.get("count", 1):
            held.update(_numbers(e["new"]))
    return held


def _probe(python: str, root: pathlib.Path, code: str) -> str:
    """Returns what `code` prints, run by python in root as pytest is."""
    env = {k: v for k, v in os.environ.items() if k not in DROPPED}
    done = subprocess.run(  # noqa: S603
        [python, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise PlantError(f"{python} cannot run {code!r}:\n{done.stderr}")
    return done.stdout.strip()


def check_setting(
    python: str, root: pathlib.Path, ids: list[str], faults: dict[str, Any]
) -> None:
    """Raises PlantError unless the given faults can be seen from root.

    The interpreter has to import root's msoaxon: with another checkout's,
    no test could see a fault, and every fault would count as surviving.
    For a Rust fault the source and the built extension have to hold its
    switch.
    """
    where = pathlib.Path(
        _probe(python, root, "import msoaxon; print(msoaxon.__file__)")
    ).resolve()
    if root.resolve() not in where.parents:
        raise PlantError(f"{python} imports msoaxon from {where}, not {root}")
    wanted = {faults[i]["switch"] for i in ids if "switch" in faults[i]}
    if not wanted:
        return
    missing = sorted(wanted - switches_in(root))
    if missing:
        raise PlantError(
            f"{root}'s Rust source lacks the switches {missing}: "
            f"`planted_faults.py switches`, then build it"
        )
    ext = pathlib.Path(
        _probe(python, root, "import msoaxon_core as m; print(m.__file__)")
    )
    built = [ext] if ext.suffix != ".py" else sorted(ext.parent.glob("*.*"))
    if not any(SWITCH_VARIABLE.encode() in p.read_bytes() for p in built):
        raise PlantError(
            f"the extension at {ext.parent} was built without the switches"
        )


def _changed(root: pathlib.Path) -> str:
    """Returns git's list of changes in root's msoaxon/ ('' without git)."""
    if not (root / ".git").exists():
        return ""
    done = subprocess.run(  # noqa: S603
        ["git", "status", "--porcelain", "--", "msoaxon"],  # noqa: S607
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _cargo(root: pathlib.Path, env: dict[str, str]) -> tuple[list[int], str]:
    """Runs the crate's own tests as CI does; returns (statuses, output)."""
    codes, out = [], ""
    for args in (["-p", "msoaxon-engine"], []):
        done = subprocess.run(  # noqa: S603
            ["cargo", "test", "-q", *args],  # noqa: S607
            cwd=root / "rust",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        out += f"\n=== cargo test {' '.join(args)}: {done.returncode}\n"
        out += done.stdout + done.stderr
        # a status that is neither passed nor failed (a build error) must
        # not look like pytest's
        codes.append(
            {0: 0, CARGO_FAILED: FAILED}.get(
                done.returncode, 1000 + done.returncode
            )
        )
    return codes, out


def run_one(fid: str, fault: dict[str, Any], a: argparse.Namespace) -> str:
    """Plants one fault, runs the tests, puts the files back.

    Returns:
        "caught" (a test failed), "survived" (none did) or "error ..."
        (a run ended in another way, such as an interrupted one).
    """
    root: pathlib.Path = a.dir
    if _changed(root):
        raise PlantError(
            f"{root}/msoaxon has changes before {fid} (a fault left in?):\n"
            f"{_changed(root)}"
        )
    switch = fault.get("switch", 0)
    env = {k: v for k, v in os.environ.items() if k not in DROPPED}
    env.update({SWITCH_VARIABLE: str(switch), "MPLBACKEND": "Agg"})
    saved: dict[pathlib.Path, bytes] = {}
    start = time.monotonic()
    try:
        for e in fault.get("edit", []):
            path = root / e["file"]
            saved.setdefault(path, path.read_bytes())
            text = _read(path)
            if text.count(e["old"]) != 1:
                raise PlantError(
                    f"{fid}: {e['file']}: {text.count(e['old'])} times, "
                    f"not 1: {e['old']!r}"
                )
            _write(path, text.replace(e["old"], e["new"]), saved[path])
        done = subprocess.run(  # noqa: S603
            [
                a.python,
                *("-m", "pytest", "-q", "-p", "no:cacheprovider"),
                *("-n", str(a.workers), "--tb=line", "-m", "not slow"),
                *(["-x"] if a.first else []),
                f"--basetemp={a.log / 'bt' / fid}",
                *(f"--deselect={d}" for d in DESELECTED),
                *a.tests,
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        codes, out = [done.returncode], done.stdout + done.stderr
        # with -x, pytest-xdist ends as an interrupted run (2) after the
        # failure it stopped at
        if (
            a.first
            and done.returncode == INTERRUPTED
            and "stopping after 1 failures" in done.stdout
            and "\nFAILED " in done.stdout
        ):
            codes = [FAILED]
        if a.cargo and (switch or fid == CONTROL):
            more, text = _cargo(root, env)
            codes += more
            out += text
    finally:
        for path, raw in saved.items():
            path.write_bytes(raw)
    (a.log / f"{fid}.txt").write_text(out, encoding="utf-8")
    other = [c for c in codes if c not in (0, FAILED)]
    status = (
        f"error (exit {other[0]})"
        if other
        else "caught"
        if FAILED in codes
        else "survived"
    )
    failed = [
        ln.split(" ")[1]
        for ln in done.stdout.splitlines()
        if ln.startswith("FAILED ")
    ]
    line = "\t".join(
        [
            fid,
            status,
            f"{time.monotonic() - start:.0f} s",
            fault["text"],
            "; ".join(failed[:3]),
        ]
    )
    with open(a.log / "results.tsv", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)
    return status


def run(a: argparse.Namespace) -> int:
    """Runs the faults asked for; returns the exit status."""
    faults = table()["fault"]
    ids = a.ids or [CONTROL, *sorted(k for k in faults if k != CONTROL)]
    unknown = [i for i in ids if i not in faults]
    if unknown:
        raise PlantError(f"no such fault: {', '.join(unknown)}")
    check_setting(a.python, a.dir, ids, faults)
    # pytest makes its --basetemp, but not the folder above it
    (a.log / "bt").mkdir(parents=True, exist_ok=True)
    found = {}
    for fid in ids:
        found[fid] = run_one(fid, faults[fid], a)
        if fid == CONTROL and found[fid] != "survived":
            raise PlantError(
                f"the control fails with no fault planted: see "
                f"{a.log / (CONTROL + '.txt')}"
            )
    found.pop(CONTROL, None)
    caught = [k for k, v in found.items() if v == "caught"]
    survived = [k for k, v in found.items() if v == "survived"]
    errors = [k for k in found if k not in caught and k not in survived]
    print(
        f"{len(caught)} of {len(found)} caught"
        + (f"; survived: {', '.join(survived)}" if survived else "")
        + (f"; not run to the end: {', '.join(errors)}" if errors else "")
    )
    return 2 if errors else 1 if survived else 0


def parser() -> argparse.ArgumentParser:
    """Returns the parser of the four commands."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="The module's docstring has the whole procedure.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the faults, one line each")
    sub.add_parser("check", help="whether every fault still fits this code")
    s = sub.add_parser("switches", help="write the Rust switches into DIR")
    s.add_argument("dir", type=pathlib.Path, metavar="DIR")
    r = sub.add_parser("run", help="plant faults in DIR and run its tests")
    r.add_argument("dir", type=pathlib.Path, metavar="DIR")
    r.add_argument("ids", nargs="*", metavar="ID", help="default: all")
    r.add_argument(
        "--python",
        default=sys.executable,
        help="the interpreter that has DIR's msoaxon and pytest",
    )
    r.add_argument("--workers", type=int, default=2, help="pytest -n")
    r.add_argument(
        "--first", action="store_true", help="stop a run at its first failure"
    )
    r.add_argument(
        "--cargo",
        action="store_true",
        help="for a Rust fault and the control, the crate's own tests too",
    )
    r.add_argument(
        "--tests",
        nargs="+",
        default=["tests"],
        metavar="PATH",
        help="what pytest runs (default: tests); a sample, not a verdict",
    )
    r.add_argument(
        "--log",
        type=pathlib.Path,
        help="folder for results.tsv and the outputs "
        "(default: DIR/planted_faults_log)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Runs one command; returns the exit status."""
    a = parser().parse_args(argv)
    try:
        if a.command == "list":
            for fid, fault in table()["fault"].items():
                print(f"{fid}\t{fault['text']}")
            return 0
        if a.command == "check":
            found = problems()
            print("\n".join(found) or "every fault fits")
            return 2 if found else 0
        a.dir = a.dir.resolve()
        if a.command == "switches":
            print(f"{write_switches(a.dir)} switch edits written to {a.dir}")
            return 0
        a.log = (a.log or a.dir / "planted_faults_log").resolve()
        return run(a)
    except PlantError as e:
        print(f"planted_faults: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
