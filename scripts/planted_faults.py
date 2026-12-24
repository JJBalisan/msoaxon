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
    planted_faults.py copy DIR
    planted_faults.py switches DIR
    planted_faults.py run DIR [ID ...] [--first] [--cargo] [--no-rust]
    planted_faults.py restore DIR

`check` reads this checkout and writes nothing: it says which entry no
longer fits the code (tests/test_planted_faults_script.py runs it).

No command changes a file of a working tree. `copy` makes DIR, a git
worktree of this checkout's HEAD, and marks it; `switches`, `run` and
`restore` refuse a folder without that mark, and this checkout itself.
Every file they change is checked to lie inside DIR. `run` saves each
file in DIR/.planted_faults/backup before it plants in it and puts it
back afterwards. A run that was killed leaves the saved files there, and
the next one refuses to start until `restore DIR` has put them back.
When done: `git worktree remove --force DIR`.

The whole procedure:

1. `planted_faults.py copy DIR`, then `planted_faults.py switches DIR`.
2. Build that extension into an environment of its own and install the
   copy's Python package there, editable:
   `uv build --wheel DIR/rust -o WHEELS`, then
   `uv pip install WHEELS/*.whl` and `uv pip install --no-deps -e DIR`,
   with the development packages (pytest, pytest-xdist).
3. `planted_faults.py run DIR --python ENV/python --first --cargo`.

Without the switches and that build, `run --no-rust` plants the Python
faults and the Python half of the faults in both languages (B14, B24,
B25, B26, B30), with the ordinary extension.

What counts: "caught" needs a test that failed, in pytest's output or in
cargo's. A run that ends in another way is "error", and so is a fault
with which the crate does not compile; neither is counted as caught. With
--first a run stops at the first test that fails, so a caught fault costs
seconds; without it the output lists every test that noticed. With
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
import re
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
# the script's own folder in a copy: the mark, the saved files, the log
OWN = ".planted_faults"
MARK = "copy"
# a file on its way to its place: written whole here, then moved there
TEMP = ".planted-new"
# what a run must not take from the caller: a mode or options of theirs, or
# another checkout's package
DROPPED = ("MSOAXON_MODE", "PYTEST_ADDOPTS", "PYTHONPATH", SWITCH_VARIABLE)
# tests that read the source as text. The first counts the literals of the
# Rust source, so it sees the switches themselves; the second checks the
# table against the code, so it fails for every planted Python fault
# whatever the fault does
DESELECTED = (
    "tests/test_fast.py::test_no_shared_constant_literal_outside_consts",
    "tests/test_planted_faults_script.py",
)
# pytest's exit status with failed tests and with a stopped run; cargo
# test's with failed tests or a crate that does not compile
FAILED, INTERRUPTED, CARGO_FAILED = 1, 2, 101
CARGO_RESULT = re.compile(r"^test result: FAILED\..*?\b[1-9]\d* failed", re.M)


class PlantError(Exception):
    """A fault could not be planted or run; it is never counted."""


def table() -> dict[str, Any]:
    """Returns planted_faults.toml: the faults by id, and the switches."""
    with open(TABLE, "rb") as f:
        return tomllib.load(f)


def _read(path: pathlib.Path) -> str:
    """Returns the file's text with Unix line ends, as the table has it."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _encode(text: str, like: bytes) -> bytes:
    """Returns text with the line ends that `like`, the old content, has."""
    if b"\r\n" in like:
        text = text.replace("\n", "\r\n")
    return text.encode("utf-8")


def _within(root: pathlib.Path, path: pathlib.Path) -> pathlib.Path:
    """Returns path if it lies inside root and no link leads to it.

    Raises:
        PlantError: The path leaves root (.., a link, a junction) or is a
            link itself. It need not exist.
    """
    real = path.resolve()
    if root not in real.parents or real != path.absolute() or path.is_symlink():
        raise PlantError(f"{path} is not a path of its own inside {root}")
    return path


def _replace(root: pathlib.Path, path: pathlib.Path, raw: bytes) -> None:
    """Gives path the content raw in one step: whole, or not at all.

    The content is written beside path first. That file is held to root
    as path is, and a kill can leave it there: unfinished() finds it.
    """
    new = _within(root, path.with_name(path.name + TEMP))
    if new.exists() and not new.is_file():
        raise PlantError(f"{new} is in the way and is no file")
    with open(new, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(new, _within(root, path))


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


def make_copy(root: pathlib.Path) -> None:
    """Makes root, a git worktree of this checkout's HEAD, and marks it."""
    if root.exists():
        raise PlantError(f"{root} is there already: `copy` makes it")
    done = subprocess.run(  # noqa: S603
        ["git", "worktree", "add", "--detach", str(root), "HEAD"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise PlantError(f"git made no worktree at {root}:\n{done.stderr}")
    (root / OWN).mkdir()
    (root / OWN / MARK).write_text(f"a copy of {REPO}\n", encoding="utf-8")


def a_copy(root: pathlib.Path) -> pathlib.Path:
    """Returns root, resolved, if it is a copy that `copy` made.

    Raises:
        PlantError: It is this checkout, or has no mark. Nothing in a
            working tree is ever changed.
    """
    root = root.resolve()
    if root == REPO or not (root / OWN / MARK).is_file():
        raise PlantError(
            f"{root} is not a copy made by `planted_faults.py copy`: "
            f"no file of a working tree is changed"
        )
    return root


def target(root: pathlib.Path, file: str) -> pathlib.Path:
    """Returns the file of the table in root, if it really is inside root.

    Raises:
        PlantError: The path leaves root (.., a link, a junction), is a
            link itself, or is no file.
    """
    path = root / file
    try:
        _within(root, path)
    except PlantError:
        path = None
    if path is None or not path.is_file():
        raise PlantError(f"{file} is not a file of its own inside {root}")
    return path


def leftover(root: pathlib.Path) -> list[pathlib.Path]:
    """Returns the files saved whole by a run that did not put them back."""
    saved = root / OWN / "backup"
    return sorted(
        p for p in saved.rglob("*") if p.is_file() and p.suffix != TEMP
    )


def unfinished(root: pathlib.Path) -> list[pathlib.Path]:
    """Returns the files a kill left half-way: written, but not moved.

    They are beside a saved file, or beside a file that the table names.
    None of them is a saved file, and none is needed: the file each was
    meant for is still whole.
    """
    saved = root / OWN / "backup"
    found = {p for p in saved.rglob("*" + TEMP) if p.is_file()}
    data = table()
    edits = [e for f in data["fault"].values() for e in f.get("edit", [])]
    for e in [*edits, *data["switch"]]:
        beside = root / (e["file"] + TEMP)
        if beside.is_file():
            found.add(beside)
    return sorted(found)


def restore(root: pathlib.Path) -> int:
    """Puts every saved file back in its place; returns how many.

    Also takes away what a kill left half-way (unfinished()).
    """
    saved = root / OWN / "backup"
    files = leftover(root)
    for backup in files:
        _within(root, backup)
        path = target(root, backup.relative_to(saved).as_posix())
        _replace(root, path, backup.read_bytes())
        backup.unlink()
    for half in unfinished(root):
        _within(root, half).unlink()
    return len(files)


def plant(root: pathlib.Path, edits: list[dict[str, str]], fid: str) -> None:
    """Saves each file of the edits, then plants the edits in it.

    Raises:
        PlantError: An old text is not in its file exactly once. The
            files planted so far are saved; the caller restores.
    """
    for e in edits:
        path = target(root, e["file"])
        backup = _within(root, root / OWN / "backup" / e["file"])
        raw = path.read_bytes()
        if not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            _replace(root, backup, raw)
        text = _read(path)
        if text.count(e["old"]) != 1:
            raise PlantError(
                f"{fid}: {e['file']}: {text.count(e['old'])} times, "
                f"not 1: {e['old']!r}"
            )
        _replace(root, path, _encode(text.replace(e["old"], e["new"]), raw))


def write_switches(root: pathlib.Path) -> int:
    """Writes every Rust switch into root's source; returns their count.

    Raises:
        PlantError: A switch does not fit, or the switches are in already.
            Nothing is written then.
    """
    switches = table()["switch"]
    texts: dict[pathlib.Path, str] = {}
    for e in switches:
        path = target(root, e["file"])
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
    # every text is ready before the first file changes, and each file
    # changes in one step
    for path, text in texts.items():
        _replace(root, path, _encode(text, path.read_bytes()))
    return len(switches)


def switches_in(root: pathlib.Path) -> set[int]:
    """Returns the numbers of the switches that root's Rust source holds."""
    held = set()
    for e in table()["switch"]:
        if _read(root / e["file"]).count(e["new"]) == e.get("count", 1):
            held.update(_numbers(e["new"]))
    return held


def _probe(python: str, root: pathlib.Path, code: str) -> str:
    """Returns what `code` prints, run by python as a test's child is.

    That is with the run's environment, and from a folder that is not the
    copy's top: a test that starts a script elsewhere must get the copy's
    package too, which only an installed one gives.
    """
    env = {k: v for k, v in os.environ.items() if k not in DROPPED}
    done = subprocess.run(  # noqa: S603
        [python, "-c", code],
        cwd=root / OWN,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise PlantError(f"{python} cannot run {code!r}:\n{done.stderr}")
    return done.stdout.strip()


def check_setting(python: str, root: pathlib.Path, switches: set[int]) -> None:
    """Raises PlantError unless faults can be seen from root.

    The interpreter has to import root's msoaxon from any folder, so the
    copy has to be installed in it (editable): with another checkout's
    package no test could see a fault, and every fault would count as
    surviving. From the copy's top alone is not enough, since some tests
    start their scripts elsewhere.
    For the Rust faults the source and the built extension have to hold
    their switches.
    """
    where = pathlib.Path(
        _probe(python, root, "import msoaxon; print(msoaxon.__file__)")
    ).resolve()
    # exactly the copy's own file: an installed copy of the package inside
    # the copy's folder (a .venv there) would not have the planted faults
    if where != (root / "msoaxon" / "__init__.py").resolve():
        raise PlantError(
            f"{python} imports msoaxon from {where}, not {root}: install "
            f"the copy in it (`uv pip install --no-deps -e {root}`)"
        )
    if not switches:
        return
    missing = sorted(switches - switches_in(root))
    if missing:
        raise PlantError(
            f"{root}'s Rust source lacks the switches {missing}: "
            f"`planted_faults.py switches`, then build it (or --no-rust)"
        )
    ext = pathlib.Path(
        _probe(python, root, "import msoaxon_core as m; print(m.__file__)")
    )
    built = [ext] if ext.suffix != ".py" else sorted(ext.parent.glob("*.*"))
    if not any(SWITCH_VARIABLE.encode() in p.read_bytes() for p in built):
        raise PlantError(
            f"the extension at {ext.parent} was built without the switches"
        )


def cargo_outcome(status: int, output: str) -> str:
    """Returns "passed", "failed" or "error ..." for one cargo test run.

    "failed" needs cargo's line of a test result with failed tests: the
    exit status 101 is also that of a crate that does not compile, which
    is no test that noticed.
    """
    if status == 0:
        return "passed"
    if status == CARGO_FAILED and CARGO_RESULT.search(output):
        return "failed"
    return f"error (cargo exit {status} without a failed test: a build error?)"


def _cargo(root: pathlib.Path, env: dict[str, str]) -> tuple[list[str], str]:
    """Runs the crate's own tests as CI does; returns (outcomes, output)."""
    outcomes, out = [], ""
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
        outcomes.append(cargo_outcome(done.returncode, done.stdout))
    return outcomes, out


def pytest_outcome(status: int, output: str, first: bool) -> str:
    """Returns "passed", "failed" or "error ..." for one pytest run.

    "failed" needs a test that pytest names as FAILED. With -x,
    pytest-xdist ends as a stopped run (2) after the failure it stopped
    at; any other stopped run is an error.
    """
    if status == 0:
        return "passed"
    named = "\nFAILED " in "\n" + output
    stopped = (
        first
        and status == INTERRUPTED
        and "stopping after 1 failures" in output
    )
    if named and (status == FAILED or stopped):
        return "failed"
    return f"error (pytest exit {status})"


def run_one(fid: str, fault: dict[str, Any], a: argparse.Namespace) -> str:
    """Plants one fault, runs the tests, puts the files back.

    Returns:
        "caught" (a test failed), "survived" (none did) or "error ..."
        (a run ended in another way, or the crate did not compile).
    """
    root: pathlib.Path = a.dir
    if leftover(root) or unfinished(root):
        raise PlantError(
            f"{root} has files of a run that did not end: "
            f"`planted_faults.py restore {root}` first"
        )
    switch = 0 if a.no_rust else fault.get("switch", 0)
    env = {k: v for k, v in os.environ.items() if k not in DROPPED}
    env.update({SWITCH_VARIABLE: str(switch), "MPLBACKEND": "Agg"})
    start = time.monotonic()
    try:
        plant(root, fault.get("edit", []), fid)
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
        outcomes = [pytest_outcome(done.returncode, done.stdout, a.first)]
        out = done.stdout + done.stderr
        if a.cargo and (switch or fid == CONTROL):
            more, text = _cargo(root, env)
            outcomes += more
            out += text
    finally:
        restore(root)
    (a.log / f"{fid}.txt").write_text(out, encoding="utf-8")
    errors = [x for x in outcomes if x.startswith("error")]
    if errors:
        status = errors[0]
    else:
        status = "caught" if "failed" in outcomes else "survived"
    failed = [
        ln.split(" ")[1]
        for ln in done.stdout.splitlines()
        if ln.startswith("FAILED ")
    ]
    if "failed" in outcomes[1:]:
        failed.append("cargo test")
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
    if a.no_rust:
        skipped = [i for i in ids if i != CONTROL and not faults[i].get("edit")]
        ids = [i for i in ids if i not in skipped]
        if skipped:
            print(f"--no-rust: not run, Rust only: {', '.join(skipped)}")
    wanted = {faults[i]["switch"] for i in ids if "switch" in faults[i]}
    check_setting(a.python, a.dir, set() if a.no_rust else wanted)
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
    """Returns the parser of the commands."""
    p = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        epilog="The module's docstring has the whole procedure.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the faults, one line each")
    sub.add_parser("check", help="whether every fault still fits this code")
    for name, text in (
        ("copy", "make DIR, a marked git worktree of this checkout's HEAD"),
        ("switches", "write the Rust switches into the copy DIR"),
        ("restore", "put back the files a killed run left planted in DIR"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("dir", type=pathlib.Path, metavar="DIR")
    r = sub.add_parser("run", help="plant faults in the copy DIR, run tests")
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
        "--no-rust",
        action="store_true",
        help="plant the Python edits only, with no switch on",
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
        help=f"folder for results.tsv and the outputs (default: DIR/{OWN}/log)",
    )
    return p


def in_copy(a: argparse.Namespace) -> int:
    """Runs a command that changes files, in a copy only."""
    a.dir = a_copy(a.dir)
    if a.command == "restore":
        print(f"{restore(a.dir)} files put back in {a.dir}")
        return 0
    if a.command == "switches":
        print(f"{write_switches(a.dir)} switch edits written to {a.dir}")
        return 0
    a.log = (a.log or a.dir / OWN / "log").resolve()
    return run(a)


def main(argv: list[str] | None = None) -> int:
    """Runs one command; returns the exit status."""
    a = parser().parse_args(argv)
    try:
        if a.command == "list":
            for fid, fault in table()["fault"].items():
                print(f"{fid}\t{fault['text']}")
        elif a.command == "check":
            found = problems()
            print("\n".join(found) or "every fault fits")
            return 2 if found else 0
        elif a.command == "copy":
            make_copy(a.dir.resolve())
            print(f"{a.dir.resolve()} is a copy of {REPO}'s HEAD")
        else:
            return in_copy(a)
    except PlantError as e:
        print(f"planted_faults: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
