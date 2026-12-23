"""Reruns PYTHON.md's tables of #77-#79, #81, #84, #85; records provenance.

    uv run scripts/publish_tables.py --out-dir figures/tables

Each table is one of the repo's own scripts, run here as a subprocess:

- na_availability: scripts/na_availability.py, the 2 x 2 of #79 (rest
  {-68, -58} x somatic Na V-half {-62.5, -77}, both models);
- inhibition_window: scripts/inhibition_window.py, window width and centre
  against dt_inh for #77;
- event_protocols: scripts/event_protocols.py, the four protocol tables of
  #78;
- coupling_plane_ref: scripts/coupling_plane_ref.py, g_Na^ref and the 3%
  window over Goldwyn's coupling plane for #84;
- jing_deprivation: scripts/jing_deprivation.py, Jing et al 2025's
  deprivation scenario in the two-compartment model for #85;
- axon_geometry: scripts/axon_geometry.py, the sweeps of the axon's geometry
  for #81;
- text_numbers: scripts/text_numbers.py, the numbers in the running text that
  are in no table (#28); it fails if one is outside its tolerance;
- random_sweep: scripts/random_sweep.py, 400 random runs against the
  reference in tests/ (#28).

The exit status is 1 if any table failed.

For each table it writes <out-dir>/<name>.txt (the script's output) and an
entry in <out-dir>/provenance.json: the commit, its tree hash (which a
squash merge keeps, though it orphans the commit), whether the tree was
clean, the command as a list (argv, with the interpreter that ran it and the
working directory) and as a quoted line for the shell named, the versions of
Python, msoaxon, numpy and scipy, the wall time, the CPU count and the exit
status. --out-dir resolves against the caller's working directory.
--only runs a subset; arguments after -- go to every script (for example
-- --quick for a smoke test).

It needs git and msoaxon's own checkout, for the commit it records. Without
either it stops before any table runs and says which is missing. A source
package unpacked inside another repository is not a checkout: that
repository's commit would say nothing of these files. git is asked without
the environment variables that point it at a repository (GIT_DIR,
GIT_WORK_TREE and the like), and the checkout it finds must be this
folder. The table scripts are started without those variables too.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import pathlib
import platform
import shlex
import shutil
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
TABLES = {
    "na_availability": "scripts/na_availability.py",
    "inhibition_window": "scripts/inhibition_window.py",
    "event_protocols": "scripts/event_protocols.py",
    "coupling_plane_ref": "scripts/coupling_plane_ref.py",
    "jing_deprivation": "scripts/jing_deprivation.py",
    "axon_geometry": "scripts/axon_geometry.py",
    "text_numbers": "scripts/text_numbers.py",
    "random_sweep": "scripts/random_sweep.py",
}


def is_checkout(folder: pathlib.Path) -> bool:
    """Whether a folder is the top of a git checkout of msoaxon itself.

    A folder inside another repository has no .git of its own: git would
    answer there with that repository's commit.
    """
    if not (folder / ".git").exists():  # a file, in a worktree
        return False
    try:
        text = (folder / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return False
    return 'name = "msoaxon"' in text.splitlines()


# what points git at a repository other than the one around the working
# directory, or stops its search for one
GIT_SELECTORS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
)


def git_env() -> dict[str, str]:
    """Returns the environment for git, without GIT_SELECTORS."""
    return {k: v for k, v in os.environ.items() if k not in GIT_SELECTORS}


def git_top() -> pathlib.Path | None:
    """Returns the top of the checkout git finds from REPO, or None."""
    try:
        top = git("rev-parse", "--show-toplevel")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return pathlib.Path(top) if top else None


def need_git() -> None:
    """Stops with a clear message if no commit can be recorded.

    Raises:
        SystemExit: git is not on the PATH, REPO is not msoaxon's own
            checkout, or the checkout git finds from REPO is another
            folder (a .git here that git does not take, inside another
            repository).
    """
    if shutil.which("git") is None:
        sys.exit(
            "publish_tables.py needs git, to record the commit of each "
            "table, and found none on the PATH. Install git, or run the "
            "table scripts one by one."
        )
    if not is_checkout(REPO):
        sys.exit(
            f"publish_tables.py needs a git checkout of msoaxon, to record "
            f"the commit of each table, and {REPO} is not one (an unpacked "
            f"source package has no commit of its own). Clone the "
            f"repository, or run the table scripts one by one."
        )
    top = git_top()
    if top is None or not top.exists() or not os.path.samefile(top, REPO):
        sys.exit(
            f"publish_tables.py needs a git checkout of msoaxon, to record "
            f"the commit of each table. From {REPO} git finds "
            f"{'no checkout' if top is None else f'the checkout {top}'}: "
            f"its commit would say nothing of these files. Clone the "
            f"repository, or run the table scripts one by one."
        )


def git(*args: str) -> str:
    """Returns the output of a git command in the repo, stripped."""
    # git from PATH, with fixed arguments: not untrusted input
    cmd = ["git", *args]
    out = subprocess.run(  # noqa: S603
        cmd,  # noqa: S607
        cwd=REPO,
        env=git_env(),
        capture_output=True,
        check=True,
    ).stdout
    # git for Windows writes a path in UTF-8, whatever the code page;
    # elsewhere a path is the file system's own bytes
    if sys.platform == "win32":
        return out.decode("utf-8").strip()
    return os.fsdecode(out).strip()


def quoted(argv: list[str]) -> str:
    """The command line for argv in this platform's shell, for a person.

    Paths with spaces stay one argument, and so do those with a character
    cmd gives a meaning (&, |, ^, parentheses ...), but for a %NAME% that is
    a variable. "argv" in the record is what to replay from a program: a
    program should not parse this string.
    """
    if sys.platform == "win32":
        return " ".join(map(_cmd_quoted, argv))
    return shlex.join(argv)


def _cmd_quoted(arg: str) -> str:
    """Returns one argument as cmd and the C runtime both read it."""
    text = subprocess.list2cmdline([arg])
    if text.startswith('"') or not set(arg) & set("&|<>^()@!;,=%"):
        return text
    ends = len(arg) - len(arg.rstrip("\\"))  # they would escape the quote
    return '"' + text + "\\" * ends + '"'


def versions() -> dict[str, str | None]:
    """The interpreter and the packages that the numbers depend on."""
    found: dict[str, str | None] = {"python": platform.python_version()}
    for name in ("msoaxon", "numpy", "scipy"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def run_one(
    name: str, out: pathlib.Path, extra: list[str]
) -> dict[str, object]:
    """Runs one table's script and returns its provenance record.

    Args:
        name: A key of TABLES.
        out: The output directory, absolute.
        extra: Further arguments for the script.

    Returns:
        The provenance record of the run; exit_status is nonzero if the
        script failed.
    """
    sub = out / name
    log_path = out / f"{name}.txt"
    script = REPO / TABLES[name]  # an absolute entry stays as it is
    cmd = [sys.executable, str(script), "--out-dir", str(sub), *extra]
    started = datetime.datetime.now(datetime.UTC)
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        # this interpreter on the repo's own scripts
        status = subprocess.run(  # noqa: S603
            cmd,
            cwd=REPO,
            env=git_env(),  # the table's own "version" asks git too
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    wall = time.perf_counter() - t0
    print(f"{name}: exit {status}, {wall / 60:.1f} min", flush=True)
    return {
        "argv": cmd,
        "executable": sys.executable,
        "cwd": str(REPO),
        "command": quoted(cmd),
        "shell": "cmd" if sys.platform == "win32" else "posix",
        "versions": versions(),
        "started_utc": started.isoformat(timespec="seconds"),
        "wall_time_s": round(wall, 1),
        "exit_status": status,
        "output": str(log_path),
    }


def main(argv: list[str] | None = None) -> None:
    """Parses the command line and runs the tables.

    Args:
        argv: The arguments, or None for sys.argv.

    Raises:
        SystemExit: 1 if any table failed, or if git or the checkout is
            missing (before any table runs).
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/tables")
    ap.add_argument("--only", nargs="+", choices=tuple(TABLES))
    ap.add_argument("extra", nargs="*", help="arguments after --")
    a = ap.parse_args(argv)
    need_git()
    out = pathlib.Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    prov_path = out / "provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    head = {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "tree_clean": git("status", "--porcelain") == "",
        "cpus": os.cpu_count(),
    }
    failed = []
    for name in a.only or TABLES:
        prov[name] = {**head, **run_one(name, out, a.extra)}
        prov_path.write_text(json.dumps(prov, indent=1))
        if prov[name]["exit_status"] != 0:
            failed.append(name)
    print(f"saved {prov_path}")
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
