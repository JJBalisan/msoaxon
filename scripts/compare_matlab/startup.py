"""Start-up of MATLAB and of msoaxon, each in a fresh process (issue #329).

    uv run scripts/compare_matlab/startup.py OUT.json /path/to/2020/files

Times five commands, each in a new process, taking turns for several rounds
(cases.json's startup_rounds): MATLAB started and stopped; MATLAB started for
one 45-compartment run of the unchanged msoAxon.m; Python started and stopped;
Python importing msoaxon; Python importing msoaxon for the same one run. For
each: the wall time and the peak memory of the process. The memory is the
largest of the process and of the children it waited for (wait4), so a helper
that MATLAB leaves running is not in it. Linux and macOS only. A command that
cannot run (no MATLAB on the path) is kept as its error text, and the others
are still timed.

On GitHub's machines MATLAB's free licence for public repositories works
only through the launcher of MathWorks' run-command action
(run-matlab-command), so that is tried first, then `matlab -batch` and
`matlab-batch`; the file says which one started MATLAB.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
"""

import datetime
import glob
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

CASES = json.loads((pathlib.Path(__file__).parent / "cases.json").read_text())
RUN = CASES["runs"][0]
ARGS = (
    f"'{RUN['stim']}',{RUN['start']},{RUN['stop']},{RUN['amp']},{RUN['node']},"
    f"'active-full',{CASES['t_end']},{CASES['v0']},1,Syn"
)
PY_RUN = (
    "import msoaxon;"
    f"t,x=msoaxon.run(msoaxon.Multi(v0={CASES['v0']},node={RUN['node']}),"
    f"'{RUN['stim']}',{RUN['start']},{RUN['stop']},{RUN['amp']},"
    f"{CASES['t_end']});assert t[-1]>={CASES['t_end']}-1e-9"
)


def matlab_run(orig: str) -> str:
    """Returns the MATLAB command of one run of the unchanged msoAxon.m."""
    return (
        f"addpath('{orig}','-begin');Syn.Exists=false;Syn.Diff=1;"
        f"[t,y]=msoAxon({ARGS});assert(t(end)>={CASES['t_end']}-1e-9)"
    )


def launchers() -> list[list[str]]:
    """Returns the launchers of the run-command action found on this machine.

    $MATLAB_LAUNCHER names one; else the action's folder beside the
    workspace's is searched, where GitHub's runner keeps the actions of a job.
    """
    named = os.environ.get("MATLAB_LAUNCHER")
    if named:
        return [[named]]
    work = pathlib.Path(os.environ.get("RUNNER_WORKSPACE", "")).parent
    found = glob.glob(
        str(work / "_actions/matlab-actions/run-command/*/dist/bin/*/*")
    )
    kind = "maci" if sys.platform == "darwin" else "glnxa64"
    return [[f] for f in sorted(found) if kind in f and os.access(f, os.X_OK)]


def measure(cmd: list[str], cwd: str) -> dict[str, Any]:
    """Runs cmd in a new process: its wall time [s] and peak memory [MiB].

    A command that fails gives the end of what it wrote as its error, 120
    characters at most: the file is kept in the run's artifact.
    """
    # the messages go to a file: a pipe would stay open with a helper process
    with tempfile.TemporaryFile() as err:
        t0 = time.perf_counter()
        try:
            p = subprocess.Popen(  # noqa: S603
                cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=err
            )
        except OSError as e:
            return {"error": f"{type(e).__name__}: {e}"}
        _, status, usage = os.wait4(p.pid, 0)
        seconds = time.perf_counter() - t0
        p.returncode = os.waitstatus_to_exitcode(status)
        err.seek(0)
        text = err.read().decode(errors="replace").strip()[-120:]
    if p.returncode:
        return {"error": f"exit {p.returncode}: {text}"}
    scale = 1024 * 1024 if sys.platform == "darwin" else 1024
    return {"seconds": seconds, "peak_rss_mb": usage.ru_maxrss / scale}


def main() -> None:
    """Times the commands in turns and writes the JSON file."""
    out_file, orig = sys.argv[1], str(pathlib.Path(sys.argv[2]).resolve())
    starts = [*launchers(), ["matlab", "-batch"], ["matlab-batch"]]
    with tempfile.TemporaryDirectory() as empty:
        tried = [(s, measure([*s, "exit"], empty)) for s in starts]
    matlab = next((s for s, m in tried if "error" not in m), starts[0])
    py = sys.executable
    commands = {
        "matlab_start": [*matlab, "exit"],
        "matlab_first_run": [*matlab, matlab_run(orig)],
        "python_start": [py, "-c", "pass"],
        "python_import": [py, "-c", "import msoaxon"],
        "python_first_run": [py, "-c", PY_RUN],
    }
    t0 = time.perf_counter()
    rounds = []
    with tempfile.TemporaryDirectory() as empty:  # no model file is in it
        for r in range(1, CASES["startup_rounds"] + 1):
            names = list(commands)
            if r % 2 == 0:  # msoaxon first on even rounds
                names = names[2:] + names[:2]
            row: dict[str, Any] = {"order": ", ".join(names)}
            for name in names:
                row[name] = measure(commands[name], empty)
                print(r, name, row[name], flush=True)
            rounds.append(row)
    body = {
        "part": "startup",
        "round": 1,
        "rounds": rounds,
        "matlab_command": " ".join(matlab),
        "matlab_path": shutil.which(matlab[0]) or "",
        "tried": [{"command": " ".join(s), **m} for s, m in tried],
        "date": datetime.date.today().isoformat(),
        "part_seconds": time.perf_counter() - t0,
    }
    pathlib.Path(out_file).write_text(json.dumps(body))


if __name__ == "__main__":
    main()
