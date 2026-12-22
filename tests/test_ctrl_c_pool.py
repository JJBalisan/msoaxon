"""Ctrl-C during a call on a worker pool (C4 of the deep review, #349).

Each test runs ctrl_c_pool_child.py: 12 tasks of 4 s on 2 workers,
interrupted 2 s in. A pool that map_tasks or batch makes itself is ended:
the script gets KeyboardInterrupt at once, no worker is left, no task goes
on, and the next call works. On a pool of the caller's, only
this call's queued tasks are cancelled: its processes or threads are left
alone, and the script still gets KeyboardInterrupt at once.

Before, the script waited for the tasks already queued (11 to 13 s in the
review's run), and on Windows for the running task even with the caller's
pool, because a wait on a lock there does not see Ctrl-C.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

CHILD = Path(__file__).with_name("ctrl_c_pool_child.py")
SQUARES = [0, 1, 4, 9, 16, 25]
# how a terminal's Ctrl-C reaches the script and its workers
TERMINAL = "console" if sys.platform == "win32" else "group"
# the start methods a pool can use here ("default": fork, which pool_context
# replaces by forkserver, on Linux before 3.14; spawn on macOS and Windows)
METHODS = (
    ["default"]
    if sys.platform == "win32"
    else ["default", "forkserver", "spawn"]
)


def interrupted(how: str, kind: str, method: str, tmp_path: Path) -> dict:
    """Runs the child and returns its report."""
    flags = {}
    if how == "console":  # a console of its own, without a window
        flags["creationflags"] = subprocess.CREATE_NO_WINDOW
    elif how == "group":  # a process group of its own
        flags["start_new_session"] = True
    done = subprocess.run(
        [sys.executable, str(CHILD), how, kind, method, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        **flags,
    )
    lines = done.stdout.strip().splitlines()
    assert lines, done.stderr[-2000:]
    report = json.loads(lines[-1])
    assert "error" not in report, report
    return report


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["map_tasks", "batch"])
@pytest.mark.parametrize("how", ["main", TERMINAL])
def test_ctrl_c_ends_the_pool_a_call_made(how, kind, method, tmp_path):
    # "main": the script alone is interrupted, its workers see nothing
    report = interrupted(how, kind, method, tmp_path)
    assert report["latency"] < 1.0  # s; it was 9 to 13 s
    assert report["children"] == 0  # no worker left
    # no task goes on (a worker that Ctrl-C reached may take one more from
    # the queue before it is ended)
    assert report["end"] == []
    assert set(report["start"]) <= {0, 1, 2, 3}
    assert report["next"] == SQUARES


@pytest.mark.parametrize("kind", ["processes", "threads"])
def test_ctrl_c_on_a_callers_pool_cancels_only_this_calls_tasks(kind, tmp_path):
    report = interrupted("main", kind, "default", tmp_path)
    assert report["latency"] < 1.0  # s; on Windows it waited for a task
    if kind == "processes":
        # the caller's workers are left as they are, and the pool works;
        # tasks already handed to its queue (workers + 1) cannot be called back
        assert report["children"] == 2
        assert set(report["start"]) <= {0, 1, 2, 3, 4}
    else:  # the running tasks go on to their end; no queued task starts
        assert report["start"] == report["end"] == [0, 1]
    assert report["next"] == SQUARES
