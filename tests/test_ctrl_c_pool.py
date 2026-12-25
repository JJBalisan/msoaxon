"""Ctrl-C during a call on a worker pool it made (C4 of the deep review, #349).

Each test runs ctrl_c_pool_child.py: 12 tasks of 4 s on 2 workers,
interrupted 1 s after both have started one. A terminal's Ctrl-C reaches
the workers too: each running task raises KeyboardInterrupt, every later
task of that worker raises it without running, and the script gets it at
once, with no worker left and the next call working. Before, the workers
ran every task the pool had queued for them: the script waited 12 s.

An interrupt of the script alone (Jupyter's, or a signal to its process)
is the limit, as before: the tasks already handed to the workers when the
script sees it finish, and no other starts.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

CHILD = Path(__file__).with_name("ctrl_c_pool_child.py")
SQUARES = [0, 1, 4, 9, 16, 25]
TASK = 4.0  # s, ctrl_c_pool_child.TASK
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
@pytest.mark.parametrize("kind", ["map_tasks", "batch", "slow_result"])
def test_a_terminals_ctrl_c_ends_the_call_at_once(kind, method, tmp_path):
    report = interrupted(TERMINAL, kind, method, tmp_path)
    # s. A call that waited for the running tasks, or for their results,
    # takes the 3 s that they have left; ending the workers takes time too
    assert report["latency"] < 2.5
    assert report["children"] == 0  # no worker left
    assert report["end"] == []  # no task went on
    assert report["start"] == [0, 1]  # and none started after
    assert report["next"] == SQUARES


# About 25 s a case, most of it waiting: slow (#341), but not on Windows,
# where the script sees the interrupt otherwise (below) and no slow job runs
ALONE_MARKS = [] if sys.platform == "win32" else [pytest.mark.slow]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "kind",
    [pytest.param(kind, marks=ALONE_MARKS) for kind in ("map_tasks", "batch")],
)
def test_an_interrupt_of_the_script_alone_starts_no_more(
    kind, method, tmp_path
):
    # the workers see nothing. On Windows the script sees it once its task
    # ends: by then each worker has taken one more, and the pool's queue
    # holds 3 (workers + 1), which run too: 7 tasks, ending 15 s after the
    # interrupt (12 for the 3 rounds after the 3 s the first task had left)
    report = interrupted("main", kind, method, tmp_path)
    # s. All 12 tasks would take 6 rounds, 23 s after the interrupt
    assert report["latency"] < 5 * TASK
    assert report["children"] == 0
    assert set(report["start"]) <= set(range(7))
    assert report["end"] == report["start"]
    assert report["next"] == SQUARES
