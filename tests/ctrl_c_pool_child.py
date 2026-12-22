"""A script for test_ctrl_c_pool.py: a pool call that Ctrl-C interrupts.

python ctrl_c_pool_child.py HOW KIND METHOD DIR

HOW is how the interrupt comes: "main" (_thread.interrupt_main: the script
alone, its workers see nothing), "console" (Windows: a real Ctrl-C to this
process's console, which reaches the workers too) or "group" (POSIX: SIGINT to
the process group, as a terminal sends it). KIND is the call: map_tasks or
batch, on a pool they make, or slow_result: map_tasks whose tasks end at once
and whose results take TASK seconds to send. METHOD is a multiprocessing start
method or "default". Each task notes its start and its end as files in DIR.
Prints one JSON line.
"""

import _thread
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from pathlib import Path

import msoaxon

PRESS = 1.0  # s after both workers have started a task
START = 60.0  # s to wait for that: a slow machine takes seconds
TASK = 4.0  # s that a task takes
N = 12  # tasks, on 2 workers


def both_started() -> None:
    """Waits until two tasks have started, or START seconds."""
    notes = Path(os.environ["CTRL_C_DIR"])
    end = time.monotonic() + START
    while len(list(notes.glob("start-*"))) < 2 and time.monotonic() < end:
        time.sleep(0.01)


def note_start(i: int) -> None:
    """Notes a task's start, and waits for the other worker's first task.

    A worker can start seconds after the other: without the wait, the first
    one's task could end, and its next start, before the interrupt.
    """
    Path(os.environ["CTRL_C_DIR"], f"start-{i}").touch()
    both_started()


def task(i: int) -> int:
    """Notes its start, takes TASK seconds (in short sleeps), notes its end."""
    note_start(i)
    end = time.monotonic() + TASK
    while time.monotonic() < end:
        time.sleep(0.01)
    Path(os.environ["CTRL_C_DIR"], f"end-{i}").touch()
    return i


class SlowResult:
    """A result that takes TASK seconds to pickle, outside the task."""

    def __reduce__(self) -> tuple:
        end = time.monotonic() + TASK
        while time.monotonic() < end:
            time.sleep(0.01)
        return int, ()


def slow_result(i: int) -> SlowResult:
    """Notes its start and returns a result that is slow to send."""
    note_start(i)
    return SlowResult()


def quantity(cell: msoaxon.Two) -> float:
    """batch's quantity: task, numbered by the cell's v0."""
    return float(task(round((-68.0 - cell.v0) * 100)))


def square(i: int) -> int:
    """A quick task for the call after the interrupt."""
    return i * i


def press(how: str) -> None:
    """Sends the interrupt."""
    if how == "main":
        _thread.interrupt_main()
    elif how == "console":
        import ctypes  # noqa: PLC0415  (Windows only)

        ctypes.windll.kernel32.GenerateConsoleCtrlEvent(0, 0)
    else:
        os.killpg(os.getpgid(0), signal.SIGINT)


def main(how: str, kind: str, method: str) -> dict:
    """Runs the call, interrupts it, and reports what happened."""
    if method != "default":
        multiprocessing.set_start_method(method)
    if how == "console":
        import ctypes  # noqa: PLC0415  (Windows only)

        # a process a tool starts may inherit "ignore Ctrl-C"; a terminal's
        # processes do not, and the workers inherit what is set here
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    calls = {
        "map_tasks": lambda: msoaxon.map_tasks(task, range(N), workers=2),
        "slow_result": lambda: msoaxon.map_tasks(
            slow_result, range(N), workers=2
        ),
        "batch": lambda: msoaxon.batch(
            quantity,
            [msoaxon.Two(v0=-68.0 - 0.01 * i) for i in range(N)],
            workers=2,
        ),
    }
    pressed = []

    def interrupt() -> None:
        both_started()
        time.sleep(PRESS)
        pressed.append(time.monotonic())
        press(how)

    presser = threading.Thread(target=interrupt, daemon=True)
    presser.start()
    try:
        out = calls[kind]()
        return {"error": f"the call returned {out!r}"}
    except KeyboardInterrupt:
        raised = time.monotonic()
    presser.join()
    report = {"latency": raised - pressed[0]}
    time.sleep(2 * TASK)  # a task that went on has ended by now
    report["children"] = len(multiprocessing.active_children())
    notes = [
        p.name.split("-") for p in Path(os.environ["CTRL_C_DIR"]).iterdir()
    ]
    for what in ("start", "end"):
        report[what] = sorted(int(i) for w, i in notes if w == what)
    report["next"] = msoaxon.map_tasks(square, range(6), workers=2)
    return report


if __name__ == "__main__":
    os.environ["CTRL_C_DIR"] = sys.argv[4]
    print(json.dumps(main(*sys.argv[1:4])), flush=True)
