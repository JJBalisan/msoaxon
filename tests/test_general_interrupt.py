"""Ctrl-C stops a run of the general cell before its end (#618).

As tests/test_interrupt.py: the handler raises at its third call, and a
run that did not ask for signals would call it once, after its end. The
runs are of a small cell, so that one that is not stopped ends too and
holds little. Run this file alone, with -n 0.
"""

import _thread
import contextlib
import signal
import threading
import time

import general_cells as cells
import numpy as np
import pytest

from msoaxon import _general, _parallel

# a million steps: seconds, and about 100 MB if nothing stops it
LONG = ([0.0, 5000.0], {"max_step": 0.005})
STEP = {"stim_type": "step", "start": 1.0, "stop": 4.0, "amp": 3000.0}


@contextlib.contextmanager
def ctrl_c(error=KeyboardInterrupt):
    """Sends SIGINT again and again; its handler raises at the third call."""
    calls, over = [], threading.Event()

    def handler(signum, frame):  # noqa: ARG001
        calls.append(time.perf_counter())
        if len(calls) == 3 and not over.is_set():
            over.set()
            raise error

    def press():
        while not over.wait(0.05):
            _thread.interrupt_main()

    old = signal.signal(signal.SIGINT, handler)
    thread = threading.Thread(target=press)
    thread.start()
    try:
        yield calls
    finally:
        over.set()
        thread.join()
        signal.signal(signal.SIGINT, old)


def test_ctrl_c_stops_a_run_and_the_next_is_as_if_nothing_had_stopped():
    general = _general.General(cells.small(), cells.FILES, STEP)
    want = general.run([0.0, 1.0, 4.0, 6.0])
    edges, kw = LONG
    with pytest.raises(KeyboardInterrupt), ctrl_c() as calls:
        general.run(edges, **kw)
    # it ended at the third press, not after the million steps (a
    # fourth can come while the third is raised)
    assert 3 <= len(calls) <= 4
    got = general.run([0.0, 1.0, 4.0, 6.0])
    assert all(np.array_equal(a, b) for a, b in zip(want, got, strict=True))


def test_what_the_handler_raises_is_what_the_run_raises():
    class MineError(Exception):
        pass

    general = _general.General(cells.small(), cells.FILES)
    edges, kw = LONG
    with pytest.raises(MineError), ctrl_c(MineError):
        general.run(edges, **kw)


def test_ctrl_c_stops_a_run_in_this_process_of_map_tasks():
    edges, kw = LONG
    task = (cells.small(), cells.FILES, STEP, edges, kw)
    with pytest.raises(KeyboardInterrupt), ctrl_c():
        _parallel.map_tasks(_general.run_task, [task], workers=1)
