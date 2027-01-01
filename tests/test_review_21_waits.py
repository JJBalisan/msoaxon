"""Waits that an interrupt must be able to end (review f21b of next/2.1).

batch_part waits for the next task that ends. On Windows, before Python
3.14, a wait without a time limit is not ended by Ctrl-C: the interrupt
was seen only when a task ended, and never if none did.
"""

import _thread
import threading
import time
from concurrent import futures

import pytest

from msoaxon import _parallel


class Silent(futures.Executor):
    """An executor whose tasks never end by themselves."""

    def __init__(self):
        self.sent = []

    def submit(self, fn, /, *args, **kw):  # noqa: ARG002
        self.sent.append(futures.Future())
        return self.sent[-1]


def test_an_interrupt_ends_the_wait_for_the_next_task():
    pool, seen = Silent(), []
    # the interrupt comes while no task has ended; were it not seen, the
    # second timer would end the wait after 5 s, so the test cannot hang
    press = threading.Timer(0.3, _thread.interrupt_main)
    free = threading.Timer(5.0, lambda: pool.sent[0].set_result((0, [])))
    start = time.perf_counter()
    press.start()
    free.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _parallel._as_they_end(pool, abs, [1, 2], seen.append)
        took = time.perf_counter() - start
    finally:
        free.cancel()
        press.cancel()
    assert took < 3.0  # s: 0.3 and one look; 5 if only a task's end is seen
    assert seen == []
    assert all(future.cancelled() for future in pool.sent)


def test_tasks_that_end_are_handed_over_without_a_wait():
    # the look for an interrupt adds no wait: a task that has ended is
    # handed over at once
    with futures.ThreadPoolExecutor(2) as pool:
        seen = []
        start = time.perf_counter()
        done = _parallel._as_they_end(
            pool, lambda i: (i, []), range(200), seen.append
        )
        took = time.perf_counter() - start
    assert sorted(seen) == list(range(200))
    assert len(done) == 200
    # s: 200 looks of _parallel._LOOK_S each would take 20 s
    assert took < 5.0
