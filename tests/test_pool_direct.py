"""Calls on msoaxon's own pool itself, and tasks that cannot be sent (#607).

A script without the main guard that calls submit() or map() of a
process_pool() gets the message that map_tasks gives, once. Two tasks that
cannot be sent end the call with their error: the standard library's own
cancelling at a shutdown could wait for the second without end.
"""

import multiprocessing
import os
import subprocess
import sys
import textwrap
import time
from concurrent import futures
from concurrent.futures.process import BrokenProcessPool

import pytest

from msoaxon import _parallel

SAID = "BrokenProcessPool: no worker process could start"

NO_GUARD = """
    import multiprocessing

    multiprocessing.set_start_method({method!r}, force=True)

    import msoaxon

    pool = msoaxon.process_pool(2)
    {call}
"""

CALLS = {
    "submit": "pool.submit(abs, -1).result()",
    "submit, exception": "raise pool.submit(abs, -1).exception()",
    "map": "list(pool.map(abs, [-1, -2]))",
    "map in chunks": "list(pool.map(abs, [-1, -2, -3, -4], chunksize=2))",
    "map_tasks": "msoaxon.map_tasks(abs, [-1, -2], executor=pool)",
}


def run(tmp_path, code, timeout=300):
    """Runs a script as a user does."""
    script = tmp_path / "mine.py"
    script.write_text(textwrap.dedent(code), "utf-8")
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
@pytest.mark.parametrize("call", CALLS)
def test_a_direct_call_without_the_guard_is_told_so_once(
    tmp_path, call, method
):
    done = run(tmp_path, NO_GUARD.format(method=method, call=CALLS[call]))
    assert done.returncode == 1
    assert done.stderr.count(SAID) == 1, done.stderr
    assert 'has no `if __name__ == "__main__":` guard' in done.stderr


def _answers(monkeypatch, future):
    """Makes the standard library's submit() return this future."""
    monkeypatch.setattr(
        futures.ProcessPoolExecutor, "submit", lambda *args, **kw: future
    )


def test_a_future_of_a_pool_without_a_worker_names_the_cause(monkeypatch):
    future, error = futures.Future(), BrokenProcessPool("ended abruptly")
    _answers(monkeypatch, future)
    with _parallel.process_pool(2) as pool:
        assert pool.submit(abs, -1) is future
        future.set_exception(error)
        with pytest.raises(BrokenProcessPool, match="usual cause") as e:
            future.result()
        assert e.value.__cause__ is error
        found = future.exception()
        assert "usual cause" in str(found) and found.__cause__ is error
        with pytest.raises(BrokenProcessPool, match="usual cause") as e:
            list(pool.map(abs, [-1]))
        assert e.value.__cause__ is error
        # once, also through map_tasks
        with pytest.raises(BrokenProcessPool, match="usual cause") as e:
            _parallel.map_tasks(abs, [-1], executor=pool)
        assert e.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [
        ValueError("the task's own"),
        RuntimeError("the task's own"),
        EOFError("the task's own"),
        ConnectionResetError("the task's own"),
        KeyboardInterrupt(),
    ],
    ids=repr,
)
def test_a_future_keeps_every_other_error(monkeypatch, error):
    future = futures.Future()
    _answers(monkeypatch, future)
    with _parallel.process_pool(2) as pool:
        assert pool.submit(abs, -1) is future
        future.set_exception(error)
        with pytest.raises(type(error)) as e:
            future.result()
        assert e.value is error
        assert future.exception() is error


def test_a_future_of_a_pool_whose_worker_was_ready_gets_no_advice(
    monkeypatch,
):
    future, error = futures.Future(), BrokenProcessPool("ended abruptly")
    _answers(monkeypatch, future)
    with _parallel.process_pool(2) as pool:
        pool._msoaxon_started.value = 1  # what a worker sets when ready
        assert pool.submit(abs, -1) is future
        future.set_exception(error)
        with pytest.raises(BrokenProcessPool) as e:
            future.result()
        assert e.value is error
        assert future.exception() is error


def test_a_future_still_gives_its_result_and_can_be_cancelled(monkeypatch):
    with _parallel.process_pool(1) as pool:
        future = pool.submit(abs, -1)
        assert future.result() == 1
        assert future.exception() is None
        assert not future.cancel()
        assert futures.wait([future]).done == {future}
    pending = futures.Future()
    _answers(monkeypatch, pending)
    with _parallel.process_pool(1) as pool:
        assert pool.submit(abs, -1).cancel()
        with pytest.raises(futures.CancelledError):
            pending.result()


def test_a_direct_submit_that_cannot_start_a_worker_names_the_cause(
    monkeypatch,
):
    error = OSError("handle is closed")

    def start():
        pool._broken = "a worker ended"
        raise error

    with _parallel.process_pool(2) as pool:
        monkeypatch.setattr(pool, "_spawn_process", start)
        with pytest.raises(BrokenProcessPool, match="usual cause") as e:
            pool.submit(abs, -1)
        assert e.value.__cause__.__cause__ is error


TWO_UNSENDABLE = """
    import faulthandler
    import threading
    from concurrent import futures

    import msoaxon

    began = threading.Event()


    class Unsendable:
        def __init__(self, late):
            self.late = late

        def __reduce__(self):
            # the second fails once the pool is shutting down
            if self.late:
                began.wait(60)
            raise RuntimeError("cannot be sent")


    if __name__ == "__main__":
        faulthandler.dump_traceback_later(120, exit=True)
        real = futures.ProcessPoolExecutor.shutdown

        def shutdown(self, *args, **kw):
            timer = threading.Timer(0.5, began.set)
            timer.daemon = True
            timer.start()
            real(self, *args, **kw)

        futures.ProcessPoolExecutor.shutdown = shutdown
        try:
            msoaxon.map_tasks(abs, [Unsendable(False), Unsendable(True)], 2)
        except RuntimeError as e:
            print(f"raised: {e}")
        print(msoaxon.map_tasks(abs, [-1, -2], 2))
"""


def test_two_tasks_that_cannot_be_sent_raise_their_error(tmp_path):
    """Without an end before: the script stops itself after two minutes."""
    done = run(tmp_path, TWO_UNSENDABLE)
    assert done.stdout.splitlines() == ["raised: cannot be sent", "[1, 2]"]
    assert done.returncode == 0, done.stderr


def _wait_for(path):
    while not os.path.exists(path):
        time.sleep(0.01)
    return path


def test_a_shutdown_still_cancels_what_no_worker_has(tmp_path):
    go = str(tmp_path / "go")
    pool = _parallel.process_pool(1)
    try:
        sent = [pool.submit(_wait_for, go)]
        while not sent[0].running():  # handed on: it cannot be cancelled
            time.sleep(0.01)
        sent += [pool.submit(_wait_for, go) for _ in range(5)]
        pool.shutdown(wait=False, cancel_futures=True)
        # the pool hands at most two tasks on beyond the one that runs;
        # its own thread may do the cancelling, a moment later
        rest, limit = sent[3:], time.monotonic() + 60
        while not all(f.cancelled() for f in rest) and time.monotonic() < limit:
            time.sleep(0.01)
        assert all(future.cancelled() for future in rest)
        assert not sent[0].cancelled()
    finally:
        open(go, "w").close()  # noqa: SIM115
        pool.shutdown(wait=True)
    assert sent[0].result() == go
    assert all(f.cancelled() or f.result() == go for f in sent)
