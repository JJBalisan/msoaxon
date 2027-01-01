"""msoaxon's pool beside the standard library's, and unsendable tasks (#607).

Two tasks that cannot be sent end the call with their error: the standard
pool's cancelling at a shutdown could wait for the second without end. The
futures and the shutdown of a process_pool() are the standard library's
own, so a script without the main guard is told so by map_tasks and the
calls built on it, and not by a submit() or map() of its own.
"""

import ctypes
import gc
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import weakref
from concurrent import futures
from concurrent.futures.process import BrokenProcessPool

import pytest

from msoaxon import _parallel

SAID = "BrokenProcessPool: no worker process could start"

NO_GUARD = """
    import multiprocessing

    multiprocessing.set_start_method({method!r}, force=True)

    import msoaxon
    from msoaxon import Two, somatic

    pool = msoaxon.process_pool(2)
    {call}
"""

CALLS = {
    "map_tasks": "msoaxon.map_tasks(abs, [-1, -2], executor=pool)",
    "batch_part": (
        "msoaxon.batch_part(somatic.rheobase_current, [Two(), Two()], "
        "FOLDER, 0, 1, executor=pool)"
    ),
    "batch": (
        "msoaxon.batch(somatic.rheobase_current, [Two(), Two()], executor=pool)"
    ),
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
def test_a_call_on_ones_own_pool_without_the_guard_is_told_so_once(
    tmp_path, call, method
):
    code = NO_GUARD.format(method=method, call=CALLS[call])
    done = run(tmp_path, code.replace("FOLDER", repr(str(tmp_path / "parts"))))
    assert done.returncode == 1
    assert done.stderr.count(SAID) == 1, done.stderr
    assert 'has no `if __name__ == "__main__":` guard' in done.stderr


def test_a_future_is_the_standard_librarys_own():
    with _parallel.process_pool(1) as pool:
        future = pool.submit(abs, -1)
        assert type(future) is futures.Future
        assert future.result() == 1


TWO_UNSENDABLE = """
    import faulthandler
    import threading
    from concurrent import futures

    import msoaxon
    from msoaxon import _parallel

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
            tasks = [Unsendable(False), Unsendable(LATE)]
            CALL
        except RuntimeError as e:
            print(f"raised: {e}")
        print(msoaxon.map_tasks(abs, [-1, -2], 2))
"""


@pytest.mark.parametrize(
    ("call", "late"),
    [
        ("msoaxon.map_tasks(abs, tasks, 2)", True),
        # here the first failure ends the call before the second is sent
        ("_parallel._map_tasks(abs, tasks, 2, each=print)", False),
    ],
    ids=["map", "as they end"],
)
def test_two_tasks_that_cannot_be_sent_raise_their_error(tmp_path, call, late):
    """Without an end before: the script stops itself after two minutes."""
    code = TWO_UNSENDABLE.replace("CALL", call).replace("LATE", str(late))
    done = run(tmp_path, code)
    assert done.stdout.splitlines() == ["raised: cannot be sent", "[1, 2]"]
    assert done.returncode == 0, done.stderr


ENDS_WHILE_SENDING = """
    import faulthandler
    import threading
    from concurrent import futures

    import msoaxon
    from msoaxon import _parallel

    sending, ending = threading.Event(), threading.Event()


    class Unsendable:
        def __reduce__(self):
            sending.set()
            ending.wait(60)  # it fails once the pool is shutting down
            raise RuntimeError("cannot be sent")


    def each(result):
        sending.wait(60)
        raise ERROR


    if __name__ == "__main__":
        faulthandler.dump_traceback_later(120, exit=True)
        real = futures.ProcessPoolExecutor.shutdown

        def shutdown(self, *args, **kw):
            timer = threading.Timer(0.5, ending.set)
            timer.daemon = True
            timer.start()
            real(self, *args, **kw)

        futures.ProcessPoolExecutor.shutdown = shutdown
        try:
            _parallel._map_tasks(abs, [-1, Unsendable()], 2, each=each)
        except ERROR as e:
            print(f"raised: {type(e).__name__}")
        print(msoaxon.map_tasks(abs, [-1, -2], 2))
"""


@pytest.mark.parametrize("error", ["TypeError", "KeyboardInterrupt"])
def test_an_end_while_a_task_cannot_be_sent_does_not_wait_for_ever(
    tmp_path, error
):
    """A result that cannot be kept, or Ctrl-C, as batch_part meets them."""
    done = run(tmp_path, ENDS_WHILE_SENDING.replace("ERROR", error))
    assert done.stdout.splitlines() == [f"raised: {error}", "[1, 2]"]
    assert done.returncode == 0, done.stderr


INTERRUPTED = """
    import faulthandler
    import linecache
    import os
    import sys
    import time
    from concurrent import futures

    import msoaxon

    HERE = os.path.dirname(os.path.abspath(__file__))


    def task(i):
        open(os.path.join(HERE, f"start-{i}"), "w").close()
        while i > 1 and not os.path.exists(os.path.join(HERE, "go")):
            time.sleep(0.01)
        return i


    def lines(frame, event, arg):
        # the first line of the pool's code or msoaxon's, in this thread,
        # once the first two tasks have run: in the middle of the call. Not
        # where a with block ends: a tracer's exception there leaves the
        # block's lock locked, which a real Ctrl-C does not do
        here = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
        if here.lstrip().startswith("with "):
            return lines
        if event == "line" and os.path.exists(os.path.join(HERE, "start-1")):
            sys.settrace(None)
            raise KeyboardInterrupt
        return lines


    def calls(frame, event, arg):
        ours = ("process.py", "_parallel.py")
        return lines if frame.f_code.co_filename.endswith(ours) else None


    if __name__ == "__main__":
        faulthandler.dump_traceback_later(120, exit=True)
        real = futures.ProcessPoolExecutor.shutdown

        def shutdown(self, *args, **kw):
            # the tasks that wait go on only now, after what ends the call
            open(os.path.join(HERE, "go"), "w").close()
            real(self, *args, **kw)

        futures.ProcessPoolExecutor.shutdown = shutdown
        sys.settrace(calls)
        try:
            msoaxon.map_tasks(task, range(16), 2, chunksize=2)
        except KeyboardInterrupt:
            print("raised")
        finally:
            sys.settrace(None)
"""


def test_an_interrupt_anywhere_in_the_call_leaves_queued_tasks_unstarted(
    tmp_path,
):
    """Also inside the pool's own code, between two results.

    Two chunks can be at work and the pool hands three more on, so of the
    eight chunks the last two were still to send when the call ended.
    """
    done = run(tmp_path, INTERRUPTED)
    assert done.stdout.splitlines() == ["raised"], done.stderr
    started = {int(p.name[6:]) for p in tmp_path.glob("start-*")}
    assert {0, 1} <= started <= set(range(12))


# the line of the standard library that notes a worker, and the workers noted
# so far; Python 3.14 has both in a function without the pool
NOTED = '"processes[p.pid] = p" in here'
KNOWN = (
    '(frame.f_locals.get("processes")'
    ' or getattr(frame.f_locals.get("self"), "_processes", None))'
)

FROM_A_HANDLER = """
    import faulthandler
    import linecache
    import multiprocessing
    import os
    import signal
    import sys
    import time
    from concurrent import futures
    from concurrent.futures.process import BrokenProcessPool

    import msoaxon

    HERE = os.path.dirname(os.path.abspath(__file__))
    ERROR = KIND("raised by a signal handler")


    def task(i):
        open(os.path.join(HERE, f"start-{i}"), "w").close()
        while i > 1 and not os.path.exists(os.path.join(HERE, "go")):
            time.sleep(0.01)
        return i


    def handler(signum, frame):
        raise ERROR


    def lines(frame, event, arg):
        here = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
        if event == "line" and WHEN:
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return lines


    def calls(frame, event, arg):
        ours = ("process.py", "_parallel.py")
        return lines if frame.f_code.co_filename.endswith(ours) else None


    if __name__ == "__main__":
        faulthandler.dump_traceback_later(120, exit=True)
        real = futures.ProcessPoolExecutor.shutdown

        def shutdown(self, *args, **kw):
            open(os.path.join(HERE, "go"), "w").close()
            real(self, *args, **kw)

        futures.ProcessPoolExecutor.shutdown = shutdown
        signal.signal(signal.SIGINT, handler)
        sys.settrace(calls)
        try:
            msoaxon.map_tasks(task, range(TASKS), 2, chunksize=2)
        except BaseException as e:
            print(e is ERROR, e.__cause__, e)
        finally:
            sys.settrace(None)
        print(len(multiprocessing.active_children()), "left")
"""


@pytest.mark.parametrize(
    ("kind", "when", "tasks"),
    [
        # no worker is ready yet: a broken pool of msoaxon's own is then
        # told of the main guard
        ("BrokenProcessPool", 'frame.f_code.co_name == "submit"', 16),
        (
            "BrokenProcessPool",
            # not at a with line: an error of a tracer where a block ends
            # leaves its lock locked, which no real signal does
            'os.path.exists(os.path.join(HERE, "start-1"))'
            ' and not here.lstrip().startswith("with ")',
            16,
        ),
        # the pool's shutdown reads these as the pipe of a broken pool
        ("OSError", '"super().shutdown(" in here', 2),
        # the worker runs, and the pool has not noted it yet
        ("OSError", NOTED, 16),
        ("OSError", NOTED + " and " + KNOWN, 16),
        # the pool has the last chunk, and nobody has its future yet
        (
            "OSError",
            '"self._queue_count += 1" in here'
            ' and frame.f_locals["self"]._queue_count == 7',
            16,
        ),
    ],
    ids=[
        "as the first task is sent",
        "among the results",
        "in the shutdown",
        "as the first worker starts",
        "as the second worker starts",
        "as the last task is sent",
    ],
)
def test_a_handlers_error_of_the_pools_kind_passes_and_the_pool_ends(
    tmp_path, kind, when, tasks
):
    """The error is the handler's own object; no worker or task stays."""
    code = FROM_A_HANDLER.replace("KIND", kind).replace("WHEN", when)
    done = run(tmp_path, code.replace("TASKS", str(tasks)))
    said = "True None raised by a signal handler"
    assert done.stdout.splitlines() == [said, "0 left"], done.stderr
    started = {int(p.name[6:]) for p in tmp_path.glob("start-*")}
    assert started <= set(range(12))


KILLED_AFTER_AN_ERROR = """
    import faulthandler
    import multiprocessing
    import os
    import time
    from concurrent import futures

    import msoaxon

    HERE = os.path.dirname(os.path.abspath(__file__))


    def _wait_for(name):
        while not os.path.exists(os.path.join(HERE, name)):
            time.sleep(0.01)


    def task(i):
        open(os.path.join(HERE, f"start-{i}"), "w").close()
        if i == 0:
            _wait_for("start-1")  # both workers have a task
            raise ValueError("task 0")
        _wait_for("go")
        if i == 1:
            os._exit(1)
        time.sleep(3600)  # only the end of its worker ends it


    if __name__ == "__main__":
        faulthandler.dump_traceback_later(60, exit=True)
        real = futures.ProcessPoolExecutor.shutdown

        def shutdown(self, *args, **kw):
            open(os.path.join(HERE, "go"), "w").close()
            real(self, *args, **kw)

        futures.ProcessPoolExecutor.shutdown = shutdown
        try:
            msoaxon.map_tasks(task, range(20), 2)
        except ValueError as e:
            print(f"raised: {e}")
        print(len(multiprocessing.active_children()), "left")
"""


def test_a_worker_killed_after_a_tasks_error_leaves_no_other(tmp_path):
    """The pool is full then, so cancelled tasks are still in its table.

    Python 3.11's pool thread dies of them and ends no worker.
    """
    done = run(tmp_path, KILLED_AFTER_AN_ERROR)
    assert done.stdout.splitlines() == ["raised: task 0", "0 left"]
    assert done.returncode == 0, done.stderr


INTERRUPTED_AT_THE_END = """
    import faulthandler
    import multiprocessing
    import os
    import sys
    import time
    from concurrent import futures

    import msoaxon

    HERE = os.path.dirname(os.path.abspath(__file__))


    def task(i):
        open(os.path.join(HERE, f"start-{{i}}"), "w").close()
        if i == 0:
            while not os.path.exists(os.path.join(HERE, "start-1")):
                time.sleep(0.01)
            raise ValueError("task 0")
        time.sleep(3600)  # only the end of its worker ends it


    def interrupted(real, times):
        left = [times]

        def call(*args, **kw):
            # the standard library's map() cancels too, before the end
            by = sys._getframe(1).f_code.co_filename
            if left[0] and os.path.basename(by) == "_parallel.py":
                left[0] -= 1
                raise KeyboardInterrupt
            return real(*args, **kw)

        return call


    if __name__ == "__main__":
        faulthandler.dump_traceback_later(60, exit=True)
        {cls}.{name} = interrupted({cls}.{name}, {times})
        try:
            msoaxon.map_tasks(task, range(20), 2)
        except KeyboardInterrupt:
            print("interrupted")
        print(len(multiprocessing.active_children()), "left")
"""


@pytest.mark.parametrize(
    ("cls", "name", "times"),
    [
        ("futures.Future", "cancel", 1),
        ("futures.Future", "cancel", 3),
        ("futures.ProcessPoolExecutor", "shutdown", 1),
        ("futures.ProcessPoolExecutor", "shutdown", 3),
    ],
)
def test_ctrl_c_at_the_end_of_a_pool_ends_its_workers_at_once(
    tmp_path, cls, name, times
):
    """Once or again and again: what still runs is not waited for."""
    code = INTERRUPTED_AT_THE_END.format(cls=cls, name=name, times=times)
    done = run(tmp_path, code)
    assert done.stdout.splitlines() == ["interrupted", "0 left"], done.stderr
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
        limit = time.monotonic() + 60  # s
        while not sent[0].running():  # handed on: it cannot be cancelled
            assert not sent[0].done() and time.monotonic() < limit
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


def _until(true, seconds=60):
    """Waits until true() is, for at most this long; returns true()."""
    limit = time.monotonic() + seconds
    while not true() and time.monotonic() < limit:
        time.sleep(0.01)
    return true()


def _runs(pid):
    """Whether the process has not ended."""
    if sys.platform != "win32":
        return _parallel._runs(pid)
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
    finally:
        kernel.CloseHandle(handle)


def _blocked(folder):
    """Says which process runs it, and waits there for `go`."""
    open(os.path.join(folder, f"{os.getpid()}.pid"), "w").close()  # noqa: SIM115
    return _wait_for(os.path.join(folder, "go"))


def test_a_worker_killed_after_a_cancelling_shutdown_ends_the_other(
    tmp_path,
):
    """As in the standard pool: its thread ends every worker (3.11 too)."""
    pool = _parallel.process_pool(2)
    try:
        sent = [pool.submit(_blocked, str(tmp_path)) for _ in range(2)]
        assert _until(lambda: len(list(tmp_path.glob("*.pid"))) == 2)
        # with both at work, the pool hands three more on and keeps the rest
        sent += [pool.submit(_blocked, str(tmp_path)) for _ in range(20)]
        assert _until(lambda: sum(f.running() for f in sent) == 5)
        first, other = (int(path.stem) for path in tmp_path.glob("*.pid"))
        pool.shutdown(wait=False, cancel_futures=True)
        os.kill(first, signal.SIGTERM)
        assert _until(lambda: not _runs(other))
        for future in sent:
            if not future.cancelled():
                error = future.exception(timeout=60)
                assert isinstance(error, BrokenProcessPool)
    finally:
        (tmp_path / "go").touch()


def test_a_finished_future_does_not_keep_its_pool(tmp_path):
    pool = _parallel.process_pool(1)
    future = pool.submit(_blocked, str(tmp_path))
    assert _until(lambda: len(list(tmp_path.glob("*.pid"))) == 1)
    (tmp_path / "go").touch()
    assert future.result(timeout=60)
    (worker,) = (int(path.stem) for path in tmp_path.glob("*.pid"))
    dropped = weakref.ref(pool)
    del pool
    assert _until(lambda: gc.collect() is not None and dropped() is None)
    assert _until(lambda: not _runs(worker))


class _Lost:
    """A task whose sending raises the error of some pool of the caller's."""

    def __reduce__(self):
        raise BrokenProcessPool("upstream worker was lost")


def test_a_tasks_own_broken_pool_error_is_not_blamed_on_the_script():
    with _parallel.process_pool(1) as pool:
        with pytest.raises(BrokenProcessPool, match="upstream worker") as e:
            _parallel.map_tasks(abs, [_Lost()], executor=pool)
        assert "could start" not in str(e.value)
        assert _parallel.map_tasks(abs, [-1], executor=pool) == [1]
        with pytest.raises(BrokenProcessPool, match="upstream worker") as e:
            _parallel._map_tasks(abs, [_Lost()], executor=pool, each=print)
        assert "could start" not in str(e.value)
    with pytest.raises(BrokenProcessPool, match="upstream worker") as e:
        _parallel.map_tasks(abs, [-1, _Lost()], workers=2)
    assert "could start" not in str(e.value)


class _RemoteTraceback(Exception):  # noqa: N818  (the standard library's name)
    """A class of the caller's with the name of the pool's own."""


def test_a_cause_that_only_has_the_name_of_a_workers_error_is_not_one(
    monkeypatch,
):
    def fail(*args, **kw):
        raise BrokenProcessPool("why") from _RemoteTraceback()

    with _parallel.process_pool(1) as pool:
        monkeypatch.setattr(pool, "map", fail)
        with pytest.raises(BrokenProcessPool, match="usual cause"):
            _parallel.map_tasks(abs, [1, 2], executor=pool)


class _Result:
    """A result that a weak reference can follow."""


def test_an_ended_tasks_result_is_not_kept_until_the_call_ends():
    with futures.ThreadPoolExecutor(1) as pool, _parallel._ended(pool):
        future = pool.submit(_Result)
        kept = weakref.ref(future.result())
        pool.submit(int).result()  # the first one's callbacks have run
        del future
        gc.collect()
        assert kept() is None


def test_ctrl_c_while_the_queued_tasks_are_cancelled_still_ends_the_pool(
    monkeypatch,
):
    """And what the first round had not cancelled does not start."""
    pool = futures.ThreadPoolExecutor(1)
    go, started = threading.Event(), []
    real, calls = futures.Future.cancel, []

    def cancel(self):
        calls.append(self)
        if len(calls) == 1:
            raise KeyboardInterrupt
        if len(calls) == 5:
            go.set()  # after the four queued or running ones, once more
        return real(self)

    monkeypatch.setattr(futures.Future, "cancel", cancel)
    with pytest.raises(KeyboardInterrupt), _parallel._ended(pool):
        running = pool.submit(go.wait, 60)
        limit = time.monotonic() + 60  # s
        while not running.running() and time.monotonic() < limit:
            time.sleep(0.01)
        runs = running.running()
        for i in range(3):
            pool.submit(started.append, i)
        raise ValueError("a task's error")
    assert runs
    assert not started
    assert "submit" not in vars(pool)
    with pytest.raises(RuntimeError, match="after shutdown"):
        pool.submit(int)
