"""Running independent simulations across worker processes."""

import contextvars
import dataclasses
import multiprocessing
import os
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from concurrent import futures
from typing import Any

from msoaxon import _checks, _common

# the warnings msoaxon issues, which a pool worker may issue in the parent's
# place
_OURS = (
    _common.UnstableRestWarning,
    _common.ShortInputWarning,
)

# every module whose functions run in pool workers
_PRELOAD = [
    "msoaxon.coincidence",
    "msoaxon.somatic",
    "msoaxon.threshold",
    "msoaxon.measure",
]

# whether this code runs under a map_tasks call with workers=1
_one_worker: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "one_worker", default=False
)

# In a worker of a pool that map_tasks made itself: the event that tells it
# to run no more tasks (set when the call is interrupted), else None
_stop: Any = None

# worker_init's `own` for the pool that process_pool() makes now: set by
# _OwnPool, the pool map_tasks makes itself
_own_pool: contextvars.ContextVar[tuple[Any, Any] | None] = (
    contextvars.ContextVar("own_pool", default=None)
)

# how often a wait for a pool's results wakes up [s]: Windows cannot interrupt
# a thread's wait on a lock, so Ctrl-C reaches the script only when it wakes
_WAKE = 0.1
# how long an interrupted call waits for its ended workers [s]
_REAP = 2.0


def pool_context(
    method: str | None = None,
) -> multiprocessing.context.BaseContext:
    """Returns the multiprocessing context for worker pools.

    That is the platform default, except that fork is replaced by
    forkserver. Forking a process that runs threads (a pytest-xdist
    worker, a numerical library's thread pool) can deadlock the child,
    and Python 3.12+ warns when it happens; Python 3.14 makes forkserver
    the Linux default for this reason. macOS and Windows already default
    to spawn.

    Args:
        method: The default start method to assume (for tests); None
            reads the platform's.

    Returns:
        A multiprocessing context.
    """
    method = method or multiprocessing.get_context().get_start_method()
    if method != "fork":
        return multiprocessing.get_context(method)
    ctx = multiprocessing.get_context("forkserver")
    # the server imports these once, so each worker forks with msoaxon, numpy
    # and scipy already loaded instead of importing them itself (nearly fork's
    # start-up cost; the server runs no other threads, so forking it is safe).
    # No effect once the server is running.
    ctx.set_forkserver_preload(_PRELOAD)
    return ctx


def warning_filters() -> list[tuple[Any, ...]]:
    """Returns the warning filters that can match msoaxon's own warnings.

    Those whose category is a base of one of _OURS, in order. Only these
    go to pool workers: a filter for a category a script defines could
    not be unpickled there.

    Returns:
        Entries of _common.active_filters().
    """
    return [
        f
        for f in _common.active_filters()
        if any(issubclass(c, f[2]) for c in _OURS)
    ]


def worker_init(
    stop_when_settled: bool,
    filters: Sequence[tuple[Any, ...]] = (),
    own: tuple[Any, Any] | None = None,
) -> None:
    """Gives a new pool worker this process's module state.

    _dispatch.STOP_WHEN_SETTLED, which scripts/benchmark_search.py toggles,
    and the warning filters for msoaxon's warnings, so that
    warnings.simplefilter("ignore", msoaxon.UnstableRestWarning) also
    silences runs in workers: a forkserver or spawned worker would
    otherwise keep the import defaults.

    It drops MSOAXON_MODE, which process_pool() has checked: a forkserver
    worker would otherwise see, and refuse, a value from the server's start
    that the user has unset since.

    Args:
        stop_when_settled: The parent's _dispatch.STOP_WHEN_SETTLED.
        filters: The parent's warning_filters(), which go in front of
            the worker's own.
        own: For a pool that map_tasks made itself, (stop event, queue):
            the worker puts its process id on the queue, so that an
            interrupted call can end it, and runs no task once the event
            is set.
    """
    global _stop  # noqa: PLW0603  (this process's state, as in _dispatch)
    from msoaxon import _dispatch  # noqa: PLC0415  (imports _parallel)

    if own is not None:
        _stop, pids = own
        pids.put(os.getpid())
    os.environ.pop(_checks.MODE_ENV, None)
    _dispatch.STOP_WHEN_SETTLED = stop_when_settled
    for action, message, category, module, lineno in reversed(filters):
        warnings.filterwarnings(
            action,
            message.pattern if message else "",
            category,
            module.pattern if module else "",
            lineno,
        )


# concurrent.futures refuses more on Windows, which cannot wait for more
# processes at once
_MOST_ON_WINDOWS = 61


def _cpus() -> int:
    """How many CPUs this process may use.

    A cluster's job or a container can have fewer than the computer. The
    environment variable PYTHON_CPU_COUNT sets it on Python 3.13 or newer.
    """
    if sys.version_info >= (3, 13):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):  # not on Windows or macOS
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def process_pool(
    max_workers: int | None = None,
) -> futures.ProcessPoolExecutor:
    """Returns a ProcessPoolExecutor using pool_context().

    Use this for every worker pool. Workers adopt this process's
    STOP_WHEN_SETTLED and its filters for msoaxon's warnings, as they are
    when the pool is made (worker_init): a forkserver worker would otherwise
    see the state of the server's start.

    Args:
        max_workers: The number of processes (default: all CPUs that this
            process may use). Windows allows at most 61; more become 61.

    Returns:
        A concurrent.futures.ProcessPoolExecutor.

    Raises:
        ValueError: If MSOAXON_MODE asks for a mode that is gone.
    """
    _checks.check_environment()
    from msoaxon import _dispatch  # noqa: PLC0415  (imports _parallel)

    if max_workers is None:
        max_workers = _cpus()
    if sys.platform == "win32":
        max_workers = min(max_workers, _MOST_ON_WINDOWS)
    return futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=pool_context(),
        initializer=worker_init,
        initargs=(
            _dispatch.STOP_WHEN_SETTLED,
            warning_filters(),
            _own_pool.get(),
        ),
    )


@dataclasses.dataclass(frozen=True)
class _Deferred:
    """A pool task's function that notes a ShortInputWarning, not issues it.

    A worker would issue it once per process, at a line of the pool's own
    code and out of reach of the parent's filters.

    Attributes:
        fn: The function to apply.
        error: Raise it inside fn instead, as it is in-process where the
            filters make it an error.
    """

    fn: Callable[[Any], Any]
    error: bool = False

    def __call__(self, task: Any) -> tuple[Any, bool]:
        """Returns (fn(task), whether a ShortInputWarning was due)."""
        if _stop is not None and _stop.is_set():  # the call was interrupted
            return None, False
        outer = getattr(_common._deferred, "noted", None)
        noted: list[bool] = []
        _common._deferred.noted = "raise" if self.error else noted
        try:
            return self.fn(task), bool(noted)
        finally:
            _common._deferred.noted = outer


def _chunk(call: _Deferred, tasks: Sequence[Any]) -> list[Any]:
    """Runs call on each of a chunk of tasks, in a pool worker."""
    return [call(t) for t in tasks]


def _result(future: futures.Future) -> Any:
    """future.result(), waking every _WAKE s so that Ctrl-C gets through."""
    while not futures.wait([future], timeout=_WAKE).done:
        pass
    return future.result()


class _OwnPool:
    """A process pool that map_tasks makes for one call, and can end.

    Its workers put their process ids on a queue and stop running tasks
    once `stop` is set (worker_init). Only public interfaces are used: the
    processes ended are those of this pool that
    multiprocessing.active_children() still lists.
    """

    def __init__(self, workers: int) -> None:
        """Starts the pool (its workers start with its first tasks)."""
        ctx = pool_context()
        self.stop, self.pids = ctx.Event(), ctx.SimpleQueue()
        token = _own_pool.set((self.stop, self.pids))
        try:
            self.pool = process_pool(workers)
        finally:
            _own_pool.reset(token)

    def end(self) -> None:
        """Cancels the queued tasks and ends the workers at once.

        What an interrupted call does: it waits for no task. A worker still
        starting runs no task (`stop`) and ends at the pool's shutdown. The
        ended workers are joined for at most _REAP s.
        """
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        pids = set()
        while not self.pids.empty():
            pids.add(self.pids.get())
        ours = [p for p in multiprocessing.active_children() if p.pid in pids]
        for p in ours:
            p.terminate()
        deadline = time.monotonic() + _REAP
        for p in ours:
            p.join(max(0.0, deadline - time.monotonic()))


def _map(
    pool: futures.Executor,
    fn: Callable[[Any], Any],
    tasks: Sequence[Any],
    chunksize: int,
    own: _OwnPool | None = None,
) -> list[Any]:
    """Runs map_tasks on a pool, issuing the workers' ShortInputWarning.

    Where the caller's filters make it an error, it is raised in the task
    instead, so that fn can handle it: batch then loses those rows only,
    as it does in-process.

    The filters are read here, once, for the line that calls msoaxon. Two
    things in-process runs follow are not known here: a filter for the
    module or line of fn's own code, and one that fn sets itself.

    On Ctrl-C (KeyboardInterrupt) or another BaseException that is not an
    Exception, the tasks of this call that have not started are cancelled,
    and on `own`, the pool map_tasks made, the workers are ended too, so
    the exception reaches the script at once (#349, C4 of the deep review).
    """
    call = _Deferred(fn, error=_common.short_input_is_error())
    tasks = list(tasks)  # an executor's map took any iterable
    pending: list[futures.Future] = []
    done: list[tuple[Any, bool]] = []
    try:
        for i in range(0, len(tasks), chunksize):
            pending.append(pool.submit(_chunk, call, tasks[i : i + chunksize]))
        for future in pending:
            done += _result(future)
    except BaseException as e:
        # this call's tasks that have not started, also on a pool of the
        # caller's; a task's own error waits for the running ones, as before
        for future in pending:
            future.cancel()
        if own is not None and not isinstance(e, Exception):
            own.end()
        raise
    if any(due for _, due in done):
        _common.issue_short_input()
    return [result for result, _ in done]


def map_tasks(
    fn: Callable[[Any], Any],
    tasks: Sequence[Any],
    workers: int | None = None,
    executor: futures.Executor | None = None,
    chunksize: int = 1,
) -> list[Any]:
    """Computes [fn(t) for t in tasks], in parallel unless workers == 1.

    Inside a worker process the default is in-process too: a quantity that
    maps its own tasks, run in a pool, would otherwise start one more pool
    of all CPUs in each worker (#241). It is in-process too for a call that
    fn makes under workers=1 (#303). A call with workers (above 1) or an
    executor of its own still uses them.

    Args:
        fn: The function to apply; it must be a module-level function
            so the workers can import it.
        tasks: The arguments, one per call.
        workers: Without an executor, the size of a pool made for this
            call (default: all CPUs, or 1 in a process that
            multiprocessing started or under another call's workers=1);
            1 (or a single task) runs in-process.
        executor: An existing pool to run on. Scripts that make several
            parallel calls should open one process_pool() and pass it to
            each: a fresh pool per call re-imports msoaxon in every
            worker and starts with an empty pre-stimulus cache. Ctrl-C
            cancels only this call's tasks that have not started on it;
            the pool is left as it is (docs/port.md).
        chunksize: Tasks sent to a worker at a time.

    Returns:
        The results, in the order of `tasks`.

    Raises:
        ValueError: If MSOAXON_MODE asks for a mode that is gone: here, once,
            and not in each task or in a worker of the caller's own pool.
        KeyboardInterrupt: On Ctrl-C, within about 1 s; a pool made for
            this call is ended first, with its workers.
    """
    _checks.check_environment()
    if executor is not None:
        return _map(executor, fn, tasks, chunksize)
    if not workers:
        # parent_process() is None in the main process, and in a spawned
        # child still importing the main script, where starting a pool must
        # go on raising the missing-__main__-guard error
        nested = multiprocessing.parent_process() is not None
        one = nested or _one_worker.get()
        workers = 1 if one else _cpus()
    elif workers == 1:  # asked for, so the default of fn's own calls
        token = _one_worker.set(True)
        try:
            return [fn(t) for t in tasks]
        finally:
            _one_worker.reset(token)
    workers = min(workers, len(tasks))
    if (
        workers <= 1
    ):  # also no tasks at all, which a pool of 0 workers would reject
        return [fn(t) for t in tasks]
    own = _OwnPool(workers)
    with own.pool:
        return _map(own.pool, fn, tasks, chunksize, own)
