"""Running independent simulations across worker processes."""

import collections
import contextlib
import contextvars
import copy
import ctypes
import dataclasses
import functools
import io
import multiprocessing
import operator
import os
import pathlib
import pickle
import pkgutil
import queue
import secrets
import signal
import sys
import threading
import traceback
import types
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
from concurrent import futures
from concurrent.futures.process import BrokenProcessPool
from typing import Any

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from msoaxon import _checks, _common, _pages, _warn, _watch, synaptic

# the warnings msoaxon issues, which a pool worker may issue in the parent's
# place
_OURS = (
    _common.UnstableRestWarning,
    _common.ShortInputWarning,
    _common.NotAtRestWarning,
    _common.StimulusWarning,
    _common.SearchLimitWarning,
    _warn.ShortLeadWarning,
)

# every module whose functions run in pool workers
_PRELOAD = [
    "msoaxon.coincidence",
    "msoaxon.somatic",
    "msoaxon.threshold",
    "msoaxon.measure",
]

# whether this process, a worker of a pool that map_tasks made, has seen
# KeyboardInterrupt: its later tasks then raise it at once (#349)
_interrupted = False


def _note_interrupt(signum: int, frame: Any) -> None:
    """Python's own SIGINT handler, which also sets _interrupted.

    So an interrupt between two tasks counts too, or while a result is sent.
    """
    global _interrupted  # noqa: PLW0603  (one flag per worker process)
    _interrupted = True
    signal.default_int_handler(signum, frame)


# whether this code runs under a map_tasks call with workers=1
_one_worker: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "one_worker", default=False
)

# the CPUs of a task that runs in a thread of the caller's ThreadPoolExecutor:
# its share of them all, which a pool that the task makes by default gets
# (#433). 0 anywhere else.
_share: contextvars.ContextVar[int] = contextvars.ContextVar("share", default=0)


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
    ctx.set_forkserver_preload(_with_ours(_preloaded()))
    return ctx


def _preloaded() -> list[str]:
    """The modules that the forkserver is set to import, by anyone.

    multiprocessing has no call that reads the list, only one that replaces
    it: this reads where that one writes. An empty list if a Python keeps it
    elsewhere, which is what msoaxon assumed before (#433).
    """
    from multiprocessing import forkserver  # noqa: PLC0415  (not on Windows)

    server = getattr(forkserver, "_forkserver", None)
    found = getattr(server, "_preload_modules", None)
    if not isinstance(found, list | tuple):
        return []
    return [name for name in found if isinstance(name, str)]


def _with_ours(already: Sequence[str]) -> list[str]:
    """The application's preload list with msoaxon's modules after it.

    What the application set before stays, in its order: setting the list
    replaces it, and msoaxon's alone would drop the application's (#433).
    """
    return [*already, *(name for name in _PRELOAD if name not in already)]


_ACCELERATE = pathlib.PurePosixPath(
    "/System/Library/Frameworks/Accelerate.framework/Accelerate"
)
_MACOS = sys.platform == "darwin"
# the class of the cause that Python gives an error from a worker
_REMOTE = ("concurrent.futures.process", "_RemoteTraceback")
# NumPy's own classes of numbers, by being the class: a class of the
# caller's can give numpy as its module
_SCALARS = frozenset(id(kind) for kind in _checks._NUMPY_SCALARS)

# What sets the thread count of the BLAS that NumPy or SciPy loads: OpenBLAS,
# MKL, BLIS and Apple's Accelerate.
_BLAS_LIMITS = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}
# What some of them read when their own is not set. Not set here: OpenMP is
# also used by libraries that are no BLAS.
_BLAS_FALLBACKS = ("GOTO_NUM_THREADS", "OMP_NUM_THREADS")


def _blas_limits() -> dict[str, str]:
    """The variables that give a worker one BLAS thread.

    None at all if the user has set any of them: the user then decides the
    threads, and one of ours could overrule a fallback that they set.
    """
    if any(os.environ.get(n) for n in (*_BLAS_LIMITS, *_BLAS_FALLBACKS)):
        return {}
    return dict(_BLAS_LIMITS)


class _Setting(dict[str, str]):
    """Becomes os.environ, with these variables set, where it is unpickled."""

    def __reduce__(self) -> tuple[Any, ...]:
        items = iter(self.items())
        return pkgutil.resolve_name, ("os:environ",), None, None, items


class _Name(str):
    """A process name that sets environment variables in that process.

    BLAS reads them when NumPy loads, and keeps the memory it takes then. A
    new worker's first act is to unpickle its name, with the script's path:
    then it loads the script, NumPy and msoaxon. So the name is the one place
    that is early enough and leaves this process's environment alone, which
    its threads and its other children see. The name is made with the
    standard library only, as nothing else can be imported yet. Should a
    later Python send the name later, worker_init still sets the count, and
    only the memory is not saved.
    """

    variables: dict[str, str]

    def __reduce__(self) -> tuple[Any, ...]:
        pair = str(self), _Setting(self.variables)
        return operator.getitem, (pair, 0)  # there, the plain name


def _with_variables(
    context: multiprocessing.context.BaseContext, variables: dict[str, str]
) -> multiprocessing.context.BaseContext:
    """Returns a copy of the context whose processes have the variables."""
    make = context.Process  # type: ignore[attr-defined]

    def process(*args: Any, **kw: Any) -> Any:
        made = make(*args, **kw)
        name = _Name(made.name)
        name.variables = variables
        made.name = name
        return made

    context = copy.copy(context)  # the original is every caller's
    context.Process = process  # type: ignore[attr-defined]
    return context


class _OwnPickler(pickle.Pickler):
    """Raises an error at the first thing that may run a caller's code.

    pickle goes through all that a task holds, and asks here about each
    object but plain Python values and containers. The bytes are not used.
    """

    def reducer_override(self, obj: Any) -> Any:
        """Passes msoaxon's own objects, and data; refuses all else."""
        kind = type(obj)
        if kind is np.ndarray or id(kind) in _SCALARS:
            held = obj.dtype  # it can hold objects, as can what describes it
            if not (held.hasobject or held.metadata or held.fields):
                return int, ()  # data only: no need to copy it
        elif obj is int or obj is sparse.csc_array or obj is functools.partial:
            return NotImplemented
        elif kind is sparse.csc_array or kind is functools.partial:
            return NotImplemented  # what it holds is asked about next
        else:
            # pickle itself refuses a function or class that only says it is
            # msoaxon's: it looks the name up there. A function is known by
            # the module it was written in: a wrapper can be put under a
            # name of msoaxon's
            if kind is types.FunctionType:
                home = obj.__globals__.get("__name__", "")
            else:
                home = (obj if isinstance(obj, type) else kind).__module__
            if _checks.internal(home):
                return NotImplemented
        raise pickle.PicklingError


def _only_own(*sent: Any) -> bool:
    """Whether a pool that is sent this runs no code but msoaxon's own.

    A caller's function can be the pool's own, or one that msoaxon's calls
    (a quantity, a source of events), or a method of a caller's class (a
    cell, a number). In doubt the answer is no.
    """
    try:
        _OwnPickler(io.BytesIO(), pickle.HIGHEST_PROTOCOL).dump(sent)
    except Exception:  # noqa: BLE001  (the pool reports what cannot be sent)
        _checks.let_handlers_pass()
        return False
    return True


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


# s between two looks whether the owner's process id is still in use
_LOOK = 1.0


def _runs(pid: int) -> bool:
    """Whether a process has this id. Not for Windows.

    There os.kill(pid, 0) sends a Ctrl-C event instead of asking.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it is there, and not ours to signal
        return True
    return True


def _exit_with_parent() -> None:
    """Ends this worker once its owner is gone, even during a long task.

    On Windows join() waits for the owner's process itself. Elsewhere it
    waits for the end of a pipe that the owner holds, and so does every
    process forked from the owner: while one of those runs, the pipe says
    nothing. So the owner's id is looked at too. A dead owner that its own
    parent has not waited for still has its id, and an id can be used again:
    then the worker lives until the pipe closes.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return
    if sys.platform == "win32":
        parent.join()
    else:
        pid = parent.pid
        while parent.is_alive() and (pid is None or _runs(pid)):
            parent.join(_LOOK)
    # No owner remains to drain the result queue during normal shutdown.
    os._exit(1)


def worker_init(
    stop_when_settled: bool,
    filters: Sequence[tuple[Any, ...]] = (),
    started: Any = None,
    one_blas_thread: bool = False,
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
        started: A shared byte to set when the worker is ready (_map).
        one_blas_thread: Whether the BLAS libraries that are loaded already
            get one thread: a forkserver's worker has them from the server.
    """
    from msoaxon import _dispatch  # noqa: PLC0415  (imports _parallel)

    if one_blas_thread:  # as synaptic._one_blas_thread, and for good
        threadpool_limits(limits=1, user_api="blas")
        for _, limit in synaptic._wheel_blas():
            limit(1)
        # Accelerate reads its variable only when it loads. Its own setting
        # (macOS 15 or newer) is for this thread, which runs the tasks
        library = synaptic._loaded(_ACCELERATE) if _MACOS else None
        single = getattr(library, "BLASSetThreading", None)
        if single:
            single.argtypes, single.restype = [ctypes.c_uint], ctypes.c_int
            single(1)  # BLAS_THREADING_SINGLE_THREADED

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
    if started is not None:
        threading.Thread(target=_exit_with_parent, daemon=True).start()
        started.value = 1


# the error when no worker of a pool got as far as worker_init()
_NO_WORKER = (
    "no worker process could start; the errors above say why. If this script "
    'has no `if __name__ == "__main__":` guard, that is the usual cause: each '
    "worker loads the script again, so all its code but the imports must be "
    'under that line ("Many runs at once" shows how, in '
    f"{_pages.named('quickstart.md')}). "
    "workers=1 needs no worker process"
)

# what an iterable of tasks gives when it has none
_NO_TASK = object()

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
    *,
    one_blas_thread: bool = False,
) -> futures.ProcessPoolExecutor:
    """Returns a ProcessPoolExecutor using pool_context().

    Use this for every worker pool. Workers adopt this process's
    STOP_WHEN_SETTLED and its filters for msoaxon's warnings, as they are
    when the pool is made (worker_init): a forkserver worker would otherwise
    see the state of the server's start.

    Args:
        max_workers: The number of processes (default: all CPUs that this
            process may use). Windows allows at most 61; more become 61.
        one_blas_thread: True gives each worker one BLAS thread. On Windows
            a worker then takes some 0.1 GB in place of 1.5 GB (with 24
            CPUs). The last digits of a function of your own that uses BLAS
            (np.dot, @, np.linalg) may change; msoaxon's own results do not.
            No effect if OPENBLAS_NUM_THREADS, OMP_NUM_THREADS or another
            variable for BLAS threads is set when the pool is made.

    Returns:
        A concurrent.futures.ProcessPoolExecutor.

    Raises:
        ValueError: If one_blas_thread is not True or False, or MSOAXON_MODE
            asks for a mode that is gone.
    """
    _checks.check_environment()
    _checks.only_plain(
        "max_workers", max_workers, "process_pool", whole=True, single=True
    )
    if max_workers is not None and type(max_workers) is not int:
        # inf was the most the platform takes
        _checks.finite("process_pool", max_workers=max_workers)
    _checks.check_flags(one_blas_thread=one_blas_thread)
    from msoaxon import _dispatch  # noqa: PLC0415  (imports _parallel)

    if max_workers is None:
        max_workers = _cpus()
    if sys.platform == "win32":
        max_workers = min(max_workers, _MOST_ON_WINDOWS)
    context = pool_context()
    limits = _blas_limits() if one_blas_thread else {}
    if limits:
        context = _with_variables(context, limits)
    started = context.RawValue("b", 0)  # stays 1 once a worker was ready
    pool = _Pool(
        max_workers=max_workers,
        mp_context=context,
        initializer=worker_init,
        initargs=(
            _dispatch.STOP_WHEN_SETTLED,
            warning_filters(),
            started,
            bool(limits),
        ),
    )
    pool._msoaxon_started = started  # type: ignore[attr-defined]  # for _map
    return pool


# This process, to tell where a task runs: its process id and a mark of its
# own. An id alone can be the same in two processes, in two containers or on
# two machines of a cluster, and a task there would take itself for one of
# the sender's own and leave the constants as it found them (#449). A mark
# alone would be the same in a forked child.
_Process = tuple[int, str]
_NOWHERE: _Process = (-1, "")
_mark = secrets.token_hex(16)


def _new_mark() -> None:
    """Gives a forked child a mark of its own."""
    global _mark  # noqa: PLW0603
    _mark = secrets.token_hex(16)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_new_mark)


def _here() -> _Process:
    """Returns what names this process: its id and its mark."""
    return os.getpid(), _mark


@contextlib.contextmanager
def _under(
    constants: tuple[tuple[str, str, Any], ...], sender: _Process
) -> Iterator[None]:
    """Runs a task under its sender's constants, in a process of its own.

    A worker process takes them first and puts the import's back after,
    whichever way the task ends. A task that runs in the sender's own process
    (a thread pool, an executor that calls in place) is under them already:
    it touches nothing, neither sets nor puts back, so that a thread or a
    nested call cannot undo what its caller set.
    """
    if _here() == sender:
        yield
        return
    _watch.adopt(constants)
    try:
        yield
    finally:
        _watch.adopt(())  # what the next task starts from: the import's


@dataclasses.dataclass(frozen=True)
class _Carry:
    """A call that a worker makes under its sender's constants.

    The worker takes them first and puts the import's back after, also when
    the call raises, so that nothing a task needed stays for the next one.

    Attributes:
        fn: The function to call.
        constants: _watch.delta() of the sender.
    """

    fn: Callable[..., Any]
    constants: tuple[tuple[str, str, Any], ...] = ()
    sender: _Process = _NOWHERE

    def __call__(self, *args: Any, **kw: Any) -> Any:
        """Returns fn(*args, **kw) under the sender's constants."""
        with _under(self.constants, self.sender):
            return self.fn(*args, **kw)


class _Pool(futures.ProcessPoolExecutor):
    """A process pool whose every task carries the constants it was sent with.

    submit() and map() (which goes through submit) send _watch.delta() with
    each task and restore the import's in the worker after it (#A2): a script
    that opens one pool with process_pool() and calls submit() itself gets
    the model it has now, not the defaults a worker imported, nor what an
    earlier task left. A pool of another kind is served through map_tasks,
    as before.

    A pool that breaks during a submit() raises BrokenProcessPool there, as
    one that broke before does. Python 3.12 or newer sees to that itself.
    On 3.11 the pool's own thread does not wait for submit(): it closes the
    pipes that the start of a worker still uses, which was an OSError
    ("handle is closed"), a TypeError or a RuntimeError.

    `_broken`, `_processes`, `_mp_context` and `_spawn_process` are the
    standard library's private names. A Python without them has a pool that
    works as its own does.
    """

    def _spawn_process(self) -> None:
        """Starts a worker, which the pool then knows even after Ctrl-C.

        The standard library starts it and then notes it. Ctrl-C between the
        two left a worker that nobody ended: it took the word to end that was
        meant for another, and the pool waited for that one without end.
        """
        context = self._mp_context
        made = []

        def process(*args: Any, **kw: Any) -> Any:
            made.append(context.Process(*args, **kw))
            return made[-1]

        self._mp_context = types.SimpleNamespace(Process=process)
        try:
            super()._spawn_process()  # type: ignore[misc]
        except BaseException:
            for worker in made:
                if worker.pid is not None:
                    self._processes[worker.pid] = worker
            raise
        finally:
            self._mp_context = context

    def submit(  # type: ignore[override]
        self, fn: Callable[..., Any], /, *args: Any, **kw: Any
    ) -> futures.Future[Any]:
        """Returns the future of fn(*args, **kw), run under the constants."""
        call = _Carry(fn, _sendable(), _here())
        try:
            future = super().submit(call, *args, **kw)
        except Exception as e:
            _checks.let_handlers_pass()
            broken = getattr(self, "_broken", False)
            if isinstance(e, BrokenProcessPool) or not broken:
                raise
            raise BrokenProcessPool(broken) from e
        broken = getattr(self, "_broken", False)
        if broken:
            # 3.11: the pool's thread may have been past this worker and this
            # task already. It would wait for the one without end, and never
            # answer the other
            workers = getattr(self, "_processes", None) or {}
            for worker in list(workers.values()):
                worker.terminate()
            if not future.done():
                raise BrokenProcessPool(broken)
        return future

    def shutdown(
        self, wait: bool = True, *, cancel_futures: bool = False
    ) -> None:
        """Ends the pool, also while its own thread closes a broken one."""
        try:
            super().shutdown(wait, cancel_futures=cancel_futures)
        except (OSError, TypeError) as e:
            theirs = _checks.from_handler(e)
            if not (theirs or getattr(self, "_broken", False)):
                raise
            # 3.11: the pipe closed between the look at it and its use: an
            # OSError, or a TypeError once its number is None. The second
            # look finds it closed. A signal handler's error goes on as it
            # is, once the pool has ended
            super().shutdown(wait, cancel_futures=cancel_futures)
            if theirs:
                raise


@dataclasses.dataclass(frozen=True)
class _Deferred:
    """A pool task's function that notes msoaxon's warnings, not issues them.

    Those that _common.warn_deferred issues (ShortInputWarning,
    NotAtRestWarning, StimulusWarning, SearchLimitWarning,
    ShortLeadWarning): a worker would issue them once per process, at a
    line of the pool's own code and out of reach of the parent's filters.

    Attributes:
        fn: The function to apply.
        filters: The parent's warning_filters(), read once, to raise in fn
            a warning they make an error, as it is in-process.
        module: The module of the parent's first caller outside msoaxon.
        lineno: Its line.
        own: A task of a pool that map_tasks made. Once one has seen
            KeyboardInterrupt in a worker, every later one there raises it
            without running: a console's Ctrl-C reaches every worker, so
            the tasks queued for them end at once too (#349).
        constants: _watch.delta() of the process that sent the task.
        sender: The sender's process (_here): a task that runs there
            changes no constant.
    """

    fn: Callable[[Any], Any]
    filters: tuple[tuple[Any, ...], ...] = ()
    module: str = ""
    lineno: int = 0
    own: bool = False
    constants: tuple[tuple[str, str, Any], ...] = ()
    sender: _Process = _NOWHERE
    # the CPUs for a pool that the task makes by default, when it runs in a
    # thread of the sender's process (_thread_share); 0: no such limit
    share: int = 0

    def __call__(self, task: Any) -> tuple[Any, list[tuple[str, Any]]]:
        """Returns (fn(task), the warnings it was due).

        The worker first takes the constants of the process that sent the
        task (_watch.adopt), whatever it ran before: a worker imports the
        defaults, and a reused pool outlives a rebinding (#A2). It puts them
        back whichever way the task ends, one that was interrupted or never
        ran included.
        """
        outer = getattr(_common._deferred, "noted", None)
        noted = _common.Noted(self.filters, self.module, self.lineno)
        with _under(self.constants, self.sender):
            if not self.share or _here() != self.sender:
                return self._run(task, noted, outer)
            token = _share.set(self.share)  # this thread's own context
            try:
                return self._run(task, noted, outer)
            finally:
                _share.reset(token)

    def _run(
        self, task: Any, noted: Any, outer: Any
    ) -> tuple[Any, list[tuple[str, Any]]]:
        """Returns __call__'s result, once the constants are in place."""
        global _interrupted  # noqa: PLW0603
        try:
            if self.own:
                if _interrupted:
                    raise KeyboardInterrupt
                if (  # a handler can only be set in a process's main thread
                    threading.current_thread() is threading.main_thread()
                    and signal.getsignal(signal.SIGINT)
                    is signal.default_int_handler
                ):
                    signal.signal(signal.SIGINT, _note_interrupt)
            _common._deferred.noted = noted
            return self.fn(task), noted.due
        except KeyboardInterrupt:
            _interrupted = _interrupted or self.own
            raise
        finally:
            _common._deferred.noted = outer


def _sendable() -> tuple[tuple[str, str, Any], ...]:
    """Returns _watch.delta(), checked to go to a worker.

    Raises:
        TypeError: If a rebound constant cannot be pickled, with its name.
    """
    wanted = _watch.delta()
    for module, name, value in wanted:
        try:
            pickle.dumps(value)
        except Exception as e:
            _checks.let_handlers_pass()
            raise TypeError(
                f"{module}.{name} was rebound to a value that cannot go to "
                f"a worker process: {e}"
            ) from e
    return wanted


def _check_opt_in(one_blas_thread: Any, executor: Any) -> None:
    """Raises ValueError unless map_tasks can do as one_blas_thread says."""
    _checks.check_flags(one_blas_thread=one_blas_thread)
    if one_blas_thread and executor is not None:
        raise ValueError(
            "one_blas_thread cannot change the workers of an executor that "
            "exists: make it with msoaxon.process_pool(one_blas_thread=True)"
        )


def _whole(workers: Any) -> int | None:
    """Returns workers as an int, or None for the default.

    An int, or a float or NumPy number that is whole, as the other counts
    of the package: 2.0 and numpy.int64(2) are 2.

    Raises:
        ValueError: If it is no whole number, or below 1.
    """
    if workers is None:
        return None
    number = _checks.whole("workers", workers)
    if number < 1:
        before = (
            "0 was all CPUs before: pass None"
            if number == 0
            else "a negative number ran in this process before: pass 1"
        )
        raise ValueError(
            f"workers must be >= 1, or None for all CPUs, got {workers!r} "
            f"({before})"
        )
    return number


@dataclasses.dataclass(frozen=True)
class About:
    """A function of msoaxon's own that works on a function of the caller's.

    map_tasks' function, when what goes to the workers with every task is
    an argument of the caller's: batch's quantity. So that _unfindable can
    look at that, and name it.

    Attributes:
        fn: msoaxon's function of one task.
        name: The caller's argument.
        value: Its value.
    """

    fn: Callable[[Any], Any]
    name: str
    value: Any

    def __call__(self, task: Any) -> Any:
        """Returns fn(task)."""
        return self.fn(task)


def _unfindable(fn: Any) -> str | None:
    """The error for a function that no worker process can find, or None.

    Two cases only, which are known by the function's name, without sending
    anything: a lambda, and a function defined inside another function.
    pickle refuses both, in the pool, once the workers are running, and
    names neither the argument nor the cause. Nothing is pickled here, and
    every other callable (a partial, a method, an object with __call__ or
    __reduce__) is left to the pool, as before. So is a function that is
    defined under `if __name__ == "__main__":` only: it has an ordinary
    name, and a spawned worker, which does not run that part of the script,
    still fails to find it.
    """
    name, value = (fn.name, fn.value) if type(fn) is About else ("fn", fn)
    if type(value) is not types.FunctionType:
        return None
    where = value.__qualname__
    if "<lambda>" not in where and "<locals>" not in where:
        return None
    return (
        f"{name} must be a function at the top level of a module, so that a "
        f"worker process can import it, got {where}. A lambda or a function "
        "defined inside another function cannot be sent to a worker. "
        "workers=1 runs any function, in this process"
    )


def _findable(fn: Any, tasks: Iterable[Any]) -> Iterable[Any]:
    """Returns the tasks for the caller's process pool, as they were given.

    Raises:
        TypeError: _unfindable(fn), if there is a task. With none nothing
            is sent, and an empty tuple is returned. One task is enough to
            know: no more is read, of an endless generator either.
    """
    problem = _unfindable(fn)
    if not problem:
        return tasks
    if isinstance(tasks, Sized):
        none = len(tasks) == 0
    else:
        none = next(iter(tasks), _NO_TASK) is _NO_TASK
    if not none:
        raise TypeError(problem)
    return ()


def _thread_share(pool: futures.Executor) -> int:
    """The CPUs for each task of the caller's thread pool, or 0 for no limit.

    A quantity that maps its own tasks makes a pool of all CPUs by default.
    In each of a ThreadPoolExecutor's threads that was a pool of all CPUs
    per thread: 96 worker processes for 3 threads on a computer of 32
    (#433). Each thread's task now gets an equal share, at least 1, which
    runs in the thread itself. Another executor gives no count of its
    threads, and stays as it was.
    """
    if not isinstance(pool, futures.ThreadPoolExecutor):
        return 0
    threads = getattr(pool, "_max_workers", 0)
    if not isinstance(threads, int) or threads < 1:
        return 0
    return max(1, _cpus() // threads)


# How long the wait for the next task lasts before it begins again [s]. On
# Windows, before Python 3.14, Ctrl-C does not end a wait without a limit:
# it was seen only when a task ended, and never if none did. A task that
# ends is handed over at once; the limit adds no wait.
_LOOK_S = 0.1


def _as_they_end(
    pool: futures.Executor,
    fn: Callable[[Any], Any],
    tasks: Iterable[Any],
    each: Callable[[Any], None],
) -> list[Any]:
    """Runs a _Deferred fn on a pool, with each(result) as every task ends.

    each is called here, in the caller's thread. A task is sent only once
    every one that has ended is handed over, and few are in flight, so a
    kill of this process loses few results. When a task fails, no more are
    sent, and those that run by then still end and are handed over.

    Returns:
        (None, noted) of each task, in the order in which they ended.
    """
    # enough that quick tasks do not wait for this process; 64: size not known
    most = 32 * getattr(pool, "_max_workers", 64)
    waiting, done = collections.deque(tasks), []
    sent: set[futures.Future[Any]] = set()
    ended: queue.SimpleQueue[futures.Future[Any]] = queue.SimpleQueue()
    failed: BaseException | None = None
    try:
        while sent or waiting:
            if waiting and len(sent) < most and ended.empty():
                try:
                    future = pool.submit(fn, waiting.popleft())
                except Exception as e:  # noqa: BLE001  (raised below)
                    _checks.let_handlers_pass()
                    failed = e
                    waiting.clear()
                    continue
                sent.add(future)
                future.add_done_callback(ended.put)
                continue
            while True:
                try:
                    future = ended.get(timeout=_LOOK_S)
                    break
                except queue.Empty:
                    _checks.let_handlers_pass()
            sent.remove(future)
            gone = future.cancelled()
            error = futures.CancelledError() if gone else future.exception()
            if error is None:
                result, noted = future.result()
                each(result)
                done.append((None, noted))
            elif failed is None:
                failed = error
                waiting.clear()
                for other in sent:
                    other.cancel()
    finally:
        for future in sent:
            future.cancel()
    if failed is not None:
        raise failed
    return done


# how often the end of a pool begins again after an error, such as Ctrl-C
# pressed again and again: more often than a person can while workers end
_ENDS = 100


@contextlib.contextmanager
def _ended(pool: futures.Executor) -> Iterator[None]:
    """Ends a pool that map_tasks made, whichever way its call ends.

    After Ctrl-C or a task's error, what is still queued does not start, and
    the workers have ended when it is raised again (#349). The futures are
    kept until they end, and cancelled here: map() keeps its own where a
    caller cannot always reach them, and with cancel_futures the standard
    library (3.11 to 3.14) forgets a task that cannot be sent just then, and
    waits for it without end.

    The end waits for the tasks that run. Ctrl-C meanwhile ends their workers
    at once, and is raised when all have ended.
    """
    sent: set[futures.Future[Any]] = set()
    submit = pool.submit

    def note(*args: Any, **kw: Any) -> futures.Future[Any]:
        future = submit(*args, **kw)
        sent.add(future)
        future.add_done_callback(sent.discard)  # its result can be large
        return future

    pool.submit = note  # type: ignore[method-assign]
    try:
        yield
    finally:
        workers = list((getattr(pool, "_processes", None) or {}).values())
        stop: BaseException | None = None
        for _ in range(_ENDS):
            try:
                vars(pool).pop("submit", None)
                # the pool's own table has the one that was being sent too
                table = getattr(pool, "_pending_work_items", None) or {}
                sent.update(item.future for item in list(table.values()))
                for future in list(sent):
                    future.cancel()
                if stop is not None:
                    for worker in workers:
                        worker.terminate()
                pool.shutdown(wait=True)
                for worker in workers:
                    # 3.11: when a worker is killed, the pool's thread dies
                    # of the first cancelled task in its table, and ends no
                    # other worker
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()
                break
            except BaseException as e:  # noqa: BLE001  (raised below)
                stop = e
        if stop is not None:
            raise stop


def _server_died(error: RuntimeError, pool: futures.Executor) -> bool:
    """Whether it is Python's error for a fork server that died (#584).

    Known by where it was raised, as a caller's error can have the same text:
    in multiprocessing's sendfds(), while this pool started a worker.
    """
    frames = [f for f, _ in traceback.walk_tb(error.__traceback__)]
    if not frames:
        return False
    last = frames[-1]
    return (
        last.f_code.co_name == "sendfds"
        and last.f_globals.get("__name__") == "multiprocessing.reduction"
        and any(
            f.f_code is _Pool.submit.__code__
            and f.f_locals.get("self") is pool  # no self: a cleared frame
            for f in frames
        )
    )


def _map(
    pool: futures.Executor,
    fn: Callable[[Any], Any],
    tasks: Sequence[Any],
    chunksize: int,
    own: bool = False,
    each: Callable[[Any], None] | None = None,
) -> list[Any]:
    """Runs map_tasks on a pool, issuing the workers' warnings once each.

    Those of _common.warn_deferred. Where the caller's filters make one an
    error, it is raised in the task instead, so that fn can handle it:
    batch then loses those rows only, as it does in-process.

    The filters are read here, once, for the line that calls msoaxon. Two
    things in-process runs follow are not known here: a filter for the
    module or line of fn's own code, and one that fn sets itself.
    """
    _, frame = _common._outside()
    call = _Deferred(
        fn,
        tuple(warning_filters()),
        frame.f_globals.get("__name__", "<string>"),
        frame.f_lineno,
        own,
        _sendable(),
        _here(),
        _thread_share(pool),
    )
    try:
        if each is None:
            done = list(pool.map(call, tasks, chunksize=chunksize))
        else:
            done = _as_they_end(pool, call, tasks, each)
    except (RuntimeError, ConnectionError, EOFError) as e:
        _checks.let_handlers_pass()
        # the last two: Python 3.14's forkserver loads the script itself, and
        # when it dies of that, the pool cannot reach it to start a worker.
        # 3.13's does too, and on macOS the error is then a RuntimeError
        if (
            isinstance(e, RuntimeError)
            and not isinstance(e, BrokenProcessPool)
            and not _server_died(e, pool)
        ):
            raise  # any other one: the caller's or the task's own
        started = getattr(pool, "_msoaxon_started", None)
        if started is None or started.value:
            raise  # not our pool, or a worker was ready: another cause
        cause = e.__cause__
        remote = (type(cause).__module__, type(cause).__name__) == _REMOTE
        if remote or not (isinstance(e, BrokenProcessPool) or cause is None):
            raise  # from a task that could not be sent, not from the start
        raise BrokenProcessPool(_NO_WORKER) from e
    due: list[tuple[str, Any]] = []
    for _, noted in done:
        due += [w for w in noted if w not in due]
    for message, category in due:
        _common.warn_outside(message, category)
    return [result for result, _ in done]


def _in_turn(
    fn: Callable[[Any], Any],
    tasks: Iterable[Any],
    each: Callable[[Any], None] | None,
) -> list[Any]:
    """Runs map_tasks in this process, reading each task at its turn."""
    if each is None:
        return [fn(t) for t in tasks]
    for task in tasks:
        each(fn(task))
    return []


def map_tasks(
    fn: Callable[[Any], Any],
    tasks: Iterable[Any],
    workers: int | None = None,
    executor: futures.Executor | None = None,
    chunksize: int = 1,
    *,
    one_blas_thread: bool = False,
) -> list[Any]:
    """Computes [fn(t) for t in tasks], in parallel unless workers == 1.

    Inside a worker process the default is in-process too: a quantity that
    maps its own tasks, run in a pool, would otherwise start one more pool
    of all CPUs in each worker (#241). It is in-process too for a call that
    fn makes under workers=1 (#303). In a thread of a ThreadPoolExecutor
    that is given here as `executor`, the default is that thread's share
    of the CPUs (#433). A call with workers (above 1) or an executor of its
    own still uses them.

    Args:
        fn: The function to apply; for worker processes it must be a
            function at the top level of a module, so that they can import
            it. A lambda and a function defined inside another are refused
            by name before a pool starts; what else cannot be sent, the
            pool reports.
        tasks: The arguments, one per call: a list, or anything a for loop
            reads (a generator too). In-process each is read when its turn
            comes. For a pool that is made here, tasks without a length
            are all read into a list before the first call, so a generator
            must end (about 8 MB of the list for a million tasks). An
            `executor` gets the iterable as it is, and may start tasks
            while more are made.
        workers: Without an executor, the size of a pool made for this
            call: a whole number of at least 1 (an int, or a float or NumPy
            number that is whole: 2.0 is 2), or
            None (default: all CPUs, or 1 in a process that
            multiprocessing started or under another call's workers=1); 1
            (or a single task) runs in-process.
        executor: An existing pool to run on. Scripts that make several
            parallel calls should open one process_pool() and pass it to
            each: a fresh pool per call re-imports msoaxon in every
            worker and starts with an empty pre-stimulus cache.
        chunksize: Tasks sent to a worker at a time.
        one_blas_thread: For a pool that is made here: see process_pool().
            Workers that run nothing but msoaxon's own functions have one
            BLAS thread anyway. In-process nothing changes, so a function of
            your own that uses BLAS can differ in its last digits between
            workers=1 and more.

    Returns:
        The results, in the order of `tasks`.

    Raises:
        TypeError: If fn is a lambda or a function defined inside another
            and would go to a worker process: before any process starts.
        ValueError: If workers is no whole number or is below 1 (0 and
            negative numbers too), if one_blas_thread is not True or False,
            or is True with an executor, or if MSOAXON_MODE asks for a mode that
            is gone: here, once, and not in each task or in a worker of the
            caller's own pool.
        KeyboardInterrupt: On Ctrl-C. On a pool made here, a terminal's
            Ctrl-C reaches the workers too: their later tasks raise it
            without running, and the pool has ended when it is raised. On
            any error the tasks not yet handed out are cancelled first. An
            interrupt of this process alone, or on `executor`, lets the
            tasks already handed out finish (docs/port.md).
    """
    return _map_tasks(
        fn, tasks, workers, executor, chunksize, one_blas_thread=one_blas_thread
    )


def _map_tasks(
    fn: Callable[[Any], Any],
    tasks: Iterable[Any],
    workers: int | None = None,
    executor: futures.Executor | None = None,
    chunksize: int = 1,
    each: Callable[[Any], None] | None = None,
    *,
    one_blas_thread: bool = False,
) -> list[Any]:
    """map_tasks, or each(result) as every task ends, and no result returned.

    In this process and thread, so that batch_part can save a row before the
    others are there. Tasks go to a pool one at a time then.
    """
    _checks.check_environment()
    if workers is not None and type(workers) is not int:
        _checks.only_plain(
            "workers", workers, "map_tasks", whole=True, single=True
        )
        # inf was a worker for every task, -inf and nan none
        _checks.finite("map_tasks", workers=workers)
    _checks.only_plain(
        "chunksize", chunksize, "map_tasks", whole=True, single=True
    )
    if type(chunksize) is not int:
        # nan was ignored with one worker and an unnamed error in a pool
        _checks.finite("map_tasks", chunksize=chunksize)
    _check_opt_in(one_blas_thread, executor)
    if executor is not None:
        _whole(workers)  # refused, though the executor has its own size
        if isinstance(executor, futures.ProcessPoolExecutor):
            tasks = _findable(fn, tasks)
        return _map(executor, fn, tasks, chunksize, each=each)
    workers = _whole(workers)
    if workers is None:
        # parent_process() is None in the main process, and in a spawned
        # child still importing the main script, where starting a pool must
        # go on raising the missing-__main__-guard error
        nested = multiprocessing.parent_process() is not None
        one = nested or _one_worker.get()
        workers = 1 if one else _share.get() or _cpus()
    elif workers == 1:  # asked for, so the default of fn's own calls
        token = _one_worker.set(True)
        try:
            return _in_turn(fn, tasks, each)
        finally:
            _one_worker.reset(token)
    if workers > 1:
        if not isinstance(tasks, Sized):
            # a pool needs their number, and its map reads them all at once:
            # a generator is read whole here, before the first call
            tasks = list(tasks)
        workers = min(workers, len(tasks))
    if (
        workers <= 1
    ):  # also no tasks at all, which a pool of 0 workers would reject
        return _in_turn(fn, tasks, each)
    if problem := _unfindable(fn):
        raise TypeError(problem)
    one = one_blas_thread or _only_own(fn, tasks, _sendable())
    pool = process_pool(workers, **({"one_blas_thread": True} if one else {}))
    with _ended(pool):
        return _map(pool, fn, tasks, chunksize, own=True, each=each)
