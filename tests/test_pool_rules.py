"""map_tasks and batch: their rules for workers, tasks and functions (#434),
and the pools and limits that threads share (#433)."""

import contextlib
import functools
import json
import multiprocessing
import os
import subprocess
import sys
import textwrap
import threading
from concurrent import futures

import numpy as np
import own_group
import pytest

import msoaxon
from msoaxon import _parallel, synaptic
from msoaxon.models import Two

WAIT = 60  # s: for a thread that would otherwise wait for ever


def double(x):
    return 2 * x


def rest(cell):
    return cell.v0


@pytest.fixture
def no_pool(monkeypatch):
    """Fails the test if a process pool is made."""

    def pool(size=None):
        raise AssertionError("a pool was started")

    monkeypatch.setattr(_parallel, "process_pool", pool)


# --- #434: workers ---------------------------------------------------------


@pytest.mark.parametrize("workers", [0, -1, -5, np.int64(0)])
def test_fewer_than_one_worker_is_refused(workers):
    """0 was all CPUs and -1 ran in this process: neither says so."""
    with pytest.raises(ValueError, match="workers must be >= 1, or None"):
        msoaxon.map_tasks(double, [1, 2], workers=workers)
    with pytest.raises(ValueError, match="workers must be >= 1, or None"):
        msoaxon.batch(rest, [Two(), Two()], workers=workers)


def test_the_message_says_what_to_write_in_its_place():
    with pytest.raises(ValueError, match="0 was all CPUs before: pass None"):
        msoaxon.map_tasks(double, [1, 2], workers=0)
    with pytest.raises(ValueError, match="ran in this process before: pass 1"):
        msoaxon.map_tasks(double, [1, 2], workers=-1)


@pytest.mark.parametrize("workers", [1.5, 2.5])
def test_workers_that_are_no_whole_number_are_refused_by_name(workers, no_pool):
    """Before any pool: the standard library's error named no argument."""
    with pytest.raises(ValueError, match="workers must be a whole number"):
        msoaxon.map_tasks(double, [1, 2], workers=workers)


def test_text_for_workers_is_refused_by_name(no_pool):
    with pytest.raises((TypeError, ValueError), match="workers"):
        msoaxon.map_tasks(double, [1, 2], workers="2")


def test_a_whole_number_of_any_type_is_that_many_workers(monkeypatch):
    """2.0 is 2, as for the package's other counts (docs/port.md)."""
    sizes = []

    def pool(size):
        sizes.append(size)
        return futures.ThreadPoolExecutor(size)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    assert msoaxon.map_tasks(double, [1, 2, 3], workers=2.0) == [2, 4, 6]
    assert sizes == [2] and type(sizes[0]) is int
    assert msoaxon.map_tasks(double, [1, 2], workers=1.0) == [2, 4]


def test_workers_are_checked_with_an_executor_too():
    """The executor has its own size, but a wrong argument is still one."""
    with futures.ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError, match="workers must be >= 1"):
            msoaxon.map_tasks(double, [1, 2], workers=0, executor=pool)
        assert msoaxon.map_tasks(double, [1, 2], 3, pool) == [2, 4]


def test_a_numpy_whole_number_of_workers_is_taken(monkeypatch):
    sizes = []

    def pool(size):
        sizes.append(size)
        return futures.ThreadPoolExecutor(size)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    assert msoaxon.map_tasks(double, [1, 2, 3], workers=np.int64(2)) == [
        2,
        4,
        6,
    ]
    assert sizes == [2] and type(sizes[0]) is int
    assert msoaxon.map_tasks(double, [1, 2], workers=np.int32(1)) == [2, 4]


def test_no_workers_given_is_still_all_cpus(monkeypatch):
    sizes = []

    def pool(size):
        sizes.append(size)
        return futures.ThreadPoolExecutor(size)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    monkeypatch.setattr(_parallel, "_cpus", lambda: 3)
    assert msoaxon.map_tasks(double, range(5)) == [0, 2, 4, 6, 8]
    assert sizes == [3]


# --- #434: tasks -----------------------------------------------------------


def test_a_generator_of_tasks_runs_in_a_pool():
    """It has no length: "object of type 'generator' has no len()" before."""
    done = msoaxon.map_tasks(double, (x for x in [1, 2, 3]), workers=2)
    assert done == [2, 4, 6]


def test_a_generator_of_tasks_runs_everywhere_else_too():
    assert msoaxon.map_tasks(double, (x for x in [1, 2]), workers=1) == [2, 4]
    with futures.ThreadPoolExecutor(2) as pool:
        tasks = (x for x in [1, 2, 3])
        assert msoaxon.map_tasks(double, tasks, executor=pool) == [2, 4, 6]
    assert msoaxon.map_tasks(double, iter([]), workers=4) == []


def test_a_generator_of_cells_makes_its_rows():
    """batch read it twice: once for the check, once (empty) for the rows."""
    cells = [Two(), Two(v0=-60.0)]
    rows = msoaxon.batch(rest, (c for c in cells), workers=1)
    assert [r["value"] for r in rows] == [c.v0 for c in cells]
    assert rows == msoaxon.batch(rest, cells, workers=1)


def reused():
    """A generator that yields one list, changed between its yields."""
    row = []
    for x in (1, 2, 3):
        row[:] = [x]
        yield row


def test_one_worker_reads_each_task_at_its_turn():
    """As before: a list of them all would hold the last one three times."""
    assert msoaxon.map_tasks(sum, reused(), workers=1) == [1, 2, 3]


def test_one_worker_stops_an_endless_generator_at_the_first_error():
    def endless():
        yield from (1, 2, 3)
        # not for ever: a list of them all would take all memory first
        raise AssertionError("a fourth task was asked for")

    def third(n):
        if n == 3:
            raise KeyError(n)
        return n

    with pytest.raises(KeyError):
        msoaxon.map_tasks(third, endless(), workers=1)


def test_a_generator_that_maps_tasks_itself_starts_no_pool(no_pool):
    """It is read under workers=1, whose default for such calls is 1 too."""

    def tasks():
        for n in (3, 4):
            yield sum(msoaxon.map_tasks(double, range(n)))

    assert msoaxon.map_tasks(double, tasks(), workers=1) == [12, 24]


def test_a_pool_gets_the_very_list_it_was_given(monkeypatch):
    """Only what has no length is made a list, and only for a pool."""
    seen = []

    class Pool(futures.ThreadPoolExecutor):
        def map(self, fn, tasks, **kw):
            seen.append(tasks)
            return super().map(fn, tasks, **kw)

    monkeypatch.setattr(_parallel, "process_pool", Pool)
    given = [1, 2, 3]
    assert msoaxon.map_tasks(double, given, workers=2) == [2, 4, 6]
    assert msoaxon.map_tasks(double, iter(given), workers=2) == [2, 4, 6]
    assert seen[0] is given and seen[1] == given and type(seen[1]) is list
    with Pool(2) as pool:
        tasks = (x for x in given)
        assert msoaxon.map_tasks(double, tasks, executor=pool) == [2, 4, 6]
    assert seen[2] is tasks  # an executor's map reads it, as before


# --- #434: the function ----------------------------------------------------


def test_a_lambda_is_refused_before_the_pool_starts(no_pool):
    with pytest.raises(TypeError) as e:
        msoaxon.map_tasks(lambda x: x, [1, 2], workers=2)
    text = str(e.value)
    assert text.startswith("fn must be a function at the top level of a module")
    assert "<lambda>" in text and "workers=1" in text
    named = lambda x: x  # noqa: E731  (a lambda under a name is one still)
    with pytest.raises(TypeError, match="top level of a module"):
        msoaxon.map_tasks(named, [1, 2], workers=2)


def test_a_function_inside_a_function_is_refused_too(no_pool):
    def inner(x):
        return x

    with pytest.raises(TypeError, match="top level of a module.*inner"):
        msoaxon.map_tasks(inner, [1, 2], workers=2)


def test_a_lambda_as_batchs_quantity_is_named_quantity(no_pool):
    with pytest.raises(TypeError) as e:
        msoaxon.batch(lambda cell: cell.v0, [Two(), Two()], workers=2)
    assert str(e.value).startswith("quantity must be a function at the top")


def test_a_lambda_is_refused_for_a_process_pool_of_the_callers():
    class Pool(futures.ProcessPoolExecutor):
        def map(self, *a, **kw):
            raise AssertionError("a task was sent")

    with (
        Pool(1, mp_context=_parallel.pool_context()) as pool,
        pytest.raises(TypeError, match="top level of a module"),
    ):
        msoaxon.map_tasks(lambda x: x, [1, 2], executor=pool)


def test_a_lambda_runs_where_nothing_is_sent(no_pool):
    """In this process, and in threads: neither pickles it."""
    assert msoaxon.map_tasks(lambda x: -x, [1, 2], workers=1) == [-1, -2]
    assert msoaxon.map_tasks(lambda x: -x, [1], workers=8) == [-1]  # one task
    with futures.ThreadPoolExecutor(2) as pool:
        assert msoaxon.map_tasks(lambda x: -x, [1, 2], executor=pool) == [
            -1,
            -2,
        ]
    rows = msoaxon.batch(lambda cell: cell.v0, [Two()], workers=1)
    assert rows[0]["value"] == Two().v0


class Counted:
    """A callable that counts how often it is pickled."""

    sent = 0

    def __call__(self, x):
        return x

    def __reduce__(self):
        type(self).sent += 1
        return (Counted, ())


class OwnError:
    def __call__(self, x):
        return x

    def __reduce__(self):
        raise AttributeError("the callable's own")


def test_nothing_of_the_callers_is_pickled_to_decide(monkeypatch):
    """Only the pool pickles: once per task, as before."""
    sent = []

    class Pool(futures.ThreadPoolExecutor):
        def map(self, fn, tasks, **kw):
            sent.append(Counted.sent)
            return super().map(fn, tasks, **kw)

    monkeypatch.setattr(_parallel, "process_pool", Pool)
    Counted.sent = 0
    assert msoaxon.map_tasks(Counted(), [1, 2], workers=2) == [1, 2]
    assert sent == [0]


def test_other_callables_are_left_to_the_pool():
    """A partial with a lambda on it worked, and works; an error of the
    callable's own pickling is the callable's, and not a lookup's."""
    with_extra = functools.partial(pow, 2)
    with_extra.diagnostic = lambda: None
    named = functools.partial(pow, 2)
    named.sent_as = "json"
    with _parallel.process_pool(1) as pool:
        with pytest.raises(AttributeError, match="the callable's own"):
            msoaxon.map_tasks(OwnError(), [1, 2], executor=pool)
        assert msoaxon.map_tasks(named, [1, 2], executor=pool) == [2, 4]
        try:
            done = msoaxon.map_tasks(with_extra, [1, 2], executor=pool)
        except Exception as e:  # noqa: BLE001  (Python's pickle, not ours)
            assert "top level of a module" not in str(e)
        else:
            assert done == [2, 4]


def test_a_lambda_with_no_task_is_not_refused():
    """Nothing is sent, so nothing can fail to arrive."""
    with _parallel.process_pool(1) as pool:
        assert msoaxon.map_tasks(lambda x: x, [], executor=pool) == []
        assert msoaxon.map_tasks(lambda x: x, iter([]), executor=pool) == []
        with pytest.raises(TypeError, match="top level of a module"):
            msoaxon.map_tasks(lambda x: x, iter([1]), executor=pool)
    assert msoaxon.map_tasks(lambda x: x, [], workers=4) == []


def test_one_task_is_looked_at_to_see_that_there_is_one():
    """Not all of them: an endless generator is refused at its first."""
    asked = []

    def endless():
        for n in (1, 2):
            asked.append(n)
            yield n
        raise AssertionError("a third task was asked for")

    with (
        _parallel.process_pool(1) as pool,
        pytest.raises(TypeError, match="top level of a module"),
    ):
        msoaxon.map_tasks(lambda x: x, endless(), executor=pool)
    assert asked == [1]


def test_an_executor_gets_the_callers_own_iterable(monkeypatch):
    """Not a list of it: its map may start tasks while more are made."""
    seen = []

    class Pool(futures.ProcessPoolExecutor):
        def map(self, fn, tasks, **kw):
            seen.append(tasks)
            return [fn(t) for t in tasks]

    tasks = (x for x in [1, 2])
    with Pool(1, mp_context=_parallel.pool_context()) as pool:
        assert msoaxon.map_tasks(double, tasks, executor=pool) == [2, 4]
    assert seen == [tasks]


def test_only_plain_functions_are_judged_by_their_name():
    class Inner:  # its __qualname__ has "<locals>" too, but it is a class
        def __call__(self, x):
            return x

    assert _parallel._unfindable(Inner()) is None
    assert _parallel._unfindable(Inner) is None
    assert _parallel._unfindable(functools.partial(lambda x: x)) is None
    assert _parallel._unfindable(double) is None
    assert _parallel._unfindable(abs) is None
    assert _parallel._unfindable([].append) is None
    about = _parallel.About(double, "quantity", lambda cell: 0)
    assert _parallel._unfindable(about).startswith("quantity must be")
    assert _parallel._unfindable(_parallel.About(double, "q", rest)) is None


# --- #433: a quantity's own pool in the caller's threads -------------------


def nested(n):
    """A quantity that maps tasks of its own, by default."""
    return sum(msoaxon.map_tasks(double, range(n)))


@pytest.fixture
def pools(monkeypatch):
    """The sizes of the pools that are made, which are thread pools here."""
    sizes, lock = [], threading.Lock()

    def pool(size=None):
        with lock:
            sizes.append(size)
        return futures.ThreadPoolExecutor(size)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    monkeypatch.setattr(_parallel, "_cpus", lambda: 32)
    return sizes


def test_threads_share_the_cpus_between_their_pools(pools):
    """3 threads on 32 CPUs: 3 pools of 10, not 3 of 32 (96 processes)."""
    with futures.ThreadPoolExecutor(3) as pool:
        done = msoaxon.map_tasks(nested, [40, 40, 40], executor=pool)
    assert done == [40 * 39] * 3
    assert pools == [10, 10, 10]


def test_more_threads_than_cpus_make_no_pool_at_all(pools):
    with futures.ThreadPoolExecutor(64) as pool:
        done = msoaxon.map_tasks(nested, [40, 40], executor=pool)
    assert done == [40 * 39] * 2
    assert pools == []


def test_the_share_ends_with_the_task(pools):
    """The thread that ran it, and this one, make a pool of all CPUs after."""
    with futures.ThreadPoolExecutor(1) as pool:
        assert msoaxon.map_tasks(nested, [40], executor=pool) == [40 * 39]
        assert pool.submit(nested, 40).result(WAIT) == 40 * 39
    assert nested(40) == 40 * 39
    assert pools == [32, 32, 32]
    with futures.ThreadPoolExecutor(4) as pool:
        msoaxon.map_tasks(nested, [40], executor=pool)
        assert pool.submit(nested, 40).result(WAIT) == 40 * 39
    assert pools[3:] == [8, 32]


def test_workers_that_are_asked_for_are_not_shared(pools):
    with futures.ThreadPoolExecutor(4) as pool:
        msoaxon.map_tasks(asked, [40, 40], executor=pool)
    assert pools == [16, 16]


def asked(n):
    return sum(msoaxon.map_tasks(double, range(n), workers=16))


def test_a_batch_in_threads_shares_them_too(pools):
    with futures.ThreadPoolExecutor(2) as pool:
        rows = msoaxon.batch(cells_own_pool, [Two(), Two()], executor=pool)
    assert [r["value"] for r in rows] == [40 * 39] * 2
    assert pools == [16, 16]


def cells_own_pool(cell):
    return nested(40)


# --- #433: the BLAS thread limit -------------------------------------------

BLAS = """
    import hashlib, json, sys, threading
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_info, threadpool_limits
    from msoaxon import synaptic

    def counts():
        return [
            lib["num_threads"]
            for lib in threadpool_info()
            if lib["user_api"] == "blas"
        ]

    def table(seed, t_end=150.0):
        syn = synaptic.SynParams(
            t_end=t_end, syn_freq=350.0, gE=1.0, random_in=seed
        )
        return hashlib.sha256(synaptic.synaptic(syn)[1].tobytes()).hexdigest()

    mode, out = sys.argv[1], {"before": counts()}

    def then():
        # this thread's own table, and what BLAS's threads are after
        out["table"] = table(433000)
        out["after"] = counts()
        with threadpool_limits(limits=2, user_api="blas"):
            out["asked for 2"] = counts()

    if mode == "after a thread":  # the thread's table first, then this one's
        # the thread stays alive meanwhile: once it has ended, threadpoolctl
        # lets another thread take its limit over, and nothing shows
        with ThreadPoolExecutor(1) as pool:
            pool.submit(table, 433001, 2.0).result()
            out["between"] = counts()
            then()
    elif mode == "overlapping":  # two threads, twenty tables each, together
        both = threading.Barrier(2)

        def many(first):
            both.wait(60)
            return [table(first + k) for k in range(20)]

        with ThreadPoolExecutor(2) as pool:
            runs = [pool.submit(many, 434000 + 100 * k) for k in (0, 1)]
            out["others"] = [run.result(600) for run in runs]
            out["between"] = counts()
            then()  # while both threads are alive
    elif mode == "others alone":
        out["others"] = [
            [table(434000 + 100 * k + n) for n in range(20)] for k in (0, 1)
        ]
        then()
    else:
        then()
    print(json.dumps(out))
"""


def blas(mode):
    """What BLAS's thread counts and a table are, in a process of 3 threads."""
    env = dict(os.environ)
    for name in ("OPENBLAS", "OMP", "MKL", "BLIS", "VECLIB"):
        env[f"{name}_NUM_THREADS"] = "3"
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", textwrap.dedent(BLAS), mode],
        check=True,
        timeout=600,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture(scope="module")
def alone():
    """A table computed by a process that did nothing before."""
    out = blas("alone")
    if not out["before"] or max(out["before"]) < 2:
        pytest.skip(f"this BLAS has one thread only: {out['before']}")
    return out


def test_a_table_alone_leaves_blas_as_it_was(alone):
    assert alone["after"] == alone["before"]
    assert alone["asked for 2"] == [2] * len(alone["before"])


def test_a_table_after_another_threads_is_the_same_table(alone):
    """Real threads and the real BLAS, above one thread (#433's review).

    With one limit shared between threads, the worker thread's was put
    back by none while that thread lived: the next table, in the main
    thread, was computed with three BLAS threads (3790 of its 15001 numbers
    differed in the last bits), and a request for 2 threads got 3. So the
    worker is kept alive here until the main thread is done.
    """
    out = blas("after a thread")
    assert out["table"] == alone["table"]
    assert out["between"] == out["after"] == alone["before"]
    assert out["asked for 2"] == alone["asked for 2"]


def test_overlapping_tables_are_the_same_tables_and_leave_blas_its_threads(
    alone,
):
    """Forty tables in two threads at once, then one in the main thread."""
    out = blas("overlapping")
    assert out["others"] == blas("others alone")["others"]
    assert out["table"] == alone["table"]
    assert out["between"] == out["after"] == alone["before"]
    assert out["asked for 2"] == alone["asked for 2"]


class Limits:
    """threadpoolctl's limit, noting which thread enters and leaves it."""

    def __init__(self):
        self.log, limits = [], self

        class Limit:
            def __init__(self, limits, user_api):
                assert (limits, user_api) == (1, "blas")

            def __enter__(self):
                limits.note("in")

            def __exit__(self, *exc):
                limits.note("out")

        self.limit = Limit

    def note(self, what):
        name = threading.current_thread().name.partition("_")[0]
        self.log.append((name, what))


class Numpy:
    """numpy, but its convolve waits where the test tells a thread to."""

    def __init__(self, hook):
        self._hook = hook

    def __getattr__(self, name):
        return getattr(np, name)

    def convolve(self, *args):
        self._hook()
        return np.convolve(*args)


def test_one_thread_at_a_time_is_inside_the_limit(monkeypatch):
    """b begins while a computes: its limit is set after a's is put back,
    and each thread leaves the limit that it entered."""
    limits = Limits()
    inside, go = threading.Event(), threading.Event()

    def hook():
        if threading.current_thread().name.startswith("a"):
            inside.set()
            assert go.wait(WAIT)

    monkeypatch.setattr(synaptic, "threadpool_limits", limits.limit)
    monkeypatch.setattr(synaptic, "np", Numpy(hook))

    def table(seed):
        return synaptic._table.__wrapped__(2.0, 350.0, 1.0, seed)

    with (
        futures.ThreadPoolExecutor(1, thread_name_prefix="a") as pool_a,
        futures.ThreadPoolExecutor(1, thread_name_prefix="b") as pool_b,
    ):
        a = pool_a.submit(table, 433001)
        assert inside.wait(WAIT)
        b = pool_b.submit(table, 433002)
        with pytest.raises(futures.TimeoutError):
            b.result(0.5)  # it waits for a
        assert limits.log == [("a", "in")]
        go.set()
        a.result(WAIT)
        b.result(WAIT)
    assert limits.log == [("a", "in"), ("a", "out"), ("b", "in"), ("b", "out")]


def test_a_table_that_fails_gives_the_limit_and_the_lock_back(monkeypatch):
    limits = Limits()

    def hook():
        raise MemoryError

    monkeypatch.setattr(synaptic, "threadpool_limits", limits.limit)
    monkeypatch.setattr(synaptic, "np", Numpy(hook))
    with pytest.raises(MemoryError):
        synaptic._table.__wrapped__(2.0, 350.0, 1.0, 433003)
    assert [what for _, what in limits.log] == ["in", "out"]
    with futures.ThreadPoolExecutor(1) as pool:  # another thread gets it
        assert pool.submit(synaptic._blas_lock.acquire, timeout=WAIT).result()
        pool.submit(synaptic._blas_lock.release).result()


@pytest.mark.parametrize("error", [None, MemoryError])
def test_the_wheels_library_is_limited_besides_threadpoolctls(
    monkeypatch, error
):
    """The one in the wheel's folder need not be the one NumPy uses (#604)."""
    limits, count, seen = Limits(), [4], []

    def hook():
        seen.append((count[0], [what for _, what in limits.log]))
        if error:
            raise error

    pair = (lambda: count[0], lambda n: count.__setitem__(0, n))
    monkeypatch.setattr(synaptic, "_wheel_blas", lambda: (pair,))
    monkeypatch.setattr(synaptic, "threadpool_limits", limits.limit)
    monkeypatch.setattr(synaptic, "np", Numpy(hook))
    with pytest.raises(error) if error else contextlib.nullcontext():
        synaptic._table.__wrapped__(2.0, 350.0, 1.0, 604001)
    assert seen and all(state == (1, ["in"]) for state in seen)
    assert count == [4]
    assert [what for _, what in limits.log] == ["in", "out"]


def _a_count_that_others_change(monkeypatch, changes):
    """The wheel's count, set to 4 by each of the first convolves (#645)."""
    limits, count, calls = Limits(), [4], []

    def hook():
        calls.append(count[0])
        if len(calls) <= changes:
            count[0] = 4  # as another thread's limit that ends just now

    pair = (lambda: count[0], lambda n: count.__setitem__(0, n))
    monkeypatch.setattr(synaptic, "_wheel_blas", lambda: (pair,))
    monkeypatch.setattr(synaptic, "threadpool_limits", limits.limit)
    monkeypatch.setattr(synaptic, "np", Numpy(hook))
    return count, calls


def test_a_table_whose_count_changed_meanwhile_is_computed_again(
    monkeypatch,
):
    usual = synaptic._table.__wrapped__(2.0, 350.0, 1.0, 645001)
    count, calls = _a_count_that_others_change(monkeypatch, changes=1)
    again = synaptic._table.__wrapped__(2.0, 350.0, 1.0, 645001)
    # the first pass saw the change, the second ran on one thread throughout
    assert calls == [1, 4, 1, 1]
    assert again[1].tobytes() == usual[1].tobytes()
    assert count == [4]


def test_a_count_that_never_stays_at_one_is_an_error_and_not_kept(
    monkeypatch,
):
    count, calls = _a_count_that_others_change(monkeypatch, changes=10**6)
    synaptic._table.cache_clear()
    with pytest.raises(RuntimeError, match="BLAS"):
        synaptic._table(2.0, 350.0, 1.0, 645002)
    assert len(calls) == 2 * synaptic._TABLE_TRIES
    assert synaptic._table.cache_info().currsize == 0
    assert count == [4]


def test_a_table_inside_a_table_of_the_same_thread_does_not_wait():
    """A signal's handler, or a finalizer: the lock is the thread's."""
    with synaptic._blas_lock:
        syn = synaptic.SynParams(t_end=2.0, random_in=433004)
        assert len(synaptic.synaptic(syn)[1]) > 0


# --- #433: the forkserver's preload list -----------------------------------


def test_the_applications_preload_list_is_kept():
    ours = _parallel._PRELOAD
    assert _parallel._with_ours([]) == ours
    assert _parallel._with_ours(["app.models", "json"]) == [
        "app.models",
        "json",
        *ours,
    ]
    again = _parallel._with_ours(["json", *ours])
    assert again == ["json", *ours]  # none of them twice


def test_fork_becomes_forkserver_with_both_lists(monkeypatch):
    """Without a forkserver of the platform's: what pool_context sets."""

    class Context:
        def set_forkserver_preload(self, names):
            self.names = names

    made = Context()
    monkeypatch.setattr(
        multiprocessing, "get_context", lambda method=None: made
    )
    monkeypatch.setattr(_parallel, "_preloaded", lambda: ["app.models"])
    assert _parallel.pool_context("fork") is made
    assert made.names == ["app.models", *_parallel._PRELOAD]


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no forkserver start method"
)
def test_the_real_forkserver_keeps_what_was_set_before():
    from multiprocessing import forkserver  # noqa: PLC0415

    before = _parallel._preloaded()
    try:
        multiprocessing.set_forkserver_preload(["json"])
        assert _parallel._preloaded() == ["json"]
        _parallel.pool_context("fork")
        assert _parallel._preloaded() == ["json", *_parallel._PRELOAD]
        _parallel.pool_context("fork")  # and it does not grow
        assert _parallel._preloaded() == ["json", *_parallel._PRELOAD]
    finally:
        forkserver._forkserver._preload_modules = before


# A module of an application's: what a process had loaded when it was forked
APP = """
import os
import sys

at_fork = []
os.register_at_fork(after_in_child=lambda: at_fork.extend(sys.modules))


def report():
    return os.getppid(), at_fork
"""

# {preload} is a line that a test puts in place of msoaxon's own list
FORKSERVER_SCRIPT = """
import json
import multiprocessing
import os

import app_490
from msoaxon import _parallel

if __name__ == "__main__":
    {preload}
    multiprocessing.set_start_method("fork")
    multiprocessing.set_forkserver_preload(["app_490"])
    with _parallel.process_pool(1) as pool:
        parent, loaded = pool.submit(app_490.report).result()
    print(json.dumps([os.getpid(), parent, _parallel._preloaded(), loaded]))
"""

# What a worker would spend its start on otherwise. Written out here: the
# list under test cannot say what is missing from it.
OURS = {
    "msoaxon.coincidence",
    "msoaxon.measure",
    "msoaxon.somatic",
    "msoaxon.threshold",
}
SLOW_TO_IMPORT = {"msoaxon", "msoaxon_core", "numpy", "scipy", *OURS}


def not_preloaded(tmp_path, preload="pass"):
    """Runs the script; returns what its server lacked of the lists above.

    Both what the server was told to import and what it had imported when it
    forked the worker: it skips a module it cannot import, silently, and
    coincidence imports measure, so either one alone would miss a fault.
    """
    (tmp_path / "app_490.py").write_text(APP)
    script = tmp_path / "script.py"
    script.write_text(FORKSERVER_SCRIPT.format(preload=preload))
    # the server finds the application's module on its own path
    paths = [str(tmp_path), os.environ.get("PYTHONPATH")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}
    done = own_group.run([sys.executable, str(script)], timeout=300, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    script_pid, parent, told, loaded = json.loads(done.stdout)
    assert parent != script_pid  # forked by the server, not by the script
    return ({"app_490"} | OURS) - set(told), (
        {"app_490"} | SLOW_TO_IMPORT
    ) - set(loaded)


has_a_fork_server = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no forkserver start method"
)


@has_a_fork_server
def test_a_worker_of_the_real_forkserver_starts_with_both_lists(tmp_path):
    assert not_preloaded(tmp_path) == (set(), set())


@has_a_fork_server
@pytest.mark.parametrize(
    ("preload", "missing"),
    [
        ("_parallel._PRELOAD.clear()", (OURS, SLOW_TO_IMPORT)),
        (
            "_parallel._PRELOAD.remove('msoaxon.measure')",
            ({"msoaxon.measure"}, set()),
        ),
    ],
    ids=["empty", "without measure"],
)
def test_a_shorter_preload_list_is_noticed(tmp_path, preload, missing):
    """The test above would fail with it."""
    assert not_preloaded(tmp_path, preload) == missing
