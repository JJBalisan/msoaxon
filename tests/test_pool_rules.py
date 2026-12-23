"""map_tasks and batch: their rules for workers, tasks and functions (#434),
and the pools and limits that threads share (#433)."""

import multiprocessing
import sys
import threading
from concurrent import futures

import numpy as np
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


@pytest.mark.parametrize("workers", [1.5, 2.5, float("nan")])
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


# --- #434: the function ----------------------------------------------------


def test_a_lambda_is_refused_before_the_pool_starts(no_pool):
    with pytest.raises(TypeError) as e:
        msoaxon.map_tasks(lambda x: x, [1, 2], workers=2)
    text = str(e.value)
    assert text.startswith("fn must be a function at the top level of a module")
    assert "<lambda>" in text and "workers=1" in text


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


class Blas:
    """A BLAS with a thread count, and threadpoolctl's limit on it."""

    def __init__(self, threads):
        self.threads = threads
        blas = self

        class Limit:
            def __init__(self, limits, user_api):
                assert (limits, user_api) == (1, "blas")
                self.before = blas.threads
                blas.threads = limits

            def restore_original_limits(self):
                blas.threads = self.before

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.restore_original_limits()

        self.limit = Limit


class Numpy:
    """numpy, but its convolve waits where the test tells a thread to."""

    def __init__(self, hook):
        self._hook = hook

    def __getattr__(self, name):
        return getattr(np, name)

    def convolve(self, *args):
        self._hook()
        return np.convolve(*args)


def test_overlapping_tables_leave_blas_its_threads(monkeypatch):
    """a begins, b begins, a ends, b ends: 8 threads after, 1 until then.

    Each with a limit of its own, a put back 8 while b still computed, and
    b then put back the 1 that it had found: one thread from then on.
    """
    blas = Blas(8)
    inside = {name: threading.Event() for name in "ab"}
    go = {name: threading.Event() for name in "ab"}
    seen = {}

    def hook():
        name = threading.current_thread().name.partition("_")[0]
        if not inside[name].is_set():  # the first of a table's two
            inside[name].set()
            assert go[name].wait(WAIT)
        seen.setdefault(name, []).append(blas.threads)

    monkeypatch.setattr(synaptic, "threadpool_limits", blas.limit)
    monkeypatch.setattr(synaptic, "np", Numpy(hook))

    def table(seed):
        syn = synaptic.SynParams(t_end=2.0, random_in=seed)
        return synaptic._table.__wrapped__(
            float(syn.t_end), float(syn.freq), float(syn.gE), seed
        )

    with (
        futures.ThreadPoolExecutor(1, thread_name_prefix="a") as pool_a,
        futures.ThreadPoolExecutor(1, thread_name_prefix="b") as pool_b,
    ):
        a = pool_a.submit(table, 433001)
        assert inside["a"].wait(WAIT)
        b = pool_b.submit(table, 433002)
        assert inside["b"].wait(WAIT)
        go["a"].set()
        a.result(WAIT)
        assert blas.threads == 1  # b is still at its table
        go["b"].set()
        b.result(WAIT)
    assert seen == {"a": [1, 1], "b": [1, 1]}
    assert blas.threads == 8
    assert synaptic._blas_users == 0 and synaptic._blas_limit is None


def test_a_table_that_fails_gives_the_limit_back(monkeypatch):
    blas = Blas(8)

    def hook():
        raise MemoryError

    monkeypatch.setattr(synaptic, "threadpool_limits", blas.limit)
    monkeypatch.setattr(synaptic, "np", Numpy(hook))
    with pytest.raises(MemoryError):
        synaptic._table.__wrapped__(2.0, 350.0, 1.0, 433003)
    assert blas.threads == 8 and synaptic._blas_users == 0


def test_one_blas_thread_is_the_real_limit():
    """With threadpoolctl itself: the count is as before, after and inside."""
    from threadpoolctl import threadpool_info  # noqa: PLC0415

    def counts():
        return [
            lib["num_threads"]
            for lib in threadpool_info()
            if lib["user_api"] == "blas"
        ]

    before = counts()
    with synaptic._one_blas_thread():
        with synaptic._one_blas_thread():
            assert counts() == [1] * len(before)
        assert counts() == [1] * len(before)
    assert counts() == before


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
