"""One BLAS thread in the workers that run msoaxon's own work (#372).

NumPy's OpenBLAS sets memory aside for one thread per CPU when it loads:
1.6 GB for each worker process on Windows with 24 CPUs. With one thread it is
54 MB. msoaxon's own numbers do not depend on the count. A caller's np.dot
does, in its last digits, so a pool that may run a caller's function keeps
the threads it has, unless the caller asks for one.
"""

import ctypes
import dataclasses
import functools
import json
import multiprocessing
import os
import subprocess
import sys
import textwrap
import types
from concurrent import futures

import numpy as np
import pytest
import threadpoolctl

import msoaxon
from msoaxon import (
    _parallel,
    coincidence,
    measure,
    resonance,
    somatic,
    synaptic,
    threshold,
)
from msoaxon.models import Multi, Two

# what the BLAS libraries of NumPy and SciPy read when they load
NAMES = (
    "OPENBLAS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
SCAN = {"freqs": (100.0, 200.0), "n_fine": 0, "cycles": 2}


@pytest.fixture(autouse=True)
def _no_setting(monkeypatch):
    """A test starts as a user who has set none of the variables."""
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)


def counts():
    """The thread count of each BLAS that this process has loaded.

    First as the library of NumPy's wheel says itself: threadpoolctl does
    not know that of NumPy 2.6.0 on Windows (#604).
    """
    found = [get() for get, _ in synaptic._wheel_blas()] + [
        info["num_threads"]
        for info in threadpoolctl.threadpool_info()
        if info["user_api"] == "blas"
    ]
    model = accelerate_model()
    return found if model is None else [*found, model]


ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"


def accelerate_model():
    """Accelerate's threading in this thread: 1 is one thread, 0 its choice.

    None where it cannot be asked: Accelerate is not loaded here, or is
    older than macOS 15. threadpoolctl does not know it.
    """
    if sys.platform != "darwin":
        return None
    try:
        library = ctypes.CDLL(ACCELERATE, mode=os.RTLD_NOLOAD)
    except OSError:
        return None
    asked = getattr(library, "BLASGetThreading", None)
    return asked and asked()


def seen(_=None):
    """A caller's task: the variables and the counts where it runs."""
    return {n: os.environ[n] for n in NAMES if n in os.environ}, counts()


def energy(seed):
    """A caller's function whose last digits follow the thread count."""
    x = np.random.default_rng(seed).standard_normal(1_000_001)
    return float(np.dot(x, x)).hex()


def plain(fn, tasks):
    """What fn gives in a pool that msoaxon has no part in."""
    with futures.ProcessPoolExecutor(
        1, mp_context=_parallel.pool_context()
    ) as pool:
        return list(pool.map(fn, tasks))


def is_limited(found):
    """Whether seen() is that of a worker with one BLAS thread."""
    variables, threads = found
    if not threads:
        pytest.skip("no BLAS here whose thread count can be read")
    return variables.get("OPENBLAS_NUM_THREADS") == "1" and set(threads) <= {1}


# --- a caller's function keeps its threads ---------------------------------


def test_a_callers_function_has_the_threads_it_always_had():
    before = plain(seen, [0])[0]
    # not {}: a fork server that started before this test keeps the variables
    # of that time, and the wheels job sets one. So: a limited pool first,
    # and nothing of it may stay
    with msoaxon.process_pool(1, one_blas_thread=True) as pool:
        pool.submit(seen).result()
    assert plain(seen, [0])[0] == before
    assert msoaxon.map_tasks(seen, [0, 1], workers=2) == [before, before]
    with msoaxon.process_pool(1) as pool:
        assert pool.submit(seen).result() == before


def test_a_callers_dot_product_keeps_its_bits():
    seeds = [1, 2]
    assert msoaxon.map_tasks(energy, seeds, workers=2) == plain(energy, seeds)


# --- the opt-in ------------------------------------------------------------


def test_a_pool_can_be_asked_for_one_thread():
    with msoaxon.process_pool(1, one_blas_thread=True) as pool:
        assert is_limited(pool.submit(seen).result())


def test_map_tasks_can_be_asked_for_one_thread():
    done = msoaxon.map_tasks(seen, [0, 1], workers=2, one_blas_thread=True)
    assert all(map(is_limited, done))


def test_the_limit_is_there_before_numpy_loads(tmp_path):
    """Later is too late: the memory stays taken (1.65 GB on Windows).

    A worker loads the script first, and with it NumPy.
    """
    script = """
        import json
        import multiprocessing
        import os

        AT_THE_START = os.environ.get("OPENBLAS_NUM_THREADS")

        import msoaxon

        def at_the_start(_):
            return AT_THE_START

        if __name__ == "__main__":
            multiprocessing.set_start_method("spawn")
            print(json.dumps([
                msoaxon.map_tasks(at_the_start, [0, 1], 2, one_blas_thread=one)
                for one in (True, False)
            ]))
    """
    path = tmp_path / "script.py"
    path.write_text(textwrap.dedent(script), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert json.loads(done.stdout) == [["1", "1"], [None, None]]


def test_the_parent_is_not_touched_even_for_a_moment(monkeypatch):
    """Its environment is what its threads and its other children see."""
    written = []
    kind = type(os.environ)
    real = kind.__setitem__

    def noted(self, key, value):
        written.append(key)
        real(self, key, value)

    environment, threads = dict(os.environ), counts()
    with monkeypatch.context() as patch:
        patch.setattr(kind, "__setitem__", noted)
        with msoaxon.process_pool(2, one_blas_thread=True) as pool:
            assert all(map(is_limited, pool.map(seen, range(4))))
        assert not set(written) & set(NAMES)
    assert dict(os.environ) == environment
    assert counts() == threads


@pytest.mark.parametrize("name", NAMES)
def test_a_value_that_the_user_set_stays(name, monkeypatch):
    """Any of them: OpenBLAS reads OMP_NUM_THREADS too, after its own."""
    monkeypatch.setenv(name, "3")
    assert _parallel._blas_limits() == {}
    if multiprocessing.get_start_method() != "spawn":
        return  # a forkserver's workers have the server's environment
    with msoaxon.process_pool(1, one_blas_thread=True) as pool:
        variables, threads = pool.submit(seen).result()
    assert variables == {name: "3"}
    assert threads == plain(seen, [0])[0][1]


@pytest.mark.parametrize("wrong", [1, 0, None, "no", 2.0])
def test_the_opt_in_is_true_or_false(wrong):
    with pytest.raises(ValueError, match="one_blas_thread must be True or F"):
        msoaxon.process_pool(1, one_blas_thread=wrong)
    with pytest.raises(ValueError, match="one_blas_thread must be True or F"):
        msoaxon.map_tasks(abs, [1], workers=1, one_blas_thread=wrong)


def test_a_pool_that_exists_cannot_be_limited():
    with (
        futures.ThreadPoolExecutor(1) as pool,
        pytest.raises(ValueError, match="process_pool.*one_blas_thread=True"),
    ):
        msoaxon.map_tasks(abs, [1], executor=pool, one_blas_thread=True)


# --- several pools ---------------------------------------------------------


def nested(one):
    """seen() in a pool that a worker makes, and in the worker after it."""
    inner = msoaxon.map_tasks(seen, [0, 1], workers=2, one_blas_thread=one)
    return inner[0], seen()


def test_pools_with_different_settings_at_the_same_time():
    default = plain(seen, [0])[0]
    with (
        msoaxon.process_pool(1) as first,
        msoaxon.process_pool(1, one_blas_thread=True) as limited,
        msoaxon.process_pool(1) as last,
    ):
        running = [p.submit(seen) for p in (first, limited, last, limited)]
        one, two, three, four = [r.result() for r in running]
    assert one == three == default
    assert is_limited(two) and is_limited(four)


def test_a_worker_can_make_a_limited_pool_and_keep_its_own_threads():
    default = plain(seen, [0])[0]
    with msoaxon.process_pool(1) as pool:
        inner, outer = pool.submit(nested, True).result()
    assert is_limited(inner)
    assert outer == default


@pytest.mark.skipif(
    "forkserver" not in multiprocessing.get_all_start_methods(),
    reason="no forkserver start method",
)
def test_a_forkserver_that_runs_already_serves_both(monkeypatch):
    """It has loaded NumPy with all threads: the limit is set in the worker."""
    real = _parallel.pool_context
    monkeypatch.setattr(_parallel, "pool_context", lambda: real("fork"))
    with msoaxon.process_pool(1) as pool:
        default = pool.submit(seen).result()
    with msoaxon.process_pool(1, one_blas_thread=True) as pool:
        assert is_limited(pool.submit(seen).result())
    with msoaxon.process_pool(1) as pool:
        assert pool.submit(seen).result() == default


def limited_late(_=None):
    """counts() before and after a worker's start that finds BLAS loaded."""
    before = counts()
    _parallel.worker_init(False, one_blas_thread=True)
    return before, counts()


def test_a_worker_that_has_blas_loaded_is_limited_in_every_library():
    """A forkserver's worker; the count is asked of NumPy's library itself."""
    before, after = plain(limited_late, [0])[0]
    if not after:
        pytest.skip("no BLAS here whose thread count can be read")
    assert len(after) == len(before)
    assert set(after) <= {1}


def accelerate_late(_=None):
    """Accelerate's threading before and after such a start."""
    before = accelerate_model()
    _parallel.worker_init(False, one_blas_thread=True)
    return before, accelerate_model()


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate is macOS's")
def test_accelerate_is_limited_in_a_worker_that_has_it_loaded():
    """It reads VECLIB_MAXIMUM_THREADS when it loads, and not again."""
    before, after = plain(accelerate_late, [0])[0]
    if before is None:
        pytest.skip("Accelerate is not loaded, or is older than macOS 15")
    assert (before, after) == (0, 1)


class StandIn:
    """Accelerate's setting, which notes how it was declared and called."""

    argtypes = restype = None

    def __init__(self):
        self.asked = []

    def __call__(self, model):
        self.asked.append((model, self.argtypes, self.restype))


def stand_in_late(macos):
    """What a worker's start asks of an Accelerate that is loaded."""
    single, real = StandIn(), synaptic._loaded
    library = types.SimpleNamespace(BLASSetThreading=single)
    synaptic._loaded = lambda path: (
        library if path.name == "Accelerate" else real(path)
    )
    _parallel._MACOS = macos
    _parallel.worker_init(False, one_blas_thread=True)
    _parallel.worker_init(False)
    return single.asked


def test_a_workers_start_asks_accelerate_for_one_thread():
    """With a stand-in, on every system; 1 is its single-threaded model."""
    declared = (1, [ctypes.c_uint], ctypes.c_int)
    assert plain(stand_in_late, [True]) == [[declared]]


def test_only_macos_is_asked_for_accelerate():
    assert plain(stand_in_late, [False]) == [[]]


# --- which work is msoaxon's own -------------------------------------------


class AskedError(Exception):
    """Ends a call where it would make its pool."""


@pytest.fixture
def asked(monkeypatch):
    """Returns what a call asks of process_pool: True for one BLAS thread."""

    def pool(size, *, one_blas_thread=False):
        raise AskedError(one_blas_thread)

    monkeypatch.setattr(_parallel, "process_pool", pool)

    def ask(call):
        with pytest.raises(AskedError) as e:
            call()
        return e.value.args[0]

    return ask


REBALANCED = Multi(v0=-62.0, membrane={"rebalance_rest": True})
TRIALS = {"delays": [0.2], "amp": 75.0, "n_trials": 17, "workers": 2}
OWN = {
    "impedance": lambda: resonance.subthreshold_resonance_scan(
        Two(), workers=2, **SCAN
    ),
    "impedance, Multi": lambda: resonance.subthreshold_resonance_scan(
        REBALANCED, workers=2, **SCAN
    ),
    "sine thresholds": lambda: resonance.spike_resonance_scan(
        Multi(), workers=2
    ),
    "train thresholds": lambda: resonance.epsg_resonance_scan(Two(), workers=2),
    "best_frequency": lambda: resonance.best_frequency(
        resonance.soma_impedance,
        Two(),
        np.array([100.0, 200.0]),
        maximum=True,
        key=abs,  # runs in this process
        workers=2,
    ),
    "a curve": lambda: coincidence.coincident_threshold_curve(
        Two(), [0.0, 0.1], workers=2
    ),
    "a curve of a source": lambda: coincidence.coincident_threshold_curve(
        Two(), [0.0, 0.1], events=synaptic.PairSource(), workers=2
    ),
    "trials": lambda: coincidence.spike_probability(Two(), **TRIALS),
    "halving": lambda: threshold.halving_threshold(
        "EPSGpair", 2, 3, 10.0, 200.0, workers=2
    ),
    "batch": lambda: msoaxon.batch(
        somatic.rheobase_current, [Two(), REBALANCED], workers=2
    ),
    "batch, a partial": lambda: msoaxon.batch(
        functools.partial(measure.passive_response, n_grid=2001),
        [Two(), Two()],
        workers=2,
    ),
    "map_tasks": lambda: msoaxon.map_tasks(
        somatic.rheobase_current, [Two(), Two()], workers=2
    ),
}


@pytest.mark.parametrize("name", OWN)
def test_msoaxons_own_work_gets_one_thread(name, asked):
    assert asked(OWN[name]) is True


class MyCell(Two):
    """A cell class of the caller's: its code runs in the worker."""


class MyFloat(float):
    """A number of the caller's."""


def my_quantity(cell):
    return cell.v0


def my_response(cell, freq):
    return freq


def my_events(delay, amp):
    return (synaptic.Event(5.0, amp), synaptic.Event(5.0 + delay, amp))


@functools.wraps(somatic.rheobase_current)
def my_wrapper(cell, **kw):
    return somatic.rheobase_current(cell, **kw)


class SaysNumPy(np.float64):
    """A number of the caller's that gives NumPy as its module."""

    __module__ = "numpy"

    def __reduce__(self):
        return energy, (1,)


class NotOwn:
    """Runs a function of the caller's when a worker unpickles it."""

    def __reduce__(self):
        return energy, (1,)


CALLERS = {
    "map_tasks": lambda: msoaxon.map_tasks(energy, [1, 2], workers=2),
    "a builtin": lambda: msoaxon.map_tasks(abs, [1, 2], workers=2),
    "NumPy's": lambda: msoaxon.map_tasks(np.sum, [1, 2], workers=2),
    "batch": lambda: msoaxon.batch(my_quantity, [Two(), Two()], workers=2),
    "batch, a wrapper": lambda: msoaxon.batch(
        my_wrapper, [Two(), Two()], workers=2
    ),
    "batch, a partial": lambda: msoaxon.batch(
        functools.partial(my_quantity), [Two(), Two()], workers=2
    ),
    "a cell": lambda: msoaxon.map_tasks(
        somatic.rheobase_current, [Two(), MyCell()], workers=2
    ),
    "a number": lambda: msoaxon.map_tasks(
        somatic.rheobase_current, [Two(), MyFloat(3)], workers=2
    ),
    "an object": lambda: msoaxon.map_tasks(
        somatic.rheobase_current, [Two(), NotOwn()], workers=2
    ),
    "a number as NumPy's": lambda: msoaxon.map_tasks(
        somatic.rheobase_current, [Two(), SaysNumPy(3)], workers=2
    ),
    "in a dtype": lambda: msoaxon.map_tasks(
        somatic.rheobase_current,
        [Two(), np.zeros(1, np.dtype("f8", metadata={"a": energy}))],
        workers=2,
    ),
    "in a field's dtype": lambda: msoaxon.map_tasks(
        somatic.rheobase_current,
        [
            Two(),
            np.zeros(1, [("x", np.dtype("f8", metadata={"a": energy}))]),
        ],
        workers=2,
    ),
    "in an array": lambda: msoaxon.map_tasks(
        somatic.rheobase_current,
        [Two(), np.array([energy], dtype=object)],
        workers=2,
    ),
    "a tasks object": lambda: msoaxon.map_tasks(
        somatic.rheobase_current, range(2), workers=2
    ),
    "best_frequency": lambda: resonance.best_frequency(
        my_response, Two(), np.array([1.0, 2.0]), maximum=True, workers=2
    ),
    "events": lambda: coincidence.coincident_threshold_curve(
        Two(), [0.0, 0.1], events=my_events, workers=2
    ),
}


@pytest.mark.parametrize("name", CALLERS)
def test_what_may_run_a_callers_code_keeps_the_default(name, asked):
    assert asked(CALLERS[name]) is False


def test_a_part_of_a_batch_is_limited_for_msoaxons_own_work_only(
    asked, tmp_path
):
    """batch_part sends its tasks one at a time, to the same kind of pool."""
    cells = [Two(), REBALANCED]

    def part(quantity, name):
        folder = tmp_path / name
        return msoaxon.batch_part(quantity, cells, folder, 0, 1, workers=2)

    assert asked(lambda: part(somatic.rheobase_current, "own")) is True
    assert asked(lambda: part(my_quantity, "mine")) is False


def test_a_callers_wrapper_under_msoaxons_name_keeps_the_default(
    asked, monkeypatch
):
    """functools.wraps gives it the module and the name of msoaxon's."""
    monkeypatch.setattr(somatic, "rheobase_current", my_wrapper)
    cells = [Two(), Two()]
    assert not asked(
        lambda: msoaxon.batch(somatic.rheobase_current, cells, workers=2)
    )


def test_what_cannot_be_sent_is_left_to_the_pool(asked):
    """Its error is the pool's, as before; and the caller may still ask."""
    task = (Two(), lambda: 0)
    assert not asked(
        lambda: msoaxon.map_tasks(somatic.rheobase_current, [task, task], 2)
    )
    assert asked(
        lambda: msoaxon.map_tasks(energy, [1, 2], 2, one_blas_thread=True)
    )


def test_an_own_scan_runs_limited_and_gives_the_same_bits(monkeypatch):
    found = []
    real = _parallel.process_pool

    def pool(size, **kw):
        made = real(size, **kw)
        found.append(made.submit(seen))
        return made

    serial = resonance.subthreshold_resonance_scan(Two(), workers=1, **SCAN)
    monkeypatch.setattr(_parallel, "process_pool", pool)
    pooled = resonance.subthreshold_resonance_scan(Two(), workers=2, **SCAN)
    assert found and all(is_limited(f.result()) for f in found)
    for one, other in zip(serial, pooled, strict=True):
        assert np.array(one).tobytes() == np.array(other).tobytes()


def bits(value):
    """value with each number as its bytes: equal only if the same bits."""
    if dataclasses.is_dataclass(value):
        value = vars(value)
    if isinstance(value, dict):
        return {key: bits(held) for key, held in value.items()}
    if isinstance(value, list | tuple):
        return [bits(held) for held in value]
    if isinstance(value, np.ndarray | np.generic | float):
        array = np.asarray(value)
        return array.dtype.str, array.shape, array.tobytes()
    return value


# the same calls, the long one shortened
RUN = OWN | {
    "sine thresholds": lambda: resonance.spike_resonance_scan(
        Two(), freqs=(200.0, 300.0), n_fine=0, workers=2
    ),
}


@pytest.mark.parametrize("name", RUN)
def test_own_work_has_the_same_bits_with_one_thread_and_with_all(
    name, monkeypatch
):
    """As msoaxon runs it, and in workers that keep their threads."""
    asked = []
    real = _parallel.process_pool

    def pool(size, **kw):
        asked.append(kw)
        return real(size, **kw)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    limited = bits(RUN[name]())
    assert asked and all(kw == {"one_blas_thread": True} for kw in asked)
    del asked[:]
    monkeypatch.setattr(_parallel, "_only_own", lambda *sent: False)
    assert bits(RUN[name]()) == limited
    assert asked and not any(asked)
