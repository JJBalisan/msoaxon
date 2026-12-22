"""The arrays the Rust binding returns: their layout, and short memory (#265).

numpy takes the binding's vectors over, so a result needs no copy on its way
to Python. One copy only trims spare capacity, and is skipped when it does not
fit. The copy that is needed (the quiet prefix: its cache keeps the original)
raises MemoryError when it does not fit; it used to panic. So does a run whose
own steps do not fit; that used to end the process.
"""

import ctypes
import sys

import numpy as np
import pytest

from msoaxon import (
    Event,
    Multi,
    _common,
    _fast,
    _parallel,
    coincidence,
    multi,
    synaptic,
    two,
)

pytestmark = [pytest.mark.usefixtures("fresh_quiet_cache")]

TOLS = (1e-6, 1e-6, np.inf)  # rtol, atol, max_step
EDGES = [0.0, 5.0, 5.1, 8.0]


def _multi_rhs():
    """Returns an EPSG pair's MultiRhs and its state at rest."""
    syn = synaptic.SynParams(t_end=8.0)
    stim = _common.stimulus("EPSGpair", 5.0, 5.1, 90.0, 8.0, syn)
    mem = multi.membrane(-68.0)
    args = ("EPSGpair", stim, 1, (True,) * 6, mem, multi.LUMPED)
    return _fast._build(*args), multi.initial_state(multi.LUMPED, mem, -68.0)


def _check(a, shape):
    """Holds an array to what numpy's own C-ordered float64 arrays are."""
    assert type(a) is np.ndarray
    assert a.dtype == np.float64 and a.dtype.isnative
    assert a.shape == shape
    assert a.flags.c_contiguous and a.flags.aligned
    like = np.zeros(shape)
    assert a.strides == like.strides or not a.size  # no rows, no stride
    assert a.flags.f_contiguous == like.flags.f_contiguous
    assert a.flags.writeable
    if a.size:
        a[...] = a + 1  # really writable


@pytest.mark.parametrize("edges", [EDGES[:2], EDGES])
def test_run_segments_arrays(edges):
    rhs, y0 = _multi_rhs()
    t, y, stopped = rhs.integrator().run_segments(y0, edges, *TOLS)
    assert stopped is False
    assert t[0] == 0 and t[-1] == edges[-1]
    np.testing.assert_array_equal(y[0], y0)
    _check(t, (len(t),))
    _check(y, (len(t), len(y0)))


def test_quiet_prefix_arrays_are_the_callers_own():
    rhs, y0 = _multi_rhs()
    it = rhs.integrator()
    first = it.quiet_prefix(b"key", y0, 5.0, *TOLS)
    t, y = first[0].copy(), first[1].copy()
    _check(first[0], (len(t),))  # these write into the arrays
    _check(first[1], (len(t), len(y0)))
    again = it.quiet_prefix(b"key", y0, 5.0, *TOLS)
    assert _fast._ext.quiet_cache_len() == 1
    np.testing.assert_array_equal(again[0], t)
    np.testing.assert_array_equal(again[1], y)


def test_rhs_arrays():
    rhs, y0 = _multi_rhs()
    _check(rhs(5.05, y0), y0.shape)


def test_two_cpt_arrays(monkeypatch):
    built = []
    real = _fast._ext.TwoCptRhs

    def keep(*args, **kwargs):
        built.append(real(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(_fast._ext, "TwoCptRhs", keep)
    args = ("step", 1, 3, 100, 3, "active-full", 3, -68.0, 1)
    _, x = two.two_cpt(*args)
    _check(built[0](0.0, x[0]), x[0].shape)


@pytest.mark.parametrize(("amp", "n_spikes"), [(0.0, 0), (6000.0, 1)])
def test_find_spikes_arrays(amp, n_spikes):
    t, x = multi.mso_axon("step", 1, 9, amp, 3, "active-full", 9, -68.0, 1)
    n = multi.LUMPED.n
    sites, _, times = _fast._ext.find_spikes(t, x, n, [2, 3], 2, 0, 60.0, 0.6)
    assert len(sites) >= n_spikes and bool(sites) == bool(n_spikes)
    _check(times, (len(sites), n))


@pytest.mark.parametrize("n_x", [0, 7])
def test_cubic_spline_arrays(n_x):
    t = np.linspace(0, 1, 9)
    got = _fast._ext.cubic_spline(t, t**3, np.linspace(0, 1, n_x), [0, 1])
    assert len(got) == 2
    for a in got:
        _check(a, (n_x,))


class _Limits(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION, the fields not used as bytes."""

    _fields_ = (
        ("times", ctypes.c_int64 * 2),
        ("flags", ctypes.c_uint32),
        ("rest", ctypes.c_size_t * 4),
        ("classes", ctypes.c_uint32 * 2),
        ("io", ctypes.c_uint64 * 6),
        ("process_memory", ctypes.c_size_t),
        ("other", ctypes.c_size_t * 3),
    )


def _cap_own_memory(extra):
    """Lets this process commit `extra` bytes more, and no other process less.

    By a Windows job object that holds this process alone.
    """
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = ctypes.c_void_p
    k32.GetCurrentProcess.restype = k32.CreateJobObjectW.restype = handle
    k32.CreateJobObjectW.argtypes = (handle, handle)
    k32.K32GetProcessMemoryInfo.argtypes = (handle, handle, ctypes.c_uint32)
    k32.SetInformationJobObject.argtypes = (
        handle,
        ctypes.c_int,
        handle,
        ctypes.c_uint32,
    )
    k32.AssignProcessToJobObject.argtypes = (handle, handle)
    me = k32.GetCurrentProcess()
    # PROCESS_MEMORY_COUNTERS: cb and the fault count, then 8 sizes, the
    # seventh of them PagefileUsage, this process's commit
    counters = (ctypes.c_size_t * 9)(ctypes.sizeof(ctypes.c_size_t * 9))
    size = ctypes.sizeof(counters)
    assert k32.K32GetProcessMemoryInfo(me, counters, size)
    limits = _Limits(flags=0x100)  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process_memory = counters[7] + extra
    job = k32.CreateJobObjectW(None, None)
    size = ctypes.sizeof(limits)
    ok = k32.SetInformationJobObject(job, 9, ctypes.byref(limits), size)
    assert ok, ctypes.get_last_error()
    assert k32.AssignProcessToJobObject(job, me), ctypes.get_last_error()


def _prefixes_under_a_cap():
    """Takes 10 copies of a 24 MB prefix with room for one and a half."""
    rhs, y0 = _multi_rhs()
    it = rhs.integrator()
    tols = (1e-6, 1e-6, 5e-4)  # at least 10,000 steps in 5 ms
    size = it.quiet_prefix(b"key", y0, 5.0, *tols)[1].nbytes
    assert size > 20e6
    _cap_own_memory(size * 3 // 2)
    kept = [it.quiet_prefix(b"key", y0, 5.0, *tols)]
    try:
        for _ in range(9):
            kept.append(it.quiet_prefix(b"key", y0, 5.0, *tols))
    except MemoryError as e:
        e.add_note(f"after {len(kept)}")
        raise
    return len(kept)


@pytest.mark.skipif(sys.platform != "win32", reason="caps by a job object")
def test_short_memory_is_a_memory_error_also_from_a_pool():
    # before #265: a pyo3 PanicException, which a pool worker cannot pickle
    with _parallel.process_pool(1) as pool:
        future = pool.submit(_prefixes_under_a_cap)
        with pytest.raises(MemoryError, match="MiB for an array of") as e:
            future.result(timeout=120)
    assert e.value.__notes__ == ["after 1"]


def _a_trial_under_a_cap():
    """Asks for one yes or no whose run holds about 100 MB, with room for 48."""

    def decide(max_step):
        trials = [(Event(0.0, g=0.0),)]
        return coincidence.spiking_trials(
            Multi(), trials, workers=1, max_step=max_step
        )

    want = decide(0.01)  # and what is allocated once is there
    _cap_own_memory(48 * 2**20)
    try:
        decide(5e-4)  # at least 40,000 steps
    except MemoryError as e:
        e.add_note(f"the next one is right: {(decide(0.01) == want).all()}")
        raise


@pytest.mark.skipif(sys.platform != "win32", reason="caps by a job object")
def test_a_run_that_does_not_fit_is_a_memory_error():
    with _parallel.process_pool(1) as pool:
        future = pool.submit(_a_trial_under_a_cap)
        with pytest.raises(MemoryError, match="MiB for an array of") as e:
            future.result(timeout=120)
    assert e.value.__notes__ == ["the next one is right: True"]
