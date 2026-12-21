"""Calculations in several threads: the caches and the warning filters."""

import contextlib
import threading
import types
import warnings
from concurrent import futures

import numpy as np
import pytest

from msoaxon import _common, _dispatch, _solve, coincidence, models, multi, two

WAIT = 30.0  # [s], for what must happen; a failure, not a hang, without it
PAUSE = 0.3  # [s], for what the old code did and a lock now holds up


class Crowded(dict):
    """A cache whose stored entry another thread evicts at once."""

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        del self[key]


class Contested(dict):
    """A cache in which two threads pick the oldest entry together."""

    def __init__(self, *args):
        super().__init__(*args)
        self.both = threading.Barrier(2)

    def __iter__(self):
        keys = list(self.keys())
        # broken if the other thread is kept out
        with contextlib.suppress(threading.BrokenBarrierError):
            self.both.wait(PAUSE)
        return iter(keys)


def _height(i):
    return coincidence.axon_spike_height(models.Two(v0=-68.0 + i))


def _two_rest(i):
    P = two.get_params(-68.0 + i, 3, 1, "active-full")
    return two._warn_if_unstable(P, None, 3, -68.0 + i)


def _mem(i, tag="same"):
    key = (-68.0 + i, 0, 0, 0, True, 0, -68.0)
    return types.SimpleNamespace(key=key, morph_key=(), tag=tag)


def _multi_rest(i):
    return multi._unstable_rest(_mem(i))


def _jac(i):
    mem = types.SimpleNamespace(blocks=8 + i)
    return multi.jac_sparsity(multi.LUMPED, mem).shape


def _quiet(i):
    y0 = np.array([float(i)])
    return _solve._quiet_prefix(None, "key", 1.0, y0, 1e-3, 1e-3, 1.0, None)


# the cache, how many entries it takes, and a use of it that stores one
CACHES = {
    "heights": (coincidence, "_HEIGHTS", 256, _height),
    "two": (two, "_STABILITY", 64, _two_rest),
    "multi": (multi, "_STABILITY", 64, _multi_rest),
    "jac": (multi, "_M_JAC", 64, _jac),
    "quiet": (_solve, "_QUIET_CACHE", 64, _quiet),
}


@pytest.fixture
def cheap(monkeypatch):
    """Puts made-up values in place of what the caches keep."""
    t = np.zeros(2)
    x = np.array([[0.0, 0.0], [1.0, 31.0]])
    monkeypatch.setattr(coincidence, "threshold", lambda *a, **k: 10.0)
    monkeypatch.setattr(_dispatch, "run_model", lambda *a, **k: (t, x))
    monkeypatch.setattr(two, "_leading_eigenvalue", lambda *a: -1.0)
    monkeypatch.setattr(multi, "_instability", lambda mem, *a: mem.tag)
    monkeypatch.setattr(multi, "_contents", lambda mem, jac: (mem.tag,))
    monkeypatch.setattr(multi, "_STABILITY_OF", {})
    monkeypatch.setattr(_solve, "_segment", lambda *a: (t, x, None))


@pytest.mark.parametrize("name", CACHES)
def test_an_entry_evicted_at_once_is_still_returned(name, cheap, monkeypatch):
    module, cache, _, use = CACHES[name]
    monkeypatch.setattr(module, cache, {})
    want = use(0)
    monkeypatch.setattr(module, cache, Crowded())
    np.testing.assert_equal(use(0), want)


@pytest.mark.parametrize("name", CACHES)
def test_two_threads_evict_at_once(name, cheap, monkeypatch):
    module, cache, size, use = CACHES[name]
    monkeypatch.setattr(module, cache, {})
    want = [use(i) for i in range(2)]
    full = Contested({("old", i): None for i in range(size)})
    monkeypatch.setattr(module, cache, full)
    with futures.ThreadPoolExecutor(2) as pool:
        runs = [pool.submit(use, i) for i in range(2)]
        got = [run.result(WAIT) for run in runs]
    np.testing.assert_equal(got, want)
    assert len(full) == size


def test_an_unstable_rest_evicted_at_once_is_still_an_error(monkeypatch):
    monkeypatch.setattr(two, "_leading_eigenvalue", lambda *a: 1.0)
    monkeypatch.setattr(two, "_STABILITY", Crowded())
    with warnings.catch_warnings():
        warnings.simplefilter("error", _common.UnstableRestWarning)
        with pytest.raises(_common.UnstableRestWarning):
            _two_rest(0)


def test_a_verdict_stays_with_the_contents_it_is_for(cheap, monkeypatch):
    """Two membranes with one key, the second stored within the first."""
    others = []

    class Interrupted(dict):
        def __setitem__(self, key, value):
            if not others:
                others.append(
                    threading.Thread(
                        target=multi._unstable_rest, args=(_mem(0, "b"),)
                    )
                )
                others[0].start()
                others[0].join(PAUSE)
            super().__setitem__(key, value)

    monkeypatch.setattr(multi, "_STABILITY", {})
    monkeypatch.setattr(multi, "_STABILITY_OF", Interrupted())
    assert multi._unstable_rest(_mem(0, "a")) == "a"
    others[0].join(WAIT)
    assert multi._unstable_rest(_mem(0, "a")) == "a"
    assert multi._unstable_rest(_mem(0, "b")) == "b"


@pytest.fixture
def unstable(monkeypatch):
    """Makes every two_cpt rest unstable, and threshold() one warning.

    Returns a dict of what a thread, by name, does within its searches'
    threshold(); the threshold falls through 100 nS at gNa2 300.
    """
    hooks = {}

    def threshold(model, delay, node, v0, *, model_kw, **kw):
        name = threading.current_thread().name.partition("_")[0]
        hooks.get(name, lambda: None)()
        _dispatch.warn_again(model, node, v0, 1, model_kw)
        return 100.0 * (model_kw["gNa2"] / 300.0) ** -1.5

    monkeypatch.setattr(two, "_leading_eigenvalue", lambda *a: 1.0)
    monkeypatch.setattr(two, "_STABILITY", {})
    monkeypatch.setattr(coincidence, "threshold", threshold)
    return hooks


def _calibrate():
    return coincidence.calibrated_gna2(100.0, models.Two(), bracket=(1.0, 1e4))


def _in_thread(name, call):
    """Starts call() in a thread of that name; returns its Future."""
    pool = futures.ThreadPoolExecutor(1, thread_name_prefix=name)
    done = pool.submit(call)
    pool.shutdown(wait=False)
    return done


def test_a_calibration_leaves_other_threads_their_warnings(unstable):
    """The other thread's run falls in the middle of the search."""
    seen = []

    def other():
        P = two.get_params(-68.0, 3, 1, "active-full")
        with pytest.raises(_common.UnstableRestWarning):
            two._warn_if_unstable(P, None, 3, -68.0)
        seen.append(True)

    def once():
        if not seen:
            _in_thread("other", other).result(WAIT)

    unstable["search"] = once
    with warnings.catch_warnings():
        warnings.simplefilter("error", _common.UnstableRestWarning)
        with pytest.raises(_common.UnstableRestWarning):  # its last run's
            _in_thread("search", _calibrate).result(WAIT)
    assert seen == [True]


@pytest.mark.parametrize("action", ["always", "error"])
def test_overlapping_calibrations_leave_the_filters(action, unstable):
    """The first to begin is the first to end."""
    a_began, b_began, a_ended = (threading.Event() for _ in range(3))

    def in_a():
        a_began.set()
        assert b_began.wait(WAIT)

    def in_b():
        b_began.set()
        assert a_ended.wait(WAIT)

    unstable.update(a=in_a, b=in_b)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter(action, _common.UnstableRestWarning)
        before = list(warnings.filters)
        a = _in_thread("a", _calibrate)
        assert a_began.wait(WAIT)
        b = _in_thread("b", _calibrate)
        errors = [a.exception(WAIT)]
        a_ended.set()
        errors.append(b.exception(WAIT))
        assert list(warnings.filters) == before
    if action == "error":
        assert [type(e) for e in errors] == [_common.UnstableRestWarning] * 2
    else:
        assert errors == [None, None]
        assert len(record) == 2  # each one's last run


@pytest.mark.parametrize("action", ["always", "default", "once", "module"])
def test_each_calibration_warns_once(action, unstable):
    """At its last run, whatever the same line has warned of before."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter(action, _common.UnstableRestWarning)
        for n in (1, 2, 3):
            _calibrate()
            assert len(record) == n


def test_a_failed_calibration_ends_its_silence(unstable):
    with pytest.raises(ValueError, match="already at or below"):
        coincidence.calibrated_gna2(100.0, models.Two(), bracket=(1e3, 1e4))
    with pytest.warns(_common.UnstableRestWarning):
        _dispatch.warn_again("two", 3, -68.0, 1, {})
