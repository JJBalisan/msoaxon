"""Calculations in several threads: the caches and the warning filters."""

import threading
import types
import warnings
from concurrent import futures

import numpy as np
import pytest

from msoaxon import _common, _dispatch, _solve, coincidence, models, multi, two

WAIT = 30.0  # [s], for what must happen; a failure, not a hang, without it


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
        self.both.wait(WAIT)
        return iter(keys)


class Growing(dict):
    """A cache that another thread adds to between iter() and next()."""

    def __iter__(self):
        keys = super().__iter__()
        super().__setitem__(("new", len(self)), None)
        return keys


class Emptied(dict):
    """A cache that another thread clears before iter()."""

    def __iter__(self):
        self.clear()
        return super().__iter__()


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
    # both dropped the same one, so one too many at most, until the next
    assert size <= len(full) <= size + 1
    monkeypatch.setattr(module, cache, dict(full))
    use(2)
    assert len(getattr(module, cache)) == size


@pytest.mark.parametrize("kind", [Growing, Emptied])
@pytest.mark.parametrize("name", CACHES)
def test_a_cache_changed_while_evicting(name, kind, cheap, monkeypatch):
    module, cache, size, use = CACHES[name]
    monkeypatch.setattr(module, cache, {})
    want = use(0)
    old = kind({("old", i): None for i in range(size)})
    monkeypatch.setattr(module, cache, old)
    np.testing.assert_equal(use(0), want)


def test_a_cache_does_not_grow_while_threads_collide():
    """At every store, another thread evicts first and adds after."""

    class Collided(dict):
        def __iter__(self):
            keys = super().__iter__()
            self.pop(next(super().__iter__()))
            return keys

        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            super().__setitem__(("other", key), value)

    cache = Collided(dict.fromkeys(range(4)))
    for i in range(100):
        _solve.store(cache, 4, ("new", i), None)
        assert len(cache) <= 5


def test_an_unstable_rest_evicted_at_once_is_still_an_error(monkeypatch):
    monkeypatch.setattr(two, "_leading_eigenvalue", lambda *a: 1.0)
    monkeypatch.setattr(two, "_STABILITY", Crowded())
    with warnings.catch_warnings():
        warnings.simplefilter("error", _common.UnstableRestWarning)
        with pytest.raises(_common.UnstableRestWarning):
            _two_rest(0)


def _once_stored(then):
    """A cache that calls then() right after its first entry is stored."""
    calls = [then]

    class Interrupted(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if calls:
                calls.pop()()

    return Interrupted()


def test_a_verdict_stays_with_the_contents_it_is_for(cheap, monkeypatch):
    """Two membranes with one key, the second stored within the first."""

    def other():
        b = _in_thread("other", lambda: multi._unstable_rest(_mem(0, "b")))
        assert b.result(WAIT) == "b"

    monkeypatch.setattr(multi, "_STABILITY", _once_stored(other))
    for tag in ("a", "a", "b"):
        assert multi._unstable_rest(_mem(0, tag)) == tag


def test_an_interrupted_verdict_stays_with_its_contents(cheap, monkeypatch):
    """Ctrl-C right after the second membrane's verdict is stored."""

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(multi, "_STABILITY", {})
    assert multi._unstable_rest(_mem(0, "a")) == "a"
    cache = _once_stored(interrupt)
    cache.update(multi._STABILITY)
    monkeypatch.setattr(multi, "_STABILITY", cache)
    with pytest.raises(KeyboardInterrupt):
        multi._unstable_rest(_mem(0, "b"))
    for tag in ("a", "b"):
        assert multi._unstable_rest(_mem(0, tag)) == tag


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
def test_equal_calibrations_in_step_both_warn(action, unstable):
    """Each run of one waits for the same run of the other."""
    both = threading.Barrier(2)
    unstable.update(a=lambda: both.wait(WAIT), b=lambda: both.wait(WAIT))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter(action, _common.UnstableRestWarning)
        for run in [_in_thread(name, _calibrate) for name in "ab"]:
            run.result(WAIT)
    assert len(record) == 2


def test_a_calibration_keeps_the_record_of_shown_warnings(unstable):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("default", _common.UnstableRestWarning)
        for _ in range(2):
            _dispatch.warn_again("two", 3, -60.0, 1, {})
            _calibrate()
    names = [w.filename for w in record]
    assert names == [_dispatch.__file__] * 3  # a run's, two calibrations'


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
