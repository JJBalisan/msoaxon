"""Ctrl-C stops a native call before its end (#349).

Rust runs with the GIL released, and only Python code calls a signal's
handler, so a native call has to ask for signals itself. A run that does not
ask calls the handler once, after its end. Each test therefore lets the
handler raise at its third call: no time limit, so a slow machine passes too.
"""

import _thread
import contextlib
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import msoaxon
from msoaxon import _fast, _solve, coincidence, somatic, synaptic, threshold

pytestmark = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)

# steps short enough that each call below takes seconds
TINY = {"max_step": 0.0005}


@pytest.fixture(autouse=True)
def _native(monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", "native")
    monkeypatch.setitem(_fast._STATE, "warned_native", True)


@contextlib.contextmanager
def ctrl_c(error=KeyboardInterrupt):
    """Sends SIGINT again and again; its handler raises at the third call."""
    calls, over = [], threading.Event()

    def handler(signum, frame):  # noqa: ARG001
        calls.append(time.perf_counter())
        if len(calls) == 3 and not over.is_set():
            over.set()
            raise error

    def press():
        while not over.wait(0.05):
            _thread.interrupt_main()

    old = signal.signal(signal.SIGINT, handler)
    thread = threading.Thread(target=press)
    thread.start()
    try:
        yield
    finally:
        over.set()
        thread.join()
        signal.signal(signal.SIGINT, old)


def step(cell, start, t_end, **kw):
    return msoaxon.run(cell, "step", start, t_end, 3000.0, t_end, **kw)


CALLS = {
    "run": lambda: step(msoaxon.Two(), 5.0, 20000.0, max_step=0.01),
    "quiet prefix": lambda: step(
        msoaxon.Two(), 20000.0, 20001.0, max_step=0.01
    ),
    "search": lambda: somatic.rheobase("multi", model_kw=TINY),
    "halving": lambda: threshold.halving_threshold(
        "EPSGpair", 1, 3, 10.0, 200.0, zoom=1e-9, workers=1, model_kw=TINY
    ),
    "delay search": lambda: coincidence.window(
        "multi", 0.2, model_kw=TINY, threshold0=50.0
    ),
    "pair trials": lambda: coincidence.probability_trials(
        "multi", [0.1], 50.0, 20, model_kw=TINY, workers=1
    ),
    "event trials": lambda: coincidence.trial_spikes(
        "multi",
        [(synaptic.Event(5.0, 1, 40.0),)] * 20,
        model_kw=TINY,
        workers=1,
    ),
    "batch": lambda: msoaxon.batch(
        step,
        [msoaxon.Two()],
        start=5.0,
        t_end=20000.0,
        workers=1,
        max_step=0.01,
    ),
}


@pytest.mark.parametrize("call", CALLS)
def test_ctrl_c_stops_a_native_call(call):
    with pytest.raises(KeyboardInterrupt), ctrl_c():
        CALLS[call]()


def test_the_next_call_is_as_if_nothing_had_stopped():
    cell = msoaxon.Multi()
    before = step(cell, 5.0, 30.0)
    rheobase = somatic.rheobase_current(cell)
    for call in ("run", "search"):
        with pytest.raises(KeyboardInterrupt), ctrl_c():
            CALLS[call]()
    for got, want in zip(step(cell, 5.0, 30.0), before, strict=True):
        np.testing.assert_array_equal(got, want)
    assert somatic.rheobase_current(cell) == rheobase


def test_a_stopped_quiet_prefix_is_not_cached():
    _solve.clear_quiet_cache()
    with pytest.raises(KeyboardInterrupt), ctrl_c():
        CALLS["quiet prefix"]()
    assert _solve.quiet_cache_len() == 0


def test_the_handlers_own_error_comes_through():
    class HandlerError(Exception):
        pass

    with pytest.raises(HandlerError), ctrl_c(HandlerError):
        CALLS["run"]()


def test_waiting_for_a_running_integrator_does_not_lock_up():
    # the run needs the GIL to ask for signals, so whoever waits for the run
    # must not hold it
    code = """
        import threading
        import numpy as np
        from msoaxon import _common, _fast, synaptic, two

        params = two.get_params(-68.0, 3, 1, "active-full")
        s = _common.stimulus("none", 0, 0, 0, 1.0, synaptic.SynParams())
        it = _fast._build_two("none", s, params).integrator()
        y0 = np.full(11, 0.5)
        y0[:2] = -68.0
        done = threading.Event()

        def wait():
            while not done.is_set():
                it.nnz

        thread = threading.Thread(target=wait)
        thread.start()
        it.run_segments(y0, [0.0, 5000.0], 1e-6, 1e-6, 0.01)
        done.set()
        thread.join()
    """
    subprocess.run(
        [sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)],
        check=True,
        timeout=60,
    )
