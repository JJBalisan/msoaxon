"""Ctrl-C stops a native call before its end (#349).

Rust runs with the GIL released, and only Python code calls a signal's
handler, so a native call has to ask for signals itself. A run that does not
ask calls the handler once, after its end. Each test therefore lets the
handler raise at its third call: no time limit, so a slow machine passes too.
"""

import _thread
import contextlib
import functools
import math
import signal
import sys
import textwrap
import threading
import time

import msoaxon_core
import numpy as np
import own_group
import pytest

import msoaxon
from msoaxon import (
    _bisect,
    _checks,
    _dispatch,
    _solve,
    coincidence,
    models,
    resonance,
    somatic,
    synaptic,
    threshold,
)

# steps short enough that each call below takes seconds
TINY = {"max_step": 0.0005}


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
    "search": lambda: somatic.rheobase_current(
        models._Resolved("multi", -68.0, 3, TINY)
    ),
    "train search": lambda: resonance.epsg_train_threshold_conductance(
        msoaxon.Multi(), 430.0, **TINY
    ),
    "halving": lambda: threshold.halving_threshold(
        "EPSGpair", 1, 3, 10.0, 200.0, zoom=1e-9, workers=1, model_kw=TINY
    ),
    "delay search": lambda: coincidence.coincidence_window(
        msoaxon.Multi(), 0.2, threshold=50.0, **TINY
    ),
    "pair trials": lambda: coincidence.spike_probability(
        msoaxon.Multi(), [0.1], 50.0, n_trials=20, workers=1, **TINY
    ),
    "event trials": lambda: coincidence.spiking_trials(
        msoaxon.Multi(),
        [(synaptic.Event(5.0, 1, 40.0),)] * 20,
        workers=1,
        **TINY,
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


class MarkedError(RuntimeError):
    """A caller's error with the marks of the solver's (_fast._solver)."""

    from_solver = True
    search = None
    amplitude = 1.0


class UnreadableError(RuntimeError):
    """A caller's error whose attributes cannot be read or set."""

    @property
    def from_solver(self):
        raise LookupError("not to be read")

    search = amplitude = from_solver


def _source(delay, amp):
    return (synaptic.Event(5.0, g=amp), synaptic.Event(5.0 + delay, g=amp))


FOREIGN = {
    name: CALLS[name]
    for name in (
        *("run", "quiet prefix", "search", "train search", "halving"),
        *("delay search", "pair trials", "event trials"),
    )
} | {
    "search in Python": lambda: coincidence.coincident_threshold(
        msoaxon.Multi(), events=_source, **TINY
    ),
    "search with no ceiling": lambda: somatic.rheobase_current(
        msoaxon.Multi(), ceiling=np.inf, **TINY
    ),
}


@pytest.mark.parametrize("kind", [MarkedError, UnreadableError])
@pytest.mark.parametrize("call", FOREIGN)
def test_a_callers_runtime_error_comes_back_as_the_same_object(call, kind):
    """No attribute of it decides whose it is: its type does (#343)."""
    error = kind("unrelated")
    with pytest.raises(kind) as caught, ctrl_c(error):
        FOREIGN[call]()
    assert caught.value is error
    assert vars(error) == {}
    assert error.__cause__ is None


@pytest.mark.parametrize("kind", [MarkedError, UnreadableError])
@pytest.mark.parametrize("call", ["run", "search"])
def test_batch_gets_a_callers_runtime_error_as_the_same_object(call, kind):
    error, seen = kind("unrelated"), []

    def quantity(cell):  # noqa: ARG001
        try:
            FOREIGN[call]()
        except Exception as e:
            seen.append(e)
            raise

    with ctrl_c(error):
        (row,) = msoaxon.batch(quantity, [msoaxon.Two()], workers=1)
    assert len(seen) == 1
    assert seen[0] is error
    assert row["error"] == f"{kind.__name__}: unrelated"


def test_a_run_takes_no_plain_error_for_the_solvers():
    """The mark alone is not enough: the extension's type decides."""
    error = RuntimeError("unrelated")
    error.from_solver = True
    with pytest.raises(RuntimeError) as caught, ctrl_c(error):
        CALLS["run"]()
    assert caught.value is error


@pytest.mark.parametrize("base", [RuntimeError, ValueError])
def test_a_callers_error_is_not_even_printed(base):
    class MuteError(base):
        def __str__(self):
            raise LookupError("not to be printed")

    error = MuteError()
    with pytest.raises(MuteError) as caught, ctrl_c(error):
        CALLS["run"]()
    assert caught.value is error


class ReadOnlyError(msoaxon_core.SolverError):
    @property
    def from_solver(self):
        raise LookupError("not to be read")


class NoisyDict(dict):
    def get(self, *args):  # noqa: ARG002
        raise LookupError("not to be called")


def _with_a_noisy_dict():
    error = msoaxon_core.SolverError("caller")
    error.__dict__ = NoisyDict()
    return error


# errors of a caller that look like the extension's own
LOOKALIKES = {
    "SolverError": lambda: msoaxon_core.SolverError("caller"),
    "its text": lambda: msoaxon_core.SolverError(
        "integration failed on [5.0, 6.0]: diffsol: caller"
    ),
    "SolverBuildError": lambda: msoaxon_core.SolverBuildError("caller"),
    "a subclass": lambda: type("CallerError", (msoaxon_core.SolverError,), {})(
        "caller"
    ),
    "a subclass of the build's": lambda: type(
        "CallerError", (msoaxon_core.SolverBuildError,), {}
    )("caller"),
    "read-only mark": lambda: ReadOnlyError("caller"),
    "noisy dict": _with_a_noisy_dict,
    "too short": lambda: ValueError("max_step is too short to step at caller"),
    "scan": lambda: TypeError("scan failed in caller"),
}


@pytest.mark.parametrize("look", LOOKALIKES)
@pytest.mark.parametrize("call", FOREIGN)
def test_a_handlers_error_is_never_taken_for_the_solvers(call, look):
    """Rust marks what it makes; what a handler raised it hands on (#343)."""
    error = LOOKALIKES[look]()
    with pytest.raises(type(error)) as caught, ctrl_c(error):
        FOREIGN[call]()
    assert caught.value is error
    assert vars(error) == {}
    assert error.__cause__ is None


@contextlib.contextmanager
def raised_as_begins(method, error):
    """A signal's handler raises `error` as the extension's `method` begins."""
    hits = []

    def handler(signum, frame):  # noqa: ARG001
        raise error

    def hook(frame, event, arg):  # noqa: ARG001
        if event == "c_call" and arg.__name__ == method and not hits:
            hits.append(method)
            _thread.interrupt_main()

    old, profile = signal.signal(signal.SIGINT, handler), sys.getprofile()
    sys.setprofile(hook)
    try:
        yield
    finally:
        sys.setprofile(profile)
        signal.signal(signal.SIGINT, old)
    assert hits == [method]


SILENT = msoaxon.Two(model_type="active-H", node=9)
METHODS = {  # the method, and after a comma which call of it
    "integrator": lambda: coincidence.coincident_threshold(
        SILENT, ceiling=np.inf
    ),
    "quiet_prefix": lambda: coincidence.coincident_threshold(
        SILENT, ceiling=np.inf
    ),
    "smallest_crossing": lambda: coincidence.coincident_threshold(
        SILENT, ceiling=np.inf
    ),
    "smallest_crossing, scan": (
        lambda: resonance.epsg_train_threshold_conductance(SILENT, 300.0)
    ),
    "decide_segments": lambda: coincidence.coincident_threshold(
        SILENT, ceiling=np.inf, events=_source
    ),
    "run_segments": lambda: step(SILENT, 5.0, 20.0),
    "halving": lambda: threshold.halving_threshold(
        "EPSGpair", 1, 3, 10.0, 200.0, workers=1
    ),
    "delay_crossing": lambda: coincidence.coincidence_window(
        msoaxon.Two(), 0.2, threshold=50.0
    ),
    "pair_trials": lambda: coincidence.spike_probability(
        SILENT, [0.1], 50.0, n_trials=2, workers=1
    ),
    "event_trials": lambda: coincidence.spiking_trials(
        SILENT, [(synaptic.Event(5.0, 1, 40.0),)], workers=1
    ),
    # the searches over a function in Python
    "smallest_crossing, of a function": (
        lambda: coincidence.coincident_threshold(
            SILENT, ceiling=np.inf, events=_source
        )
    ),
    # after the solver's failure that ends the search in Rust
    "lowest_crossing": lambda: resonance.epsg_train_threshold_conductance(
        SILENT, 300.0, ceiling=np.inf
    ),
    "crossing": lambda: coincidence.coincidence_window_edges(
        msoaxon.Two(), 0.2, events=_source
    ),
    "smallest_firing": lambda: _bisect.smallest_firing(
        _fires, 100.0, np.inf, 0.1
    ),
    "halving, of a function": lambda: threshold._search(
        lambda *a: _fires(a[3]), "step", 1, 10.0, 4096.0, 1.0, 0.0
    ),
}


def _fires(amp):
    return _dispatch.spikes(SILENT, "step", 5.0, 10.0, amp, 12.0, factor=10.0)


@pytest.mark.parametrize("look", LOOKALIKES)
@pytest.mark.parametrize("method", METHODS)
def test_an_error_as_a_call_of_rust_begins_is_the_callers(method, look):
    """A search with no ceiling took it for its end and returned inf."""
    error, name = LOOKALIKES[look](), method.partition(",")[0]
    with pytest.raises(type(error)) as caught, raised_as_begins(name, error):
        METHODS[method]()
    assert caught.value is error
    assert vars(error) == {}
    assert error.__cause__ is None


def test_a_solver_failure_raised_again_is_the_callers():
    """The one inside a public error has no mark left that would claim it."""
    with pytest.raises(RuntimeError) as failed:
        msoaxon.run(msoaxon.Two(), "step", 5.0, 10.0, 1e30, 12.0)
    error = failed.value.__cause__
    assert type(error) is msoaxon_core.SolverError
    with (
        pytest.raises(RuntimeError) as caught,
        raised_as_begins("smallest_crossing", error),
    ):
        METHODS["smallest_crossing"]()
    assert caught.value is error


def test_a_failure_raised_again_does_not_end_the_check_of_the_axon():
    """The search returned inf: it took it for a failure of the extra run."""
    with pytest.raises(RuntimeError) as failed:
        msoaxon.run(msoaxon.Two(), "step", 5.0, 10.0, 1e30, 12.0)
    error = failed.value
    with (
        pytest.raises(RuntimeError) as caught,
        raised_as_begins("run_segments", error),
    ):
        coincidence.coincident_threshold(msoaxon.Multi(), input_node=4)
    assert caught.value is error


def test_a_run_too_short_raised_again_is_the_callers():
    with pytest.raises(ValueError, match="too short for a run") as failed:
        msoaxon.run(msoaxon.Multi(), "step", 0.0, 10.0, 100.0, 1e-20)
    error = failed.value.__cause__
    with (
        pytest.raises(ValueError, match="too short to step") as caught,
        raised_as_begins("run_segments", error),
    ):
        METHODS["run_segments"]()
    assert caught.value is error


# --- #646: an error of msoaxon's own kind that a handler raises -------------

GNA2 = {"rel_tol": 1e-2, "samples": 3, "bracket": (20.0, 400.0)}


def _saved(call):
    """The error of an earlier call, and every error inside it."""
    with pytest.raises(Exception) as failed:  # noqa: PT011
        call()
    chain, error = [], failed.value
    while error is not None:
        chain.append(error)
        error = error.__cause__ or error.__context__
    return chain


def _state(error):
    return dict(vars(error)), error.args, error.__cause__


@pytest.mark.parametrize("depth", [0, 1])
@pytest.mark.parametrize(
    "method", ["smallest_crossing", "lowest_crossing", "crossing"]
)
def test_a_saved_solver_error_does_not_end_a_search(method, depth):
    """Case 1: it has the solver's mark, and inside it an old search's."""
    error = _saved(lambda: somatic.rheobase_current(SILENT, ceiling=1e40))[
        depth
    ]
    assert vars(error)["from_solver"] is True
    before = _state(error)
    with (
        pytest.raises(RuntimeError) as caught,
        raised_as_begins(method, error),
    ):
        METHODS[method]()
    assert caught.value is error
    assert _state(error) == before


def _calibrate(raise_at, error):
    """calibrated_gna2; a handler raises `error` at that search of its."""
    hits = []

    def handler(signum, frame):  # noqa: ARG001
        raise error

    def hook(frame, event, arg):  # noqa: ARG001
        if event == "c_call" and arg.__name__ == "smallest_crossing":
            hits.append(1)
            if len(hits) == raise_at:
                _thread.interrupt_main()

    old, profile = signal.signal(signal.SIGINT, handler), sys.getprofile()
    sys.setprofile(hook)
    try:
        coincidence.calibrated_gna2(msoaxon.Two(node=5), 45.0, **GNA2)
    finally:
        sys.setprofile(profile)
        signal.signal(signal.SIGINT, old)
    return len(hits)


@pytest.mark.parametrize("which", ["the first sample", "the last run"])
def test_a_saved_fires_without_input_is_no_threshold_of_zero(which):
    """Case 2: calibrated_gna2 read it as a cell that fires with no input."""
    error = msoaxon.FiresWithoutInputError("saved from an earlier search")
    searches = _calibrate(0, error)  # no signal: how many searches it makes
    assert searches > 3
    with pytest.raises(msoaxon.FiresWithoutInputError) as caught:
        _calibrate(1 if which == "the first sample" else searches, error)
    assert caught.value is error
    assert _state(error) == ({}, ("saved from an earlier search",), None)


def test_a_saved_fires_without_input_gets_no_other_text():
    """The searches put their call into the text of their own (#646)."""
    error = msoaxon.FiresWithoutInputError("saved from an earlier search")
    with (
        pytest.raises(msoaxon.FiresWithoutInputError) as caught,
        raised_as_begins("smallest_crossing", error),
    ):
        somatic.rheobase_current(SILENT, ceiling=np.inf)
    assert caught.value is error
    assert _state(error) == ({}, ("saved from an earlier search",), None)


@pytest.mark.parametrize("kind", [ValueError, TypeError])
@pytest.mark.parametrize(
    "text", ["ceiling must be mine", "rel_tol needs a word from me"]
)
def test_a_handlers_text_about_an_argument_gets_no_function(kind, text):
    """Case 3: it became "... (ceiling of coincident_threshold())"."""
    error = kind(text)
    with (
        pytest.raises(kind) as caught,
        raised_as_begins("smallest_crossing", error),
    ):
        METHODS["smallest_crossing"]()
    assert caught.value is error
    assert _state(error) == ({}, (text,), None)


def test_a_saved_error_about_an_argument_keeps_its_function():
    (error,) = _saved(
        lambda: coincidence.coincident_threshold(SILENT, ceiling=math.nan)
    )
    assert "(ceiling of coincident_threshold())" in str(error)
    before = _state(error)
    with (
        pytest.raises(ValueError, match="ceiling") as caught,
        raised_as_begins("smallest_crossing", error),
    ):
        somatic.rheobase_current(SILENT, ceiling=np.inf)
    assert caught.value is error
    assert _state(error) == before


class _Callable:
    def __call__(self, signum, frame):
        raise KeyError("from an object")

    def method(self, signum, frame):
        raise KeyError("from a method")


def _function(signum, frame, more=None):  # noqa: ARG001
    raise KeyError("from a function")


HANDLERS = {
    "function": _function,
    "method": _Callable().method,
    "partial": functools.partial(_function, more=1),
    "object": _Callable(),
}


@pytest.mark.parametrize("kind", HANDLERS)
def test_a_handlers_error_is_known_by_the_handlers_function(kind):
    old = signal.signal(signal.SIGINT, HANDLERS[kind])
    try:
        with pytest.raises(KeyError) as caught:
            signal.raise_signal(signal.SIGINT)
        assert _checks.from_handler(caught.value)
        try:  # raised again by the caller: it still came out of the handler
            raise caught.value
        except KeyError as again:
            assert _checks.from_handler(again)
    finally:
        signal.signal(signal.SIGINT, old)
    # the stated limit: the handler is no longer set
    assert not _checks.from_handler(caught.value)


def test_an_error_of_a_function_that_is_no_handler_is_not_a_handlers():
    old = signal.signal(signal.SIGINT, _function)
    try:
        with pytest.raises(KeyError) as caught:
            {}["no handler raised this"]
        assert not _checks.from_handler(caught.value)
    finally:
        signal.signal(signal.SIGINT, old)


# What the tests below run in a process of their own: a lock-up is then a
# test that fails, and a slow machine has five minutes.
SETUP = """
    import _thread
    import signal
    import threading
    import time

    import msoaxon_core
    import numpy as np

    from msoaxon import _common, _fast, synaptic, two

    LONG = 20000.0  # ms, seconds of work: every run is stopped in time
    PARAMS = two.get_params(-68.0, 3, 1, "active-full")
    Y0 = np.full(11, 0.5)
    Y0[:2] = -68.0
    TOLS = (1e-6, 1e-6, 0.01)

    def integrator(stim):
        event = synaptic.Event(2.0, 1, 40.0)
        syn = synaptic.SynParams(events=(event,) if stim == "Events" else ())
        s = _common.stimulus(stim, 1.0, LONG, 1.0, LONG, syn)
        return _fast._build_two(stim, s, PARAMS).integrator()

    def busy(call):
        try:
            call()
        except RuntimeError as e:
            assert "busy" in str(e), e
            return True
        return False

    class Done(Exception):
        pass

    def stopped(call, handler):
        # presses Ctrl-C until the handler stops the call by raising Done
        over, handling = threading.Event(), threading.Lock()

        def press():
            while not over.wait(0.02):
                _thread.interrupt_main()

        def on_signal(signum, frame):
            # not again while the handler itself is interrupted
            if not over.is_set() and handling.acquire(blocking=False):
                try:
                    handler()
                finally:
                    handling.release()

        signal.signal(signal.SIGINT, on_signal)
        thread = threading.Thread(target=press)
        thread.start()
        try:
            call()
        except Done:
            return True
        finally:
            over.set()
            thread.join()
        return False
"""


def in_its_own_process(code):
    code = textwrap.dedent(SETUP) + textwrap.dedent(code)
    done = own_group.run(
        [sys.executable, "-W", "ignore", "-c", code], timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_handler_is_told_busy_and_the_next_run_is_as_if_nothing_had_been():
    # each method is interrupted by a handler that also calls every method:
    # the interrupted and the refused calls must leave no change behind
    in_its_own_process("""
        spike, pair = (1, 20.0), (0.2, 0.2)
        step, epsgs, events, quiet, other = map(
            integrator, ("step", "EPSGpair", "Events", "none", "none")
        )
        args = (Y0, [0.0, LONG], *TOLS)
        ends = (Y0, (1.0, LONG), *TOLS)  # from the pair's start
        column = ([LONG - 1.0], [0], [1.0], [0.2], [0.2], [1.0], [0.0])
        # the amplitudes, onsets and events differ from those built in
        # every method: the integrators it holds, and a call that takes seconds
        RUNS = {
            "run_segments": ([step], lambda: step.run_segments(*args)),
            "decide_segments": (
                [step], lambda: step.decide_segments(*args, spike)
            ),
            "smallest_crossing": (
                [step],
                lambda: step.smallest_crossing(
                    *args, spike, None, -np.inf, 7.0, 1e6, 0.01
                ),
            ),
            "smallest_crossing, scan": (
                [step],
                lambda: step.smallest_crossing(
                    *args, spike, None, -np.inf, 7.0, 1e6, 0.01, scan=True
                ),
            ),
            "halving": (
                [step], lambda: step.halving(*args, spike, None, 7.0, 0.1)
            ),
            "delay_crossing": (
                [epsgs],
                lambda: epsgs.delay_crossing(
                    *ends, spike, False, 1.0, pair, -np.inf, 1.0, 0.1
                ),
            ),
            "pair_trials": (
                [epsgs, quiet],
                lambda: epsgs.pair_trials(
                    Y0, LONG, *TOLS, spike, False, pair,
                    [(9.0, LONG - 1.0, LONG - 1.0)], quiet,
                ),
            ),
            "quiet_prefix": (
                [quiet], lambda: quiet.quiet_prefix(b"k", Y0, LONG, *TOLS)
            ),
            "event_trials": (
                [events, quiet],
                lambda: events.event_trials(
                    quiet, b"k", Y0, LONG, *TOLS, spike, False, [column]
                ),
            ),
        }
        BRIEF = {
            "nnz": lambda it: it.nnz,
            "hold_events": lambda it: it.hold_events(0),
        }
        methods = {n for n in dir(msoaxon_core.Integrator) if n[0] != "_"}
        assert methods == {*(n.split(",")[0] for n in RUNS), *BRIEF}

        def short(it):
            return it.run_segments(Y0, [0.0, 5.0], *TOLS)

        def same(got, exact):
            for a, b in zip(got, exact, strict=True):
                np.testing.assert_array_equal(a, b)

        want = {
            it: short(integrator(stim))
            for it, stim in (
                (step, "step"), (epsgs, "EPSGpair"), (events, "Events"),
                (quiet, "none"), (other, "none"),
            )
        }

        def check(held):
            if not all(busy(lambda it=it: it.nnz) for it in held):
                return  # the call has not begun its long run yet
            for it in held:
                for call in BRIEF.values():
                    assert busy(lambda: call(it))
            for used, call in RUNS.values():
                if any(it in held for it in used):
                    assert busy(call)
            # what the run does not hold still works, and gives the same
            assert msoaxon_core.quiet_cache_len() == 0
            msoaxon_core.quiet_cache_clear()
            same(short(other), want[other])
            raise Done

        for name, (held, call) in RUNS.items():
            assert stopped(call, lambda: check(held)), name
            for it, exact in want.items():  # let go of, and unchanged
                same(short(it), exact)
    """)


def test_a_handler_does_not_wait_for_another_threads_integrator():
    # that thread waits for the very run the handler interrupted
    in_its_own_process("""
        quiet, epsgs = integrator("none"), integrator("EPSGpair")

        def trials():
            epsgs.pair_trials(
                Y0, 5.0, *TOLS, (1, 20.0), False, (0.2, 0.2),
                [(1.0, 2.0, 2.0)], quiet,
            )

        thread = threading.Thread(target=trials)

        def handler():
            if not busy(lambda: quiet.nnz):
                return  # the run has not begun yet
            thread.start()
            while not busy(lambda: epsgs.nnz):
                time.sleep(0.01)
            raise Done

        run = lambda: quiet.run_segments(Y0, [0.0, LONG], *TOLS)
        assert stopped(run, handler)
        thread.join()
    """)


def test_an_integrator_cannot_be_its_own_quiet_run():
    # whether the prefix is cached or not
    in_its_own_process("""
        it = integrator("Events")
        column = ([3.0], [0], [1.0], [0.2], [0.2], [1.0], [0.0])
        trials = lambda: it.event_trials(
            it, b"k", Y0, 5.0, *TOLS, (1, 20.0), False, [column]
        )
        for warm in (False, True):
            if warm:
                it.quiet_prefix(b"k", Y0, 3.0, *TOLS)
            try:
                trials()
            except ValueError as e:
                assert "another integrator" in str(e), e
            else:
                raise AssertionError(warm)
    """)


def test_two_calls_cannot_wait_for_each_others_integrators():
    # each held its own while it waited for the other's, for ever
    in_its_own_process("""
        def trials(it, quiet):
            column = ([3.0], [0], [1.0], [0.2], [0.2], [1.0], [0.0])
            return it.event_trials(
                quiet, b"k", Y0, 5.0, *TOLS, (1, 20.0), False, [column]
            )

        def pairs(it, quiet):
            return it.pair_trials(
                Y0, 5.0, *TOLS, (1, 20.0), False, (0.2, 0.3),
                [(1.0, 2.0, 2.0)], quiet,
            )

        def refused(call, *its):
            try:
                call(*its)
            except ValueError as e:
                return str(e)

        for call, stim in ((trials, "Events"), (pairs, "EPSGpair")):
            a, b = integrator(stim), integrator(stim)
            none, other = integrator("none"), integrator("none")
            assert "run without a stimulus" in refused(call, a, b)
            assert "run with a stimulus" in refused(call, none, other)
            assert refused(call, a, none) is None
            # before any lock: asked in the middle of b's own run, where a
            # lock of b is a RuntimeError ("busy")

            def handler():
                if not busy(lambda: b.nnz):
                    return  # the run has not begun yet
                assert "run without a stimulus" in refused(call, a, b)
                raise Done

            run = lambda: b.run_segments(Y0, [0.0, 10 * LONG], *TOLS)
            assert stopped(run, handler)
    """)


def test_waiting_for_a_running_integrator_does_not_lock_up():
    # the run needs the GIL to ask for signals, so whoever waits for the run
    # must not hold it
    in_its_own_process("""
        it = integrator("none")
        done = threading.Event()

        def wait():
            while not done.is_set():
                it.nnz

        thread = threading.Thread(target=wait)
        thread.start()
        it.run_segments(Y0, [0.0, 5000.0], *TOLS)
        done.set()
        thread.join()
    """)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot fork")
def test_a_run_asks_only_in_the_main_thread_of_the_import():
    # the known limit in docs/port.md (#490): in a process forked from
    # another thread that thread is Python's main one, but no run asks there.
    # the calls below are made from C, one after the other: Python cannot call
    # the handler in between, so no time matters. The last one asks for
    # signals, as Python's own loop does not in such a process from 3.13 on
    in_its_own_process("""
        import ctypes
        import functools
        import operator
        import os

        def made(it):
            # the calls that ended before KeyboardInterrupt came
            run = functools.partial(it.run_segments, Y0, [0.0, 50.0], *TOLS)
            ask = ctypes.pythonapi.PyErr_CheckSignals
            ended = []
            try:
                ended.extend(
                    map(operator.call, [_thread.interrupt_main, run, ask])
                )
            except KeyboardInterrupt:
                pass
            return len(ended)

        def fork():
            pid = os.fork()
            if not pid:
                try:
                    main = threading.current_thread() is threading.main_thread()
                    os._exit(made(it) if main else 100)
                finally:
                    os._exit(101)
            codes.append(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))

        signal.signal(signal.SIGINT, signal.default_int_handler)
        it, codes = integrator("none"), []
        # the first native call with an array loads NumPy's C API with Python
        # code, which would call the handler: done here, without a run
        msoaxon_core.interp(Y0, Y0, 0.0)
        thread = threading.Thread(target=fork)
        thread.start()
        thread.join()
        assert codes == [2], codes  # the run had ended
        assert made(it) == 1  # the import's main thread: it was stopped
    """)
