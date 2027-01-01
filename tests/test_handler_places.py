"""A signal handler's error goes back as it is from every catch (#646).

A handler can raise an error of any class with any text while msoaxon
works, also one of msoaxon's own that it saved. Every `except` of msoaxon/
that reads, changes, replaces or swallows an error by its class or its text
would take such an error for its own. So each begins with
`_checks.let_handlers_pass()`, or is listed in EXEMPT with the reason.

Three kinds of test: the rule itself (_checks.from_handler), the source (no
catch without the call or a reason), and each catch with a real handler
that raises in its `try`.

What the third kind shows differs by place. The handler raises an error of
the class the place catches, once with a plain text and once with a text
as msoaxon's own about an argument ("cell must ..."). Where the place
would change, replace or swallow such an error, the test fails without the
call. About twenty places ask for more than a class and a text: an error
that the search itself kept (Own.failed), a mark, or they only keep the
error and raise it again. There the test shows only that the error comes
back as it is, which it also would without the call; the source test is
what holds the call in place. The tests with a marked error below cover
the three of them where a handler's error was read as the solver's.
"""

import ast
import builtins
import dataclasses
import functools
import importlib.metadata
import inspect
import pathlib
import signal
import sys
import tempfile
import threading
import types
import warnings
from concurrent import futures

import general_cells
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    _bisect,
    _card,
    _channel_file,
    _checks,
    _common,
    _dispatch,
    _fast,
    _general,
    _parallel,
    _solve,
    _watch,
    coincidence,
    constants,
    initiation,
    measure,
    models,
    multi,
    plotting,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
    trains,
    two,
)

HOME = pathlib.Path(msoaxon.__file__).parent
WATCHER = "only in a worker's thread that waits for its owner's end"

# catches without the call: "file:function:classes" -> why
EXEMPT = {
    "_batch.py:_row:Exception": (
        "batch's contract, with a test: any Exception of a row becomes "
        "the row's text (test_batch_gets_a_callers_runtime_error...)"
    ),
    "_parallel.py:_runs:ProcessLookupError": WATCHER,
    "_parallel.py:_runs:OSError": WATCHER,
    "_parallel.py:_Pool._spawn_process:BaseException": (
        "it raises the same error again, and first notes the worker that "
        "runs already, so that the pool ends it (test_pool_direct.py)"
    ),
    "_parallel.py:_Pool.shutdown:(OSError, TypeError)": (
        "the pool must end first: it is shut down again, and only then "
        "is a handler's error raised as it is (test_pool_direct.py)"
    ),
    "_parallel.py:_ended:BaseException": (
        "the pool must end first: its workers are ended, and only then is "
        "the same error raised as it is (test_pool_direct.py)"
    ),
    "_parallel.py:_Deferred._run:KeyboardInterrupt": (
        "it raises the same error again, and first notes that the worker "
        "was interrupted, so that the tasks queued for it end at once (#349)"
    ),
}


class Site:
    """One place of msoaxon/ that catches: an `except` or a suppress()."""

    def __init__(self, home, path, names, kind, line, body=()):
        self.file = path.relative_to(home).as_posix()
        self.path = str(path)
        self.kind = kind
        self.key = f"{self.file}:{'.'.join(names)}:{kind}"
        self.line = line  # the first line of its `try`
        first = body[0] if body else None
        if first and ast.unparse(first) == "from msoaxon import _checks":
            first = body[1]  # a module that _checks itself imports
        self.guarded = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Call)
            and ast.unparse(first.value).removeprefix("_checks.")
            == "let_handlers_pass()"
        )

    def error(self, text):
        """An error of the first class that this clause catches."""
        name = self.file.removesuffix(".py").replace("/", ".")
        scope = {**vars(builtins), **vars(sys.modules[f"msoaxon.{name}"])}
        kind = eval(self.kind, scope)  # noqa: S307  (msoaxon's source)
        while isinstance(kind, tuple):
            kind = kind[0]
        if kind is UnicodeDecodeError:  # it takes no text alone
            return kind("utf-8", b"", 0, 1, text)
        return kind(text)


def _suppress(tree):
    """The names that contextlib.suppress has in a module."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {
                f"{alias.asname or alias.name}.suppress"
                for alias in node.names
                if alias.name == "contextlib"
            }
        elif isinstance(node, ast.ImportFrom) and node.module == "contextlib":
            names |= {
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "suppress"
            }
    return names


def _sites(home=HOME):
    found, keys = [], {}

    def add(site):
        n = keys[site.key] = keys.get(site.key, 0) + 1
        if n > 1:
            site.key += f"#{n}"
        found.append(site)

    for path in sorted(home.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        swallows = _suppress(tree)

        def walk(node, names, path=path, swallows=swallows):
            for child in ast.iter_child_nodes(node):
                inner, where = names, names[-2:]
                if isinstance(
                    child,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                ):
                    inner = [*names, child.name]
                if isinstance(child, (ast.Try, ast.TryStar)):
                    for handler in child.handlers:
                        kind = (
                            ast.unparse(handler.type)
                            if handler.type
                            else "BaseException"
                        )
                        line = child.body[0].lineno
                        add(Site(home, path, where, kind, line, handler.body))
                if (
                    isinstance(child, ast.Call)
                    and ast.unparse(child.func) in swallows
                ):  # it swallows, and nothing can be called before it does
                    kinds = ", ".join(map(ast.unparse, child.args))
                    kind = f"suppress({kinds})"
                    add(Site(home, path, where, kind, child.lineno))
                walk(child, inner)

        walk(tree, [])
    return {site.key: site for site in found}


SITES = _sites()


# --- the source -------------------------------------------------------------


def test_every_catch_lets_a_handlers_error_pass_or_says_why_not():
    bare = sorted(
        key
        for key, site in SITES.items()
        if not site.guarded and key not in EXEMPT
    )
    assert not bare, (
        "begin each with _checks.let_handlers_pass(), or list it in EXEMPT "
        f"with the reason: {bare}"
    )


def test_the_list_of_exempt_catches_names_only_what_is_there():
    stale = sorted(
        key for key in EXEMPT if key not in SITES or SITES[key].guarded
    )
    assert not stale


SOURCE = """
import contextlib as cl
from contextlib import suppress as quiet
def f():
    with cl.suppress(KeyError), quiet(OSError, ValueError):
        pass
    try:
        pass
    except* TypeError:
        pass
    try:
        pass
    except:
        _checks.let_handlers_pass()
"""


def test_the_scan_sees_every_way_to_catch_and_every_folder(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.py").write_text(SOURCE, encoding="utf-8")
    found = _sites(tmp_path)
    assert {key: site.guarded for key, site in found.items()} == {
        "sub/deep.py:f:suppress(KeyError)": False,
        "sub/deep.py:f:suppress(OSError, ValueError)": False,
        "sub/deep.py:f:TypeError": False,
        "sub/deep.py:f:BaseException": True,
    }


# --- the rule ---------------------------------------------------------------


def _raise(signum, frame, *more):  # noqa: ARG001
    raise KeyError("from a handler")


class _Object:
    def __call__(self, signum, frame):
        _raise(signum, frame)

    def method(self, signum, frame):
        _raise(signum, frame)

    partial_method = functools.partialmethod(method)


class _Static:
    @staticmethod
    def __call__(signum, frame):
        _raise(signum, frame)


class _Class:
    @classmethod
    def __call__(cls, signum, frame):
        _raise(signum, frame)


class _Partial(functools.partial):
    pass


def _logged(fn):
    """A decorator of the caller's: every function it wraps shares its code."""

    @functools.wraps(fn)
    def wrapper(*args, **kw):
        return fn(*args, **kw)

    return wrapper


def _any(*args):
    _raise(*args)


HANDLERS = {
    "function": _raise,
    "lambda": lambda signum, frame: _raise(signum, frame, "more"),
    "any arguments": _any,
    "method": _Object().method,
    "object": _Object(),
    "partial": functools.partial(_raise),
    "partial of a partial": functools.partial(functools.partial(_raise)),
    "partial with more": functools.partial(_any, "more", 2),
    "a subclass of partial": _Partial(_raise),
    "partialmethod": _Object().partial_method,
    "method of a partial": types.MethodType(
        functools.partial(lambda self, *a: _raise(*a)), _Object()
    ),
    "static __call__": _Static(),
    "class __call__": _Class(),
    "decorated": _logged(_raise),
}


@pytest.fixture
def handler(request):
    """Sets a SIGINT handler for the test: the one named, or the param."""
    old = signal.getsignal(signal.SIGINT)

    def install(how):
        signal.signal(signal.SIGINT, how)

    try:
        yield install
    finally:
        signal.signal(signal.SIGINT, old)


@pytest.mark.parametrize("kind", HANDLERS)
def test_a_handlers_error_is_known_however_the_handler_is_made(kind, handler):
    handler(HANDLERS[kind])
    with pytest.raises(KeyError) as caught:
        signal.raise_signal(signal.SIGINT)
    assert _checks.from_handler(caught.value)
    try:  # raised again by the caller: it still came out of a handler
        raise caught.value
    except KeyError as again:
        assert _checks.from_handler(again)


def _raised(call):
    with pytest.raises(KeyError) as caught:
        call()
    return caught.value


def test_what_shares_a_wrapper_with_a_handler_is_no_handlers(handler):
    """The false yes of the first rule: it went by the code object."""

    @_logged
    def source():
        raise KeyError("the caller's own")

    handler(_logged(_raise))
    assert not _checks.from_handler(_raised(source))
    handler(_Object())
    assert not _checks.from_handler(_raised(lambda: _Object()(None, None)))
    handler(functools.partial(_any, 1))
    assert not _checks.from_handler(_raised(functools.partial(_any, 2, 3)))
    # the handler's own function, called by the caller with other things
    handler(_raise)
    assert not _checks.from_handler(_raised(lambda: _raise("amp", 2.0)))
    assert not _checks.from_handler(_raised(lambda: _raise(2, "a frame")))
    # with a number and a frame, but the frame is not one the error left
    other = sys._getframe(1)
    assert not _checks.from_handler(_raised(lambda: _raise(2, other)))


def test_no_handler_runs_outside_the_main_thread(handler):
    handler(_raise)
    found = []

    def work():
        try:
            _raise(int(signal.SIGINT), sys._getframe())
        except KeyError as error:
            found.append(_checks.from_handler(error))

    thread = threading.Thread(target=work)
    thread.start()
    thread.join()
    assert found == [False]


def test_the_stated_limits_of_the_rule(handler):
    """A false no, as the docstring says: the error is then read as before."""

    def forgets(signum, frame):
        del frame
        raise KeyError(signum)

    handler(forgets)
    with pytest.raises(KeyError) as caught:
        signal.raise_signal(signal.SIGINT)
    assert not _checks.from_handler(caught.value)


def _given(call, number):
    """Calls as a handler is called: a number, then a frame the error leaves."""
    call(number, sys._getframe())


def test_a_flag_is_no_signals_number(handler, monkeypatch):
    """True is 1, and 1 is a signal where there is a SIGHUP."""
    monkeypatch.setattr(signal, "valid_signals", lambda: {1, signal.SIGINT})
    handler(_raise)
    assert not _checks.from_handler(_raised(lambda: _given(_raise, True)))
    assert _checks.from_handler(_raised(lambda: _given(_raise, 1)))


def test_a_module_whose_name_is_no_text_is_looked_at_as_any_other(handler):
    scope = {"__name__": 646}
    exec("def call(a, b): raise KeyError(a)", scope)  # noqa: S102
    handler(_raise)
    assert not _checks.from_handler(_raised(lambda: scope["call"]("a", 2)))
    number = int(signal.SIGINT)
    assert _checks.from_handler(_raised(lambda: _given(scope["call"], number)))


# --- each catch, with a real handler ----------------------------------------

TWO = msoaxon.Two()
SILENT = msoaxon.Two(model_type="active-H", node=9)
MULTI = msoaxon.Multi()
EVENT = synaptic.Event(5.0, 1, 40.0)


def _source(delay, amp):
    return (synaptic.Event(5.0, g=amp), synaptic.Event(5.0 + delay, g=amp))


_RAISED = []  # what the test's handler raises


def _refused(call, *kinds):
    """Runs a call that msoaxon refuses: the tour is the way to the refusal."""
    try:
        call()
    except BaseException as error:
        if error in _RAISED or not isinstance(
            error, kinds or (TypeError, ValueError)
        ):
            raise  # the handler's own goes on, as from a caller's call


# Calls that between them enter the `try` of the catches. Each is run once
# to see which it enters, and once more for each of those.
TOURS = {
    "run": lambda: msoaxon.run(TWO, "step", 5.0, 10.0, 300.0, 12.0),
    "run multi": lambda: msoaxon.run(MULTI, "step", 1.0, 2.0, 300.0, 3.0),
    "run events": lambda: msoaxon.run(
        TWO,
        "Events",
        5.0,
        10.0,
        1.0,
        12.0,
        syn=synaptic.SynParams(events=(EVENT,)),
    ),
    "run synaptic": lambda: msoaxon.run(
        TWO,
        "Synaptic",
        0.0,
        2.0,
        1.0,
        2.0,
        syn=synaptic.SynParams(t_end=2.0, random_in=646),
    ),
    "run fails": lambda: _refused(
        lambda: msoaxon.run(TWO, "step", 5.0, 10.0, 1e30, 12.0),
        RuntimeError,
    ),
    "run too short": lambda: _refused(
        lambda: msoaxon.run(MULTI, "step", 0.0, 10.0, 100.0, 1e-20)
    ),
    "run bad keyword": lambda: _refused(
        lambda: msoaxon.run(TWO, "step", 5.0, 10.0, 300.0, 12.0, nodes=3)
    ),
    "run bad amp": lambda: _refused(
        lambda: msoaxon.run(TWO, "step", 5.0, 10.0, "much", 12.0)
    ),
    "cells": lambda: (
        msoaxon.Two(v0=-65, node=5, params={"gNa2": 100.0}),
        msoaxon.run(
            msoaxon.Multi(
                morph=multi.with_axon(), membrane={"rebalance_rest": True}
            ),
            "step",
            1.0,
            2.0,
            300,
            3.0,
        ),
        _refused(lambda: type("Mine", (msoaxon.Two,), {})(nodes=3)),
        msoaxon.Multi(v0=-65.0, membrane={"rebalance_rest": True}),
        _refused(lambda: msoaxon.Two(v0="low")),
        _refused(lambda: msoaxon.Two(nodes=3)),
        _refused(lambda: msoaxon.Multi(membrane={"gl": [[]]})),
    ),
    "rheobase": lambda: somatic.rheobase_current(TWO),
    # from 1e6 pA up the same path to the solver's failure has fewer runs
    "rheobase no ceiling": lambda: somatic.rheobase_current(
        SILENT, guess=1e6, ceiling=np.inf
    ),
    "rheobase fails": lambda: _refused(
        lambda: somatic.rheobase_current(SILENT, guess=1e6, ceiling=1e40),
        RuntimeError,
    ),
    "threshold": lambda: coincidence.coincident_threshold(TWO, rel_tol=0.1),
    "threshold of a source": lambda: coincidence.coincident_threshold(
        TWO, events=_source, rel_tol=0.1
    ),
    "threshold of events": lambda: coincidence.coincident_threshold(
        TWO, events=(EVENT,), rel_tol=0.1
    ),
    "threshold no ceiling": lambda: coincidence.coincident_threshold(
        SILENT, ceiling=np.inf, events=_source
    ),
    "threshold elsewhere": lambda: _refused(
        lambda: coincidence.coincident_threshold(
            MULTI, input_node=4, rel_tol=0.1
        )
    ),
    "threshold that fires alone": lambda: (
        _refused(
            lambda: coincidence.coincident_threshold(
                msoaxon.Multi(v0=-60.0), rel_tol=0.1
            )
        ),
        _refused(lambda: somatic.rheobase_current(msoaxon.Multi(v0=-60.0))),
    ),
    "height": lambda: coincidence.axon_spike_height(msoaxon.Two(v0=-67.5)),
    "height of a source": lambda: coincidence._source_height(
        models._Resolved("two", -67.25, 3, {}), synaptic.PairSource()
    ),
    "gna2": lambda: coincidence.calibrated_gna2(
        msoaxon.Two(node=5),
        45.0,
        rel_tol=1e-2,
        samples=3,
        bracket=(20.0, 400.0),
    ),
    "window": lambda: coincidence.coincidence_window(TWO, 0.2, threshold=50.0),
    "trials": lambda: coincidence.spike_probability(
        TWO, [0.1], 50.0, n_trials=2, workers=1
    ),
    "trials at two nodes": lambda: coincidence.spike_probability(
        msoaxon.Multi(model_type="passive"),
        [-0.1],
        50.0,
        n_trials=2,
        workers=1,
        input_node=1,
        input_node2=2,
    ),
    "event trials": lambda: coincidence.spiking_trials(
        TWO, [(EVENT,)], workers=1
    ),
    "drive": lambda: (
        coincidence.fibre_window(TWO, [0.1], n_trials=1, repeats=1, workers=1),
        coincidence.bilateral_spike_probability(
            TWO, [0.1], n_trials=1, workers=1
        ),
        coincidence.itd_tuning(TWO, [0.0], n_trials=1, workers=1),
    ),
    "halving": lambda: threshold.halving_threshold(
        "step", 1, 3, 10.0, 4096.0, workers=1
    ),
    "train": lambda: resonance.epsg_train_threshold_conductance(SILENT, 300.0),
    # a scan now refuses an unknown keyword before its try: one that runs
    "scan": lambda: resonance.epsg_resonance_scan(
        SILENT, freqs=[300.0], n_fine=0, workers=1
    ),
    "batch": lambda: (
        msoaxon.batch(somatic.rheobase_current, [TWO], workers=1),
        _refused(lambda: msoaxon.batch(somatic.rheobase_current, [TWO], x=1)),
    ),
    "interp": lambda: (
        synaptic.interp_g([0.0, 1.0], [0.0, 1.0], 0.5),
        _refused(lambda: synaptic.interp_g([0.0, 1.0], [0.0], 0.5)),
    ),
    "inputs": lambda: (
        synaptic.SynParams(t_end=2.0, epsg_tau=(0.2, 0.3)),
        synaptic.SynParams.of(
            types.SimpleNamespace(
                **{
                    **dataclasses.asdict(synaptic.SynParams()),
                    "events": [
                        types.SimpleNamespace(**dataclasses.asdict(EVENT))
                    ],
                }
            )
        ),
        synaptic.fibre_events(2, 1),
        synaptic.bilateral_events(0.1, 1),
        _refused(lambda: synaptic.SynParams(t_end=[[1.0]])),
        _refused(lambda: synaptic.SynParams(events=[[EVENT, [EVENT]]])),
    ),
    "numbers": lambda: (
        _checks.number("x", 10**400),
        _checks.number_1x(x=1.0),
        _checks.all_finite("x", [1.0, 2.0]),
        _checks.as_arrays([1.0, 2.0], [[1.0], [1.0, 2.0]]),
        _checks.default_rng(np.random.RandomState(0)),
        _checks.only_plain("x", 0.1),
        _checks._hints(synaptic.SynParams),
        _refused(lambda: _checks.only_plain("x", "0.1")),
        _refused(lambda: _checks.only_plain("x", "1e-400")),
        _bisect._shown(1.0, ".4g"),
        spiking._floats("x", [1.0], 1),
        initiation._lead(0.5),
        two.applied_current(
            0.0,
            -60.0,
            "step",
            _common.stimulus("step", 1.0, 2.0, 1.0, 3.0, synaptic.SynParams()),
        ),
    ),
    "constants": lambda: (
        constants.h_axon_curve((-60.0, 8.0)),
        constants.gate_fits(8.0, constants.IH_TAU_DORSAL_BAUMANN_2013),
        constants.two_gate_h(
            constants.IH_TWO_GATE_KHURANA_2011,
            constants.IH_TAU_DORSAL_BAUMANN_2013,
        ),
    ),
    "measure": lambda: (
        measure.soma_voltage(
            *msoaxon.run(TWO, "step", 1.0, 2.0, 1.0, 3.0), -68.0, 0.0, 3.0
        ),
        measure.passive_response(TWO),
    ),
    "membrane": lambda: multi.membrane(v0=-65.0),
    "old fields": lambda: (
        _refused(
            lambda: synaptic.synaptic(
                types.SimpleNamespace(
                    t_end=2.0, gE=1.0, random_in=0, freq=350.0
                )
            )
        ),
        _refused(lambda: type("Mine", (synaptic.SynParams,), {})(freq=350.0)),
    ),
    "trials that fire alone": lambda: _refused(
        lambda: coincidence.spike_probability(
            msoaxon.Multi(v0=-60.0),
            [0.1],
            50.0,
            n_trials=2,
            workers=1,
            criterion=coincidence.Relative(0.5),
        )
    ),
    "a general cell": lambda: _general.General(
        general_cells.small(), general_cells.FILES
    ),
    "the package": lambda: (
        _fast._import_ext(),
        _fast._installed("msoaxon", importlib.metadata.version),
        synaptic._loaded(pathlib.Path(np.__file__)),
    ),
}


def _constant_tour():
    """Sets a constant to an equal number, looks for changes, puts it back."""
    (module, name), base = next(
        (key, value)
        for key, value in _watch._baseline.items()
        if type(value) is float
    )
    with _watch.unlocked():
        setattr(sys.modules[module], name, base + 0.0)
        try:
            _watch.delta()
        finally:
            setattr(sys.modules[module], name, base)


def _halving_tour():
    """A halving search whose runs are Python's: there is no search in Rust."""
    real = _dispatch.search
    _dispatch.search = lambda *args, **kw: None
    try:
        threshold.halving_threshold("step", 1, 3, 10.0, 4096.0, workers=1)
    finally:
        _dispatch.search = real


def _parts_tour():
    with tempfile.TemporaryDirectory() as folder:
        for _ in range(2):  # the second reads what the first saved
            msoaxon.batch_part(
                somatic.rheobase_current, [TWO], folder, 0, 1, workers=1
            )


def _channel_tour():
    """Reads a channel file that is JSON and no channel."""
    _channel_file._show(1.0)
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "channel.json")
        path.write_text("{}", encoding="utf-8")
        _refused(lambda: _channel_file.load(path))


def _card_tour():
    """Reads a card that is no JSON, and one that is JSON and no card."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "card.json")
        for text in ("{", "{}"):
            path.write_text(text, encoding="utf-8")
            _refused(lambda: _card.load(path))


def _trains_tour():
    """Writes a file of spike times and reads it."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "spikes.csv")
        trains.save(path, [trains.Train("cell", "MSO", [5.0])])
        trains.load(path)


def _swc_tour():
    """Makes a cell from an SWC file: a soma and one piece of an axon."""
    msoaxon._cell.built.cache_clear()  # a cell that was built is kept
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder, "cell.swc")
        rows = ("1 1 0 0 0 10 -1", "2 2 10 0 0 1 1", "3 2 60 0 0 1 2")
        path.write_text("\n".join(rows), encoding="utf-8")
        msoaxon.Cell.from_swc(
            path, Ra=150.0, cm=1.0, g_pas=5e-5, e_pas=-68.0, v0=-68.0
        )


def _version_tour():
    """Asks a git that is not there about a folder with a .git in it.

    So the tour is the same with and without git, and in a copy of the
    source that is no checkout (an sdist, an installed package).
    """
    real = plotting.shutil.which, plotting._is_checkout
    with tempfile.TemporaryDirectory() as folder:
        pathlib.Path(folder, ".git").mkdir()
        plotting._is_checkout(pathlib.Path(folder))  # no pyproject.toml
        plotting.shutil.which = lambda name: str(pathlib.Path(folder, name))
        plotting._is_checkout = lambda top: True
        try:
            plotting.version()
        finally:
            plotting.shutil.which, plotting._is_checkout = real
            plotting.version.cache_clear()


def _rebound_tour():
    """Asks what goes to a worker while a constant has another value."""
    (module, name), base = next(
        (key, value)
        for key, value in _watch._baseline.items()
        if type(value) is float
    )
    with _watch.unlocked():
        setattr(sys.modules[module], name, base + 1.0)
        try:
            _parallel._sendable()
        finally:
            setattr(sys.modules[module], name, base)


def _pool_tour():
    """Both ways to run tasks on a pool, and a task sent to msoaxon's own."""
    _parallel._only_own(abs, [-1])
    with futures.ThreadPoolExecutor(1) as pool:
        msoaxon.map_tasks(abs, [-1], executor=pool)
        _parallel._map_tasks(abs, [-1], executor=pool, each=abs)
    with _parallel.process_pool(1) as pool:
        pool.submit(abs, -1).result()


def _cell_tour():
    msoaxon._cell.built.cache_clear()  # a cell that was built is kept
    msoaxon.Cell(
        sections=[{"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}],
        Ra=150.0,
        cm=1.0,
        g_pas={"rule": "constant", "gbar": 5e-5},
        e_pas=-68.0,
        v0=-68.0,
    )


TOURS |= {
    "a pool": _pool_tour,
    "a constant to send": _rebound_tour,
    "the version": _version_tour,
    "a constant set": _constant_tour,
    "halving in Python": _halving_tour,
    "parts": _parts_tour,
    "a channel file": _channel_tour,
    "a model card": _card_tour,
    "a file of spike times": _trains_tour,
    # multi._doubles, which tree() and cylinders() read their numbers with
    "a tree of cylinders": lambda: multi.tree(
        roles=("soma", "axon"),
        **multi.cylinders(
            parents=[1],
            L=[20.0, 100.0],
            diam=[20.0, 2.0],
            Ra=100.0,
            cm=1.0,
            gbar_lk=0.0002,
        ),
    ),
    # _cell._dense, which names the entry that a rule is in
    "a cell of sections": _cell_tour,
    "a cell from an SWC file": _swc_tour,
    # comparison.compare, which keeps an error as a row's reason
    "a table of models": lambda: msoaxon.compare(
        {"two": TWO}, msoaxon.comparison.Protocol(spike_rules=("paper",))
    ),
    "the name of a call": lambda: coincidence._call_of(
        "coincident_threshold",
        inspect.signature(coincidence.coincident_threshold),
        (TWO,),
        {"rel_tol": 0.1},
    ),
}
# the slow ones last: a catch is tried with the first tour that enters it
for _slow in ("rheobase no ceiling", "rheobase fails"):
    TOURS[_slow] = TOURS.pop(_slow)

# catches that no tour enters: "file:function:classes" -> why
NOT_ENTERED: dict[str, str] = {}
if sys.platform == "win32":
    NOT_ENTERED["synaptic.py:_loaded:OSError"] = (
        "Windows asks for a loaded library without a try"
    )


class _Watch:
    """Calls `hit` as a line of msoaxon's own code begins (sys.settrace)."""

    def __init__(self, hit):
        self.hit = hit

    def __enter__(self):
        self.old = sys.gettrace()
        sys.settrace(self._calls)

    def __exit__(self, *exc):
        sys.settrace(self.old)

    def _calls(self, frame, event, arg):  # noqa: ARG002
        if frame.f_code.co_filename.startswith(str(HOME)):
            return self._lines
        return None

    def _lines(self, frame, event, arg):  # noqa: ARG002
        if event == "line":
            self.hit(frame.f_code.co_filename, frame.f_lineno)
        return self._lines


def _fresh():
    """Forgets what an earlier call kept, so that a tour runs in full."""
    _solve.clear_quiet_cache()
    coincidence._HEIGHTS.clear()
    synaptic._table.cache_clear()
    plotting.version.cache_clear()
    _watch._last = None
    # the constants are compared in every tour, and not only in the first
    # after another test file has set one and put it back
    _watch._sealed = -1
    for kept in (multi._M_JAC, multi._STABILITY, two._STABILITY):
        kept.clear()


def _tour(name):
    _fresh()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        TOURS[name]()


@pytest.fixture(scope="module")
def entered():
    """Which tour enters the `try` of which catch: key -> tour."""
    tries = {(site.path, site.line): [] for site in SITES.values()}
    for site in SITES.values():
        tries[site.path, site.line].append(site.key)
    found = {}
    for name in TOURS:  # once before: what only a first call does is done
        _tour(name)
    for name in TOURS:
        seen = set()
        with _Watch(lambda file, line, seen=seen: seen.add((file, line))):
            _tour(name)
        for place in seen & tries.keys():
            for key in tries[place]:
                found.setdefault(key, name)
    return found


PLACES = [key for key, site in SITES.items() if key not in EXEMPT]


def test_the_tours_enter_every_catch_but_the_listed_ones(entered):
    missed = sorted(set(PLACES) - entered.keys())
    assert missed == sorted(NOT_ENTERED)


def _in_the_try(key, error, entered, handler):
    """Runs the tour of a catch; a handler raises `error` in its `try`."""
    site, fired = SITES[key], []

    def raises(signum, frame):  # noqa: ARG001
        raise error

    def hit(file, line):
        if not fired and (file, line) == (site.path, site.line):
            fired.append(line)
            signal.raise_signal(signal.SIGINT)

    handler(raises)
    _RAISED[:] = [error]
    before = dict(vars(error)), error.args
    with pytest.raises(type(error)) as caught, _Watch(hit):
        _tour(entered[key])
    assert fired
    assert caught.value is error
    assert (dict(vars(error)), error.args) == before
    assert error.__cause__ is None
    assert not getattr(error, "__notes__", None)


# the argument that an error's text names, where the place takes no `cell`
ARGUMENT = {
    "measure.py:soma_voltage:(TypeError, ValueError)": "t",
    "synaptic.py:interp_g:ValueError": "t",
}


@pytest.mark.parametrize("key", PLACES)
def test_a_handlers_error_in_the_try_of_a_catch_comes_back_as_it_is(
    key, entered, handler
):
    if key in NOT_ENTERED:
        pytest.skip(NOT_ENTERED[key])
    about = ARGUMENT.get(key, "cell")
    for text in ("raised by a signal handler", f"{about} must be so"):
        _in_the_try(key, SITES[key].error(text), entered, handler)


@pytest.mark.parametrize(
    "key",
    [
        "_fast.py:_solver:_ext.SolverError",
        "_fast.py:_plain:_ext.SolverError",
        "_common.py:integrate:(RuntimeError, ValueError)",
    ],
)
def test_a_handlers_solver_error_with_the_mark_is_not_the_solvers(
    key, entered, handler
):
    """One from msoaxon_core itself, which no public error holds (#646).

    A search with no ceiling took it for its own end and returned inf.
    """
    error = _fast._ext.SolverError("raised by a signal handler")
    error.from_solver = True
    _in_the_try(key, error, entered, handler)


def test_a_handlers_too_short_error_keeps_its_mark(entered, handler):
    """spiking_trials hands out the mark; a run then took the error's text."""
    error = ValueError("raised by a signal handler")
    error.too_short_at = "0"
    key = "_common.py:integrate:(RuntimeError, ValueError)"
    _in_the_try(key, error, entered, handler)
