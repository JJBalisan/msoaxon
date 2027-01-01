"""Which keyword was refused is read from the call's own plain keys (#525).

msoaxon's wrappers add the keywords a function takes to Python's refusal
of one it does not take. A key that is not a plain str can put any name
into the text of that refusal, so the text decides nothing: such a key
gets what the same function gets without the wrapper, and no method of it
runs while msoaxon decides (_checks.refused, _keywords.unknown).
"""

import importlib
import inspect
import pathlib

import pytest

import msoaxon
from msoaxon import _checks, _keywords, resonance

MODULES = sorted(
    path.stem
    for path in pathlib.Path(msoaxon.__file__).parent.glob("*.py")
    if path.stem[0] != "_"
)
WRAPPERS = (
    "numbers_first.<locals>.checked",
    "checked.<locals>.wrapper",
    "model.<locals>.checked",
)
WRONG = "no_such_keyword"


def wrapped():
    found = {}
    for name in MODULES:
        module = importlib.import_module(f"msoaxon.{name}")
        for fn in vars(module).values():
            code = getattr(fn, "__code__", None)
            if code is not None and code.co_qualname in WRAPPERS:
                found[f"{fn.__module__}.{fn.__qualname__}"] = fn
    return found


WRAPPED = wrapped()


def hands_on(fn):
    """Whether fn takes any keyword (**kw): Python refuses none for it."""
    kinds = [p.kind for p in inspect.signature(fn).parameters.values()]
    return inspect.Parameter.VAR_KEYWORD in kinds


class BoomError(Exception):
    pass


def alias(name):
    class Alias(str):
        __slots__ = ()

        def __str__(self):
            return name

    return Alias("other")


def colliding(name, calls):
    class Collides(str):
        __slots__ = ()

        def __hash__(self):
            return hash(name)

        def __eq__(self, other):
            calls.append("eq")
            return str.__eq__(self, other)

        def __ne__(self, other):
            calls.append("ne")
            return str.__ne__(self, other)

    return Collides("other")


def raising(method):
    def boom(self, *args):
        raise BoomError(method)

    members = {"__slots__": (), method: boom}
    if method == "__eq__":
        members["__hash__"] = str.__hash__
    return type("Raises", (str,), members)("other")


def outcome(fn, kw):
    try:
        fn(**kw)
    except Exception as error:  # noqa: BLE001
        try:
            return type(error), str(error)
        except BoomError as again:
            return type(error), BoomError, again.args
    return None


def test_the_wrapped_functions_are_found():
    assert len(WRAPPED) >= 14
    assert "msoaxon.threshold.sweep_x" in WRAPPED
    assert "msoaxon.resonance.impedance_times" in WRAPPED


@pytest.mark.parametrize("where", WRAPPED)
def test_a_plain_wrong_keyword_gets_the_keywords_the_function_takes(where):
    fn = WRAPPED[where]
    if hands_on(fn):
        pytest.skip("it takes any keyword: only a run can refuse one")
    got = outcome(fn, {WRONG: 1})
    assert got[0] is TypeError
    assert f"got an unexpected keyword argument {WRONG!r}" in got[1]


@pytest.mark.parametrize("where", WRAPPED)
def test_a_key_that_calls_itself_another_name_gets_what_python_gives(where):
    fn = WRAPPED[where]
    key = alias(WRONG)
    got = outcome(fn, {key: 1})
    assert got == outcome(inspect.unwrap(fn), {key: 1})
    assert got[0] is TypeError
    if not hands_on(fn):
        assert got[1].endswith(f"got an unexpected keyword argument {WRONG!r}")
    after = outcome(fn, {key: 1, WRONG: 1})
    assert after == outcome(inspect.unwrap(fn), {key: 1, WRONG: 1})


@pytest.mark.parametrize("where", WRAPPED)
def test_a_key_with_the_hash_of_a_name_gets_what_python_gives(where):
    fn = WRAPPED[where]
    taken = next(iter(inspect.signature(fn).parameters))
    for name in (WRONG, taken):
        kw = {colliding(name, []): 1}
        assert outcome(fn, kw) == outcome(inspect.unwrap(fn), kw)


@pytest.mark.parametrize("method", ["__eq__", "__str__", "__repr__"])
@pytest.mark.parametrize("where", WRAPPED)
def test_a_key_whose_method_raises_gets_what_python_gives(where, method):
    fn = WRAPPED[where]
    got = outcome(fn, {raising(method): 1})
    assert got == outcome(inspect.unwrap(fn), {raising(method): 1})
    assert got is not None
    after = outcome(fn, {raising(method): 1, WRONG: 1})
    assert after == outcome(inspect.unwrap(fn), {raising(method): 1, WRONG: 1})


def test_the_pass_over_the_keys_runs_no_method_of_a_key():
    # The wrappers' check of the numbers and Python's own binding compare
    # keys; how often depends on the hash seed. The pass that decides
    # which keyword was refused is asked here alone.
    names = frozenset({"freq", "cell"})
    calls = []
    key = colliding("f", calls)
    for kw, found in (
        ({"f": 1, key: 1}, "f"),
        ({key: 1, "f": 1}, None),
        ({"freq": 1, key: 1}, None),
        ({"freq": 1, "f": 1, key: 1}, "f"),
    ):
        before = len(calls)
        assert _checks.refused(kw, names) == found
        assert calls[before:] == []
    for method in ("__eq__", "__str__", "__repr__"):
        assert _checks.refused({raising(method): 1}, names) is None
    assert _checks.refused({"freq": 1, "cell": 1}, names) is None
    assert _checks.refused({}, names) is None
    # a function that takes any keyword refuses none
    assert _checks.refused({"f": 1}, None) is None


SCAN = resonance.subthreshold_resonance_scan


@pytest.mark.parametrize("fn", [resonance.soma_impedance, SCAN])
def test_the_check_before_any_work_runs_no_method_of_a_key(fn):
    calls = []
    key = colliding(WRONG, calls)
    for kw, found in (
        ({WRONG: 1, key: 1}, True),
        ({key: 1, WRONG: 1}, False),
        ({"max_step": 1, key: 1}, False),
        ({"max_step": 1}, False),
    ):
        before = len(calls)
        got = _keywords.unknown(fn, kw)
        assert (got is not None) == found
        assert calls[before:] == []
    for method in ("__eq__", "__str__", "__repr__"):
        assert _keywords.unknown(fn, {raising(method): 1}) is None
    text = str(_keywords.unknown(fn, {WRONG: 1}))
    assert text.startswith(
        f"{fn.__name__}() got an unexpected keyword argument {WRONG!r}. "
        "The keywords are: cell, "
    )


def test_the_check_says_nothing_where_it_cannot_know():
    def theirs(cell, **kw):
        return 0

    class Called:
        def __call__(self, cell, **kw):
            return 0

    assert _keywords.unknown(theirs, {WRONG: 1}) is None
    assert _keywords.unknown(msoaxon.run, {"r1": 1}) is None  # the cell's
    assert _keywords.unknown(Called(), {WRONG: 1}) is None
