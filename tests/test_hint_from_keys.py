"""A rename hint comes from the call's own plain keys, not from a text (#525).

The wrappers _checks.numbers_first and _checks.renamed add what replaces a
1.x keyword to Python's refusal of it. A key that is not a plain str can
put any name into the text of that refusal, so the text decides nothing:
such a key gets what the same function gets without the wrapper.
"""

import importlib
import inspect
import pathlib

import pytest

import msoaxon
from msoaxon import _removed

OLD = [
    *{name for names in _removed.KEYWORDS.values() for name in names},
    *{name for names in _removed.RENAMED_KEYWORDS.values() for name in names},
    *_removed.CELL_KEYWORDS,
]
MODULES = sorted(
    path.stem
    for path in pathlib.Path(msoaxon.__file__).parent.glob("*.py")
    if path.stem[0] != "_"
)
WRAPPERS = ("numbers_first.<locals>.checked", "renamed.<locals>.named")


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


def old_names(fn):
    taken = inspect.signature(fn).parameters
    return [
        name
        for name in OLD
        if name not in taken and _removed.keyword(fn, name) is not None
    ]


HINTED = [
    (where, old) for where, fn in WRAPPED.items() for old in old_names(fn)
]
# every wrapped function, with an old name of its own where it has one
EVERY = [
    (where, (old_names(fn) or ["stim_type"])[0])
    for where, fn in WRAPPED.items()
]


class BoomError(Exception):
    pass


def alias(old):
    class Alias(str):
        __slots__ = ()

        def __str__(self):
            return old

    return Alias("other")


def colliding(old, calls):
    class Collides(str):
        __slots__ = ()

        def __hash__(self):
            return hash(old)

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
    assert "msoaxon.two.applied_current" in WRAPPED
    assert ("msoaxon.threshold.sweep_x", "stim_type") in HINTED
    assert ("msoaxon.resonance.impedance_times", "f") in HINTED


@pytest.mark.parametrize(("where", "old"), HINTED)
def test_a_plain_old_keyword_still_gets_its_hint(where, old):
    fn = WRAPPED[where]
    got = outcome(fn, {old: 1})
    assert got[0] is TypeError
    assert f" {_removed.keyword(fn, old)} " in got[1]
    assert " The keywords are: " in got[1]
    assert got != outcome(inspect.unwrap(fn), {old: 1})


@pytest.mark.parametrize(("where", "old"), HINTED)
def test_a_plain_old_keyword_before_another_key_still_gets_its_hint(where, old):
    fn = WRAPPED[where]
    got = outcome(fn, {old: 1, alias(old): 1})
    assert got[0] is TypeError
    assert f" {_removed.keyword(fn, old)} " in got[1]
    assert " The keywords are: " in got[1]


@pytest.mark.parametrize(("where", "old"), EVERY)
def test_a_key_that_calls_itself_an_old_name_gets_no_hint(where, old):
    fn = WRAPPED[where]
    got = outcome(fn, {alias(old): 1})
    assert got == outcome(inspect.unwrap(fn), {alias(old): 1})
    assert got[0] is TypeError
    assert got[1].endswith(f"got an unexpected keyword argument {old!r}")
    after = outcome(fn, {alias(old): 1, old: 1})
    assert after == outcome(inspect.unwrap(fn), {alias(old): 1, old: 1})


def compared(fn, first, name):
    """What a call with a key of name's hash gives, and what it compared."""
    calls = []
    kw = {first: 1} if first else {}
    kw[colliding(name, calls)] = 1
    before = len(calls)
    return outcome(fn, kw), calls[before:]


@pytest.mark.parametrize(("where", "old"), EVERY)
def test_a_key_with_the_hash_of_an_old_name_is_not_compared(where, old):
    fn = WRAPPED[where]
    # The wrapper's check of the numbers compares each key with names of
    # its own, and its copy of the keywords lets the dict compare two keys
    # of one hash. Both are the same for a name that is no old one: the
    # hint adds no comparison.
    got, calls = compared(fn, None, old)
    assert got == compared(inspect.unwrap(fn), None, old)[0]
    assert calls == compared(fn, None, "no_old_name")[1]
    got, calls = compared(fn, old, old)
    assert calls == compared(fn, "no_old_name", "no_old_name")[1]
    if (where, old) in HINTED:
        assert f" {_removed.keyword(fn, old)} " in got[1]
    else:
        assert got == compared(inspect.unwrap(fn), old, old)[0]


@pytest.mark.parametrize("method", ["__eq__", "__str__", "__repr__"])
@pytest.mark.parametrize(("where", "old"), EVERY)
def test_a_key_whose_method_raises_gets_what_python_gives(where, old, method):
    fn = WRAPPED[where]
    got = outcome(fn, {raising(method): 1})
    assert got == outcome(inspect.unwrap(fn), {raising(method): 1})
    assert got is not None
    after = outcome(fn, {raising(method): 1, old: 1})
    assert after == outcome(inspect.unwrap(fn), {raising(method): 1, old: 1})
