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
from msoaxon import _checks, _removed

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
WRAPPERS = (
    "numbers_first.<locals>.checked",
    "renamed.<locals>.named",
    "checked.<locals>.wrapper",
    "no_mode.<locals>.checked",
)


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


def old_names(fn):
    taken = inspect.signature(fn).parameters
    if hands_on(fn):
        return []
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
    if not hands_on(fn):
        assert got[1].endswith(f"got an unexpected keyword argument {old!r}")
    after = outcome(fn, {alias(old): 1, old: 1})
    assert after == outcome(inspect.unwrap(fn), {alias(old): 1, old: 1})


def compared(fn, first, name):
    """What a call with a key of name's hash gives."""
    kw = {first: 1} if first else {}
    kw[colliding(name, [])] = 1
    return outcome(fn, kw)


@pytest.mark.parametrize(("where", "old"), EVERY)
def test_a_key_with_the_hash_of_an_old_name_gets_no_hint(where, old):
    fn = WRAPPED[where]
    assert compared(fn, None, old) == compared(inspect.unwrap(fn), None, old)
    got = compared(fn, old, old)
    if (where, old) in HINTED:
        assert f" {_removed.keyword(fn, old)} " in got[1]
    else:
        # no old name of this function: at most the keywords it takes
        plain = compared(inspect.unwrap(fn), old, old)
        assert got[0] is plain[0] and got[1].startswith(plain[1])
        assert "msoaxon 2.0" not in got[1]


def test_the_pass_over_the_keys_runs_no_method_of_a_key():
    # The wrappers' check of the numbers and Python's own binding compare
    # keys, as they did; how often depends on the hash seed. The pass that
    # decides the hint is asked here alone.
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


@pytest.mark.parametrize("method", ["__eq__", "__str__", "__repr__"])
@pytest.mark.parametrize(("where", "old"), EVERY)
def test_a_key_whose_method_raises_gets_what_python_gives(where, old, method):
    fn = WRAPPED[where]
    got = outcome(fn, {raising(method): 1})
    assert got == outcome(inspect.unwrap(fn), {raising(method): 1})
    assert got is not None
    after = outcome(fn, {raising(method): 1, old: 1})
    assert after == outcome(inspect.unwrap(fn), {raising(method): 1, old: 1})
