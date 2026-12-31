"""batch() and best_frequency() with a quantity that is no plain function.

Second review of #513: batch's hint for a keyword that 2.0.0 renamed or
removed asked the quantity for its name, which a functools.partial and an
object with __call__ do not have, and gave msoaxon's hint for a function
of the caller's own. The hint is for msoaxon's own functions, under any
partials; every other refusal is Python's own, as before the hint.
"""

import asyncio
import functools
import gc
import importlib
import inspect
import pkgutil
import sys
import threading
import types
from unittest import mock

import pytest

import msoaxon
from msoaxon import (
    Two,
    _batch,
    _checks,
    _dispatch,
    _namespaces,
    _removed,
    _watch,
    coincidence as co,
    multi,
    resonance,
    somatic,
    spiking,
)

GUIDE = "docs/migration-2.0.md"


def metric(cell, scale=1.0):
    return scale * cell.v0


def loose(cell, **kw):
    return float(len(kw))


class Metric:
    def __call__(self, cell, scale=1.0):
        return scale * cell.v0


class Lab:
    def metric(self, cell, scale=1.0):
        return scale * cell.v0


WINDOW = functools.partial(co.coincidence_window, margin=0.1)
# quantities that are not msoaxon's own, by what they are
THEIRS = {
    "function": metric,
    "lambda": lambda cell, scale=1.0: scale * cell.v0,
    "callable instance": Metric(),
    "method": Lab().metric,
    "partial": functools.partial(metric, scale=2.0),
    "nested partial": functools.partial(functools.partial(metric), scale=2.0),
}
# the keywords that msoaxon's own functions answer with a hint
OLD = ["threshold0", "mode", "other"]


def pythons(quantity, **kw):
    """The error that binding quantity's signature gives, as main's batch."""
    with pytest.raises(TypeError) as caught:
        inspect.signature(quantity).bind(None, **kw)
    return str(caught.value)


def renamed(caught, where):
    said = str(caught.value)
    start = f"{where} got an unexpected keyword argument 'threshold0'. "
    assert said.startswith(start), said
    assert "threshold0= was renamed in msoaxon 2.0; use threshold= " in said
    assert GUIDE in said
    return True


@pytest.mark.parametrize(
    "window",
    [
        WINDOW,
        functools.partial(WINDOW, max_delay=1.0),
        functools.partial(functools.partial(co.coincidence_window), margin=0.1),
    ],
    ids=["partial", "partial of a partial", "partial of an empty partial"],
)
def test_batch_gives_the_new_keyword_under_a_partial(window):
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(window, [Two()], workers=1, threshold0=48.0)
    assert renamed(caught, "coincidence_window()")


def test_batch_gives_the_new_keyword_that_a_partial_holds():
    window = functools.partial(co.coincidence_window, threshold0=48.0)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(window, [Two()], margin=0.1, workers=1)
    assert renamed(caught, "coincidence_window()")


def test_batch_gives_the_new_keyword_that_an_inner_partial_holds():
    inner = functools.partial(co.coincidence_window, threshold0=48.0)
    window = functools.partial(inner, margin=0.1)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(window, [Two()], workers=1)
    assert renamed(caught, "coincidence_window()")


def test_a_partial_with_any_other_wrong_keyword_is_refused_as_before():
    window = functools.partial(co.coincidence_window, other=1)
    with pytest.raises(ValueError, match="has incorrect arguments$"):
        msoaxon.batch(window, [Two()], margin=0.1, workers=1)


def test_batch_refuses_any_other_keyword_of_a_partial_as_python_does():
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(WINDOW, [Two()], workers=1, other=1)
    assert str(caught.value) == pythons(WINDOW, other=1)
    assert str(caught.value) == "got an unexpected keyword argument 'other'"


@pytest.mark.parametrize("name", OLD)
@pytest.mark.parametrize("kind", THEIRS)
def test_batch_refuses_a_keyword_of_their_quantity_as_python_does(kind, name):
    quantity = THEIRS[kind]
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(quantity, [Two()], workers=1, **{name: 1})
    said = str(caught.value)
    assert said == pythons(quantity, **{name: 1})
    assert said == f"got an unexpected keyword argument {name!r}"
    assert "msoaxon" not in said


@pytest.mark.parametrize("kind", THEIRS)
def test_batch_runs_their_quantity(kind):
    cell = Two()
    (row,) = msoaxon.batch(THEIRS[kind], [cell], workers=1, scale=3.0)
    assert row["error"] is None and row["value"] == 3.0 * cell.v0


@pytest.mark.parametrize("name", OLD)
def test_their_quantity_may_take_any_keyword(name):
    (row,) = msoaxon.batch(loose, [Two()], workers=1, **{name: 1})
    assert row["error"] is None and row["value"] == 1.0


def test_batch_runs_a_partial_of_msoaxons_own():
    window = functools.partial(co.coincidence_window, margin=0.1)
    (row,) = msoaxon.batch(
        window, [Two()], threshold=50.0, delay_tol=1e-2, workers=1
    )
    assert row["error"] is None and row["threshold"] == 50.0


@pytest.mark.parametrize(
    "window",
    [
        functools.partial(co.coincidence_window, max_delay=1.0),
        functools.partial(functools.partial(co.coincidence_window)),
    ],
    ids=["partial", "nested partial"],
)
def test_best_frequency_gives_the_new_keyword_under_a_partial(window):
    with pytest.raises(TypeError) as caught:
        resonance.best_frequency(
            window,
            Two(),
            [0.1, 0.2],
            maximum=True,
            kw={"threshold0": 48.0},
            workers=1,
            key=lambda found: found.width,
        )
    assert renamed(caught, "coincidence_window()")


def test_best_frequency_gives_the_new_keyword_that_a_partial_holds():
    window = functools.partial(co.coincidence_window, threshold0=48.0)
    with pytest.raises(TypeError) as caught:
        resonance.best_frequency(
            window,
            Two(),
            [0.1, 0.2],
            maximum=True,
            workers=1,
            key=lambda found: found.width,
        )
    assert renamed(caught, "coincidence_window()")


@pytest.mark.parametrize("kind", THEIRS)
def test_best_frequency_refuses_a_keyword_of_theirs_as_python_does(kind):
    def scan(cell, freq, scale=1.0):
        return THEIRS[kind](cell, scale) * freq

    with pytest.raises(TypeError) as caught:
        resonance.best_frequency(
            scan, Two(), [0.1, 0.2], maximum=True, kw={"mode": 1}, workers=1
        )
    assert "msoaxon" not in str(caught.value)
    assert "unexpected keyword argument 'mode'" in str(caught.value)


# Third review of #513: what is msoaxon's own is the very function that
# msoaxon's module holds under the name, not one that carries its name


def hinted():
    """(function, old keyword) for each of msoaxon's that batch refuses."""
    found = {}
    tables = [_removed.KEYWORDS, _removed.RENAMED_KEYWORDS]
    for where in sorted({key for table in tables for key in table}):
        module, name = where.rsplit(".", 1)
        fn = getattr(importlib.import_module(f"msoaxon.{module}"), name)
        for table in tables:
            for old in table.get(where, {}):
                found[f"{where} {old}"] = (fn, old)
    for info in pkgutil.iter_modules(msoaxon.__path__):
        if info.name.startswith("_"):
            continue
        module = importlib.import_module(f"msoaxon.{info.name}")
        for name, fn in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(fn):
                continue
            if next(iter(inspect.signature(fn).parameters), None) == "cell":
                found.setdefault(f"{info.name}.{name} node", (fn, "node"))
    refused = {}
    for case, (fn, old) in found.items():
        try:
            inspect.signature(fn).bind(None, **{old: 1})
        except TypeError:
            refused[case] = (fn, old)
    return dict(sorted(refused.items()))


HINTED = hinted()


def wrapped(fn):
    @functools.wraps(fn)
    def custom(cell, **kw):
        return cell.v0

    return custom


def test_the_cases_cover_the_tables_and_the_functions_of_a_cell():
    assert len(HINTED) > 30
    assert "coincidence.coincidence_window threshold0" in HINTED
    assert "somatic.rheobase_current node" in HINTED


@pytest.mark.parametrize("case", HINTED)
def test_batch_gives_the_hint_for_each_of_msoaxons_own(case):
    fn, old = HINTED[case]
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(fn, [Two()], workers=1, **{old: 1})
    said = str(caught.value)
    start = f"{fn.__name__}() got an unexpected keyword argument {old!r}. "
    assert said.startswith(start + f"{old}= was "), said
    assert "in msoaxon 2.0; " in said and GUIDE in said


@pytest.mark.parametrize("case", HINTED)
def test_a_function_that_wraps_one_of_msoaxons_is_the_callers(case):
    fn, old = HINTED[case]
    custom = wrapped(fn)
    assert custom.__module__ == fn.__module__
    assert custom.__qualname__ == fn.__qualname__
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(custom, [Two()], workers=1, **{old: 1})
    assert str(caught.value) == pythons(custom, **{old: 1})
    assert "msoaxon" not in str(caught.value)


@pytest.mark.parametrize("workers", [1, 2])
def test_the_reviews_case(workers):
    custom = wrapped(somatic.rheobase_current)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(custom, [Two()], node=1, workers=workers)
    assert str(caught.value) == "got an unexpected keyword argument 'node'"


@pytest.mark.parametrize("case", HINTED)
def test_a_partial_of_the_wrapping_function_is_refused_as_before(case):
    fn, old = HINTED[case]
    held = functools.partial(wrapped(fn), **{old: 1})
    # ValueError "has incorrect arguments", or the TypeError of a missing
    # argument where the function takes any keyword: as the binding says
    with pytest.raises((TypeError, ValueError)) as expected:
        inspect.signature(held).bind(None)
    with pytest.raises(type(expected.value)) as caught:
        msoaxon.batch(held, [Two()], workers=1)
    assert str(caught.value) == str(expected.value)
    assert "msoaxon 2.0" not in str(caught.value)
    given = functools.partial(wrapped(fn))
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(given, [Two()], workers=1, **{old: 1})
    assert str(caught.value) == pythons(given, **{old: 1})
    assert "msoaxon" not in str(caught.value)


def test_a_function_that_wraps_the_callers_is_the_callers():
    custom = wrapped(metric)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(custom, [Two()], workers=1, mode=1)
    assert str(caught.value) == "got an unexpected keyword argument 'mode'"


@pytest.mark.parametrize("old", ["node", "threshold0", "other"])
def test_a_function_with_msoaxons_name_set_by_hand_is_the_callers(old):
    def mine(cell, scale=1.0):
        return scale * cell.v0

    theirs = co.coincidence_window
    mine.__module__, mine.__name__ = theirs.__module__, theirs.__name__
    mine.__qualname__ = theirs.__qualname__
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(mine, [Two()], workers=1, **{old: 1})
    assert str(caught.value) == f"got an unexpected keyword argument {old!r}"
    (row,) = msoaxon.batch(mine, [Two()], workers=1, scale=2.0)
    assert row["error"] is None


@pytest.mark.parametrize("case", HINTED)
def test_a_copy_of_one_of_msoaxons_is_the_callers(case):
    fn, old = HINTED[case]
    copy = types.FunctionType(
        fn.__code__,
        fn.__globals__,
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    functools.update_wrapper(copy, fn)  # its name, module and __wrapped__
    copy.__wrapped__ = getattr(fn, "__wrapped__", fn)
    assert copy is not fn and copy.__module__ == fn.__module__
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(copy, [Two()], workers=1, **{old: 1})
    assert str(caught.value) == pythons(copy, **{old: 1})
    assert "msoaxon" not in str(caught.value)


def test_a_subclass_of_partial_over_msoaxons_own_is_the_callers():
    # fourth review: a subclass may have a __call__ of its own, so it gets
    # what main gives (this test expected the hint before)
    class Mine(functools.partial):
        pass

    window = Mine(co.coincidence_window, margin=0.1)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(window, [Two()], workers=1, threshold0=48.0)
    assert str(caught.value) == pythons(window, threshold0=48.0)
    assert "msoaxon" not in str(caught.value)


def test_a_name_that_msoaxon_gives_twice_is_one_function():
    # msoaxon.batch's own check of what it is given: the function of the
    # module and the one at the top of the package are the same object
    assert msoaxon.run is _dispatch.run
    assert msoaxon.run.__module__ == "msoaxon._dispatch"
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(msoaxon.run, [Two()], workers=1, node=1)
    assert str(caught.value).startswith("run() got an unexpected keyword ")
    assert "node= was removed in msoaxon 2.0" in str(caught.value)


# Fourth review of #513: deciding on a hint runs nothing of the caller's
# and cannot raise. What main raises for a quantity is what batch raises
# whenever there is no hint, type and text.


def mains(quantity, **kw):
    """(type, text) of what main's batch raises: its lines, in its order."""
    try:
        if _checks.internal(getattr(quantity, "__module__", None) or ""):
            _checks.refuse_mode(kw)
        sig = inspect.signature(quantity)
        seeded = "seed" in sig.parameters
        sig.bind(None, **kw, **({"seed": 0} if seeded else {}))
    except Exception as error:  # noqa: BLE001  (whatever it is, as it is)
        return type(error), str(error)
    return None


def batchs(quantity, workers=1, **kw):
    """(type, text) of what batch raises, or None."""
    try:
        msoaxon.batch(quantity, [Two()], workers=workers, **kw)
    except Exception as error:  # noqa: BLE001
        return type(error), str(error)
    return None


SIG = inspect.signature(lambda cell: None)


class Called:
    def __call__(self, cell):
        return cell.v0


class PartialWithCall(functools.partial):
    def __call__(self, cell):
        return cell.v0


class PartialSub(functools.partial):
    pass


class PartialBadFunc(functools.partial):
    __signature__ = SIG

    @property
    def func(self):
        raise RuntimeError("func read")


class PartialBadKeywords(functools.partial):
    __signature__ = SIG

    @property
    def keywords(self):
        raise RuntimeError("keywords read")


class FakePartial(Called):
    __signature__ = SIG

    @property
    def __class__(self):
        return functools.partial


class ModuleRaises(Called):
    @property
    def __module__(self):
        raise RuntimeError("module read")


class NoModule(Called):
    def __getattribute__(self, name):
        if name == "__module__":
            raise AttributeError(name)
        return object.__getattribute__(self, name)


class NameIsAList(Called):
    __module__ = "msoaxon.somatic"
    __signature__ = SIG

    def __getattr__(self, name):
        if name == "__name__":
            return []
        raise AttributeError(name)


class NameIsADict(NameIsAList):
    def __getattr__(self, name):
        if name == "__name__":
            return {}
        raise AttributeError(name)


class NameRaises(NameIsAList):
    def __getattr__(self, name):
        if name == "__name__":
            raise RuntimeError("name read")
        raise AttributeError(name)


class NameOfTheirs(Called):
    __module__ = "msoaxon.somatic"
    __name__ = "rheobase_current"


class Label(str):
    __slots__ = ()
    __hash__ = None


class HashRaises(str):
    __slots__ = ()

    def __hash__(self):
        raise RuntimeError("hash")


class Blank:
    __slots__ = ()


def labelled(label):
    def custom(cell):
        return cell.v0

    custom.__module__ = label
    return custom


def renamed_by_hand(name):
    def custom(cell):
        return cell.v0

    custom.__module__ = "msoaxon.somatic"
    custom.__name__ = name
    return custom


RHEOBASE = somatic.rheobase_current
# what the caller defines: name -> a function that makes the quantity
ODD = {
    "partial subclass with __call__": lambda: PartialWithCall(RHEOBASE),
    "partial of one": lambda: functools.partial(PartialWithCall(RHEOBASE)),
    "partial subclass of one": lambda: PartialSub(PartialWithCall(RHEOBASE)),
    "partial subclass with __call__ over theirs": lambda: PartialWithCall(
        metric
    ),
    "partial subclass": lambda: PartialSub(RHEOBASE),
    "partial of a partial subclass": lambda: functools.partial(
        PartialSub(RHEOBASE)
    ),
    "partial subclass, func raises": lambda: PartialBadFunc(metric),
    "partial subclass, keywords raise": lambda: PartialBadKeywords(metric),
    "Mock(spec=partial)": lambda: mock.Mock(spec=functools.partial),
    "object that says it is a partial": FakePartial,
    "partial of an object whose __module__ raises": lambda: functools.partial(
        ModuleRaises()
    ),
    "object whose __module__ raises": ModuleRaises,
    "object without __module__": NoModule,
    "object whose __name__ is a list": NameIsAList,
    "object whose __name__ is a dict": NameIsADict,
    "object whose __name__ raises": NameRaises,
    "object with msoaxon's module and name": NameOfTheirs,
    "function whose __module__ has no hash": lambda: labelled(
        Label("msoaxon.somatic")
    ),
    "function whose __module__'s hash raises": lambda: labelled(
        HashRaises("msoaxon.somatic")
    ),
    "function whose __module__ is a list": lambda: labelled([]),
    "function whose __module__ is no module": lambda: labelled(
        "msoaxon.nothing"
    ),
    "function named as one of msoaxon's": lambda: renamed_by_hand(
        "rheobase_current"
    ),
    "function named as nothing of msoaxon's": lambda: renamed_by_hand("x"),
    "function of theirs": lambda: metric,
}
KEYWORDS = [{"node": 1}, {"other": 1}, {"mode": 1}, {}]


def flattened(quantity):
    """Whether Python itself made quantity a plain partial of msoaxon's.

    functools.partial(p) of a partial p takes p's function and drops p,
    for a subclass too since Python 3.13 (unless p has attributes of its
    own): the result is an exact partial of rheobase_current, and calling
    it calls rheobase_current, not the subclass's __call__. It is then
    one of msoaxon's own under a partial, and gets the hint.
    """
    return type(quantity) is functools.partial and quantity.func is RHEOBASE


def test_python_drops_a_partial_subclass_under_a_partial_from_3_13():
    made = ODD["partial of one"]()
    assert flattened(made) is (sys.version_info >= (3, 13))
    assert flattened(ODD["partial of a partial subclass"]())
    marked = PartialWithCall(RHEOBASE)
    marked.marker = 1  # attributes of its own: Python keeps it
    kept = functools.partial(marked)
    assert not flattened(kept)
    assert batchs(kept, node=1) == mains(kept, node=1)
    assert batchs(kept, node=1)[1] == (
        "got an unexpected keyword argument 'node'"
    )


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("kw", KEYWORDS, ids=["node", "other", "mode", "none"])
@pytest.mark.parametrize("kind", ODD)
def test_batch_raises_what_main_raises_for_what_the_caller_defines(
    kind, kw, workers
):
    quantity = ODD[kind]()
    expected = mains(quantity, **kw)
    if flattened(quantity) and ("node" in kw or "mode" in kw):
        got = batchs(quantity, workers, **kw)
        assert got[0] is TypeError and f"{[*kw][0]}= was removed in" in got[1]
        return
    assert batchs(quantity, workers, **kw) == expected
    if kw and expected is not None:
        assert "node= was removed" not in expected[1]


@pytest.mark.parametrize(
    "kind", ["partial subclass with __call__", "partial subclass"]
)
def test_a_subclass_of_partial_gets_no_hint(kind):
    # main's text: whether it has a __call__ of its own or not
    got = batchs(ODD[kind](), node=1)
    assert got == (TypeError, "got an unexpected keyword argument 'node'")


@pytest.mark.parametrize(
    "module", [object(), Blank(), None, "msoaxon.somatic", mock.Mock()]
)
@pytest.mark.parametrize("kw", [{"node": 1}, {"unrelated": 1}])
def test_what_sys_modules_holds_does_not_matter(module, kw, monkeypatch):
    # sixth review: the decision does not read sys.modules (this test
    # expected no hint for a module replaced there, when it was read)
    before = batchs(RHEOBASE, **kw)
    monkeypatch.setitem(sys.modules, "msoaxon.somatic", module)
    assert batchs(RHEOBASE, **kw) == before
    assert before[0] is TypeError
    assert ("node= was removed in msoaxon" in before[1]) is ("node" in kw)


def test_a_module_that_no_longer_holds_the_function_gives_no_hint(monkeypatch):
    monkeypatch.setattr(somatic, "rheobase_current", metric)
    got = batchs(RHEOBASE, node=1)
    assert got == (TypeError, "got an unexpected keyword argument 'node'")


def test_the_hint_looks_only_at_exact_partials_and_functions():
    # the first wall: none of these reaches a line that could raise
    for kind, make in ODD.items():
        if not flattened(make()):
            assert _batch._hint(make(), {"node": 1}) is None, kind
    assert _batch._hint(RHEOBASE, {"node": 1}) is not None
    held = functools.partial(functools.partial(RHEOBASE, node=1))
    assert _batch._hint(held, {}) is not None


def test_an_error_while_deciding_on_a_hint_means_no_hint(monkeypatch):
    # the second wall: the first should make it unreachable, so break it
    def broken(fn, name):
        raise RuntimeError("the lookup broke")

    assert _batch._hint(RHEOBASE, {"node": 1}) is not None
    monkeypatch.setattr(_removed, "keyword", broken)
    assert _batch._hint(RHEOBASE, {"node": 1}) is None
    got = batchs(RHEOBASE, node=1)
    assert got == (TypeError, "got an unexpected keyword argument 'node'")


def test_every_quantity_of_msoaxons_is_a_plain_function_of_its_module():
    # what the hint goes by: an exact function, held under its name by a
    # module of msoaxon's (a plain module or _watch's counted one)
    kinds = set()
    for case, (fn, _) in HINTED.items():
        assert type(fn) is types.FunctionType, case
        module = sys.modules[fn.__module__]
        kinds.add(type(module).__name__)
        assert vars(module)[fn.__name__] is fn, case
    assert kinds <= {"module", "_Watched"}
    assert type(msoaxon.run) is types.FunctionType


# Fifth review of #513: the exact-type rule holds for every operand of the
# decision, not only for the callable: names, module names, every keyword
# key, each partial's keywords, and the walk under partials is bounded.

CALLED = []  # what of the caller's ran, while ARMED
ARMED = [False]


def ran(what):
    if ARMED[0]:
        CALLED.append(what)
        raise asyncio.CancelledError(what)  # a BaseException: no guard


class Trap(str):
    """A str whose every hook says that it ran (and raises, when armed)."""

    __slots__ = ()

    def __hash__(self):
        ran("hash")
        return super().__hash__()

    def __eq__(self, other):
        ran("eq")
        return super().__eq__(other)

    def __ne__(self, other):
        ran("ne")
        return super().__ne__(other)

    def __bool__(self):
        ran("bool")
        return True

    def __repr__(self):
        ran("repr")
        return super().__repr__()

    def __str__(self):
        ran("str")
        return super().__str__()

    def __format__(self, spec):
        ran("format")
        return super().__format__(spec)

    def startswith(self, *args):
        ran("startswith")
        return super().startswith(*args)


class Wrong(str):
    __slots__ = ()

    def __format__(self, spec):
        return "wrong"


class HashCancels(str):
    __slots__ = ()

    def __hash__(self):
        raise asyncio.CancelledError("hashed function name")


class Keys(dict):
    def __iter__(self):
        ran("iter")
        return super().__iter__()

    def keys(self):
        ran("keys")
        return super().keys()

    def __getitem__(self, item):
        ran("get")
        return super().__getitem__(item)


def theirs(module="msoaxon.somatic", name="rheobase_current"):
    def custom(cell):
        return cell.v0

    custom.__module__, custom.__name__ = module, name
    return custom


def chain(length, end, *, close=False):
    """Exact partials, each the func of the next; close=True makes a ring."""
    links = [functools.partial(metric) for _ in range(length)]
    for inner, outer in zip(links, links[1:], strict=False):
        outer.__setstate__((inner, (), {}, None))
    links[0].__setstate__((links[-1] if close else end, (), {}, None))
    links[-1].__signature__ = SIG  # main's binding: a TypeError for node=
    return links[-1]


def held(fn, keywords):
    """An exact partial of fn whose keywords went in by __setstate__."""
    made = functools.partial(fn)
    made.__setstate__((fn, (), keywords, None))
    return made


# name -> a function that makes (quantity, keywords); none gets a hint
OPERANDS = {
    "partial that is its own func": lambda: (chain(1, None, close=True), NODE),
    "ring of 2 partials": lambda: (chain(2, None, close=True), NODE),
    "ring of 3 partials": lambda: (chain(3, None, close=True), NODE),
    "1000 partials over msoaxon's": lambda: (chain(1000, RHEOBASE), NODE),
    "17 partials over msoaxon's": lambda: (
        chain(17, RHEOBASE),
        NODE,
    ),
    "function whose __name__ is a str subclass": lambda: (
        theirs(name=Trap("rheobase_current")),
        NODE,
    ),
    "function whose __name__'s hash cancels": lambda: (
        theirs(name=HashCancels("custom")),
        NODE,
    ),
    "function whose __module__ is a str subclass": lambda: (
        theirs(module=Trap("msoaxon.somatic"), name="custom"),
        NODE,
    ),
    "partial of one": lambda: (
        functools.partial(theirs(name=Trap("rheobase_current"))),
        NODE,
    ),
    "key that is a str subclass": lambda: (RHEOBASE, {Trap("node"): 1}),
    "key whose format is another word": lambda: (
        RHEOBASE,
        {Wrong("node"): 1},
    ),
    "key of a partial that is a str subclass": lambda: (
        functools.partial(RHEOBASE, **{Trap("node"): 1}),
        {},
    ),
    "key of an inner partial that is a str subclass": lambda: (
        chain(2, held(RHEOBASE, {Trap("node"): 1})),
        {"other": 1},  # so that main refuses
    ),
    "str subclass over a partial's key": lambda: (
        functools.partial(RHEOBASE, node=1),
        {Trap("node"): 2},
    ),
    "key over a partial's str subclass": lambda: (
        functools.partial(RHEOBASE, **{Trap("node"): 1}),
        {"node": 2},
    ),
    "str subclass over a partial of theirs": lambda: (
        functools.partial(metric, node=1),
        {Trap("node"): 2},
    ),
    "key over a str subclass in a partial of theirs": lambda: (
        functools.partial(metric, **{Trap("node"): 1}),
        {"node": 2},
    ),
    "dict subclass of str subclasses in a partial": lambda: (
        held(RHEOBASE, Keys({Trap("node"): 1})),
        {},
    ),
    "key of a partial that is no str": lambda: (held(RHEOBASE, {1: 2}), NODE),
}
NODE = {"node": 1}


def raised(call):
    """(type, text) of what call raises, a BaseException too, or None."""
    try:
        call()
    except BaseException as error:  # noqa: BLE001  (compared, not hidden)
        return type(error), str(error)
    return None


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("kind", OPERANDS)
def test_batch_raises_what_main_raises_for_each_odd_operand(kind, workers):
    quantity, kw = OPERANDS[kind]()
    expected = raised(lambda: mains(quantity, **kw))
    assert expected is None, expected  # main's lines raise no BaseException
    expected = mains(quantity, **kw)
    assert expected is not None and expected[0] in (TypeError, ValueError)
    got = raised(
        lambda: msoaxon.batch(quantity, [Two()], workers=workers, **kw)
    )
    assert got == expected
    assert "was removed in msoaxon" not in got[1]
    assert "wrong" not in got[1]


@pytest.mark.parametrize("kind", OPERANDS)
def test_the_first_wall_alone_gives_no_hint_and_runs_nothing(kind):
    # _owned has no guard: armed, anything of the caller's that ran would
    # raise a BaseException through it
    quantity, kw = OPERANDS[kind]()
    CALLED.clear()
    ARMED[0] = True
    try:
        found = _batch._owned(quantity, kw)
    finally:
        ARMED[0] = False
    assert found is None
    assert CALLED == []


@pytest.mark.parametrize("length", [1, 2, 3, 16])
def test_partials_up_to_the_bound_are_looked_under(length):
    quantity = chain(length, RHEOBASE)
    got = raised(lambda: msoaxon.batch(quantity, [Two()], workers=1, node=1))
    assert got[0] is TypeError
    assert got[1].startswith(
        "rheobase_current() got an unexpected keyword argument 'node'. node="
    )


def test_the_bound_on_partials_is_16():
    assert _batch.DEPTH == 16
    assert _batch._owned(chain(16, RHEOBASE), {}) is not None
    assert _batch._owned(chain(17, RHEOBASE), {}) is None


def test_a_partials_keywords_are_a_plain_dict_even_from_a_subclass():
    # CPython's partial.__setstate__ copies a dict subclass (3.11 to 3.14)
    made = held(RHEOBASE, Keys(node=1))
    assert type(made.keywords) is dict
    got = raised(lambda: msoaxon.batch(made, [Two()], workers=1))
    assert got[0] is TypeError and "node= was removed in msoaxon" in got[1]


def test_the_hint_names_the_keys_of_the_call_and_of_each_partial():
    fn, names = _batch._owned(
        chain(2, functools.partial(RHEOBASE, node=1)), {"other": 2}
    )
    assert fn is RHEOBASE and names == ["other", "node"]
    assert all(type(name) is str for name in names)


def test_the_text_of_the_hint_is_msoaxons_own():
    got = raised(lambda: msoaxon.batch(RHEOBASE, [Two()], workers=1, node=1))
    assert got == raised(
        lambda: msoaxon.batch(
            functools.partial(RHEOBASE, node=1), [Two()], workers=1
        )
    )
    said = _removed.keyword(RHEOBASE, "node")
    assert got[1] == (
        f"rheobase_current() got an unexpected keyword argument 'node'. {said}"
    )


def test_a_str_subclass_planted_as_a_key_is_not_asked(monkeypatch):
    # in sys.modules, and in a module's own dict: a lookup by hash would
    # compare the plain name with it, and its __eq__ would run
    alias = "msoaxon.zz_planted"
    module = types.ModuleType(alias)
    custom = theirs(module=alias, name="custom")
    vars(module)[Trap("custom")] = custom
    monkeypatch.setitem(sys.modules, Trap(alias), module)
    CALLED.clear()
    ARMED[0] = True
    try:
        found = _batch._owned(custom, {"node": 1})
        mine = _batch._owned(RHEOBASE, {"node": 1})
    finally:
        ARMED[0] = False
    assert found is None and CALLED == []
    assert mine == (RHEOBASE, ["node"])


# After the merge of #516 (I -> amp, stim_type -> stim, max_I -> max_amp):
# its old keywords get their hints through batch as well

NEXT = {
    "multi.mso_axon I": "amp",
    "multi.mso_axon stim_type": "stim",
    "two.two_cpt I": "amp",
    "two.two_cpt stim_type": "stim",
    "threshold.halving_threshold stim_type": "stim",
    "threshold.halving_threshold max_I": "max_amp",
    "threshold.halving_threshold factor": "criterion",
}


@pytest.mark.parametrize("held_by_a_partial", [False, True])
@pytest.mark.parametrize("case", NEXT)
def test_batch_gives_the_new_name_of_each_renamed_argument(
    case, held_by_a_partial
):
    fn, old = HINTED[case]
    if held_by_a_partial:
        quantity, kw = functools.partial(fn, **{old: 1}), {}
    else:
        quantity, kw = fn, {old: 1}
    got = raised(lambda: msoaxon.batch(quantity, [Two()], workers=1, **kw))
    assert got[0] is TypeError
    assert got[1].startswith(
        f"{fn.__name__}() got an unexpected keyword argument {old!r}. "
        f"{old}= was renamed in msoaxon 2.0; use {NEXT[case]}= (see "
    )


@pytest.mark.parametrize("old", ["I", "stim_type", "max_I"])
def test_a_function_without_the_old_argument_gets_no_hint_for_it(old):
    got = raised(
        lambda: msoaxon.batch(RHEOBASE, [Two()], workers=1, **{old: 1})
    )
    assert got == (TypeError, f"got an unexpected keyword argument {old!r}")


# Sixth review of #513: the decision reads no dict that other code can
# resize. msoaxon's modules give their own namespaces at import
# (_namespaces.NAMESPACES), and sys.modules is not read at all.

WINDOW_CALL = {"margin": 0.1, "threshold0": 48.0}


def window_hint():
    got = raised(
        lambda: msoaxon.batch(
            co.coincidence_window, [Two()], workers=1, **WINDOW_CALL
        )
    )
    return got[0] is TypeError and "; use threshold= (see " in got[1]


def in_the_decision():
    """Whether a frame of batch's hint decision is running in this thread."""
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_globals is vars(_batch) and frame.f_code.co_name in (
            "_hint",
            "_owned",
            "_held",
            "_find",
            "_names",
        ):
            return True
        frame = frame.f_back
    return False


def test_a_collection_that_adds_a_module_in_the_decision_keeps_the_hint():
    # as a finalizer that imports does: here every collection that starts
    # inside the decision puts a new module into sys.modules
    added = []

    def collected(phase, info):
        if phase == "start" and in_the_decision():
            name = f"zz_review_{len(added)}"
            sys.modules[name] = types.ModuleType(name)
            added.append(name)

    old = gc.get_threshold()
    gc.callbacks.append(collected)
    try:
        gc.set_threshold(1, 1, 1)
        hints = [window_hint() for _ in range(100)]
    finally:
        gc.set_threshold(*old)
        gc.callbacks.remove(collected)
        for name in added:
            del sys.modules[name]
    assert len(added) >= 100  # collections did start inside the decision
    assert hints == [True] * 100


def test_a_finalizer_that_imports_keeps_the_hint():
    # the review's default_gc.py, with the collection forced to be due
    class Pending:
        def __init__(self):
            self.cycle = self

        def __del__(self):
            import colorsys  # noqa: F401, PLC0415

    hints = []
    old = gc.get_threshold()
    try:
        for _ in range(100):
            gc.collect()
            sys.modules.pop("colorsys", None)
            Pending()
            gc.set_threshold(1, 1, 1)
            hints.append(window_hint())
            gc.set_threshold(*old)
    finally:
        gc.set_threshold(*old)
    assert hints == [True] * 100


def test_a_thread_that_changes_sys_modules_keeps_the_hint():
    stop = threading.Event()

    def change():
        while not stop.is_set():
            sys.modules["zz_review_thread"] = types.ModuleType("zz")
            del sys.modules["zz_review_thread"]

    worker = threading.Thread(target=change)
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    worker.start()
    try:
        hints = [window_hint() for _ in range(100)]
    finally:
        stop.set()
        worker.join()
        sys.setswitchinterval(old)
    assert hints == [True] * 100


def test_the_decision_reads_only_what_msoaxon_registered():
    assert not hasattr(_batch, "_find")
    for fn in (_batch._hint, _batch._owned, _batch._held, _batch._names):
        assert "sys" not in fn.__code__.co_names, fn.__name__
    held = _namespaces.NAMESPACES
    assert type(held) is list and len(held) >= 10
    assert all(type(namespace) is dict for namespace in held)
    names = {namespace["__name__"] for namespace in held}
    assert {"msoaxon.spiking", "msoaxon.somatic", "msoaxon._dispatch"} <= names
    assert all(name.startswith("msoaxon.") for name in names)
    for namespace in held:  # the module's own dict, not a copy
        assert vars(sys.modules[namespace["__name__"]]) is namespace


def test_every_hinted_function_is_in_a_registered_namespace():
    for case, (fn, _) in HINTED.items():
        assert _batch._held(fn), case
    assert _batch._held(msoaxon.run) and _batch._held(_dispatch.run)
    assert _batch._held(msoaxon.mso_axon) and _batch._held(msoaxon.two_cpt)


def test_a_function_defined_in_one_module_and_held_by_another_is_found():
    # a decorated function is the wrapper, whose globals are the
    # decorator's module; the module that holds it is what counts
    fn = msoaxon.mso_axon
    assert fn.__globals__ is not vars(multi)
    assert vars(multi)["mso_axon"] is fn and _batch._held(fn)
    got = raised(lambda: msoaxon.batch(fn, [Two()], workers=1, I=1))
    assert got[0] is TypeError and "I= was renamed in msoaxon 2.0" in got[1]


def test_registering_a_module_twice_holds_it_once():
    before = list(_namespaces.NAMESPACES)
    _namespaces.register(spiking.__name__)  # as a reload of it would
    assert len(_namespaces.NAMESPACES) == len(before)
    assert all(
        a is b for a, b in zip(_namespaces.NAMESPACES, before, strict=True)
    )


@pytest.mark.parametrize("kind", [types.ModuleType, _watch._Watched])
def test_a_module_put_into_sys_modules_is_not_msoaxons(kind, monkeypatch):
    # the fifth review's msoaxon.zz_review: it never registered itself
    alias = "msoaxon.zz_review"
    custom = theirs(module=alias, name="custom")
    module = kind(alias)
    module.custom = custom
    monkeypatch.setitem(sys.modules, alias, module)
    assert not _batch._held(custom)
    assert batchs(custom, node=1) == mains(custom, node=1)
    assert batchs(custom, node=1)[1] == (
        "got an unexpected keyword argument 'node'"
    )
