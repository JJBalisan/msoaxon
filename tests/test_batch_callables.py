"""batch() and best_frequency() with a quantity that is no plain function.

Second review of #513: batch's hint for a keyword that 2.0.0 renamed or
removed asked the quantity for its name, which a functools.partial and an
object with __call__ do not have, and gave msoaxon's hint for a function
of the caller's own. The hint is for msoaxon's own functions, under any
partials; every other refusal is Python's own, as before the hint.
"""

import functools
import importlib
import inspect
import pkgutil
import types

import pytest

import msoaxon
from msoaxon import (
    Two,
    _dispatch,
    _removed,
    coincidence as co,
    resonance,
    somatic,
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


def test_a_subclass_of_partial_over_msoaxons_own_is_a_partial():
    class Mine(functools.partial):
        pass

    window = Mine(co.coincidence_window, margin=0.1)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(window, [Two()], workers=1, threshold0=48.0)
    assert renamed(caught, "coincidence_window()")


def test_a_name_that_msoaxon_gives_twice_is_one_function():
    # msoaxon.batch's own check of what it is given: the function of the
    # module and the one at the top of the package are the same object
    assert msoaxon.run is _dispatch.run
    assert msoaxon.run.__module__ == "msoaxon._dispatch"
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(msoaxon.run, [Two()], workers=1, node=1)
    assert str(caught.value).startswith("run() got an unexpected keyword ")
    assert "node= was removed in msoaxon 2.0" in str(caught.value)
