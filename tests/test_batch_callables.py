"""batch() and best_frequency() with a quantity that is no plain function.

Second review of #513: batch's hint for a keyword that 2.0.0 renamed or
removed asked the quantity for its name, which a functools.partial and an
object with __call__ do not have, and gave msoaxon's hint for a function
of the caller's own. The hint is for msoaxon's own functions, under any
partials; every other refusal is Python's own, as before the hint.
"""

import functools
import inspect

import pytest

import msoaxon
from msoaxon import Two, coincidence as co, resonance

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
