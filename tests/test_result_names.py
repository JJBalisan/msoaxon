"""The result names that 2.0.0 changed (#438, group A).

`Window.th0` and `WindowEdges.th0` are `threshold`, `WindowEdges.best` is
`delay`, `PrepulseThresholds.th0` is `baseline`, and coincidence_window's
`threshold0=` is `threshold=`. An old name raises an error that gives the
new one. The values and their order are as they were.
"""

import copy
import inspect
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import Two, coincidence as co

WINDOW = co.Window(0.2, 48.0)
EDGES = co.WindowEdges(-0.1, 0.3, 0.05, 30.0)
PRE = co.PrepulseThresholds(48.0, np.array([50.0, 49.0]))


def test_the_fields_have_the_new_names_in_the_old_order():
    assert co.Window._fields == ("width", "threshold")
    assert co.WindowEdges._fields == ("lo", "hi", "delay", "threshold")
    assert co.PrepulseThresholds._fields == ("baseline", "thresholds")


def test_the_new_names_give_the_values():
    assert (WINDOW.width, WINDOW.threshold) == (0.2, 48.0)
    assert (EDGES.lo, EDGES.hi) == (-0.1, 0.3)
    assert (EDGES.delay, EDGES.threshold) == (0.05, 30.0)
    assert PRE.baseline == 48.0
    assert PRE.thresholds.tolist() == [50.0, 49.0]


@pytest.mark.parametrize("result", [WINDOW, EDGES, PRE])
def test_any_other_name_gets_pythons_own_error(result):
    with pytest.raises(AttributeError, match="has no attribute 'th1'"):
        result.th1  # noqa: B018


def test_the_window_takes_threshold_and_returns_it():
    got = co.coincidence_window(Two(), 0.1, delay_tol=1e-2, threshold=50.0)
    assert isinstance(got, co.Window)
    assert got.threshold == 50.0 and got.width > 0


def test_a_wrong_threshold_is_named_as_the_caller_gave_it():
    with pytest.raises(ValueError, match=r"^threshold must be > 0"):
        co.coincidence_window(Two(), 0.1, threshold=0.0)
    with pytest.raises(ValueError, match=r"^threshold does not apply"):
        co.coincidence_window(Two(), 0.1, threshold=48.0, dt_inh=-0.2)


def test_a_result_unpacks_and_indexes_as_before():
    width, threshold = WINDOW
    assert (width, threshold) == (0.2, 48.0) == (WINDOW[0], WINDOW[1])
    lo, hi, delay, threshold = EDGES
    assert (lo, hi, delay, threshold) == (-0.1, 0.3, 0.05, 30.0)
    baseline, thresholds = PRE
    assert baseline == 48.0 and thresholds is PRE.thresholds


def test_asdict_and_replace_use_the_new_names():
    assert WINDOW._asdict() == {"width": 0.2, "threshold": 48.0}
    assert list(EDGES._asdict()) == ["lo", "hi", "delay", "threshold"]
    assert list(PRE._asdict()) == ["baseline", "thresholds"]
    assert WINDOW._replace(threshold=1.0) == (0.2, 1.0)
    assert EDGES._replace(delay=0.0, threshold=1.0) == (-0.1, 0.3, 0.0, 1.0)
    assert PRE._replace(baseline=1.0).baseline == 1.0
    assert co.Window(width=0.2, threshold=48.0) == WINDOW


# result, a name it does not have, a field it has
FIELDS = [
    (WINDOW, "th0", "threshold"),
    (EDGES, "th0", "threshold"),
    (EDGES, "best", "delay"),
    (PRE, "th0", "baseline"),
]
IDS = ["Window.th0", "WindowEdges.th0", "WindowEdges.best", "Prepulse.th0"]


@pytest.mark.parametrize(("result", "wrong", "field"), FIELDS, ids=IDS)
def test_the_class_and_replace_take_the_fields_only(result, wrong, field):
    values = result._asdict()
    values[wrong] = values.pop(field)
    name = type(result).__name__
    text = f"^{name}.*got an unexpected keyword argument '{wrong}'"
    with pytest.raises(TypeError, match=text):
        type(result)(**values)
    place = result._fields.index(field)
    with pytest.raises(TypeError, match=text):  # with some by position
        type(result)(*result[:place], **{wrong: 1.0})
    with pytest.raises((TypeError, ValueError), match=wrong):
        result._replace(**{wrong: 1.0})
    with pytest.raises(AttributeError, match=f"no attribute '{wrong}'"):
        getattr(result, wrong)


@pytest.mark.skipif(not hasattr(copy, "replace"), reason="Python 3.13 on")
@pytest.mark.parametrize(("result", "wrong", "field"), FIELDS, ids=IDS)
def test_copy_replace_takes_the_fields_only(result, wrong, field):
    with pytest.raises((TypeError, ValueError), match=wrong):
        copy.replace(result, **{wrong: 1.0})
    again = copy.replace(result, **{field: 1.0})
    assert again == result._replace(**{field: 1.0})
    assert type(again) is type(result)


@pytest.mark.parametrize("result", [WINDOW, EDGES, PRE])
def test_any_other_wrong_name_gets_pythons_own_error(result):
    # a TypeError from the class; from _replace a ValueError before
    # Python 3.13 and a TypeError since
    with pytest.raises(TypeError, match="other") as caught:
        type(result)(*result, other=1.0)
    assert "renamed" not in str(caught.value)
    with pytest.raises((TypeError, ValueError), match="other") as caught:
        result._replace(other=1.0)
    assert "renamed" not in str(caught.value)
    with pytest.raises(TypeError, match="missing"):
        type(result)()


SHOWN = {
    co.Window: (
        "(width: float, threshold: float)",
        "Window(width=0.2, threshold=48.0)",
    ),
    co.WindowEdges: (
        "(lo: float, hi: float, delay: float, threshold: float)",
        "WindowEdges(lo=-0.1, hi=0.3, delay=0.05, threshold=30.0)",
    ),
    co.PrepulseThresholds: (
        "(baseline: float, thresholds: numpy.ndarray)",
        "PrepulseThresholds(baseline=48.0, thresholds=array([50., 49.]))",
    ),
}


@pytest.mark.parametrize("result", [WINDOW, EDGES, PRE])
def test_a_result_is_made_and_shown_as_any_named_tuple(result):
    cls = type(result)
    signature, shown = SHOWN[cls]
    assert str(inspect.signature(cls)) == signature
    assert repr(result) == shown
    plain = tuple(result)
    assert type(plain) is tuple and len(plain) == len(cls._fields)
    for made in (
        cls(*plain),
        cls(**result._asdict()),
        cls._make(plain),
        cls._make(iter(plain)),
        result._replace(),
    ):
        assert type(made) is cls
        assert all(a is b for a, b in zip(made, plain, strict=True))
    assert cls.__new__.__name__ == "__new__"
    assert cls._replace.__name__ == "_replace"
    assert cls.__match_args__ == cls._fields
    assert cls.__getnewargs__(result) == plain


@pytest.mark.parametrize("result", [WINDOW, EDGES])
def test_a_result_is_equal_and_hashes_as_its_tuple(result):
    assert result == tuple(result) and tuple(result) == result
    assert hash(result) == hash(tuple(result))
    assert {result: 1}[tuple(result)] == 1
    assert result != tuple(result)[:-1]


def test_batch_still_refuses_any_other_keyword_as_python_does():
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(co.coincidence_window, [Two()], margin=0.1, other=1)
    assert str(caught.value) == "got an unexpected keyword argument 'other'"


def test_the_rows_of_batch_have_the_new_names():
    (row,) = msoaxon.batch(
        co.coincidence_window,
        [Two()],
        margin=0.1,
        threshold=50.0,
        delay_tol=1e-2,
        workers=1,
    )
    assert row["error"] is None and row["threshold"] == 50.0
    assert row["width"] > 0 and "th0" not in row


@pytest.mark.parametrize("result", [WINDOW, EDGES])
def test_a_result_survives_a_pickle_and_a_copy(result):
    for same in (
        pickle.loads(pickle.dumps(result)),  # noqa: S301
        copy.copy(result),
        copy.deepcopy(result),
    ):
        assert type(same) is type(result) and same == result


def test_a_pickle_holds_the_values_and_no_field_name():
    # so one made before the names changed loads with the new names
    for result in (WINDOW, EDGES, PRE):
        for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
            data = pickle.dumps(result, protocol)
            for name in result._fields:
                assert name.encode() not in data
    same = pickle.loads(pickle.dumps(PRE))  # noqa: S301
    assert same.baseline == 48.0
    assert same.thresholds.tolist() == [50.0, 49.0]
