"""The result names that 2.0.0 changed (#438, group A).

`Window.th0` and `WindowEdges.th0` are `threshold`, `WindowEdges.best` is
`delay`, `PrepulseThresholds.th0` is `baseline`, and coincidence_window's
`threshold0=` is `threshold=`. An old name raises an error that gives the
new one. The values and their order are as they were.
"""

import copy
import pickle

import numpy as np
import pytest

from msoaxon import Two, coincidence as co

GUIDE = "docs/migration-2.0.md"
WINDOW = co.Window(0.2, 48.0)
EDGES = co.WindowEdges(-0.1, 0.3, 0.05, 30.0)
PRE = co.PrepulseThresholds(48.0, np.array([50.0, 49.0]))
# class, old field -> new field
RENAMED = [
    (WINDOW, "th0", "threshold"),
    (EDGES, "th0", "threshold"),
    (EDGES, "best", "delay"),
    (PRE, "th0", "baseline"),
]
IDS = ["Window.th0", "WindowEdges.th0", "WindowEdges.best", "Prepulse.th0"]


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


@pytest.mark.parametrize(("result", "old", "new"), RENAMED, ids=IDS)
def test_an_old_field_raises_an_error_that_gives_the_new_one(result, old, new):
    name = type(result).__name__
    with pytest.raises(AttributeError) as caught:
        getattr(result, old)
    text = str(caught.value)
    assert text.startswith(f"{name}.{old} was renamed in msoaxon 2.0")
    assert f"use {name}.{new} " in text and GUIDE in text
    assert not hasattr(result, old)


@pytest.mark.parametrize("result", [WINDOW, EDGES, PRE])
def test_any_other_name_gets_pythons_own_error(result):
    with pytest.raises(AttributeError, match="has no attribute 'th1'"):
        result.th1  # noqa: B018


def test_the_window_takes_threshold_and_returns_it():
    got = co.coincidence_window(Two(), 0.1, delay_tol=1e-2, threshold=50.0)
    assert isinstance(got, co.Window)
    assert got.threshold == 50.0 and got.width > 0


def test_the_old_keyword_raises_an_error_that_gives_the_new_one():
    with pytest.raises(TypeError) as caught:
        co.coincidence_window(Two(), 0.1, delay_tol=1e-2, threshold0=50.0)
    text = str(caught.value)
    assert "unexpected keyword argument 'threshold0'" in text
    assert "threshold0= was renamed in msoaxon 2.0; use threshold= " in text
    assert GUIDE in text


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


@pytest.mark.parametrize(("result", "old", "new"), RENAMED, ids=IDS)
def test_replace_and_the_class_refuse_an_old_name(result, old, new):
    # Python's own TypeError: it names the old field, not the new one
    with pytest.raises(TypeError, match=old):
        result._replace(**{old: 1.0})
    values = result._asdict()
    values[old] = values.pop(new)
    with pytest.raises(TypeError, match=old):
        type(result)(**values)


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
