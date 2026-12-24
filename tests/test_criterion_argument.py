"""The spike criterion is `criterion` in every public function (#438, C).

halving_threshold, spiking, spike_indices and count_spikes called it
`factor`. The old keyword raises an error that gives the new one; a call
that gives it by position is as it was.
"""

import inspect
import math

import numpy as np
import pytest

from msoaxon import coincidence, spiking, threshold

GUIDE = "docs/migration-2.0.md"
X = np.array([[0.0, 2.0], [0.0, 0.0], [0.0, 3.0]])
SOMA, AXON = [0.0, 0.0, 0.0, 0.0], [0.0, 11.0, -1.0, 12.0]
# function -> the position of the criterion among its arguments
PLACE = {
    spiking.spiking: 1,
    spiking.spike_indices: 2,
    spiking.count_spikes: 2,
    threshold.halving_threshold: 3,
}
# function -> its other arguments by position, and those after the criterion
# by the name the function gives them (another change may rename one)
CALLS = {
    spiking.spiking: ((X,), ("two",)),
    spiking.spike_indices: ((SOMA, AXON), ()),
    spiking.count_spikes: ((SOMA, AXON), ()),
    threshold.halving_threshold: (("EPSGpair", 0, 3), (100.0,)),
}
IDS = [fn.__name__ for fn in CALLS]


def call(fn, value, name=None):
    """Calls fn with the criterion by position, or by the keyword `name`."""
    before, after = CALLS[fn]
    if name is None:
        return fn(*before, value, *after)
    names = list(inspect.signature(fn).parameters)[len(before) + 1 :]
    return fn(*before, **{name: value}, **dict(zip(names, after, strict=False)))


@pytest.mark.parametrize("fn", CALLS, ids=IDS)
def test_the_argument_is_called_criterion_in_its_old_place(fn):
    names = list(inspect.signature(fn).parameters)
    assert names[PLACE[fn]] == "criterion"
    assert "factor" not in names


@pytest.mark.parametrize("fn", CALLS, ids=IDS)
def test_the_keyword_gives_what_the_position_gives(fn):
    by_place, by_name = call(fn, 1.5), call(fn, 1.5, "criterion")
    assert np.array_equal(by_place, by_name)
    assert type(by_place) is type(by_name)


def test_a_call_by_position_gives_what_it_gave():
    assert spiking.spiking(X, 1.5, "two").tolist() == [[0, 1], [0, 0], [0, 1]]
    assert spiking.spiking(X, 2.5, "two").tolist() == [[0, 0], [0, 0], [0, 1]]
    assert spiking.spike_indices(SOMA, AXON, 10.0) == [1, 3]
    assert spiking.spike_indices(SOMA, AXON, 11.5) == [3]
    assert spiking.count_spikes(SOMA, AXON, 10.0) == 2
    assert threshold.halving_threshold("EPSGpair", 0, 3, 10.0, 100.0) == (
        [],
        [],
    )


@pytest.mark.parametrize("fn", CALLS, ids=IDS)
def test_the_old_keyword_raises_an_error_that_gives_the_new_one(fn):
    with pytest.raises(TypeError) as caught:
        call(fn, 1.5, "factor")
    text = str(caught.value)
    assert text.startswith(
        f"{fn.__name__}() got an unexpected keyword argument 'factor'. "
        "factor= was removed in msoaxon 2.0; use criterion= (see "
    )
    assert GUIDE in text and "criterion" in text.split("keywords are")[1]


@pytest.mark.parametrize("fn", CALLS, ids=IDS)
def test_a_wrong_criterion_is_named_as_the_caller_gave_it(fn):
    with pytest.raises(ValueError) as caught:
        call(fn, math.nan)
    assert str(caught.value) == (
        f"criterion must be finite, got nan (criterion of {fn.__name__}())"
    )
    with pytest.raises(TypeError, match=r"^criterion must be a number, not"):
        call(fn, True)


def test_halving_threshold_needs_a_criterion_above_0():
    with pytest.raises(ValueError, match=r"^criterion must be > 0, got 0.0"):
        threshold.halving_threshold("EPSGpair", 0, 3, 0.0, 100.0)


@pytest.mark.parametrize("fn", CALLS, ids=IDS)
def test_another_unknown_keyword_is_still_a_type_error(fn):
    before, after = CALLS[fn]
    with pytest.raises(TypeError, match="unexpected keyword argument 'other'"):
        fn(*before, 1.5, *after, other=1.0)


@pytest.mark.parametrize("fn", CALLS, ids=IDS)
def test_the_criterion_here_is_a_number_and_no_relative(fn):
    # coincidence's and somatic's `criterion` also take a Relative: these
    # four take the multiple of the resting slope only, and say so
    with pytest.raises(TypeError) as caught:
        call(fn, coincidence.Relative(0.5), "criterion")
    said = str(caught.value)
    assert said.startswith("criterion must be a number, got a "), said
    assert "Relative is not taken" in said
    assert said.endswith(f"(criterion of {fn.__name__}())")
