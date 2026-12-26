"""The sixteenth review of #465: the list of kinds holds only what is sure.

A kind is on the list of what is refused by name as `syn` or `inh` only
if no attribute can be set on an object of it and none of the fields can
be read through it. A bound method hands out its function's attributes,
so it is not on the list. An iterator is not on it either: Python has
many kinds of them, and each ran 1.x's code, so each still does.

The lists of NumPy's scalar classes are written out by name. They are
not read from numpy.sctypeDict, which a caller can add a class to.
"""

import dataclasses
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

import msoaxon
from msoaxon import Two, _checks, coincidence
from msoaxon.synaptic import Inhibition, SynParams

FIELDS = {**vars(SynParams()), **vars(Inhibition())}


def step(syn):
    return msoaxon.run(Two(), "step", 0.2, 0.6, 50.0, 1.0, syn=syn)


def probability(inh):
    return coincidence.spike_probability(
        Two(), [0.0], 60.0, n_trials=1, workers=1, seed=1, inh=inh
    )


def same(got, want):
    return len(got[0]) == len(want[0]) and np.array_equal(got[1], want[1])


# --- a bound method has its function's attributes ----------------------------


def made_method():
    def holder(self):
        return None

    bound = types.MethodType(holder, object())
    vars(bound).update(FIELDS)
    return bound


def instance_method():
    class Mine:
        def holder(self):
            return None

    vars(Mine.holder).update(FIELDS)
    return Mine().holder


@pytest.mark.parametrize("make", [made_method, instance_method])
def test_a_method_whose_function_has_the_fields_is_a_syn_as_in_1x(make):
    assert same(step(make()), step(None))


@pytest.mark.parametrize("make", [made_method, instance_method])
def test_a_method_whose_function_has_the_fields_is_an_inh_as_in_1x(make):
    assert probability(make()).tolist() == probability(Inhibition()).tolist()


def test_no_field_can_be_read_through_a_class_on_the_list():
    # by the class: none has an attribute with the name of a field, and
    # none has a __getattr__ that could supply one
    names = {
        field.name
        for kind in (SynParams, Inhibition)
        for field in dataclasses.fields(kind)
    }
    for kind in _checks._NO_OBJECT:
        assert not hasattr(kind, "__getattr__"), kind
        assert not names & set(dir(kind)), kind


# --- an iterator is none of the kinds: as in 1.x ------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: iter([1.0]),
        lambda: reversed([]),
        lambda: reversed((1, 2)),
        lambda: iter(range(10**30)),
        lambda: iter("a"),
        lambda: map(abs, [1.0]),
        lambda: zip([1.0], strict=True),
        lambda: enumerate([1.0]),
    ],
    ids=[
        *("of a list", "of a list, reversed", "of a tuple, reversed"),
        *("of a long range", "of text", "a map", "a zip", "an enumerate"),
    ],
)
def test_an_iterator_as_syn_fails_as_in_1x(make):
    assert _checks.callers_own(make())
    with pytest.raises(AttributeError, match="epsg_tau"):
        step(make())


class Array(np.ndarray):
    pass


def test_an_array_class_without_the_fields_fails_as_in_1x():
    with pytest.raises(ValueError, match="truth value"):
        step(np.ones(2).view(Array))
    with pytest.raises(AttributeError, match="epsg_tau"):
        step(np.ones(1).view(Array))


def test_an_array_class_that_says_it_is_false_runs_the_default_as_in_1x():
    assert same(step(np.zeros(1).view(Array)), step(None))


# --- NumPy's scalar classes, by name ------------------------------------------


def test_the_numpy_scalars_by_name_are_all_that_numpy_has():
    # in a new interpreter, where nothing was added to the registry
    code = (
        "import numpy as np; from msoaxon import _checks; "
        "assert set(_checks._NUMPY_SCALARS) == "
        "set(np.sctypeDict.values()) - {np.object_}"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


REGISTERED = """
import numpy as np

class Mine(np.float64):
    sine_freq = 100.0
    asked = []

    def __float__(self):
        Mine.asked.append("float")
        return 1.0

np.sctypeDict["mine"] = Mine

import msoaxon
from msoaxon import Two, _checks

assert Mine not in _checks.PLAIN
assert Mine not in _checks._NO_OBJECT
assert _checks.callers_own(Mine(1.0))
try:
    msoaxon.run(Two(), "step", Mine(0.2), 0.6, 50.0, 1.0)
except _checks.NotPlainError:
    pass
else:
    raise AssertionError("taken as a plain number")
assert Mine.asked == []
print("as a class of the caller's")
"""


def test_a_class_added_to_numpy_s_registry_is_a_class_of_the_caller_s(
    tmp_path: pathlib.Path,
):
    script = tmp_path / "registered.py"
    script.write_text(REGISTERED, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "as a class of the caller's" in done.stdout
