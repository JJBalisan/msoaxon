"""A Two that has no axonal Na needs no gNa2, at any node (#438).

A Two at another node than 3 and 5 is refused at its use unless its params
give gNa2 (tests/test_uncalibrated_two.py). The owner's second decision of
25 December 2026: not where its model_type has no axonal Na, as the value
is not used there. Such a cell runs as in 1.14.0. Nothing is filled in for
it: its params stay as they were given, and two.get_params has 0 nS.
"""

import copy
import dataclasses
import functools
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Two,
    _common,
    coincidence,
    measure,
    models,
    resonance,
    somatic,
    two,
)

NO_NA = [
    "active-KLT",
    "active-H",
    "active-KLT+H",
    "active-KHT",
    "active-sodium",  # TwoCpt.m's own spelling is "Active-sodium"
    "passive",
]
WITH_NA = ["active-full", "Active-sodium"]
NODES = [2, 4, 9, 45]


class Mine(Two):
    """A cell of a class of the caller's."""


def step(cell):
    return msoaxon.run(cell, "step", 0.2, 0.6, 3000.0, 2.0)


# the ways to use a cell; a low ceiling where one is taken, as none fires
CALLS = {
    "run": step,
    "coincident_threshold": lambda c: coincidence.coincident_threshold(
        c, 0.1, ceiling=100.0
    ),
    "rheobase_current": somatic.rheobase_current,
    "step_response": lambda c: somatic.step_response(c, 3000.0),
    "passive_response": measure.passive_response,
    "soma_impedance": lambda c: resonance.soma_impedance(c, 300.0),
    "sine_threshold_current": lambda c: resonance.sine_threshold_current(
        c, 300.0, ceiling=5000.0
    ),
    "spike_probability": lambda c: coincidence.spike_probability(
        c, [0.0], 30.0, n_trials=2, workers=1
    ),
}


def same(a, b):
    """Asserts that two results are the same to the last bit."""
    if dataclasses.is_dataclass(a):
        a, b = dataclasses.astuple(a), dataclasses.astuple(b)
    if isinstance(a, tuple | list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    elif a is None or isinstance(a, str):
        assert a == b
    else:
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def refused(cell):
    with pytest.raises(ValueError, match="no calibrated axonal Na") as caught:
        step(cell)
    return str(caught.value)


def test_the_two_lists_are_the_model_s_own():
    assert sorted(NO_NA + WITH_NA) == sorted(_common.MODEL_TYPES)
    for node in NODES:
        for name in NO_NA:
            assert two.get_params(-68.0, node, 1, name).gNa2 == 0.0
        for name in WITH_NA:
            assert two.get_params(-68.0, node, 1, name).gNa2 == 140.0


def test_the_model_and_its_check_read_one_list(monkeypatch):
    # so that they cannot differ after an edit of one of them (#563)
    refused(Two(node=9, model_type="Active-sodium"))
    monkeypatch.setattr(_common, "TWO_NA_MODEL_TYPES", ("active-full",))
    assert two.get_params(-68.0, 9, 1, "Active-sodium").gNa2 == 0.0
    step(Two(node=9, model_type="Active-sodium"))
    refused(Two(node=9, model_type="active-full"))


@pytest.mark.parametrize("kind", [Two, Mine])
@pytest.mark.parametrize("node", NODES)
@pytest.mark.parametrize("model_type", NO_NA)
def test_the_run_is_the_one_with_any_value(model_type, node, kind):
    got = step(kind(node=node, model_type=model_type))
    for value in (0.0, 140.0, None):
        params = {"gNa2": value}
        same(got, step(kind(node=node, model_type=model_type, params=params)))
    # and the one of the model's own function, as in 1.14.0
    same(
        got,
        two.two_cpt("step", 0.2, 0.6, 3000.0, node, model_type, 2.0, -68.0, 1),
    )


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("model_type", NO_NA)
def test_each_use_takes_it(model_type, call):
    cell = Two(node=9, model_type=model_type)
    got = CALLS[call](cell)
    for value in (0.0, 140.0):
        given = dataclasses.replace(cell, params={"gNa2": value})
        same(got, CALLS[call](given))


def test_a_function_that_needs_a_spike_says_that_there_is_none():
    cell = Two(node=9, model_type="active-H")
    with pytest.raises(ValueError, match="no EPSG pair up to the ceiling"):
        coincidence.axon_spike_height(cell)


@pytest.mark.parametrize("model_type", WITH_NA)
@pytest.mark.parametrize("node", NODES)
def test_a_type_with_na_is_refused_as_it_was(node, model_type):
    text = refused(Two(node=node, model_type=model_type))
    assert text == (
        f"a Two at node {node} has no calibrated axonal Na conductance: "
        "TwoCpt.m gives one for nodes 3 and 5 only, and 140 nS, "
        'uncalibrated, to every other. Give it as params={"gNa2": ...} '
        "[nS]; coincidence.calibrated_gna2(cell, target) finds the one at "
        "which this cell's pair threshold is `target`"
    )


def test_a_batch_in_place_and_in_a_pool():
    cells = [Two(node=9, model_type=name) for name in NO_NA]
    cells.append(Two(node=9))
    fn = functools.partial(measure.passive_response, n_grid=501)
    here = msoaxon.batch(fn, cells, workers=1)
    pool = msoaxon.batch(fn, cells, workers=2)
    for rows in (here, pool):
        assert [row["error"] for row in rows[:-1]] == [None] * len(NO_NA)
        assert rows[-1]["error"].startswith("ValueError: a Two at node 9 has")
    for a, b in zip(here[:-1], pool[:-1], strict=True):
        assert a.keys() == b.keys()
        same([a[k] for k in a if k != "cell"], [b[k] for k in a if k != "cell"])


@pytest.mark.parametrize("model_type", NO_NA)
def test_copies_run_and_a_change_to_a_type_with_na_is_refused(model_type):
    cell = Two(node=9, model_type=model_type)
    want = step(cell)
    for other in (
        copy.copy(cell),
        copy.deepcopy(cell),
        pickle.loads(pickle.dumps(cell)),  # noqa: S301
        dataclasses.replace(cell, tol=cell.tol),
        dataclasses.replace(Two(node=9), model_type=model_type),
    ):
        assert other == cell
        same(want, step(other))
    for name in WITH_NA:
        refused(dataclasses.replace(cell, model_type=name))
    # one changed after it ran, behind the dataclass's back
    object.__setattr__(cell, "model_type", "active-full")
    refused(cell)
    object.__setattr__(cell, "model_type", model_type)
    same(want, step(cell))


@pytest.mark.parametrize("model_type", NO_NA)
@pytest.mark.parametrize("params", [None, {}, {"gC": 56.4}, {"gNa2": None}])
def test_nothing_is_filled_in(model_type, params):
    cell = Two(node=9, model_type=model_type, params=params)
    held = cell.params
    at_3 = Two(node=3, model_type=model_type, params=params)
    assert held == at_3.params
    resolved = models._resolve(cell)
    assert resolved.kw == models._resolve(at_3).kw
    assert resolved.kw.get("gNa2") is None
    step(cell)
    assert cell.params is held


@pytest.mark.parametrize("node", [3, 9])
def test_a_calibration_ends_as_at_node_3(node):
    # a pair does not make such a cell fire, whatever its gNa2
    cell = Two(node=node, model_type="active-H")
    with pytest.raises(ValueError, match="no gNa2 in"):
        coincidence.calibrated_gna2(cell, 40.0, samples=2)


def test_a_model_type_of_another_text_class_is_read_as_the_model_reads_it():
    want = step(Two(node=9, model_type="active-H"))
    same(want, step(Two(node=9, model_type=np.str_("active-H"))))
    refused(Two(node=9, model_type=np.str_("active-full")))


def test_an_unknown_model_type_is_the_model_s_to_refuse():
    cell = Two(node=9)
    object.__setattr__(cell, "model_type", "active-h")
    with pytest.raises(ValueError, match="unknown model type 'active-h'"):
        step(cell)


def test_the_fields_are_read_as_at_node_3():
    read = []

    class Counted(Two):
        def __getattribute__(self, name):
            read.append(name)
            return object.__getattribute__(self, name)

    found = []
    for node in (3, 9):
        cell = Counted(node=node, model_type="active-H")
        read.clear()
        step(cell)
        found.append(list(read))
    assert found[0] == found[1]
