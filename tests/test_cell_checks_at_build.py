"""A Multi or a Two refuses, where it is written, what no run takes (#438).

Point e of the issue, the owner's decision of 25 December 2026: a node
out of range, an unknown model_type and a tol that is not > 0 are
refused when a cell of the class itself is made, not at its first use.
The check at each use stays as it was, so a cell that was changed
behind the dataclass's back or came out of a pickle is refused there,
with the text it had. A cell of a class of the caller's is made as in
1.x and refused at its use.
"""

import copy
import dataclasses
import pickle
import sys

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _common, models, multi

HILLOCK = multi.with_axon(ais_start=4.0)  # 46 compartments
KINDS = {"Multi": Multi, "Two": Two}
LOW = {"Multi": 1, "Two": 2}
LISTED = {"Multi": _common.MULTI_MODEL_TYPES, "Two": _common.MODEL_TYPES}
# (cell, node): out of range
NODES = [
    ("Multi", 0),
    ("Multi", -3),
    ("Multi", 46),
    ("Multi", 99),
    ("Multi", np.int64(46)),
    ("Multi", 46.0),
    ("Two", 1),
    ("Two", 0),
    ("Two", 46),
    ("Two", np.int64(1)),
]
TOLS = [0.0, -1.0, float("nan"), 0, np.float64(-1.0), -1e-300]
TYPES = [
    *("bogus", "", "active", "Passive", 3, None, 1.5),
    *(True, False, np.bool_(True), b"active-full"),
]


def step(cell):
    return msoaxon.run(cell, "step", 0.2, 0.6, 50.0, 1.0)


def at_use(cell):
    """Returns the text of the refusal of a run of `cell`."""
    with pytest.raises(ValueError) as caught:
        step(cell)
    return str(caught.value)


@pytest.mark.parametrize(("name", "node"), NODES)
def test_a_node_out_of_range_is_refused_at_build(name, node):
    want = (
        f"node must be {LOW[name]}..45 (1-indexed), got {int(node)} "
        f"(node of {name}())"
    )
    with pytest.raises(ValueError) as caught:
        KINDS[name](node=node)
    assert str(caught.value) == want


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("node", [2, 3, 3.0, np.int64(5), 45])
def test_a_node_in_range_is_made_and_runs(name, node):
    cell = KINDS[name](node=node)
    assert cell.node == int(node)
    if name == "Two":  # to run, any node but 3 and 5 needs its gNa2
        cell = Two(node=node, params={"gNa2": 140.0})
    assert step(cell)[0].size


def test_the_soma_is_a_node_of_a_multi_as_before():
    assert step(Multi(node=1))[0].size


def test_a_hillock_gives_a_multi_one_more_node():
    cell = Multi(node=46, morph=HILLOCK)
    assert step(cell)[0].size
    with pytest.raises(ValueError) as caught:
        Multi(node=47, morph=HILLOCK)
    assert str(caught.value) == (
        "node must be 1..46 (1-indexed), got 47 (node of Multi())"
    )
    for morph in (None, multi.LUMPED, multi.with_axon()):
        with pytest.raises(ValueError, match=r"1\.\.45 .*got 46 \(node of"):
            Multi(node=46, morph=morph)


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("tol", TOLS)
def test_a_tol_that_is_not_positive_is_refused_at_build(name, tol):
    with pytest.raises(ValueError) as caught:
        KINDS[name](tol=tol)
    assert str(caught.value) == (
        f"tol must be > 0, got {tol!r} (tol of {name}())"
    )


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize(
    "tol",
    [
        [],
        [1e-6],
        [-1e-6],
        [1.0, 2.0],
        [[1e-6]],
        (1e-6,),
        (1.0, 2.0),
        np.array([]),
        np.array([1e-6]),
        np.array([-1e-6]),
        np.array([[1e-6]]),
        np.array([1.0, 2.0]),
    ],
    ids=str,
)
def test_a_tol_that_is_not_one_number_is_refused_at_build(name, tol):
    # the text of the use, for every length: numpy takes an array of one
    # for its number, and says something else of none and of two
    with pytest.raises(ValueError) as caught:
        KINDS[name](tol=tol)
    said = f"tol must be one number, got {tol!r} (tol of "
    assert str(caught.value) == f"{said}{name}())"
    cell = KINDS[name]()
    object.__setattr__(cell, "tol", tol)
    assert at_use(cell) == f"{said}msoaxon.run())"


@pytest.mark.parametrize("name", KINDS)
def test_a_0d_array_is_the_number_it_holds(name):
    cell = KINDS[name](tol=np.array(1e-6), node=np.array(3))
    assert (cell.tol, cell.node) == (1e-6, 3)
    assert step(cell)[0].size


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize(
    "node",
    [[], [3], [3, 4], np.array([]), np.array([3]), np.array([3, 4])],
    ids=str,
)
def test_a_node_that_is_not_one_number_is_refused_as_it_was(name, node):
    with pytest.raises(ValueError) as caught:
        KINDS[name](node=node)
    assert str(caught.value) == (
        f"node must be a whole number, got {node!r} (node of {name}())"
    )
    for other in (True, "3"):
        with pytest.raises(TypeError, match="node must be a"):
            KINDS[name](node=other)


@pytest.mark.parametrize("name", KINDS)
def test_no_tol_and_a_positive_one_are_made(name):
    # None is the model's own; inf is refused at build too
    assert step(KINDS[name](tol=None))[0].size
    assert step(KINDS[name](tol=1e-6))[0].size
    assert step(KINDS[name](tol=np.float64(1e-6)))[0].size
    with pytest.raises(ValueError, match="^tol must be finite, got inf"):
        KINDS[name](tol=float("inf"))


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("kind", TYPES)
def test_an_unknown_model_type_is_refused_at_build(name, kind):
    with pytest.raises(ValueError) as caught:
        KINDS[name](model_type=kind)
    assert str(caught.value) == (
        f"unknown model type {kind!r}; expected one of "
        f"{LISTED[name]} (model_type of {name}())"
    )


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("kind", _common.MODEL_TYPES)
def test_every_model_type_of_the_model_is_made(name, kind):
    if name == "Multi" and kind not in multi.ACTIVE_GATES:
        pytest.skip("the two-compartment model's own spelling")
    cell = KINDS[name](model_type=kind)
    assert cell.model_type == kind
    assert step(cell)[0].size


def test_the_two_s_own_spelling_is_no_model_type_of_a_multi():
    # TwoCpt.m's 'Active-sodium': mso_axon has refused it at each run
    assert set(_common.MODEL_TYPES) - set(multi.ACTIVE_GATES) == {
        "Active-sodium"
    }
    made = Multi()
    object.__setattr__(made, "model_type", "Active-sodium")
    said = "unknown model type 'Active-sodium'; did you mean 'active-sodium'?"
    assert at_use(made) == said
    with pytest.raises(ValueError) as caught:
        Multi(model_type="Active-sodium")
    assert str(caught.value) == f"{said} (model_type of Multi())"


@pytest.mark.parametrize("name", KINDS)
def test_replace_checks_as_a_new_cell_does(name):
    cell = KINDS[name]()
    for change in ({"node": 99}, {"model_type": "bogus"}, {"tol": 0.0}):
        with pytest.raises(ValueError, match=rf"of {name}\(\)\)$"):
            dataclasses.replace(cell, **change)
        if sys.version_info >= (3, 13):
            with pytest.raises(ValueError, match=rf"of {name}\(\)\)$"):
                copy.replace(cell, **change)
    assert dataclasses.replace(cell, node=5).node == 5


CHANGES = {
    "node": (99, "node must be {low}..45 (1-indexed), got 99 (node of "),
    "model_type": ("bogus", "unknown model type 'bogus'; expected one of "),
    "tol": (-1.0, "tol must be > 0, got -1.0 (tol of "),
}


def changed(name, field):
    """Returns a cell with `field` set behind the dataclass's back."""
    cell = KINDS[name]()
    object.__setattr__(cell, field, CHANGES[field][0])
    return cell, CHANGES[field][1].format(low=LOW[name])


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("field", CHANGES)
def test_a_cell_changed_behind_its_back_is_refused_at_use_as_before(
    name, field
):
    cell, start = changed(name, field)
    text = at_use(cell)
    assert text.startswith(start)
    # the use's own text: no word of the class that was not asked
    assert f"of {name}())" not in text


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("field", CHANGES)
def test_a_pickle_and_a_copy_are_not_checked_until_their_use(name, field):
    cell, start = changed(name, field)
    for other in (
        pickle.loads(pickle.dumps(cell)),  # noqa: S301
        copy.copy(cell),
        copy.deepcopy(cell),
    ):
        assert other == cell
        assert at_use(other).startswith(start)


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("field", CHANGES)
def test_a_cell_of_a_class_of_the_callers_is_made_as_in_1x(name, field):
    mine = type("Mine", (KINDS[name],), {})
    cell = mine(**{field: CHANGES[field][0]})
    assert at_use(cell).startswith(CHANGES[field][1].format(low=LOW[name]))


def test_a_morphology_of_a_class_of_the_callers_is_not_read_at_build():
    read = []

    def get(self, key):
        read.append(key)
        return object.__getattribute__(self, key)

    mine = type("Mine", (multi.Morphology,), {"__getattribute__": get})
    shape = mine(
        **{
            field.name: getattr(HILLOCK, field.name)
            for field in dataclasses.fields(HILLOCK)
        }
    )
    read.clear()
    cell = Multi(node=46, morph=shape)
    assert [key for key in read if not key.startswith("__")] == []
    assert step(cell)[0].size
    read.clear()
    # its labels say which the last node is: that waits for the use
    beyond = Multi(node=47, morph=shape, model_type="passive")
    assert [key for key in read if not key.startswith("__")] == []
    assert at_use(beyond) == (
        "node must be 1..46 (1-indexed), got 47 (node of msoaxon.run())"
    )
    # and nothing else does
    for bad in ({"model_type": "bogus"}, {"tol": 0.0}):
        with pytest.raises(ValueError, match=r"of Multi\(\)\)$"):
            Multi(node=47, morph=shape, **bad)


def test_nothing_is_built_or_looked_up_when_a_cell_is_made(monkeypatch):
    models._membrane.cache_clear()
    monkeypatch.setattr(multi, "_silent_membrane", None)  # a call fails
    cell = Multi(node=5, morph=HILLOCK, membrane={"soma_klt_scale": 2.0})
    with pytest.raises(ValueError):
        Multi(node=47, morph=HILLOCK, membrane={"soma_klt_scale": 2.0})
    info = models._membrane.cache_info()
    assert (info.hits, info.misses, info.currsize) == (0, 0, 0)
    assert cell.node == 5
