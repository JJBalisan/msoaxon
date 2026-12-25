"""A Two without a calibrated axonal Na is refused at its use (#438).

Point c of the issue, the owner's decision of 25 December 2026. TwoCpt.m
calibrated gNa2 for nodes 3 and 5 only and gives every other node 140 nS,
with which `Two(node=7)` ran without a word. Such a cell is refused now
wherever it is run, unless its params give gNa2. It is made all the same,
because coincidence.calibrated_gna2, which finds the value, takes that
very cell; that one function is let through. The functions of the model
itself (two.two_cpt, two.get_params), the port of TwoCpt.m, are as they
were.
"""

import copy
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _common,
    coincidence,
    measure,
    models,
    resonance,
    somatic,
    two,
)

GIVEN = {"gNa2": 140.0}


class Mine(Two):
    """A cell of a class of the caller's."""


def step(cell):
    return msoaxon.run(cell, "step", 0.2, 0.6, 3000.0, 2.0)


CALLS = {
    "run": step,
    "coincident_threshold": lambda c: coincidence.coincident_threshold(c, 0.1),
    "axon_spike_height": coincidence.axon_spike_height,
    "rheobase_current": somatic.rheobase_current,
    "passive_response": measure.passive_response,
    "soma_impedance": lambda c: resonance.soma_impedance(c, 300.0),
    "best_frequency": lambda c: resonance.best_frequency(
        resonance.soma_impedance,
        c,
        [100.0, 200.0, 300.0],
        key=abs,
        maximum=True,
        workers=1,
    ),
    "spike_probability": lambda c: coincidence.spike_probability(
        c, [0.0], 30.0, n_trials=2, workers=1
    ),
}


def refusal(call, cell):
    with pytest.raises(ValueError) as caught:
        call(cell)
    return str(caught.value)


@pytest.mark.parametrize("call", CALLS)
def test_a_two_at_another_node_is_refused_at_each_use(call):
    text = refusal(CALLS[call], Two(node=7))
    assert text == (
        "a Two at node 7 has no calibrated axonal Na conductance: TwoCpt.m "
        "gives one for nodes 3 and 5 only, and 140 nS, uncalibrated, to "
        'every other. Give it as params={"gNa2": ...} [nS]; '
        "coincidence.calibrated_gna2(cell, target) finds the one at which "
        "this cell's pair threshold is `target`"
    )


@pytest.mark.parametrize("node", [2, 4, 6, 7, 45])
@pytest.mark.parametrize("kind", [Two, Mine])
def test_every_node_but_3_and_5(kind, node):
    assert f"node {node} has no calibrated" in refusal(step, kind(node=node))
    # None is get_params' own word for "not given"
    cell = kind(node=node, params={"gNa2": None})
    assert f"node {node} has no calibrated" in refusal(step, cell)
    other = kind(node=node, params={"gC": 56.4})
    assert f"node {node} has no calibrated" in refusal(step, other)


@pytest.mark.parametrize("kind", [Two, Mine])
def test_3_and_5_run_with_their_own_value(kind):
    for node, own in ((3, 119.0), (5, 25.5)):
        t, x = step(kind(node=node))
        t2, x2 = step(kind(node=node, params={"gNa2": own}))
        assert np.array_equal(t, t2) and np.array_equal(x, x2)


@pytest.mark.parametrize("model_type", ["active-full", "active-H", "passive"])
def test_with_gna2_given_the_run_is_the_one_it_was(model_type):
    # two_cpt still gives the node its 140 nS: the run a Two(node=7) made
    cell = Two(node=7, model_type=model_type, params=GIVEN)
    t, x = step(cell)
    t2, x2 = two.two_cpt("step", 0.2, 0.6, 3000.0, 7, model_type, 2.0, -68.0, 1)
    assert np.array_equal(t, t2) and np.array_equal(x, x2)
    # the rule is by node, whatever the model type
    assert "node 7 has no" in refusal(step, Two(node=7, model_type=model_type))


NO_NA = [
    "active-KLT",
    "active-H",
    "active-KLT+H",
    "active-KHT",
    "active-sodium",  # TwoCpt.m's own spelling is "Active-sodium"
    "passive",
]


@pytest.mark.parametrize("model_type", NO_NA)
def test_a_model_type_without_na_is_told_that_any_value_will_do(model_type):
    # calibrated_gna2 always fails for such a cell: it never fires
    text = refusal(step, Two(node=9, model_type=model_type))
    assert text == (
        "a Two at node 9 has no calibrated axonal Na conductance: TwoCpt.m "
        "gives one for nodes 3 and 5 only. "
        f"Model type '{model_type}' does not use it, so any value will do: "
        'give params={"gNa2": 0.0}'
    )
    runs = [
        step(Two(node=9, model_type=model_type, params={"gNa2": g}))
        for g in (0.0, 140.0)
    ]
    assert np.array_equal(runs[0][0], runs[1][0])
    assert np.array_equal(runs[0][1], runs[1][1])


def test_each_model_type_has_the_advice_for_its_na():
    for model_type in _common.MODEL_TYPES:
        text = refusal(step, Two(node=9, model_type=model_type))
        uses_it = two.get_params(-68.0, 9, 1, model_type).gNa2 != 0.0
        assert ("calibrated_gna2" in text) == uses_it
        assert (model_type in NO_NA) != uses_it


def test_the_value_found_is_the_value_to_give():
    cell = Two(node=7)
    found = coincidence.calibrated_gna2(cell, 40.0)
    ready = Two(node=7, params={"gNa2": found.gNa2})
    assert coincidence.coincident_threshold(ready, 0.0) == pytest.approx(
        40.0, rel=1e-3
    )
    # that call lets the cell through, and no later one
    assert "node 7 has no" in refusal(step, cell)
    with pytest.raises(ValueError, match="params cannot set gNa2"):
        coincidence.calibrated_gna2(ready, 40.0)


def test_nobody_else_can_ask_for_the_exception():
    with pytest.raises(TypeError):
        msoaxon.run(Two(), "step", 0.2, 0.6, 50.0, 1.0, uncalibrated=True)
    with pytest.raises(ValueError, match="uncalibrated"):
        Two(node=7, params={"uncalibrated": True})


def test_a_cell_is_made_copied_and_pickled_as_before():
    cell = Two(node=7)
    for other in (copy.copy(cell), pickle.loads(pickle.dumps(cell))):  # noqa: S301
        assert other == cell
        assert "node 7 has no" in refusal(step, other)
    rows = msoaxon.batch(measure.passive_response, [Two(), cell], workers=1)
    assert rows[0]["error"] is None
    assert rows[1]["error"].startswith("ValueError: a Two at node 7 has no")


def test_a_node_no_run_takes_has_the_text_it_had():
    cell = Two()
    for node in (1, 46):
        object.__setattr__(cell, "node", node)
        assert refusal(step, cell).startswith(
            f"node must be 2..45 (1-indexed), got {node}"
        )


def test_a_multi_and_the_model_s_own_functions_are_as_they_were():
    assert step(Multi(node=7))[0].size
    assert two.get_params(-68.0, 7, 1, "active-full").gNa2 == 140.0


def test_no_field_of_a_caller_s_cell_is_read_for_it():
    read = []

    class Counted(Two):
        def __getattribute__(self, name):
            read.append(name)
            return object.__getattribute__(self, name)

    cell = Counted(params=GIVEN)
    counts = []
    for node in (3, 7):
        object.__setattr__(cell, "node", node)
        read.clear()
        models._resolve(cell)
        counts.append((read.count("node"), read.count("params")))
    assert counts == [(1, 1), (1, 1)]
