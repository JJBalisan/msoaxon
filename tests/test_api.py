"""The new API's first part (plan row 15b): model objects and new names.

Each new entry point must return exactly what the same call returns with the
arguments themselves, as a models._Resolved: the cell's fields reach the run
as the old functions' arguments did.
"""

import dataclasses
import pickle

import numpy as np
import pytest

from msoaxon import Multi, Two, measure, models, multi, run, somatic, two

SCOTT = {"soma_na_vhalf": -77.0, "rebalance_rest": True}
# (cell, model, v0, the run keywords for it, as 1.x called them model_kw)
CELLS = {
    "multi": (Multi(), "multi", -68.0, {}),
    "two": (Two(), "two", -68.0, {}),
    "multi-scott": (
        Multi(v0=-58.0, membrane=SCOTT),
        "multi",
        -58.0,
        {"mem": multi.membrane(-58.0, **SCOTT)},
    ),
    "two-gC": (
        Two(params={"gC": 56.4, "r1": 10.0}),
        "two",
        -68.0,
        {"gC": 56.4},
    ),
}


def given(model, v0, node=3, **kw):
    """The arguments themselves: what a cell stands for."""
    return models._Resolved(model, v0, node, kw)


def same(new, old):
    """new == old field by field, arrays by np.array_equal."""
    assert new._fields == old._fields
    for k in new._fields:
        a, b = getattr(new, k), getattr(old, k)
        if isinstance(b, tuple):
            assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
        else:
            assert a == b or (a != a and b != b), k


@pytest.mark.parametrize("name", CELLS)
def test_somatic(name):
    cell, model, v0, kw = CELLS[name]
    rb = somatic.rheobase_current(given(model, v0, **kw))
    assert somatic.rheobase_current(cell) == rb
    if name == "two":
        rb5 = somatic.rheobase_current(given(model, v0, 5, **kw))
        assert somatic.rheobase_current(Two(node=5)) == rb5 != rb
    amp = 1.5 * rb
    old = somatic.ap_amplitude(given(model, v0, **kw), amp, with_trace=True)
    same(somatic.ap_amplitude(cell, amp, with_trace=True), old)
    assert somatic.ap_amplitude(cell, amp).trace is None
    assert not somatic.ap_amplitude(cell, 0.5 * rb).fired


@pytest.mark.parametrize("name", CELLS)
def test_measure(name):
    cell, model, v0, kw = CELLS[name]
    old = measure.passive_response(given(model, v0, **kw), n_grid=2001)
    same(measure.passive_response(cell, n_grid=2001), old)
    if name == "two":  # node is the compartment two stands for
        old = measure.passive_response(given(model, v0, 5), n_grid=2001)
        same(measure.passive_response(Two(node=5), n_grid=2001), old)


def test_tol_replaces_the_module_global(load_script):
    parity = load_script("parity")
    with parity.solver_tol(multi, 1e-11):
        old = measure.passive_response(given("multi", -68.0), n_grid=2001)
    assert (multi.RTOL, multi.ATOL) == (1e-8, 1e-8)
    same(measure.passive_response(Multi(tol=1e-11), n_grid=2001), old)
    assert measure.passive_response(Multi(), n_grid=2001) != old


def test_defaults_are_todays():
    assert Multi.v0 == Two.v0 == -68.0
    assert Multi.node == Two.node == 3
    assert Multi.model_type == Two.model_type == "active-full"
    assert Multi.tol == multi.RTOL == multi.ATOL
    assert Two.tol == two.RTOL == two.ATOL
    assert Multi().morph is Multi().membrane is Two().params is None


def test_model_objects_are_frozen_values():
    a = Multi(membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True})
    b = Multi(membrane={"rebalance_rest": True, "soma_na_vhalf": -77.0})
    assert a == b and hash(a) == hash(b)
    assert a.membrane == (("rebalance_rest", True), ("soma_na_vhalf", -77.0))
    assert a != Multi() and Multi() != Two() and hash(Two()) == hash(Two())
    assert pickle.loads(pickle.dumps(a)) == a  # noqa: S301
    assert Two(params={"gC": 1.0}) == Two(params=(("gC", 1.0),))
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.v0 = -60.0
    assert dataclasses.replace(a, v0=-60.0).membrane == a.membrane
    with pytest.raises(ValueError, match="unknown multi.membrane keywords: gC"):
        Multi(membrane={"gC": 1.0})
    with pytest.raises(
        ValueError, match="unknown two.get_params keywords: mem"
    ):
        Two(params={"mem": None})
    with pytest.raises(TypeError, match="a Multi, a Two or a Cell"):
        somatic.rheobase_current("multi")


@pytest.mark.parametrize(
    "knob", [{"ih_density_scale": 0.4}, {"klt_to_leak": "chord"}]
)
def test_multi_takes_a_morph_with_a_knob_on_its_densities(knob):
    D = multi.with_dendrites()
    cell = Multi(morph=D, membrane=knob)
    t, y = run(cell, "EPSG", 1, 2, 10.0, 3)
    mem = multi.membrane(-68.0, morph=D, **knob)
    assert mem.morph is D
    t2, y2 = multi.mso_axon(
        "EPSG", 1, 2, 10.0, 3, "active-full", 3, -68.0, 1, mem=mem
    )
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(y, y2)
