"""The new API's first part (plan row 15b): model objects and new names.

Each new entry point must return exactly what the old function it wraps
returns, in native and exact mode, the mode coming from MSOAXON_MODE.
"""

import dataclasses
import inspect
import pickle

import numpy as np
import pytest

from msoaxon import Multi, Two, _fast, measure, multi, run, somatic, two

SCOTT = {"soma_na_vhalf": -77.0, "rebalance_rest": True}
# (cell, model, v0, the old functions' model_kw for it)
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


EXACT = pytest.param("exact", marks=pytest.mark.exact_equivalence)


@pytest.fixture(params=["native", EXACT])
def mode(request, monkeypatch):
    """Sets MSOAXON_MODE; the old functions get the same mode= explicitly.

    CI runs the exact half nightly: both names then run the pure-Python
    model. test_forwarding.py checks the names without a run (#228).
    """
    if request.param == "native" and _fast.effective("native") != "native":
        pytest.skip("no native extension")
    monkeypatch.setenv("MSOAXON_MODE", request.param)
    return request.param


def same(new, old):
    """new == old field by field, arrays by np.array_equal."""
    assert new._fields == tuple(old)
    for k in new._fields:
        a, b = getattr(new, k), old[k]
        if isinstance(b, tuple):
            assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
        else:
            assert a == b or (a != a and b != b), k


@pytest.mark.parametrize("name", CELLS)
def test_somatic(name, mode):
    cell, model, v0, kw = CELLS[name]
    kw = {**kw, "mode": mode}
    rb = somatic.rheobase(model, v0=v0, model_kw=kw)
    assert somatic.rheobase_current(cell) == rb
    if name == "two":
        rb5 = somatic.rheobase(model, 5, model_kw=kw)
        assert somatic.rheobase_current(Two(node=5)) == rb5 != rb
    amp = 1.5 * rb
    old = somatic.spike_amplitude(model, amp, v0=v0, model_kw=kw)
    same(somatic.ap_amplitude(cell, amp, with_trace=True), old)
    assert somatic.ap_amplitude(cell, amp).trace is None
    assert somatic.ap_amplitude(cell, 0.5 * rb) is None


@pytest.mark.parametrize("name", CELLS)
def test_measure(name, mode):
    cell, model, v0, kw = CELLS[name]
    old = measure.passive_step(model, v0, n_grid=2001, mode=mode, **kw)
    same(measure.passive_response(cell, n_grid=2001), old)
    if name == "two":  # node is the compartment two stands for
        old = measure.passive_step(model, n_grid=2001, node=5, mode=mode)
        same(measure.passive_response(Two(node=5), n_grid=2001), old)


def test_tol_replaces_the_module_global(load_script):
    parity = load_script("parity")
    with parity.solver_tol(multi, 1e-11):
        old = measure.passive_step("multi", n_grid=2001)
    assert (multi.RTOL, multi.ATOL) == (1e-8, 1e-8)
    same(measure.passive_response(Multi(tol=1e-11), n_grid=2001), old)
    assert measure.passive_response(Multi(), n_grid=2001) != tuple(old.values())


@pytest.mark.old_modes
def test_exact_env_routes_to_the_reference(monkeypatch):
    if _fast.effective("native") != "native":
        pytest.skip("no native extension")
    exact = measure.passive_step("multi", n_grid=2001, mode="exact")
    native = measure.passive_step("multi", n_grid=2001, mode="native")
    assert exact != native  # rin_peak 4.7621 against 4.7567 at 1e-8
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    same(measure.passive_response(Multi(), n_grid=2001), exact)


def test_defaults_are_todays():
    for fn in (somatic.rheobase, measure.passive_step):
        p = inspect.signature(fn).parameters
        assert p["v0"].default == Multi.v0 == Two.v0
        if "node" in p:
            assert p["node"].default == Multi.node == Two.node
    p = inspect.signature(measure.passive_step).parameters
    assert p["model_type"].default == Multi.model_type == Two.model_type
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
    with pytest.raises(TypeError, match="Multi or a Two"):
        somatic.rheobase_current("multi")


@pytest.mark.parametrize(
    "knob", [{"ih_density_scale": 0.4}, {"klt_to_leak": "chord"}]
)
def test_multi_takes_a_morph_with_a_knob_that_copies_it(knob):
    """It used to raise: the run got the original beside the copy's mem."""
    D = multi.with_dendrites()
    cell = Multi(morph=D, membrane=knob)
    t, y = run(cell, "EPSG", 1, 2, 10.0, 3)
    mem = multi.membrane(-68.0, morph=D, **knob)
    assert mem.morph is not D
    t2, y2 = multi.mso_axon(
        "EPSG", 1, 2, 10.0, 3, "active-full", 3, -68.0, 1, mem=mem
    )
    np.testing.assert_array_equal(t, t2)
    np.testing.assert_array_equal(y, y2)
