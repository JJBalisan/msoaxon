"""The new API's run, somatic, measure and initiation names (plan row 15b).

Each new entry point must return exactly what the same call returns with the
arguments themselves, as a models._Resolved (the 1.x functions' model, v0,
node and model_kw): the cell's fields reach the run as those did.
"""

import warnings

import numpy as np
import pytest
import test_api

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _dispatch,
    initiation,
    measure,
    models,
    multi,
    somatic,
)

CELLS, same, given = test_api.CELLS, test_api.same, test_api.given


def equal(new, old):
    """new == old, element by element, arrays by np.array_equal."""
    assert len(new) == len(old)
    for a, b in zip(new, old, strict=True):
        assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("name", CELLS)
def test_run(name):
    cell, model, v0, kw = CELLS[name]
    args = ("step", 5.0, 10.0, 3000.0)
    old = _dispatch._run(given(model, v0, **kw), *args, 15.0, max_step=0.05)
    equal(msoaxon.run(cell, *args, 15.0, max_step=0.05), old)
    if name == "two":  # without a membrane, v0 is the rest
        old = _dispatch._run(models._Resolved(model, -60.0, 3, {}), *args, 15.0)
        equal(msoaxon.run(Two(v0=-60.0), *args, 15.0), old)
        old = _dispatch._run(
            models._Resolved("multi", -60.0, 3, {}), *args, 15.0
        )
        equal(msoaxon.run(Multi(v0=-60.0), *args, 15.0), old)
    with pytest.raises(TypeError, match="native is the only mode"):
        msoaxon.run(cell, *args, 15.0, mode="native")


@pytest.mark.parametrize("name", CELLS)
def test_somatic(name):
    cell, model, v0, kw = CELLS[name]
    for amp in (2000.0, 6000.0):
        old = somatic.step_response(given(model, v0, **kw), amp)
        assert somatic.step_response(cell, amp) == old
        assert somatic.step_response(cell, amp)._fields == ("spiked", "peak")
        assert somatic.step_fires(cell, amp) == old[0]
    if name == "two":  # node is the compartment two stands for
        old = somatic.step_response(given(model, v0, 5, **kw), 4000.0)
        assert somatic.step_response(Two(node=5), 4000.0) == old
    ev = (msoaxon.Event(5.0, g=1.0), msoaxon.Event(5.0, g=1.0))
    for g in (20.0, 80.0):
        old = somatic.step_fires(given(model, v0, **kw), g, events=ev)
        assert somatic.step_fires(cell, g, events=ev) == old


@pytest.mark.parametrize("name", ["two", "multi-scott"])
def test_train_resistance(name):
    cell, model, v0, kw = CELLS[name]
    args = {"freq": 400.0, "n": 6, "amp": 300.0}
    old = measure.train_resistance(given(model, v0, **kw), **args)
    same(measure.train_resistance(cell, **args), old)
    if name == "two":
        old = measure.train_resistance(given(model, v0, 5), **args)
        same(measure.train_resistance(Two(node=5), **args), old)
        assert old != measure.train_resistance(given(model, v0), **args)


def test_pure_helpers():
    x = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    t = measure.tuning_summary(x, [0.0, 0.4, 1.0, 0.6, 0.1])
    assert t._fields == ("peak", "width", "centre", "centroid", "lo", "hi")
    assert t.peak == 1.0
    assert t.lo == pytest.approx(0.1 + 0.1 / 6)  # 0.5 between 0.4 and 1.0
    assert t.hi == pytest.approx(0.32)  # 0.5 between 0.6 and 0.1
    assert t.width == t.hi - t.lo and t.centre == (t.lo + t.hi) / 2
    assert t.centroid == pytest.approx(0.46 / 2.1)
    flat = measure.tuning_summary(x, [0.8] * 5)
    assert flat.peak == 0.8 and flat.centroid == pytest.approx(0.2)
    assert np.isnan([flat.width, flat.centre, flat.lo, flat.hi]).all()
    zero = measure.tuning_summary(x, [0.0] * 5)
    assert zero.peak == 0.0 and np.isnan(zero[1:]).all()
    t = np.linspace(0.0, 2.0, 21)
    state = np.column_stack([np.sin(t), np.cos(t)])
    grid = measure.soma_voltage(t, state, -1.0, 0.5, 1.5, 0.01)
    assert grid._fields == ("t", "v")
    equal(
        grid,
        (np.arange(0.5, 1.5, 0.01), np.interp(grid.t, t, state[:, 0]) + 1.0),
    )


def test_initiation():
    morph = multi.with_axon(ais_start=4.0)  # a hillock: sites shift by one
    cell = Multi(-62.0, 4, morph=morph, membrane={"soma_na_vhalf": -70.0})
    kw = {"t_end": 20.0, "g_e": 1.04e8}
    mem = multi.membrane(-62.0, morph=morph, soma_na_vhalf=-70.0)
    syn = msoaxon.SynParams(
        t_end=20.0, syn_freq=350.0, gE=1.04e8, random_in=1396
    )
    # the arguments themselves: the model's run, read out by hand
    t, x = multi.mso_axon(
        *("Synaptic", 5.0, 20.0, 0.0, 4, "active-full", 20.0, -62.0, 1),
        syn=syn,
        morph=morph,
        mem=mem,
    )
    spikes = initiation.spike_sites(t, x, morph)
    old = initiation.site_fractions(spikes, morph)
    assert len(spikes) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.ShortLeadWarning)
        assert initiation.initiation_fractions(cell, **kw) == old
    # this cell is not at rest and fires as the run begins: the first
    # spike has no settled start, and no longer lead is promised to help.
    # At the default lead too, but there the warning stops 0.006 ms above
    # it, and that place moves by 0.001 ms between machines: asked at 0.58
    with pytest.warns(msoaxon.ShortLeadWarning, match="probably not help") as w:
        initiation.initiation_fractions(cell, lead=0.58, **kw)
    said = [str(m.message) for m in w if m.category is msoaxon.ShortLeadWarning]
    assert len(said) == 1 and "pass a longer lead" not in said[0]
    assert old != initiation.initiation_fractions(Multi(morph=morph), **kw)
    t, x = msoaxon.run(cell, "Synaptic", 5.0, 20.0, 0.0, 20.0, syn=syn)
    new = initiation.spike_sites(t, x, morph)
    assert len(new) == len(spikes)
    for a, b in zip(new, spikes, strict=True):
        assert (a.compartment, a.time) == (b.compartment, b.time)
        assert np.array_equal(a.times, b.times, equal_nan=True)
    with pytest.raises(TypeError, match="needs a Multi"):
        initiation.initiation_fractions(Two())


@pytest.mark.parametrize(
    ("morph", "knobs"),
    [
        (multi.LUMPED, {"ih_density_scale": 2.0}),
        (multi.with_axon(internode_length=90.0), {"ih_density_scale": 2.0}),
        (multi.with_axon(), {"temperature": 36.0}),
        (multi.LUMPED, {"klt_to_leak": "chord"}),
        (multi.LUMPED, {"ais_cap_scale": 0.5}),
        (multi.with_axon(), {"ais_leak_scale": 2.0}),
        (multi.with_dendrites(), {"dendrite_kht_scale": 0.05}),
        (multi.with_dendrites(), {"rebalance_rest": True}),
    ],
)
def test_a_morphology_goes_with_any_membrane(morph, knobs):
    """Such knobs put their densities in the membrane's own morphology."""
    cell = Multi(morph=morph, membrane=knobs)
    args = ("step", 1.0, 2.0, 5000.0)
    mem = multi.membrane(-68.0, morph=morph, **knobs)
    given = models._Resolved("multi", -68.0, 3, {"mem": mem})
    old = _dispatch._run(given, *args, 3.0)
    equal(msoaxon.run(cell, *args, 3.0), old)
    plain = msoaxon.run(Multi(morph=morph), *args, 3.0)
    assert not np.array_equal(plain[1], old[1])  # the knob did something


def test_initiation_takes_the_membranes_morphology():
    knobs, kw = {"ih_density_scale": 2.0}, {"t_end": 20.0, "g_e": 1.04e8}
    new = initiation.initiation_fractions(Multi(membrane=knobs), **kw)
    cell = Multi(morph=multi.LUMPED, membrane=knobs)
    assert initiation.initiation_fractions(cell, **kw) == new
