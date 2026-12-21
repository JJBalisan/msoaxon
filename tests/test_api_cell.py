"""The new API's run, somatic, measure and initiation names (plan row 15b).

Each new entry point must return exactly what the old function it wraps
returns, in native and exact mode, the mode coming from MSOAXON_MODE.
"""

import numpy as np
import pytest
import test_api

import msoaxon
from msoaxon import Multi, Two, _dispatch, initiation, measure, multi, somatic

CELLS, same = test_api.CELLS, test_api.same
mode = test_api.mode  # the fixture: MSOAXON_MODE native, then exact


def equal(new, old):
    """new == old, element by element, arrays by np.array_equal."""
    assert len(new) == len(old)
    for a, b in zip(new, old, strict=True):
        assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("name", CELLS)
def test_run(name, mode):
    cell, model, v0, kw = CELLS[name]
    args = ("step", 5.0, 10.0, 3000.0)
    old = _dispatch.run_model(
        model, *args, 3, 15.0, v0, 1, mode=mode, max_step=0.05, **kw
    )
    equal(msoaxon.run(cell, *args, 15.0, max_step=0.05), old)
    if name == "two":  # without a membrane, v0 is the rest
        old = _dispatch.run_model(model, *args, 3, 15.0, -60.0, 1, mode=mode)
        equal(msoaxon.run(Two(v0=-60.0), *args, 15.0), old)
        old = _dispatch.run_model("multi", *args, 3, 15.0, -60.0, 1, mode=mode)
        equal(msoaxon.run(Multi(v0=-60.0), *args, 15.0), old)
    with pytest.raises(TypeError, match="no mode"):
        msoaxon.run(cell, *args, 15.0, mode="native")


@pytest.mark.parametrize("name", CELLS)
def test_somatic(name, mode):
    cell, model, v0, kw = CELLS[name]
    kw = {**kw, "mode": mode}
    for amp in (2000.0, 6000.0):
        old = somatic.response(model, amp, v0=v0, model_kw=kw)
        assert somatic.step_response(cell, amp) == old
        assert somatic.step_response(cell, amp)._fields == ("spiked", "peak")
        assert somatic.step_fires(cell, amp) == old[0]
    if name == "two":  # node is the compartment two stands for
        old = somatic.response(model, 4000.0, 5, model_kw=kw)
        assert somatic.step_response(Two(node=5), 4000.0) == old
    ev = (msoaxon.Event(5.0, g=1.0), msoaxon.Event(5.0, g=1.0))
    for g in (20.0, 80.0):
        old = somatic.fires(model, g, v0=v0, model_kw=kw, events=ev)
        assert somatic.step_fires(cell, g, events=ev) == old


@pytest.mark.parametrize("name", ["two", "multi-scott"])
def test_train_resistance(name, mode):
    cell, model, v0, kw = CELLS[name]
    args = {"rate": 400.0, "n": 6, "amp": 300.0}
    old = measure.train_rin(model, v0=v0, mode=mode, **args, **kw)
    same(measure.train_resistance(cell, **args), old)
    if name == "two":
        old = measure.train_rin(model, node=5, mode=mode, **args)
        same(measure.train_resistance(Two(node=5), **args), old)
        assert old != measure.train_rin(model, mode=mode, **args)


def test_pure_helpers():
    x = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    for p in ([0.0, 0.4, 1.0, 0.6, 0.1], [0.8, 0.8, 0.8, 0.8, 0.8], [0.0] * 5):
        old = measure.curve_summary(x, p)
        t = measure.tuning_summary(x, p)
        assert t._fields == tuple(old)
        equal(tuple(t), tuple(old.values()))
    t = np.linspace(0.0, 2.0, 21)
    state = np.column_stack([np.sin(t), np.cos(t)])
    old = measure.soma_on_grid(t, state, -1.0, 0.5, 1.5, 0.01)
    equal(measure.soma_voltage(t, state, -1.0, 0.5, 1.5, 0.01), old)


def test_initiation(mode):
    morph = multi.with_axon(ais_start=4.0)  # a hillock: sites shift by one
    cell = Multi(-62.0, 4, morph=morph, membrane={"soma_na_vhalf": -70.0})
    kw = {"t_end": 20.0, "g_e": 1.04e8}
    mem = multi.membrane(-62.0, morph=morph, soma_na_vhalf=-70.0)
    old = initiation.sustained_input(
        **kw, morph=morph, v0=-62.0, node=4, mem=mem, mode=mode
    )
    assert initiation.initiation_fractions(cell, **kw) == old
    assert old != initiation.sustained_input(**kw, morph=morph, mode=mode)
    syn = msoaxon.SynParams(t_end=20.0, freq=350.0, gE=1.04e8, random_in=1396)
    t, x = msoaxon.run(cell, "Synaptic", 5.0, 20.0, 0.0, 20.0, syn=syn)
    spikes = initiation.find_spikes(t, x, morph, mode=mode)
    new = initiation.spike_sites(t, x, morph)
    assert len(new) == len(spikes) > 0
    for a, b in zip(new, spikes, strict=True):
        assert (a.compartment, a.time) == (b.compartment, b.time)
        assert np.array_equal(a.times, b.times, equal_nan=True)
    assert initiation.site_fractions(new, morph) == old
    assert initiation.group_fractions(spikes, morph) == old
    with pytest.raises(TypeError, match="needs a Multi"):
        initiation.initiation_fractions(Two())


# guards a bug fix (#272), so the exact half runs on a pull request too: these
# modes replace the fixture's, whose "exact" is marked exact_equivalence
@pytest.mark.parametrize(
    "mode",
    ["native", pytest.param("exact", marks=pytest.mark.old_modes)],
    indirect=True,
)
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
def test_a_morphology_goes_with_any_membrane(morph, knobs, mode):
    """Such knobs put their densities in the membrane's own morphology."""
    cell = Multi(morph=morph, membrane=knobs)
    args = ("step", 1.0, 2.0, 5000.0)
    mem = multi.membrane(-68.0, morph=morph, **knobs)
    old = _dispatch.run_model(
        "multi", *args, 3, 3.0, -68.0, 1, mode=mode, mem=mem
    )
    equal(msoaxon.run(cell, *args, 3.0), old)
    plain = msoaxon.run(Multi(morph=morph), *args, 3.0)
    assert not np.array_equal(plain[1], old[1])  # the knob did something


def test_initiation_takes_the_membranes_morphology():
    knobs, kw = {"ih_density_scale": 2.0}, {"t_end": 20.0, "g_e": 1.04e8}
    new = initiation.initiation_fractions(Multi(membrane=knobs), **kw)
    cell = Multi(morph=multi.LUMPED, membrane=knobs)
    assert initiation.initiation_fractions(cell, **kw) == new
