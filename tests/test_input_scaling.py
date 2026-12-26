"""input_scaling="none": the whole input at input_node in a Multi (#472).

msoAxon.m divides a current and the Synaptic conductance by the soma's area
wherever they enter, and puts every step into the soma. That stays the
default. The charge tests measure what enters from the run itself: the change
of a compartment's own charge less what its channels and its neighbours give,
which the equations without an input say.
"""

import functools
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    Two,
    _common,
    _fast,
    coincidence,
    multi,
    resonance,
    somatic,
    threshold,
)

CURRENTS = ("step", "ramp", "ramp2", "sine")
SYNAPTIC = ("Synaptic", "SynapticPair")
START, STOP, T_END = 5.0, 6.0, 6.5
SYN = SynParams(t_end=T_END, sine_freq=500.0)
TWO_VALUES = "input_scaling must be 'area' .* or 'none' "
AIS, NODE = 3, 5  # the distal AIS and a node of Ranvier


def run(stim, k, amp=50.0, cell=None, **kw):
    kw = {"syn": SYN, "max_step": 0.002, **kw}
    return msoaxon.run(
        cell or Multi(), stim, START, STOP, amp, T_END, input_node=k, **kw
    )


def entered(cell, t, x):
    """The charge [pA ms] each compartment got from the input in a run."""
    morph = cell.morph or multi.LUMPED
    mem = multi.membrane(cell.v0, morph=morph, **dict(cell.membrane or ()))
    s = _common.stimulus("none", START, STOP, 0.0, T_END, SYN)
    active = multi.ACTIVE_GATES[cell.model_type]
    quiet = _fast.build_native("none", s, 1, active, mem, morph)
    n = morph.n
    rest = np.array([quiet(a, b)[:n] for a, b in zip(t, x, strict=True)])
    gained = x[-1, :n] - x[0, :n] - np.trapezoid(rest, t, axis=0)
    return np.asarray(mem.cap) * morph.sa * gained


def wanted(stim, t, x, k, amp=50.0):
    """The integral [pA ms] of the input that the arguments say."""
    on = STOP - START
    if stim == "step":
        return amp * on
    if stim == "ramp":
        return amp * on / 2
    if stim == "ramp2":  # rises to amp, then holds it
        return amp * on / 2 + amp * (T_END - STOP)
    if stim == "sine":  # half of one period of 2 ms: the positive half
        return amp * 2 / np.pi
    s = _common.stimulus(stim, START, STOP, amp, T_END, SYN)
    at = np.linspace(START, STOP, 20001)
    g = np.interp(at, s.t_syn, s.g_syn)
    if stim == "SynapticPair":
        g = g + np.interp(at + SYN.diff, s.t_syn, s.g_syn, right=0.0)
    v = np.interp(at, t, x[:, k - 1])
    return np.trapezoid(g * (SYN.VsynE - v), at)


@pytest.mark.parametrize("k", [1, AIS, NODE])
@pytest.mark.parametrize("stim", CURRENTS + SYNAPTIC)
def test_the_charge_that_enters_is_the_integral_of_the_input(stim, k):
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.StimulusWarning)
        t, x = run(stim, k, input_scaling="none")
    want = wanted(stim, t, x, k)
    got = entered(Multi(), t, x)
    assert abs(want) > 1.0
    assert got[k - 1] == pytest.approx(want, rel=0.005)
    others = np.delete(got, k - 1)
    assert np.abs(others).max() < 0.005 * abs(want)


@pytest.mark.parametrize("stim", ["ramp", "ramp2", "sine", *SYNAPTIC])
def test_the_default_keeps_the_share_of_the_area(stim):
    with pytest.warns(msoaxon.StimulusWarning, match="input_scaling='none'"):
        t, x = run(stim, AIS, 50000.0)
    share = multi.LUMPED.sa[AIS - 1] / multi.LUMPED.sa[0]
    want = share * wanted(stim, t, x, AIS, 50000.0)
    assert entered(Multi(), t, x)[AIS - 1] == pytest.approx(want, rel=0.005)


@pytest.mark.parametrize("stim", CURRENTS + SYNAPTIC)
def test_area_is_the_default_to_the_bit(stim):
    with pytest.warns(msoaxon.StimulusWarning):
        plain = run(stim, AIS)
    with pytest.warns(msoaxon.StimulusWarning):
        named = run(stim, AIS, input_scaling="".join(["ar", "ea"]))
    for a, b in zip(plain, named, strict=True):
        assert np.array_equal(a, b)


def test_the_default_keeps_a_step_in_the_soma():
    with pytest.warns(msoaxon.StimulusWarning, match="input_scaling='none'"):
        t, x = run("step", AIS)
    got = entered(Multi(), t, x)
    assert got[0] == pytest.approx(50.0, rel=0.005)
    assert abs(got[AIS - 1]) < 0.25


def test_another_morphology_has_its_own_areas():
    morph = multi.with_dendrites()
    k = int(morph.lateral[0])
    cell = Multi(morph=morph, membrane={"rebalance_rest": True})
    t, x = run("sine", k, cell=cell, input_scaling="none")
    got = entered(cell, t, x)
    assert got[k - 1] == pytest.approx(100 / np.pi, rel=0.005)


@pytest.mark.parametrize(
    "stim", [*CURRENTS, *SYNAPTIC, "EPSG", "EPSGpair", "Events"]
)
def test_at_the_soma_it_changes_no_bit(stim):
    syn = SynParams(t_end=T_END, events=(msoaxon.Event(5.0, 3, 10.0),))
    plain = run(stim, 1, syn=syn)
    whole = run(stim, 1, syn=syn, input_scaling="none")
    for a, b in zip(plain, whole, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("stim", ["EPSG", "EPSGpair", "Events"])
def test_a_synaptic_event_is_whole_already(stim):
    syn = SynParams(t_end=T_END, events=(msoaxon.Event(5.0, 3, 10.0),))
    plain = run(stim, AIS, 2.0, syn=syn)
    whole = run(stim, AIS, 2.0, syn=syn, input_scaling="none")
    for a, b in zip(plain, whole, strict=True):
        assert np.array_equal(a, b)


def test_the_warning_of_the_timing_stays():
    with pytest.warns(msoaxon.StimulusWarning) as record:
        msoaxon.run(
            Multi(), "ramp", 3, 7, 50.0, 8, input_node=3, input_scaling="none"
        )
    (w,) = record
    assert "jumps on to 50% of amp" in str(w.message)
    assert "times amp" not in str(w.message)


def test_the_model_itself_takes_it():
    args = (START, STOP, 50.0, 3, "active-full", T_END, -68.0, AIS)
    t, x = multi.mso_axon("step", *args, max_step=0.002, input_scaling="none")
    t_run, x_run = run("step", AIS, input_scaling="none")
    assert np.array_equal(t, t_run)
    assert np.array_equal(x, x_run)


def test_a_two_refuses_it():
    with pytest.raises(ValueError, match="'none' applies to a Multi only"):
        run("step", 2, cell=Two(), input_scaling="none")
    run("step", 2, cell=Two(), input_scaling="area", max_step=0.1)


@pytest.mark.parametrize("cell", [Multi(), Two()])
@pytest.mark.parametrize(
    "value", [True, None, "None", "", "areas", np.array(["none"])]
)
def test_any_other_value_is_refused_with_the_two_that_work(cell, value):
    with pytest.raises(ValueError, match=TWO_VALUES):
        run("step", 1, cell=cell, input_scaling=value)
    with pytest.raises(ValueError, match=TWO_VALUES):
        multi.mso_axon(
            *("step", 5, 6, 1.0, 3, "active-full", 7, -68.0, 1),
            input_scaling=value,
        )


def _peak(cell, *, input_node, **kw):
    _, x = msoaxon.run(cell, "step", 5, 6, 50.0, 7, input_node=input_node, **kw)
    return float(x[:, input_node - 1].max())


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_hands_it_on(workers):
    kw = {"input_node": AIS, "input_scaling": "none"}
    multi_row, two_row = msoaxon.batch(
        _peak, [Multi(), Two()], workers=workers, **kw
    )
    assert multi_row["value"] == _peak(Multi(), **kw)
    with pytest.warns(msoaxon.StimulusWarning):
        assert multi_row["value"] > _peak(Multi(), input_node=AIS) + 1.0
    assert "input_scaling='none' applies to a Multi only" in two_row["error"]


@pytest.mark.parametrize(
    "call",
    [
        functools.partial(coincidence.coincident_threshold, Multi(), 0.0),
        functools.partial(coincidence.coincidence_window, Multi()),
        functools.partial(somatic.rheobase_current, Multi()),
        functools.partial(resonance.sine_threshold_current, Multi(), 100.0),
        functools.partial(threshold.sweep_x, "ramp", 2),
    ],
)
def test_an_analysis_function_refuses_it_by_name(call):
    """None of them puts a current anywhere but into the soma."""
    with pytest.raises(TypeError, match="input_scaling"):
        call(input_scaling="none")


def test_the_sweep_over_both_models_refuses_it():
    """halving_threshold hands model_kw to a Multi and a Two, at the soma."""

    def sweep(**model_kw):
        return threshold.halving_threshold(
            *("ramp", 1, 3, 10.0, 20000.0),
            zoom=1000.0,
            workers=1,
            model_kw=model_kw,
        )

    assert repr(sweep(input_scaling="area")) == repr(sweep())
    with pytest.raises(ValueError, match="'none' applies to a Multi only"):
        sweep(input_scaling="none")


@pytest.mark.parametrize("k", [1, 2])
def test_the_twos_refusal_is_true_of_either_compartment(k):
    """Review of #574: input_node=1 is the soma, not the axon compartment."""
    with pytest.raises(ValueError, match="'none' applies to a Multi") as e:
        run("step", k, cell=Two(), input_scaling="none")
    text = str(e.value)
    assert "a Two does not scale its inputs by compartment area" in text
    # "Events" do not read input_node, so the text must not name it
    assert "input_node" not in text
    assert "axon compartment" not in text
