"""Unusual inputs that were accepted, or refused with an unclear message (#431).

A v0 far from any cell, a stop_on_spike at or below 0, a negative pre-pulse,
True or False for a number, a margin inside its threshold's tolerance, a grid
too coarse for the time constant, and a state that is no run on the given
morphology are refused. Four errors name what the caller gave. The default
calls run as before.
"""

import dataclasses
import inspect
import types
import typing
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _checks,
    _common,
    _solve,
    coincidence,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    synaptic,
    threshold,
    two,
)

RUN = ("step", 5.0, 10.0, 100.0, 12.0)
CELLS = pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])


class RunReachedError(Exception):
    """A run was reached: every check before it passed."""


@pytest.fixture
def no_run(monkeypatch):
    """Ends a call at its first run, after every check of its arguments."""

    def stop(*args, **kwargs):
        raise RunReachedError

    monkeypatch.setattr(_solve, "integrate", stop)


# --- v0: from -150 to 50 mV ---------------------------------------------------


@pytest.mark.parametrize("cls", [Multi, Two])
@pytest.mark.parametrize("v0", [60.0, 50.001, -150.001, -1e6, 1e6])
def test_a_cell_refuses_a_v0_outside_the_range(cls, v0):
    with pytest.raises(ValueError, match="v0 must be from -150 to 50 mV") as e:
        cls(v0=v0)
    assert repr(v0) in str(e.value)


@pytest.mark.parametrize("cls", [Multi, Two])
@pytest.mark.parametrize("v0", [float("nan"), float("inf"), float("-inf")])
def test_a_cell_refuses_a_v0_that_is_not_finite(cls, v0):
    with pytest.raises(ValueError, match="v0 must be finite"):
        cls(v0=v0)


@pytest.mark.parametrize("cls", [Multi, Two])
@pytest.mark.parametrize(
    "v0", [-150.0, -68.0, -58.0, 0.0, 50.0, np.float64(-60)]
)
def test_a_cell_takes_a_v0_in_the_range_both_ends_included(cls, v0):
    assert cls(v0=v0).v0 == v0


@pytest.mark.parametrize("model", [msoaxon.mso_axon, msoaxon.two_cpt])
def test_the_models_refuse_the_same_v0(model, no_run):
    args = ("step", 5.0, 10.0, 100.0, 3, "active-full", 12.0)
    with pytest.raises(ValueError, match="v0 must be from -150 to 50 mV"):
        model(*args, 60.0, 1)
    with pytest.raises(RunReachedError), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model(*args, -60.0, 1)


def test_soma_voltage_keeps_any_baseline():
    # its v0 is a level to subtract, not a cell's
    t = np.linspace(0.0, 1.0, 5)
    got = measure.soma_voltage(t, np.zeros((5, 2)), v0=1000.0, t0=0.0, t1=1.0)
    assert got.v.max() == -1000.0


# --- stop_on_spike: not below 0 -----------------------------------------------


@CELLS
@pytest.mark.parametrize("level", [-5.0, -1e-9, float("nan"), -float("inf")])
def test_a_run_refuses_a_stop_on_spike_below_0(cell, level, no_run):
    with pytest.raises(ValueError, match="stop_on_spike must be") as e:
        msoaxon.run(cell, *RUN, stop_on_spike=level)
    if level == level and level != -float("inf"):
        assert "must be >= 0" in str(e.value)
        assert "rise above the soma" in str(e.value)


@CELLS
@pytest.mark.parametrize("level", [0.0, -0.0, 1e-9, 10.0, float("inf"), None])
def test_a_run_takes_a_stop_on_spike_of_0_or_more(cell, level, no_run):
    with pytest.raises(RunReachedError):
        msoaxon.run(cell, *RUN, stop_on_spike=level)


@CELLS
def test_a_stop_just_above_0_stops_after_the_step_in_both_models(cell):
    # at 0 a Two stops at 0 ms, before its input: tests/test_spike_edges.py
    t, _ = msoaxon.run(
        cell, "step", 5.0, 30.0, 8000.0, 30.0, stop_on_spike=1e-9
    )
    assert 5.0 < t[-1] < 6.0


# --- a negative pre-pulse -----------------------------------------------------


@CELLS
def test_a_negative_pre_pulse_is_refused_as_a_negative_fibre_is(cell, no_run):
    with pytest.raises(ValueError) as e:
        coincidence.prepulse_coincident_thresholds(cell, g_pre=-37.0)
    assert str(e.value) == "g_pre must be >= 0, got -37.0"
    with pytest.raises(ValueError) as fibre:
        synaptic.fibre_events(2, np.random.default_rng(0), g=-37.0)
    assert str(fibre.value) == str(e.value).replace("g_pre", "g")


@pytest.mark.parametrize("g_pre", [0.0, 37.0])
def test_a_pre_pulse_of_0_or_more_is_taken(g_pre, no_run):
    with pytest.raises(RunReachedError):
        coincidence.prepulse_coincident_thresholds(
            Two(), g_pre=g_pre, workers=1
        )


# --- True and False are not numbers -------------------------------------------

T = np.linspace(0.0, 1.0, 10)
# what a required argument is given while another one is tried
BASE = {
    "cell": Two(),
    "amp": 100.0,
    "f": 300.0,
    "margin": 0.1,
    "delays": [0.0, 0.1],
    "thresholds": [1.0, 2.0],
    "target": 50.0,
    "amplitude": 50.0,
    "event_lists": [[Event(5.0)]],
    "rate": 300.0,
    "fn": resonance.soma_impedance,
    "freqs": (100.0, 200.0, 300.0),
    "maximum": True,
    "t": T,
    "x": np.zeros((10, 45)),
    "v0": -68.0,
    "t0": 0.0,
    "t1": 1.0,
    "criterion": 10.0,
    "stim_type": "EPSG",
    "stim": "EPSG",
    "n_points": 2,
    "node": 3,
    "factor": 10.0,
    "max_I": 100.0,
    "p": [0.1, 0.5, 0.1],
    "start": 5.0,
    "stop": 10.0,
    "I": 100.0,
    "model_type": "active-full",
    "t_end": 12.0,
    "input_node": 1,
    "quantity": measure.passive_response,
    "cells": [Two()],
    "spikes": [],
    "fraction": 0.5,
    "events": synaptic.PairSource(),
}
OWN = {
    "tuning_summary": {"x": [0.0, 1.0, 2.0]},
    "initiation_fractions": {"cell": Multi()},
    "Event": {"t": 5.0},
}
# results, errors and warnings, and the pool helpers (tried below)
# soma_voltage keeps a bool as a number: tests/test_wrong_input_numbers.py
# gives it t0=False
NOT_CALLED = ("Spike", "Fractions", "map_tasks", "process_pool", "soma_voltage")


def public_callables():
    """Every public function and input class, as (name, callable)."""
    found = [(name, getattr(msoaxon, name)) for name in msoaxon.__all__]
    for module in (somatic, measure, coincidence, resonance, initiation):
        found += [
            (name, obj)
            for name, obj in vars(module).items()
            if name[0] != "_"
            and getattr(obj, "__module__", "") == module.__name__
        ]
    found += [
        ("halving_threshold", threshold.halving_threshold),
        ("membrane", multi.membrane),
        ("with_axon", multi.with_axon),
        ("with_dendrites", multi.with_dendrites),
        ("get_params", two.get_params),
        ("PairSource", synaptic.PairSource),
        ("Inhibition", synaptic.Inhibition),
    ]
    return [
        (name, obj)
        for name, obj in found
        if callable(obj)
        and name not in NOT_CALLED
        and not (
            inspect.isclass(obj)
            and issubclass(obj, tuple | BaseException | Warning)
        )
    ]


def numeric_cases():
    """(function name, function, its other arguments, a number of its)."""
    cases = []
    for name, fn in public_callables():
        parameters = inspect.signature(fn).parameters
        base = {
            p.name: OWN.get(name, {}).get(p.name, BASE.get(p.name))
            for p in parameters.values()
            if p.default is p.empty and p.kind not in (p.VAR_KEYWORD,)
        }
        for arg, p in parameters.items():
            if arg[0] != "_" and _checks._is_number(p.annotation):
                cases.append(pytest.param(fn, base, arg, id=f"{name}-{arg}"))
    return cases


NUMERIC = numeric_cases()


def test_the_numbers_of_the_public_functions_are_found():
    ids = {case.id for case in NUMERIC}
    assert len(ids) > 250
    assert {
        "Multi-v0",
        "Multi-node",
        "Two-tol",
        "run-amp",
        "run-t_end",
        "mso_axon-max_step",
        "two_cpt-r1",
        "membrane-v0",
        "membrane-soma_klt_scale",
        "get_params-tau_est",
        "with_dendrites-n_seg",
        "step_fires-amp",
        "passive_response-n_grid",
        "soma_impedance-amp",
        "coincidence_window-margin",
        "coincidence_window-epsg_tau",
        "spike_sites-reference",
        "initiation_fractions-random_in",
        "batch-workers",
        "Event-g",
        "SynParams-gE",
        "Inhibition-g",
        "Relative-fraction",
    } <= ids
    # a flag is no number: these stay as they are
    assert (
        not {
            "membrane-rebalance_rest",
            "get_params-klt_to_m",
            "ap_amplitude-with_trace",
            "best_frequency-maximum",
            "with_dendrites-conserve_totals",
        }
        & ids
    )


def bool_for(fn, base, arg, flag):
    """Returns flag as fn's arg takes it: alone, or first of a sequence."""
    p = inspect.signature(fn).parameters[arg]
    hint = p.annotation
    union = typing.get_origin(hint) in (types.UnionType, typing.Union)
    if hint in (float, int) or (
        union and {float, int} & set(typing.get_args(hint))
    ):
        return flag
    like = p.default if isinstance(p.default, tuple) and p.default else None
    if like is None:
        like = base.get(arg) or (0.1, 0.18)  # (rise, decay) and the like
    return type(like)((flag, *like[1:]))


@pytest.mark.parametrize(("fn", "base", "arg"), NUMERIC)
@pytest.mark.parametrize("flag", [True, np.False_], ids=["True", "np.False_"])
def test_a_bool_is_refused_where_a_number_is_expected(
    fn, base, arg, flag, no_run
):
    with pytest.raises(TypeError) as e:
        fn(**{**base, arg: bool_for(fn, base, arg, flag)})
    text = str(e.value)
    assert text.startswith(f"{arg} must be a number, not a bool, got "), text
    assert repr(flag) in text


def test_an_array_of_bools_is_refused():
    with pytest.raises(TypeError, match="delays must be numbers, not bools"):
        coincidence.coincident_threshold_curve(Two(), np.array([True, False]))


def test_a_0_d_array_of_a_bool_is_a_bool():
    with pytest.raises(TypeError, match="node must be a number, not a bool"):
        Multi(node=np.array(True))


def test_the_pool_helpers_refuse_a_bool_too():
    with pytest.raises(TypeError, match="workers must be a number, not a bool"):
        msoaxon.map_tasks(abs, [1, 2], workers=True)
    with pytest.raises(TypeError, match="max_workers must be a number"):
        msoaxon.process_pool(True)


def test_a_flag_is_still_a_bool():
    mem = multi.membrane(-68.0, rebalance_rest=np.True_)
    assert ("rebalance_rest", True) in mem.settings
    assert multi.with_dendrites(conserve_totals=False).n > multi.LUMPED.n
    assert Two(params={"klt_to_m": True}).params == (("klt_to_m", True),)
    assert Multi(membrane={"rebalance_rest": True}).membrane == (
        ("rebalance_rest", True),
    )


def test_one_and_zero_are_still_numbers():
    assert Multi(node=1).node == 1
    assert Two(v0=0).v0 == 0
    assert Event(0, 1, 1).g == 1
    assert _checks.whole("node", np.int64(1)) == 1


# --- a margin inside the tolerance of its threshold ---------------------------


def test_a_window_refuses_a_margin_below_rel_tol(no_run):
    with pytest.raises(ValueError) as e:
        coincidence.coincidence_window(Two(), 1e-9)
    assert str(e.value) == (
        "margin must be at least rel_tol, got margin=1e-09 with "
        "rel_tol=0.0001: the threshold that the margin is above is found to "
        "within rel_tol only. Lower rel_tol or raise the margin"
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda: coincidence.coincidence_window(Two(), 0.01, rel_tol=0.02),
        lambda: coincidence.coincidence_window(Two(), 1e-9, dt_inh=-0.2),
        lambda: coincidence.coincidence_window(
            Two(), 1e-9, events=synaptic.PairSource()
        ),
        lambda: coincidence.coincidence_window_edges(
            Two(), 1e-9, events=synaptic.PairSource()
        ),
    ],
    ids=["rel_tol given", "inhibition", "events", "edges"],
)
def test_every_window_search_refuses_it(call, no_run):
    with pytest.raises(ValueError, match="margin must be at least rel_tol"):
        call()


@pytest.mark.parametrize(
    "call",
    [
        lambda: coincidence.coincidence_window(Two(), 0.1),
        lambda: coincidence.coincidence_window(Two(), 1e-4),  # equal to it
        lambda: coincidence.coincidence_window(Two(), 1e-9, rel_tol=1e-10),
        # a given threshold has no tolerance to compare with
        lambda: coincidence.coincidence_window(Two(), 1e-9, threshold0=40.0),
        lambda: coincidence.coincidence_window_edges(
            Two(), 1e-9, events=synaptic.PairSource(), reference=(0.0, 40.0)
        ),
        lambda: coincidence.coincidence_window_edges(
            Two(), 0.1, events=synaptic.PairSource()
        ),
    ],
    ids=["default", "equal", "both small", "threshold0", "reference", "edges"],
)
def test_a_margin_of_at_least_rel_tol_reaches_the_runs(call, no_run):
    with pytest.raises(RunReachedError):
        call()


def test_the_width_of_a_given_curve_keeps_any_margin():
    # no search, so no tolerance
    width = coincidence.threshold_curve_width([0.0, 1.0], [1.0, 3.0], 1e-9)
    assert width == pytest.approx(1e-9)


# --- amp and n_grid of the passive measures -----------------------------------


@pytest.mark.parametrize("amp", [float("nan"), float("inf"), -float("inf")])
def test_passive_response_refuses_an_amp_that_is_not_finite(amp, no_run):
    # by the model, which calls it I (tests/test_search_validation.py)
    with pytest.raises(ValueError, match="I must be finite"):
        measure.passive_response(Two(), amp=amp)


@pytest.mark.parametrize("n_grid", [2, 10, measure.MIN_GRID - 1])
def test_passive_response_refuses_a_grid_too_coarse_for_tau(n_grid, no_run):
    with pytest.raises(ValueError) as e:
        measure.passive_response(Two(), n_grid=n_grid)
    assert str(e.value) == f"n_grid must be >= 400, got {n_grid}"


def test_the_smallest_grid_has_a_step_of_a_tenth_of_a_millisecond():
    assert measure.MIN_GRID == 400
    assert pytest.approx(0.1) == 39.9 / (measure.MIN_GRID - 1)
    got = measure.passive_response(Two(), n_grid=measure.MIN_GRID)
    fine = measure.passive_response(Two(), n_grid=20001)
    assert got.rin_steady == pytest.approx(fine.rin_steady, rel=1e-12)
    assert fine.tau < got.tau <= fine.tau + 0.1  # at most one step too long


@pytest.mark.parametrize("amp", [-2.0, 2.0, 1e5])
def test_passive_response_takes_either_sign_and_any_size(amp, no_run):
    with pytest.raises(RunReachedError):
        measure.passive_response(Two(), amp=amp)


@pytest.mark.parametrize("amp", [0.0, -20.0, float("nan"), float("inf")])
def test_soma_impedance_refuses_an_amp_that_is_not_positive_and_finite(
    amp, no_run
):
    with pytest.raises(ValueError, match="amp must be"):
        resonance.soma_impedance(Two(), 300.0, amp=amp)


def test_soma_impedance_takes_a_large_amp(no_run):
    with pytest.raises(RunReachedError):
        resonance.soma_impedance(Two(), 300.0, amp=1e5)


@pytest.mark.parametrize(
    "fn", [measure.passive_response, resonance.soma_impedance]
)
def test_the_docstrings_say_the_result_holds_for_small_amplitudes(fn):
    text = " ".join(fn.__doc__.split())
    assert "The result holds for small amplitudes only" in text
    assert "no upper limit is checked" in text


# --- no limit on the cost of a run, and the docstring says so -----------------


@pytest.mark.parametrize("fn", [msoaxon.run, msoaxon.mso_axon, msoaxon.two_cpt])
def test_the_docstring_says_what_a_run_costs(fn):
    assert "grows as t_end / max_step" in " ".join(fn.__doc__.split())


@CELLS
def test_a_tiny_max_step_is_not_refused(cell, no_run):
    with pytest.raises(RunReachedError):
        msoaxon.run(cell, *RUN, max_step=1e-7)


# --- spike_sites: the state must be a run on the morphology -------------------

DENDRITES = multi.with_dendrites()


def test_a_state_of_a_smaller_morphology_is_refused():
    n = DENDRITES.n
    assert multi.LUMPED.n * 7 > n  # so the old check let it through
    x = np.full((10, multi.LUMPED.n * 7), -68.0)
    with pytest.raises(ValueError) as e:
        initiation.spike_sites(T, x, DENDRITES)
    assert str(e.value) == (
        f"x has 315 columns, which is no run on a morphology of {n} "
        f"compartments: that has {7 * n} columns or more, or {n} for the "
        "voltages alone. Pass the morph that the run used"
    )


def test_soma_voltage_still_takes_a_bool_as_a_number():
    t = np.array([0.0, 0.99])
    grid = measure.soma_voltage(t, np.zeros((2, 1)), 0.0, False, 1, 0.01)
    assert len(grid.t) == 100


def test_a_two_compartment_state_is_refused_as_before():
    with pytest.raises(ValueError, match="at least 45 columns"):
        initiation.spike_sites(T, np.zeros((10, 11)))


@pytest.mark.parametrize("morph", [multi.LUMPED, DENDRITES], ids=["45", "55"])
@pytest.mark.parametrize("blocks", [1, 7, 8, 9, 20])
def test_the_voltages_or_a_whole_state_are_taken(morph, blocks):
    x = np.full((10, blocks * morph.n), -68.0)
    assert initiation.spike_sites(T, x, morph) == []


def test_a_real_run_is_read_as_before():
    cell = Multi()
    t, x = msoaxon.run(cell, "step", 5.0, 10.0, 6000.0, 12.0)
    whole = initiation.spike_sites(t, x)
    alone = initiation.spike_sites(t, x[:, :45])
    assert whole and len(whole) == len(alone)
    for a, b in zip(whole, alone, strict=True):
        assert (a.compartment, a.time) == (b.compartment, b.time)
        assert np.array_equal(a.times, b.times)


def test_a_label_for_a_compartment_the_cell_lacks_is_refused():
    more = dataclasses.replace(
        multi.LUMPED, labels=(*multi.LUMPED.labels, "node")
    )
    x = np.full((10, 45), -68.0)
    with pytest.raises(ValueError) as e:
        initiation.spike_sites(T, x, more)
    assert str(e.value) == (
        "morph has 46 labels for its 45 compartments: each compartment has one"
    )


# --- messages that name what the caller gave ----------------------------------


@pytest.mark.parametrize(
    ("cell", "kw", "where"),
    [
        (Multi(), {"tol": 1e-6}, "Multi(tol=1e-06)"),
        (Two(), {"tol": 1e-6}, "Two(tol=1e-06)"),
        (Two(), {"model_type": "passive"}, "Two(model_type='passive')"),
        (Two(params={"r1": 9.0}), {"r1": 8.0}, "Two(params={'r1': ...})"),
        (Multi(morph=DENDRITES), {"morph": DENDRITES}, "Multi(morph=...)"),
        (
            Multi(membrane={"soma_klt_scale": 0.5}),
            {"mem": multi.membrane(-68.0)},
            "Multi(membrane={...})",
        ),
    ],
    ids=["multi tol", "two tol", "model_type", "params", "morph", "mem"],
)
def test_run_says_that_a_keyword_belongs_to_the_cell(cell, kw, where, no_run):
    (name,) = kw
    with pytest.raises(TypeError) as e:
        msoaxon.run(cell, *RUN, **kw)
    assert str(e.value) == (
        f"msoaxon.run() got multiple values for keyword argument {name!r}: "
        f"{name} belongs to the cell. Set it there, as in {where}, and leave "
        "it out of the call"
    )
    assert "_simulate" not in str(e.value)


def test_run_still_takes_what_the_cell_does_not_set(no_run):
    with pytest.raises(RunReachedError):
        msoaxon.run(Two(), *RUN, r1=9.0)
    with pytest.raises(RunReachedError):
        msoaxon.run(Multi(), *RUN, morph=DENDRITES)
    with pytest.raises(RunReachedError):
        msoaxon.run(Multi(), *RUN, mem=multi.membrane(-68.0))


@pytest.mark.parametrize(
    "morph", ["lumped", 45, {"n": 45}, multi.membrane(-68.0)]
)
def test_a_multi_refuses_a_morph_that_is_none_when_it_is_made(morph):
    with pytest.raises(TypeError) as e:
        Multi(morph=morph)
    text = str(e.value)
    assert text.startswith("morph must be a morphology: multi.LUMPED, or one")
    assert "multi.with_dendrites() or multi.with_axon()" in text
    assert text.endswith(f"Got {morph!r}")
    assert "labels" not in text.split("Got", maxsplit=1)[0]


@pytest.mark.parametrize("morph", [None, multi.LUMPED, DENDRITES])
def test_a_multi_takes_a_morphology_or_none(morph):
    assert Multi(morph=morph).morph is morph


@CELLS
def test_a_solver_failure_names_the_stimulus_and_its_amplitude(cell):
    with pytest.raises(RuntimeError) as e:
        msoaxon.run(cell, "step", 5.0, 10.0, 1e30, 12.0)
    text = str(e.value)
    assert text.startswith("integration failed on [5.0, 10.0]: diffsol: ")
    assert text.endswith(" (stimulus 'step', amplitude 1e+30)")


def test_a_synaptic_inputs_failure_names_its_conductance():
    syn = msoaxon.SynParams(t_end=20.0, gE=3e9)
    with (
        pytest.raises(RuntimeError) as e,
        _common.naming_input("Synaptic", 0.0, 20.0, None, syn),
    ):
        raise RuntimeError("integration failed on [5.0, 20.0]: diffsol: x")
    assert str(e.value).endswith(" (stimulus 'Synaptic', syn.gE=3000000000.0)")


def test_any_other_error_of_a_run_is_left_alone():
    syn = msoaxon.SynParams()
    for error in (RuntimeError("no memory"), ValueError("t must be finite")):
        with (
            pytest.raises(type(error)) as e,
            _common.naming_input("step", 1.0, 20.0, None, syn),
        ):
            raise error
        assert e.value is error


def test_a_run_too_short_to_step_in_names_t_end():
    # mso_axon's largest step is a tenth of t_end: the caller gave none
    with pytest.raises(ValueError) as e:
        msoaxon.run(Multi(), "step", 0.0, 10.0, 100.0, 1e-20)
    assert str(e.value) == (
        "t_end=1e-20 ms is too short for a run: the solver cannot step at 0 "
        "ms. Give a longer t_end"
    )


def test_a_max_step_too_short_to_step_with_is_named_with_its_value():
    with pytest.raises(ValueError) as e:
        msoaxon.run(Two(), "step", 0.0, 10.0, 100.0, 1.0, max_step=1e-300)
    assert str(e.value) == (
        "max_step=1e-300 ms is too short: the solver cannot step at 0 ms. "
        "Give a longer max_step"
    )


@CELLS
@pytest.mark.parametrize("t_end", [[], (), np.array([]), [1.0, 2.0]])
def test_an_empty_t_end_is_named(cell, t_end, no_run):
    with pytest.raises(ValueError, match="t_end must be one number, got"):
        msoaxon.run(cell, "step", 5.0, 10.0, 100.0, t_end)


@CELLS
@pytest.mark.parametrize("t_end", [None, ""])
def test_a_t_end_that_is_no_number_is_named(cell, t_end, no_run):
    with pytest.raises(ValueError, match="t_end must be a number, got"):
        msoaxon.run(cell, "step", 5.0, 10.0, 100.0, t_end)


# --- the default calls run as before ------------------------------------------


def test_the_default_cells_are_as_they_were():
    assert Multi() == Multi(v0=-68.0, node=3, tol=1e-8)
    assert Two() == Two(v0=-68.0, node=3, tol=1e-8)
    goldwyn = dict(two.GOLDWYN_2019)
    assert Two(v0=goldwyn.pop("v0"), params=goldwyn).v0 == -58.0


@CELLS
def test_a_default_run_is_the_models_own(cell):
    t, x = msoaxon.run(cell, *RUN)
    model = msoaxon.two_cpt if isinstance(cell, Two) else msoaxon.mso_axon
    tm, xm = model("step", 5.0, 10.0, 100.0, 3, "active-full", 12.0, -68.0, 1)
    assert np.array_equal(t, tm)
    assert np.array_equal(x, xm)


def test_the_default_calls_of_the_changed_functions_run():
    cell = Two()
    assert measure.passive_response(cell).tau == pytest.approx(0.1187, abs=1e-3)
    assert abs(resonance.soma_impedance(cell, 300.0)) > 0
    window = coincidence.coincidence_window(cell, 0.1)
    assert window.width > 0 and window.th0 > 0
    pre = coincidence.prepulse_coincident_thresholds(cell, workers=1)
    assert pre.th0 == pytest.approx(window.th0, rel=1e-3)
    assert len(pre.thresholds) == 3
    assert somatic.step_fires(cell, 3000.0) in (True, False)
