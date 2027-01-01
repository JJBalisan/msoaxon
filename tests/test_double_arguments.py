"""A real number is used as the double it is, whatever its NumPy type.

5.0 + np.float16(0.1) is a float16, so a delay given as a narrow scalar
moved a search to another delay than the one given (the final review's
search-1). Every public function that takes one real number is called
here with each such argument as np.float16 and np.float32, and must
give what it gives for the same value as a Python float.
"""

import collections
import dataclasses
import importlib
import inspect
import typing
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    coincidence as co,
    constants,
    initiation,
    measure,
    multi,
    plotting,
    resonance,
    somatic,
    spiking,
    synaptic as syn,
    threshold,
    two,
)

TWO = Two()
FEW = {"n_trials": 4, "workers": 1}
QUICK = {"rel_tol": 0.011, "delay_tol": 0.011}
PAIR = syn.PairSource()
INH = syn.Inhibition()
T, X = msoaxon.run(TWO, "step", 5.0, 6.0, 6000.0, 8.0)
T45, X45 = msoaxon.run(Multi(), "step", 5.0, 6.0, 6000.0, 7.0)
EVENTS = (syn.Event(5.0, 1, 30.0),)
EV = syn.event_arrays(EVENTS)
# name: (function, positional arguments, keywords). Each keyword that is
# one real number of the function is tried, and each such argument that
# is left out and has a number as its default
ROWS = {
    "run": (msoaxon.run, (TWO, "EPSGpair", 5.1, 5.3, 60.3, 7.7), {}),
    "two_cpt": (
        msoaxon.two_cpt,
        ("step", 5.1, 6.3, 6000.3, 2, "active-full", 7.7, -58.3, 1),
        {},
    ),
    "mso_axon": (
        msoaxon.mso_axon,
        ("step", 5.1, 5.6, 6000.3, 20, "active-full", 6.1, -68.3, 1),
        {},
    ),
    "coincident_threshold": (
        co.coincident_threshold,
        (TWO, 0.1),
        {"rel_tol": 0.011, "max_step": 0.011},
    ),
    "coincident_threshold, events": (
        co.coincident_threshold,
        (TWO,),
        {"delay": 0.1, "rel_tol": 0.011, "events": PAIR},
    ),
    "coincident_threshold_curve": (
        co.coincident_threshold_curve,
        (TWO, [0.1]),
        {"rel_tol": 0.011, "workers": 1},
    ),
    "calibrated_gna2": (
        co.calibrated_gna2,
        (TWO, 49.3),
        {"delay": 0.1, "rel_tol": 0.011, "ceiling": 1999.3, "samples": 3},
    ),
    "prepulse_coincident_thresholds": (
        co.prepulse_coincident_thresholds,
        (TWO, [-1.0]),
        {"delay": 0.1, "g_pre": 37.3, "rel_tol": 0.011, "workers": 1},
    ),
    "coincidence_window": (
        co.coincidence_window,
        (TWO, 1.3),
        {**QUICK, "max_delay": 0.9, "threshold": 48.3},
    ),
    "coincidence_window, inh": (
        co.coincidence_window,
        (TWO, 1.3),
        {**QUICK, "dt_inh": -0.3, "inh": INH},
    ),
    "coincidence_window_edges": (
        co.coincidence_window_edges,
        (TWO, 0.1),
        {**QUICK, "events": PAIR, "max_delay": 0.9},
    ),
    "lowest_threshold": (co.lowest_threshold, (TWO,), {**QUICK, "span": 0.3}),
    "spike_probability": (
        co.spike_probability,
        (TWO, [0.0, 0.1], 48.3),
        {**FEW, "dt_inh": -0.3, "inh": INH, "inh_jitter": 0.1},
    ),
    "bilateral_spike_probability": (
        co.bilateral_spike_probability,
        (TWO, [0.0]),
        {**FEW, "g": 37.3, "jitter": 0.3},
    ),
    "spiking_trials": (
        co.spiking_trials,
        (TWO, [(syn.Event(5.0, 1, 60.0),)]),
        {"workers": 1},
    ),
    "fibre_window": (co.fibre_window, (TWO, [0.0]), {**FEW, "repeats": 1}),
    "itd_tuning": (co.itd_tuning, (TWO, [0.0]), FEW),
    "spike_criterion": (co.spike_criterion, (TWO, 10.3), {}),
    "axon_spike_height": (co.axon_spike_height, (TWO,), {"max_step": 0.011}),
    "threshold_curve_width": (
        co.threshold_curve_width,
        ([0.0, 0.1, 0.2], [48.0, 50.0, 60.0], 1.3),
        {},
    ),
    "step_fires": (somatic.step_fires, (TWO, 6000.3), {}),
    "step_response": (somatic.step_response, (TWO, 6000.3), {}),
    "ap_amplitude": (somatic.ap_amplitude, (TWO, 6000.3), {}),
    "rheobase_current": (somatic.rheobase_current, (TWO,), {"rel_tol": 0.011}),
    "epsg_train_events": (resonance.epsg_train_events, (300.3,), {"dur": 20.3}),
    "epsg_train_threshold_conductance": (
        resonance.epsg_train_threshold_conductance,
        (TWO, 300.3),
        {"dur": 20.3, "rel_tol": 0.011},
    ),
    "impedance_times": (
        resonance.impedance_times,
        (300.3,),
        {"settle": 10.3},
    ),
    "sine_threshold_current": (
        resonance.sine_threshold_current,
        (TWO, 300.3),
        {"dur": 20.3, "rel_tol": 0.011},
    ),
    "soma_impedance": (
        resonance.soma_impedance,
        (TWO, 300.3),
        {"settle": 10.3, "cycles": 3},
    ),
    "epsg_resonance_scan": (
        resonance.epsg_resonance_scan,
        (TWO,),
        {
            "freqs": [300.0],
            "workers": 1,
            "max_step": 0.011,
            "dur": 20.3,
            "rel_tol": 0.011,
        },
    ),
    "spike_resonance_scan": (
        resonance.spike_resonance_scan,
        (TWO,),
        {
            "freqs": [300.0],
            "workers": 1,
            "max_step": 0.011,
            "dur": 20.3,
            "rel_tol": 0.011,
        },
    ),
    "subthreshold_resonance_scan": (
        resonance.subthreshold_resonance_scan,
        (TWO,),
        {
            "freqs": [300.0],
            "workers": 1,
            "max_step": 0.011,
            "settle": 10.3,
            "cycles": 3,
        },
    ),
    "halving_threshold": (
        threshold.halving_threshold,
        ("EPSGpair", 2, 2, 10.3, 100.3),
        {"zoom": 1.1, "workers": 1},
    ),
    "sweep_setting": (threshold.sweep_setting, ("EPSGpair", 1), {}),
    "sweep_x": (threshold.sweep_x, ("EPSGpair", 1), {}),
    "passive_response": (measure.passive_response, (TWO,), {"n_grid": 2001}),
    "train_resistance": (measure.train_resistance, (TWO,), {"n": 3}),
    "soma_voltage": (measure.soma_voltage, (T, X, -58.0, 0.1, 7.9, 0.1), {}),
    "initiation_fractions": (
        initiation.initiation_fractions,
        (Multi(),),
        {"g_e": 1.3e4, "t_end": 12.3},
    ),
    "spike_sites": (initiation.spike_sites, (T45, X45), {}),
    "bilateral_events": (syn.bilateral_events, (0.1, 3), {"t0": 5.1}),
    "current_event": (syn.current_event, (5.1, 30.3), {}),
    "epsc_train": (syn.epsc_train, (3, 300.3, 30.3), {}),
    "event_syn": (syn.event_syn, (PAIR, 0.1, 30.3, 15.3), {}),
    "fibre_events": (
        syn.fibre_events,
        (4, 3),
        {"g_sd": 1.3, "jitter": 0.3, "release_p": 0.7},
    ),
    "fibre_events, rate": (
        syn.fibre_events,
        (4, 3),
        {"rate": 300.3, "duration": 10.3},
    ),
    "ipsg": (syn.ipsg, (5.1,), {}),
    "epsg_unitary": (
        syn.epsg_unitary,
        (np.linspace(0, 1, 5),),
        {"inv_peak": 4.7},
    ),
    "epsg_unitary, one time": (syn.epsg_unitary, (0.31,), {"inv_peak": 4.7}),
    "check_events": (syn.check_events, (EVENTS, None, 15.3), {}),
    "first_input": (syn.first_input, (EV, 15.3), {}),
    "interp_g": (syn.interp_g, ([0.0, 1.0], [0.0, 2.0], 0.3), {}),
    "spiking": (spiking.spiking, (X, 10.3, "two"), {}),
    "spike_indices": (spiking.spike_indices, (X[:, 0], X[:, 1], 10.3), {}),
    "count_spikes": (spiking.count_spikes, (X[:, 0], X[:, 1], 10.3), {}),
    "matlab_round": (spiking.matlab_round, (2.5,), {}),
    "with_dendrites": (
        multi.with_dendrites,
        (),
        {"length": 200.3, "diameter": 5.1, "klt_lambda": 74.3},
    ),
    "with_axon": (
        multi.with_axon,
        (),
        {"internode_length": 100.3, "diameter": 0.66, "ais_start": 0.3},
    ),
    # each may be one number for all parts, or one for each (#609)
    "cylinders": (
        multi.cylinders,
        (),
        {
            "parents": [1],
            "L": [20.3, 100.3],
            "diam": [20.3, 2.1],
            "Ra": 100.3,
            "cm": 1.1,
            "gbar_na": 0.11,
            "gbar_kht": 0.013,
            "gbar_klt": 0.17,
            "gbar_h": 0.0021,
            "gbar_lk": 0.00023,
        },
    ),
    "with_axon, scales": (
        multi.with_axon,
        (),
        {"internode_scale": 1.3, "node_scale": 0.7},
    ),
    "membrane": (
        multi.membrane,
        (-58.3,),
        {"soma_klt_scale": 1.1, "ih_vhalf": -80.4, "na_act_vhalf": -46.3},
    ),
    "get_params": (
        two.get_params,
        (-58.3, 3, 1, "active-full"),
        {"r1": 10.3, "gh": 70.3, "ih_vhalf": -80.4},
    ),
}
# soma_voltage has a rule of its own for its grid: a float32 0.01 is
# the 0.01 that it prints as, so that 100 steps of it end at 1
OWN_RULE = {"soma_voltage": {"t0", "t1", "dt"}}
MODULES = (
    "coincidence",
    "somatic",
    "resonance",
    "threshold",
    "measure",
    "initiation",
    "synaptic",
    "spiking",
    "constants",
    "multi",
    "two",
    "plotting",
)


def numbers_of(fn):
    return getattr(fn, "msoaxon_numbers", None) or getattr(fn, "numbers", None)


def one_or_many(fn):
    """The names of fn's arguments that are an array or one real number."""
    return {
        name
        for name, p in inspect.signature(fn).parameters.items()
        if all(
            kind in typing.get_args(p.annotation)
            for kind in (float, np.ndarray)
        )
    }


def real(fn):
    """The names of fn's arguments that are, or may be, one real number."""
    numbers = numbers_of(fn)
    if numbers is None:  # no record: by the annotation
        return one_or_many(fn) | {
            name
            for name, p in inspect.signature(fn).parameters.items()
            if p.annotation in (float, "float")
        }
    return one_or_many(fn) | (numbers.single - numbers.whole)


def values(value):
    """A result with every number as a double: its values, not their types."""
    if isinstance(value, dict):
        return {k: values(v) for k, v in value.items()}
    if isinstance(value, np.ndarray) and value.dtype.kind in "fiub":
        return (value.shape, value.astype(float).tobytes())
    if isinstance(value, np.ndarray | tuple | list):
        return [values(v) for v in value]
    if isinstance(value, bool | np.bool_ | str | None):
        return value
    if isinstance(value, int | float | np.number):
        return float(value).hex()
    if dataclasses.is_dataclass(value):
        return values(dataclasses.astuple(value))
    return repr(value)


def cases():
    for name, (fn, args, kw) in ROWS.items():
        parameters = inspect.signature(fn).parameters
        bound = inspect.signature(fn).bind(*args, **kw).arguments
        handed = set(kw) - set(parameters)  # by the function's **kw
        for arg in sorted((real(fn) | handed) - OWN_RULE.get(name, set())):
            given = bound.get(arg, kw.get(arg))
            if arg in parameters and arg not in bound:
                given = parameters[arg].default
            # a float, or the default criterion, which is one (FACTOR)
            if type(given) is float or given is co._common.FACTOR:
                yield pytest.param(name, arg, given, id=f"{name}: {arg}")


@pytest.mark.parametrize(("name", "arg", "given"), list(cases()))
@pytest.mark.parametrize("kind", [np.float16, np.float32])
def test_a_narrow_scalar_is_the_double_of_its_value(kind, name, arg, given):
    fn, args, kw = ROWS[name]
    bound = inspect.signature(fn).bind(*args, **kw)
    narrow = kind(given)
    results = []
    held = bound.arguments
    if arg not in bound.signature.parameters:  # handed on by **kw
        held = next(
            v for v in held.values() if isinstance(v, dict) and arg in v
        )
    for value in (float(narrow), narrow, np.array(narrow)):
        held[arg] = value
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(values(fn(*bound.args, **bound.kwargs)))
    assert results[1] == results[0]
    assert results[2] == results[0]  # a 0-d array of the type


def test_every_row_gives_a_case():
    # three rows gave none (the review of #509): two with arguments that
    # the function refuses, one with no real number among its arguments
    counted = collections.Counter(case.values[0] for case in cases())
    assert [name for name in ROWS if not counted[name]] == []


def test_the_spike_rows_have_a_spike():
    # so that a criterion that moved would move the result
    _, args, _ = ROWS["count_spikes"]
    assert spiking.count_spikes(*args) > 0


# --- functions that check their numbers themselves, or not at all ------------

V = np.linspace(-80.0, -40.0, 5)
GATE = 0.3 * np.ones(2)
# name: (function, positional arguments, the index of the real number)
UNWRAPPED = {
    "soma_voltage: v0": (measure.soma_voltage, (T, X, -58.3, 0.1, 7.9, 0.1), 2),
    "epsg_near: rise": (syn.epsg_near, (0.1, 0.125000002), 0),
    "epsg_near: decay": (syn.epsg_near, (0.1, 0.125000002), 1),
    "epsg_floor: rise": (syn.epsg_floor, (0.1, 0.3), 0),
    "epsg_floor: decay": (syn.epsg_floor, (0.1, 0.3), 1),
    "epsg_floor: decay, long": (syn.epsg_floor, (0.7, 1.3), 1),
    "minf: vhalf": (constants.minf, (V, -38.3, 7.1), 1),
    "minf: k": (constants.minf, (V, -38.3, 7.1), 2),
    "hinf: vhalf": (constants.hinf, (V, -65.3), 1),
    "pinf: vhalf": (constants.pinf, (V, -23.3, 6.1), 1),
    "pinf: k": (constants.pinf, (V, -23.3, 6.1), 2),
    "p_open: power": (constants.p_open, (GATE, 1.3), 1),
    "ainf: vhalf": (constants.ainf, (V, -77.3, 10.1), 1),
    "ainf: k": (constants.ainf, (V, -77.3, 10.1), 2),
    "taum: q": (constants.taum, (V, 1.3), 1),
    "tauh: q": (constants.tauh, (V, 1.3), 1),
    "taup: q": (constants.taup, (V, 1.3, 0.7), 1),
    "taup: tau": (constants.taup, (V, 1.3, 0.7), 2),
    "tauw: q": (constants.tauw, (V, 1.3), 1),
    "tauz: q": (constants.tauz, (V, 1.3), 1),
    "taua: q": (constants.taua, (V, 1.3), 1),
    "tauu: q": (constants.tauu, (V, 1.3), 1),
    "tau_ih: q": (
        constants.tau_ih,
        (V, 1.3, constants.IH_TWO_GATE_KHURANA_2011.fast),
        1,
    ),
    "colour_limits: min_span": (plotting.colour_limits, ([1.0, 1.05], 0.1), 1),
    "wilson_interval: z": (plotting.wilson_interval, ([0.3], 4, 1.3), 2),
    "ceiling_mask: ceiling": (plotting.ceiling_mask, ([1.0, 2.3, 5.0], 2.3), 1),
    "event_window: t_end": (plotting.event_window, (T, X[:, :2], 7.7, 5.1), 2),
    "event_window: start": (plotting.event_window, (T, X[:, :2], 7.7, 5.1), 3),
}
# Every argument of a gate or rate function of constants as one number: a
# voltage, a gate or a factor. The rows above give the voltage as an array
# of doubles, so a narrow voltage was never tried (second review of #509).
SCALAR = {
    constants.minf: (-60.3, 46.3, -11.2),
    constants.hinf: (-60.3, 62.3),
    constants.na_open: (0.31, 0.72, 1.3),
    constants.pinf: (-60.3, 23.3, 6.1),
    constants.p_open: (0.31, 2.0),
    constants.winf: (-60.3,),
    constants.zinf: (-60.3,),
    constants.ainf: (-60.3, 80.3, 0.11),
    constants.taum: (-60.3, 1.3),
    constants.tauh: (-60.3, 1.3),
    constants.taup: (-60.3, 1.3, 0.0),
    constants.tauw: (-60.3, 1.3),
    constants.tauz: (-60.3, 1.3),
    constants.taua: (-60.3, 1.3),
    constants.tau_ih: (-60.3, 1.3, constants.IH_TWO_GATE_KHURANA_2011.fast),
    constants.uinf: (-60.3,),
    constants.tauu: (-60.3, 1.3),
}
for _fn, _args in SCALAR.items():
    _names = list(inspect.signature(_fn).parameters)
    for _at, _value in enumerate(_args):
        if type(_value) is float:
            _row = f"{_fn.__name__}: {_names[_at]}, all single"
            UNWRAPPED[_row] = (_fn, _args, _at)
# The public functions with a real number that are in neither table. All
# but applied_current check the arguments of a public function that has a
# row, which has made doubles of them before it calls this one.
# applied_current is not like that: plotting.input_trace calls it with each
# time and soma voltage of the arrays it is given, and passes those on as
# they are. With the arrays of a run they are doubles. An array of several
# narrow numbers is outside what this file covers, here as everywhere, so
# input_trace with a float16 time array still computes in float16
INNER = {
    "h_reversal",  # membrane, get_params
    "gate_fits",
    "two_gate_h",
    "starts_at_rest",  # mso_axon
    "initial_state",
    "applied_current",  # see above: by plotting.input_trace
    "warn_rest",  # two_cpt
}


def typed(value):
    """A result with its numbers and their types."""
    if isinstance(value, np.ndarray):
        return (value.dtype.char, value.shape, value.tobytes())
    if isinstance(value, tuple | list):
        return [typed(v) for v in value]
    if isinstance(value, float | np.floating):
        return (type(value).__name__, float(value).hex())
    return (type(value).__name__, repr(value))


@pytest.mark.parametrize("row", UNWRAPPED)
@pytest.mark.parametrize("kind", [np.float16, np.float32, np.longdouble])
def test_a_narrow_scalar_is_a_double_without_a_wrapper_too(kind, row):
    # the review of #509: soma_voltage's v0 as a longdouble gave longdouble
    # samples, and epsg_near(np.float32(0.1), 0.125000002) another answer
    # than for the same value as a float
    fn, args, at = UNWRAPPED[row]
    narrow = kind(args[at])
    results = [
        typed(fn(*args[:at], value, *args[at + 1 :]))
        for value in (float(narrow), narrow, np.array(narrow))
    ]
    assert results[1] == results[0]
    assert results[2] == results[0]  # a 0-d array of the type


def public_functions():
    public = [msoaxon.run, msoaxon.two_cpt, msoaxon.mso_axon]
    for module in MODULES:
        mod = importlib.import_module("msoaxon." + module)
        public += [
            fn
            for key, fn in vars(mod).items()
            if key[0] != "_"
            and inspect.isfunction(fn)
            and fn.__module__ == mod.__name__
        ]
    return public


def test_every_public_function_with_a_real_number_has_a_row():
    rows = {fn for fn, _, _ in ROWS.values()}
    rows |= {fn for fn, _, _ in UNWRAPPED.values()}
    missing = [
        fn.__name__
        for fn in public_functions()
        if real(fn) and fn not in rows and fn.__name__ not in INNER
    ]
    assert missing == []


def test_every_argument_without_a_wrapper_or_of_two_kinds_has_a_case():
    # by argument, not by function (second review of #509): a function
    # had rows for its factors and none for its voltage, which is
    # annotated np.ndarray | float and so was not counted as a number.
    # A wrapper treats all its numbers alike; a function without one
    # treats each as its body does, and so does an argument that may be
    # an array: each of those needs a case with one narrow number
    tried = {
        (fn, list(inspect.signature(fn).parameters)[at])
        for fn, _, at in UNWRAPPED.values()
    }
    tried |= {(ROWS[case.values[0]][0], case.values[1]) for case in cases()}
    missing = [
        (fn.__name__, name)
        for fn in public_functions()
        if fn.__name__ not in INNER
        for name in sorted(
            real(fn) if numbers_of(fn) is None else one_or_many(fn)
        )
        if (fn, name) not in tried and name not in OWN_RULE.get(fn.__name__, ())
    ]
    assert missing == []
