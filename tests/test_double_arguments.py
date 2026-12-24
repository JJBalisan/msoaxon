"""A real number is used as the double it is, whatever its NumPy type.

5.0 + np.float16(0.1) is a float16, so a delay given as a narrow scalar
moved a search to another delay than the one given (the final review's
search-1). Every public function that takes one real number is called
here with each such argument as np.float16 and np.float32, and must
give what it gives for the same value as a Python float.
"""

import dataclasses
import importlib
import inspect
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    coincidence as co,
    initiation,
    measure,
    resonance,
    somatic,
    spiking,
    synaptic as syn,
    threshold,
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
        {**QUICK, "max_delay": 0.9, "threshold0": 48.3},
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
    "epsg_unitary": (syn.epsg_unitary, (np.linspace(0, 1, 5),), {}),
    "event_currents": (
        syn.event_currents,
        (5.1, np.array([-58.0]), EV, 1.3),
        {},
    ),
    "check_events": (syn.check_events, (EVENTS, None, 15.3), {}),
    "first_input": (syn.first_input, (EV, 15.3), {}),
    "interp_g": (syn.interp_g, ([0.0, 1.0], [0.0, 2.0], 0.3), {}),
    "spiking": (spiking.spiking, (X, 10.3, "two"), {}),
    "spike_indices": (spiking.spike_indices, (X, 10.3, "two"), {}),
    "count_spikes": (spiking.count_spikes, (X, 10.3, "two"), {}),
    "matlab_round": (spiking.matlab_round, (2.5,), {}),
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
)


def numbers_of(fn):
    return getattr(fn, "msoaxon_numbers", None) or getattr(fn, "numbers", None)


def real(fn):
    """The names of fn's arguments that are one real number."""
    numbers = numbers_of(fn)
    if numbers is None:  # no record: by the annotation
        return {
            name
            for name, p in inspect.signature(fn).parameters.items()
            if p.annotation in (float, "float")
        }
    return numbers.single - numbers.whole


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
            if type(given) is float:
                yield pytest.param(name, arg, given, id=f"{name}: {arg}")


@pytest.mark.parametrize(("name", "arg", "given"), cases())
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


def test_every_public_function_with_a_real_number_has_a_row():
    rows = {fn for fn, _, _ in ROWS.values()}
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
    missing = [fn.__name__ for fn in public if real(fn) and fn not in rows]
    assert missing == []
