"""Calls with every kind of holder and of number, and what they give.

For tests/test_holder_values.py (#431). Where the package expects a
number or numbers it takes plain ones only: an int or a float (NumPy's
too), a list, a tuple and a NumPy array of whole or real numbers.

- A call with plain inputs gives what it gave before #431.
- A call with anything else (PLAIN_HOLDERS and PLAIN_NUMBERS say what is
  plain) is refused.

This module uses the public functions only, so the same file runs on the
code before #431: `python tests/holder_values.py out.json` writes what
every plain call gives there, and tests/holder_values_main.json is that
record.
"""

import array
import collections
import collections.abc
import dataclasses
import decimal
import fractions
import hashlib
import json
import sys
import warnings

import numpy as np

from msoaxon import (
    Event,
    Multi,
    SynParams,
    Two,
    coincidence,
    constants,
    initiation,
    measure,
    multi,
    resonance,
    run,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)


class OwnList(list):
    """A list of the caller's own kind."""


class Swap(list):
    """A list that is iterated from its end: NumPy reads it so."""

    def __iter__(self):
        return reversed(list(self[:]))


class OneSequence(collections.abc.Sequence):
    """A sequence with a length and items, iterated once only."""

    def __init__(self, values):
        self.values = list(values)
        self.left = iter(self.values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, at):
        return self.values[at]

    def __iter__(self):
        return self.left


class Given:
    """Something NumPy can make an array of, and that cannot be iterated."""

    def __init__(self, values):
        self.values = values

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values, dtype=dtype)


class FloatOnly:
    """One number with __float__ and nothing else."""

    def __init__(self, value):
        self.value = value

    def __float__(self):
        return float(self.value)

    def __iter__(self):
        raise TypeError("one number has no items")


class NamedArray:
    """One number with __float__ and __array__."""

    def __init__(self, value):
        self.value = value

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.value, dtype=dtype)

    def __float__(self):
        return float(self.value)


class OwnFloat(float):
    """A float of the caller's own kind."""


def _whole(make):
    """A holder of whole numbers only: it would change the others."""

    def made(items):
        if any(np.ndim(i) or i != int(i) for i in np.ravel(items)):
            raise UnfitError
        return make(items)

    return made


class UnfitError(Exception):
    """The holder cannot hold these items: no case."""


def _flat(make):
    """A holder of one row of numbers: no pairs in it."""

    def made(items):
        if np.ndim(items) != 1:
            raise UnfitError
        return make(items)

    return made


HOLDERS = {
    "list": list,
    "tuple": tuple,
    "float64": lambda v: np.array(v, dtype=np.float64),
    "float32": lambda v: np.array(v, dtype=np.float32),
    "int": _whole(lambda v: np.array(v, dtype=np.int64)),
    "object": lambda v: np.array(list(v), dtype=object),
    "masked": lambda v: np.ma.array(np.array(v, dtype=float), mask=False),
    "list subclass": OwnList,
    "UserList": collections.UserList,
    "deque": collections.deque,
    "memoryview": lambda v: memoryview(np.array(v, dtype=np.float64)),
    "array.array": _flat(lambda v: array.array("d", v)),
    "one-reading sequence": OneSequence,
    "reversed list": Swap,
    "generator": lambda v: (item for item in v),
    "iterator": iter,
    "array giver": Given,
    "set": _flat(set),
    "dict": _flat(dict.fromkeys),
    "record array": _flat(
        lambda v: np.array([(x,) for x in v], dtype=[("f", "f8")])
    ),
    "complex array": lambda v: np.array(v, dtype=complex),
}
# the holders that are plain: every other one is refused
PLAIN_HOLDERS = ("list", "tuple", "float64", "float32", "int")
KINDS = {
    "float": float,
    "int": _whole(int),
    "float subclass": OwnFloat,
    "np.float64": np.float64,
    "np.float32": np.float32,
    "np.int64": _whole(np.int64),
    "0-d": lambda v: np.array(float(v)),
    "0-d object": lambda v: np.array(float(v), dtype=object),
    "0-d masked": lambda v: np.ma.array(float(v), mask=False),
    "Fraction": fractions.Fraction,
    "Decimal": lambda v: decimal.Decimal(repr(v)),
    "only __float__": FloatOnly,
    "__float__ and __array__": NamedArray,
    "complex": complex,
    "np.complex128": np.complex128,
    "text": repr,
    "bytes": lambda v: repr(v).encode(),
    "time span": _whole(lambda v: np.timedelta64(int(v), "ms")),
}
# the numbers that are plain: every other kind is refused
PLAIN_NUMBERS = ("float", "int", "np.float64", "np.float32", "np.int64", "0-d")

T3 = [0.0, 1.0, 2.0]
X3 = np.full((3, 45), -68.0)
X3[1, 44] = 20.0
X2 = np.ones((3, 2))
FIT = [70.0, 400.0, -60.0, 700.0]
GATE = constants.IH_TWO_GATE_KHURANA_2011
EV = synaptic.event_arrays((Event(5.0), Event(5.5)))
FAST = {"rel_tol": 1e-2}


def _cell():
    return Two()


def _events_run(tau):
    syn = SynParams(t_end=6.0, events=(Event(5.0, tau=tau),))
    return run(_cell(), "Events", 0.0, 1.0, 1.0, 6.0, syn=syn)


def _epsg_run(tau):
    syn = SynParams(t_end=6.0, epsg_tau=tau)
    return run(_cell(), "EPSG", 5.0, 10.0, 30.0, 6.0, syn=syn)


def _pairs(h, pairs):
    """pairs in the holder, and each pair in it too where it can be."""
    try:
        return h([h(pair) for pair in pairs])
    except (UnfitError, TypeError):  # a set of sets is none
        return h(pairs)


# Every public function with an argument that is a sequence or an array:
# name -> the call, given the holder's maker
CALLS = {
    # synaptic
    "Event tau": lambda h: Event(5.0, tau=h([0.2, 1.5])),
    "events run": lambda h: _events_run(h([0.2, 1.5])),
    "events run default": lambda h: _events_run(h([0.1, 0.18])),
    "events run whole": lambda h: _events_run(h([1.0, 2.0])),
    "ipsg tau": lambda h: synaptic.ipsg(1.0, tau=h([0.2, 1.5])),
    "ipsg tau by position": lambda h: synaptic.ipsg(1.0, 4.0, 1, h([1.0, 2.0])),
    "current_event tau": lambda h: synaptic.current_event(
        1.0, 2.0, tau=h([0.2, 1.5])
    ),
    "epsc_train tau": lambda h: synaptic.epsc_train(
        1, 100.0, 2.0, tau=h([1.0, 2.0])
    ),
    "Inhibition tau": lambda h: synaptic.PairSource(
        inh=synaptic.Inhibition(tau=h([0.3, 1.5]))
    )(0.1, 10.0),
    "PairSource tau": lambda h: synaptic.PairSource(tau=h([0.2, 1.5]))(
        0.1, 10.0
    ),
    "PairSource tau default": lambda h: synaptic.PairSource(tau=h([0.1, 0.18]))(
        0.1, 10.0
    ),
    "PairSource pre": lambda h: synaptic.PairSource(pre=h([(-0.5, 37.0)]))(
        0.1, 10.0
    ),
    "PairSource pre pairs": lambda h: synaptic.PairSource(
        pre=_pairs(h, [[-0.5, 37.0], [-1.0, 5.0]])
    )(0.1, 10.0),
    "PairSource run": lambda h: coincidence.coincident_threshold(
        _cell(), events=synaptic.PairSource(pre=h([(-1.0, 37.0)])), **FAST
    ),
    "fibre_events tau": lambda h: synaptic.fibre_events(
        3, 1, tau=h([0.2, 1.5]), jitter=0.1
    ),
    "bilateral_events nodes": lambda h: synaptic.bilateral_events(
        0.1, 1, nodes=h([1, 2])
    ),
    "event_currents v": lambda h: synaptic.event_currents(
        5.7, h([-68.0, -60.0]), EV, 1.0
    ),
    "event_currents ev": lambda h: synaptic.event_currents(
        5.7,
        np.array([-68.0, -60.0]),
        {
            key: (h(list(value)) if key != "k" else value)
            for key, value in EV.items()
        },
        1.0,
    ),
    "epsg_inv_peak": lambda h: synaptic.epsg_inv_peak(h([0.2, 1.5])),
    "epsg_inv_peak default": lambda h: synaptic.epsg_inv_peak(h([0.1, 0.18])),
    "epsg_inv_peak near": lambda h: synaptic.epsg_inv_peak(h([0.2, 0.21])),
    "epsg_inv_peak whole": lambda h: synaptic.epsg_inv_peak(h([1.0, 2.0])),
    "epsg_unitary t": lambda h: synaptic.epsg_unitary(h([-1.0, 0.25, 2.0])),
    "epsg_unitary t whole": lambda h: synaptic.epsg_unitary(
        h([-1.0, 1.0, 2.0])
    ),
    "epsg_unitary tau": lambda h: synaptic.epsg_unitary(0.3, h([0.2, 1.5])),
    "epsg_unitary tau default": lambda h: synaptic.epsg_unitary(
        0.3, h([0.1, 0.18])
    ),
    "epsg_unitary tau by name": lambda h: synaptic.epsg_unitary(
        np.linspace(-1, 2, 7), tau=h([1.0, 2.0])
    ),
    "epsg_unitary tau and peak": lambda h: synaptic.epsg_unitary(
        0.3, h([0.2, 1.5]), 2.0
    ),
    "epsg_near": lambda h: synaptic.epsg_near(
        np.array([0.2, 1.0]), h([0.21, 2.0])
    ),
    "epsg_floor": lambda h: synaptic.epsg_floor(
        np.array([0.2, 1.0]), h([0.21, 2.0])
    ),
    "check_epsg_tau": lambda h: synaptic.check_epsg_tau(h([0.2, 1.5])),
    "SynParams epsg_tau": lambda h: _epsg_run(h([0.2, 1.5])),
    "SynParams epsg_tau default": lambda h: _epsg_run(h([0.1, 0.18])),
    "interp_g t_syn": lambda h: synaptic.interp_g(h(T3), [0.0, 2.0, 1.0], 0.5),
    "interp_g g_syn": lambda h: synaptic.interp_g(T3, h([0.0, 2.0, 1.0]), 0.5),
    # spiking
    "spiking x": lambda h: spiking.spiking(
        _pairs(h, [[0.0, 2.0], [0.0, 0.0]]), 0.5, "two"
    ),
    "spike_indices soma": lambda h: spiking.spike_indices(
        h([0.0, 2.0, 0.0]), [2.0, 2.0, 5.0], 1.0
    ),
    "spike_indices axon": lambda h: spiking.spike_indices(
        [0.0, 2.0, 0.0], h([2.0, 2.0, 5.0]), 1.0
    ),
    "spike_indices both": lambda h: spiking.spike_indices(
        h([0.0, 2.0]), h([2.0, 2.0]), 1.0
    ),
    "count_spikes": lambda h: spiking.count_spikes(
        h([0.0, 1.0, 0.0]), h([1.0, 3.0, 5.0]), 1.0
    ),
    "count_rising_edges": lambda h: spiking.count_rising_edges(
        h([0.0, 1.0, 0.0])
    ),
    # measure and initiation
    "soma_voltage t": lambda h: measure.soma_voltage(
        h(T3), X2, 0.0, 0.0, 1.0, 0.5
    ),
    "soma_voltage x": lambda h: measure.soma_voltage(
        T3, _pairs(h, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), 0.0, 0.0, 1.0, 0.5
    ),
    "tuning_summary x": lambda h: measure.tuning_summary(
        h([0.0, 0.1, 0.2]), [0.1, 0.5, 0.1]
    ),
    "tuning_summary p": lambda h: measure.tuning_summary(
        [0.0, 0.1, 0.2], h([0.0, 1.0, 0.0])
    ),
    "train_resistance probe_tau": lambda h: measure.train_resistance(
        _cell(), rate=300.0, n=2, probe_tau=h([2.0, 4.0])
    ),
    "spike_sites t": lambda h: initiation.spike_sites(h(T3), X3),
    "spike_sites x": lambda h: initiation.spike_sites(
        T3, _pairs(h, [list(row) for row in X3])
    ),
    # coincidence
    "coincident_threshold epsg_tau": lambda h: coincidence.coincident_threshold(
        _cell(), epsg_tau=h([0.1, 0.3]), **FAST
    ),
    "coincident_threshold epsg_tau default": lambda h: (
        coincidence.coincident_threshold(
            _cell(), epsg_tau=h([0.1, 0.18]), **FAST
        )
    ),
    "coincident_threshold events": lambda h: coincidence.coincident_threshold(
        _cell(), events=h([Event(5.0), Event(5.2)]), **FAST
    ),
    "coincident_threshold_curve delays": lambda h: (
        coincidence.coincident_threshold_curve(
            _cell(), h([0.0, 1.0]), workers=1, **FAST
        )
    ),
    "coincident_threshold_curve epsg_tau": lambda h: (
        coincidence.coincident_threshold_curve(
            _cell(), [0.0, 0.1], epsg_tau=h([0.1, 0.3]), workers=1, **FAST
        )
    ),
    "threshold_curve_width delays": lambda h: coincidence.threshold_curve_width(
        h([0.0, 1.0, 2.0]), [80.0, 90.0, 120.0], 0.03
    ),
    "threshold_curve_width thresholds": lambda h: (
        coincidence.threshold_curve_width(
            [0.0, 0.1, 0.2], h([80.0, 90.0, 120.0]), 0.03
        )
    ),
    "coincidence_window epsg_tau": lambda h: coincidence.coincidence_window(
        _cell(), 0.5, epsg_tau=h([0.1, 0.3]), threshold0=60.0, delay_tol=0.05
    ),
    "lowest_threshold epsg_tau": lambda h: coincidence.lowest_threshold(
        _cell(), epsg_tau=h([0.1, 0.3]), delay_tol=0.2, **FAST
    ),
    "coincidence_window_edges reference": lambda h: (
        coincidence.coincidence_window_edges(
            _cell(),
            0.5,
            events=synaptic.PairSource(),
            reference=h([0.0, 60.0]),
            delay_tol=0.05,
        )
    ),
    "calibrated_gna2 bracket": lambda h: coincidence.calibrated_gna2(
        _cell(), 60.0, bracket=h([1.0, 1000.0]), rel_tol=1e-2, samples=3
    ),
    "axon_spike_height epsg_tau": lambda h: coincidence.axon_spike_height(
        _cell(), epsg_tau=h([0.1, 0.18])
    ),
    "spike_criterion epsg_tau": lambda h: coincidence.spike_criterion(
        _cell(), coincidence.Relative(0.5), epsg_tau=h([0.1, 0.18])
    ),
    "spike_probability delays": lambda h: coincidence.spike_probability(
        _cell(), h([0.0, 1.0]), 60.0, n_trials=2, workers=1
    ),
    "spike_probability epsg_tau": lambda h: coincidence.spike_probability(
        _cell(), [0.0, 0.2], 60.0, n_trials=2, epsg_tau=h([0.1, 0.3]), workers=1
    ),
    "bilateral_spike_probability delays": lambda h: (
        coincidence.bilateral_spike_probability(
            _cell(), h([0.0, 1.0]), n_trials=2, repeats=1, workers=1
        )
    ),
    "fibre_window delays": lambda h: coincidence.fibre_window(
        _cell(), h([0.0, 1.0]), n_trials=2, repeats=1, workers=1
    ),
    "itd_tuning itds": lambda h: coincidence.itd_tuning(
        _cell(), h([0.0, 1.0]), n_trials=2, repeats=1, workers=1
    ),
    "prepulse_coincident_thresholds pre_dts": lambda h: (
        coincidence.prepulse_coincident_thresholds(
            _cell(), h([-2.0, -1.0]), g_pre=10.0, workers=1, **FAST
        )
    ),
    "prepulse_coincident_thresholds epsg_tau": lambda h: (
        coincidence.prepulse_coincident_thresholds(
            _cell(),
            [-1.0],
            g_pre=10.0,
            epsg_tau=h([0.1, 0.3]),
            workers=1,
            **FAST,
        )
    ),
    # resonance
    "best_frequency freqs": lambda h: resonance.best_frequency(
        resonance.soma_impedance,
        _cell(),
        h([100.0, 200.0, 300.0]),
        maximum=True,
        key=abs,
        n_fine=0,
        workers=1,
    ),
    "subthreshold_resonance_scan freqs": lambda h: (
        resonance.subthreshold_resonance_scan(
            _cell(), freqs=h([100.0, 200.0, 300.0]), n_fine=0, workers=1
        )
    ),
    "spike_resonance_scan freqs": lambda h: resonance.spike_resonance_scan(
        _cell(),
        freqs=h([100.0, 200.0, 300.0]),
        n_fine=0,
        workers=1,
        rel_tol=1e-2,
    ),
    "epsg_resonance_scan freqs": lambda h: resonance.epsg_resonance_scan(
        _cell(),
        freqs=h([100.0, 200.0, 300.0]),
        n_fine=0,
        workers=1,
        rel_tol=1e-2,
    ),
    # the builders and the cells
    "membrane ih_tau_fit": lambda h: multi.membrane(-68.0, ih_tau_fit=h(FIT)),
    "membrane ih_two_gate": lambda h: multi.membrane(
        -68.0,
        ih_two_gate=(GATE.fast_share, h(list(GATE.fast)), h(list(GATE.slow))),
    ),
    "membrane ih_axon_curve": lambda h: multi.membrane(
        -68.0, ih_axon_curve=h([-80.0, 8.0])
    ),
    "get_params ih_tau_fit": lambda h: two.get_params(
        -68.0, 3, 1, "active-full", ih_tau_fit=h(FIT)
    ),
    "get_params ih_two_gate": lambda h: two.get_params(
        -68.0,
        3,
        1,
        "active-full",
        ih_two_gate=(GATE.fast_share, h(list(GATE.fast)), h(list(GATE.slow))),
    ),
    "get_params ih_axon_curve": lambda h: two.get_params(
        -68.0, 3, 1, "active-full", ih_axon_curve=h([-80.0, 8.0])
    ),
    "Two ih_tau_fit": lambda h: run(
        Two(params={"ih_tau_fit": h(FIT)}), "step", 0.0, 1.0, 100.0, 0.5
    ),
    "Multi ih_tau_fit": lambda h: run(
        Multi(membrane={"ih_tau_fit": h(FIT)}), "step", 0.0, 1.0, 100.0, 0.2
    ),
    "two_cpt ih_axon_curve": lambda h: two.two_cpt(
        "step",
        0.0,
        1.0,
        100.0,
        3,
        "active-full",
        0.5,
        -68.0,
        1,
        ih_axon_curve=h([-80.0, 8.0]),
    ),
    "with_axon node_scale": lambda h: _scaled("node_scale", h),
    "with_axon internode_scale": lambda h: _scaled("internode_scale", h),
}
# how many numbers with_axon takes for each of its two scales
_SCALES = {}


def _scaled(name, h):
    """multi.with_axon with one number for each node or internode."""
    if name not in _SCALES:
        for count in range(1, 100):
            try:
                multi.with_axon(**{name: [1.0] * count})
            except ValueError:
                continue
            _SCALES[name] = count
            break
    return multi.with_axon(
        **{name: h([1.0 + at for at in range(_SCALES[name])])}
    )


def _by(name, value):
    return {name: value}


# One number of every kind, by position and by keyword: name -> the call,
# given the number's maker
NUMBERS = {
    "membrane v0": lambda k: multi.membrane(k(-68.0)),
    "membrane v0 by name": lambda k: multi.membrane(v0=k(-68.0)),
    "get_params v0": lambda k: two.get_params(k(-68.0), 3, 1, "active-full"),
    "get_params v0 by name": lambda k: two.get_params(
        v0=k(-68.0), node=3, input_node=1, model_type="active-full"
    ),
    "get_params node": lambda k: two.get_params(-68.0, k(3), 1, "active-full"),
    "Two v0": lambda k: run(Two(k(-60.0)), "step", 0.0, 1.0, 100.0, 0.5),
    "Two v0 by name": lambda k: run(
        Two(v0=k(-60.0)), "step", 0.0, 1.0, 100.0, 0.5
    ),
    "Two node": lambda k: Two(node=k(3)),
    "Two tol": lambda k: run(Two(tol=k(1e-6)), "step", 0.0, 1.0, 100.0, 0.5),
    "Two r1": lambda k: run(
        Two(params={"r1": k(10.0)}), "step", 0.0, 1.0, 100.0, 0.5
    ),
    "Multi v0": lambda k: run(Multi(v0=k(-68.0)), "step", 0.0, 1.0, 100.0, 0.2),
    "Multi node": lambda k: Multi(node=k(3)),
    "run start": lambda k: run(_cell(), "step", k(0.0), 1.0, 100.0, 0.5),
    "run stop": lambda k: run(_cell(), "step", 0.0, k(1.0), 100.0, 0.5),
    "run amp": lambda k: run(_cell(), "step", 0.0, 1.0, k(100.0), 0.5),
    "run amp by name": lambda k: run(
        _cell(), "step", start=0.0, stop=1.0, amp=k(100.0), t_end=0.5
    ),
    "run amp multi": lambda k: run(Multi(), "step", 0.0, 1.0, k(100.0), 0.2),
    "run t_end": lambda k: run(_cell(), "step", 0.0, 1.0, 100.0, k(1.0)),
    "run t_end by name": lambda k: run(
        _cell(), "step", 0.0, 1.0, 100.0, t_end=k(1.0)
    ),
    "run max_step": lambda k: run(
        _cell(), "step", 0.0, 1.0, 100.0, 0.5, max_step=k(0.25)
    ),
    "run stop_on_spike": lambda k: run(
        _cell(), "step", 0.0, 1.0, 100.0, 0.5, stop_on_spike=k(10.0)
    ),
    "run input_node": lambda k: run(
        Multi(), "step", 0.0, 1.0, 100.0, 0.2, input_node=k(2)
    ),
    "two_cpt I": lambda k: two.two_cpt(
        "step", 0.0, 1.0, k(100.0), 3, "active-full", 0.5, -68.0, 1
    ),
    "two_cpt v0 by name": lambda k: two.two_cpt(
        "step",
        0.0,
        1.0,
        100.0,
        node=3,
        model_type="active-full",
        t_end=0.5,
        v0=k(-68.0),
        input_node=1,
    ),
    "Event t": lambda k: _run_event(Event(k(5.0))),
    "Event g": lambda k: _run_event(Event(5.0, g=k(2.0))),
    "Event g by position": lambda k: _run_event(Event(5.0, 1, k(2.0))),
    "Event node": lambda k: Event(5.0, node=k(1)),
    "ipsg t": lambda k: synaptic.ipsg(k(1.0)),
    "ipsg g by name": lambda k: synaptic.ipsg(1.0, g=k(4.0)),
    "current_event t": lambda k: synaptic.current_event(k(5.0), 2.0),
    "current_event amp": lambda k: synaptic.current_event(5.0, k(2.0)),
    "current_event amp by name": lambda k: synaptic.current_event(
        5.0, amp=k(2.0)
    ),
    "epsc_train n": lambda k: synaptic.epsc_train(k(2), 100.0, 2.0),
    "epsc_train rate": lambda k: synaptic.epsc_train(2, k(100.0), 2.0),
    "epsc_train amp": lambda k: synaptic.epsc_train(2, 100.0, k(2.0)),
    "epsc_train t0 by name": lambda k: synaptic.epsc_train(
        2, 100.0, 2.0, t0=k(1.0)
    ),
    "PairSource delay": lambda k: synaptic.PairSource()(k(1.0), 10.0),
    "PairSource amp": lambda k: synaptic.PairSource()(1.0, k(10.0)),
    "PairSource amp by name": lambda k: synaptic.PairSource()(
        delay=1.0, amp=k(10.0)
    ),
    "PairSource start": lambda k: synaptic.PairSource(start=k(4.0))(1.0, 10.0),
    "PairSource pre": lambda k: synaptic.PairSource(pre=((k(-1.0), k(37.0)),))(
        1.0, 10.0
    ),
    "Inhibition g": lambda k: synaptic.PairSource(
        inh=synaptic.Inhibition(k(-1.0), g=k(4.0))
    )(1.0, 10.0),
    "Fixed amp": lambda k: synaptic.Fixed((Event(5.0),))(0.0, k(2.0)),
    "event_syn": lambda k: synaptic.event_syn(
        synaptic.PairSource(), k(1.0), k(10.0), k(12.0)
    ),
    "fibre_events g": lambda k: synaptic.fibre_events(2, 1, g=k(20.0)),
    "fibre_events n": lambda k: synaptic.fibre_events(k(2), 1),
    "fibre_events t0 by position": lambda k: synaptic.fibre_events(
        2, 1, k(5.0)
    ),
    "bilateral_events delay": lambda k: synaptic.bilateral_events(k(1.0), 1),
    "event_currents t": lambda k: synaptic.event_currents(
        k(6.0), np.array([-68.0, -60.0]), EV, 1.0
    ),
    "event_currents scale": lambda k: synaptic.event_currents(
        6.0, np.array([-68.0, -60.0]), EV, scale=k(2.0)
    ),
    "epsg_unitary t": lambda k: synaptic.epsg_unitary(k(1.0)),
    "epsg_unitary t by name": lambda k: synaptic.epsg_unitary(t=k(1.0)),
    "epsg_unitary inv_peak": lambda k: synaptic.epsg_unitary(
        1.0, inv_peak=k(2.0)
    ),
    "epsg_unitary tau": lambda k: synaptic.epsg_unitary(1.0, (k(1.0), k(2.0))),
    "epsg_inv_peak tau": lambda k: synaptic.epsg_inv_peak((k(1.0), k(2.0))),
    "epsg_near": lambda k: synaptic.epsg_near(k(1.0), k(2.0)),
    "epsg_floor": lambda k: synaptic.epsg_floor(k(1.0), decay=k(2.0)),
    "interp_g t": lambda k: synaptic.interp_g(T3, [0.0, 2.0, 1.0], k(1.0)),
    "SynParams gE": lambda k: synaptic.synaptic(
        SynParams(t_end=k(1.0), gE=k(2.0))
    ),
    "matlab_round": lambda k: spiking.matlab_round(k(2.0)),
    "matlab_round digits": lambda k: spiking.matlab_round(0.25, digits=k(1)),
    "spiking factor": lambda k: spiking.spiking(
        np.array([[0.0, 2.0], [0.0, 0.0]]), k(1.0), "two"
    ),
    "spike_indices factor": lambda k: spiking.spike_indices(
        [0.0, 2.0], [2.0, 2.0], factor=k(1.0)
    ),
    "soma_voltage v0": lambda k: measure.soma_voltage(
        T3, X2, k(1.0), 0.0, 1.0, 0.5
    ),
    "soma_voltage t0": lambda k: measure.soma_voltage(
        T3, X2, 0.0, k(0.0), 2.0, 0.5
    ),
    "soma_voltage t1": lambda k: measure.soma_voltage(
        T3, X2, 0.0, 0.0, k(1.0), 0.5
    ),
    "soma_voltage dt by name": lambda k: measure.soma_voltage(
        T3, X2, 0.0, 0.0, 1.0, dt=k(1.0)
    ),
    "passive_response amp": lambda k: measure.passive_response(
        _cell(), amp=k(10.0), n_grid=1000
    ),
    "passive_response n_grid": lambda k: measure.passive_response(
        _cell(), n_grid=k(1000)
    ),
    "spike_sites lead": lambda k: initiation.spike_sites(T3, X3, lead=k(1.0)),
    "soma_impedance f": lambda k: resonance.soma_impedance(_cell(), k(300.0)),
    "soma_impedance amp": lambda k: resonance.soma_impedance(
        _cell(), 300.0, amp=k(10.0)
    ),
    "step_fires amp": lambda k: somatic.step_fires(_cell(), k(2000.0)),
    "step_fires amp by name": lambda k: somatic.step_fires(
        _cell(), amp=k(2000.0)
    ),
    "coincident_threshold delay": lambda k: coincidence.coincident_threshold(
        _cell(), delay=k(1.0), **FAST
    ),
    "coincident_threshold rel_tol": lambda k: coincidence.coincident_threshold(
        _cell(), rel_tol=k(0.25)
    ),
    "threshold_curve_width margin": lambda k: coincidence.threshold_curve_width(
        [0.0, 0.1, 0.2], [80.0, 90.0, 120.0], k(1.0)
    ),
    "coincidence_window margin": lambda k: coincidence.coincidence_window(
        _cell(), k(1.0), threshold0=60.0, delay_tol=0.05
    ),
    "sweep_x": lambda k: threshold.sweep_x("ramp", k(2)),
    "sweep_setting dt": lambda k: threshold.sweep_setting(
        "EPSGpair", 2, epsg_pair_dt=k(1.0)
    ),
    "with_dendrites length": lambda k: multi.with_dendrites(length=k(100.0)),
}


def _run_event(event):
    syn = SynParams(t_end=6.0, events=(event,))
    return run(_cell(), "Events", 0.0, 1.0, 1.0, 6.0, syn=syn)


def _number(x):
    """One number: its type and its value, a float as hex."""
    return [type(x).__name__, float(x).hex()]


def encode(x):
    """Returns a result as text and lists, bit for bit.

    Types and values, floats as hex and a long array as the hash of its
    bytes.
    """
    if isinstance(x, np.ndarray):
        raw = np.ascontiguousarray(x).tobytes()
        return [
            type(x).__name__,
            str(x.dtype),
            list(x.shape),
            raw.hex() if len(raw) <= 256 else hashlib.sha256(raw).hexdigest(),
        ]
    if isinstance(x, int | float | np.number | np.bool_):
        return _number(x)
    if x is None or isinstance(x, str):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = {
            f.name: encode(getattr(x, f.name)) for f in dataclasses.fields(x)
        }
        return [type(x).__name__, fields]
    if isinstance(x, dict):
        return ["dict", {str(k): encode(v) for k, v in x.items()}]
    if isinstance(x, list | tuple):
        return [type(x).__name__, [encode(item) for item in x]]
    return ["object", type(x).__name__]


# the calls whose holder holds no numbers: Event objects, which a run reads
# from any sequence or iterator, as before #431
NOT_NUMBERS = ("coincident_threshold events",)


def cases(plain=None):
    """Returns the cases' names: "holder | call | holder's kind".

    Args:
        plain: True for the cases with plain inputs only, False for the
            others, None for all.
    """
    found = [
        (f"holder | {call} | {holder}", holder in PLAIN_HOLDERS)
        for call in CALLS
        for holder in HOLDERS
        if holder in PLAIN_HOLDERS or call not in NOT_NUMBERS
    ] + [
        (f"number | {call} | {kind}", kind in PLAIN_NUMBERS)
        for call in NUMBERS
        for kind in KINDS
    ]
    return [case for case, is_plain in found if plain in (None, is_plain)]


def outcome(case):
    """Returns what a case gives.

    The result as encode() writes it for a call that works,
    ["error", type, text] for one that is refused, and "unfit" where the
    holder cannot hold the call's numbers.
    """
    table, call, how = case.split(" | ")
    calls, makers = (CALLS, HOLDERS) if table == "holder" else (NUMBERS, KINDS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return {"result": encode(calls[call](makers[how]))}
        except UnfitError:
            return "unfit"
        except Exception as error:  # noqa: BLE001  (any refusal is an outcome)
            return ["error", type(error).__name__, str(error)[:200]]


def worked(got):
    """Whether an outcome is a result."""
    return isinstance(got, dict)


def record():
    """Returns what the plain cases that work give here, for the test.

    For each, "same": the plain cases that give the same, bit for bit.
    No number is in the record, so it does not depend on the machine; the
    second value returned is every outcome, to compare two versions with
    on one machine.
    """
    found = {case: outcome(case) for case in cases(plain=True)}
    out = {}
    for case, got in found.items():
        if worked(got):
            table, call, _ = case.split(" | ")
            out[case] = {
                "same": [
                    other
                    for other, gave in found.items()
                    if other != case
                    and other.split(" | ")[:2] == [table, call]
                    and gave == got
                ]
            }
    return out, found


if __name__ == "__main__":
    kept, everything = record()
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(kept, file, indent=0, sort_keys=True)
    if len(sys.argv) > 2:  # every outcome, to compare two versions with
        with open(sys.argv[2], "w", encoding="utf-8") as file:
            json.dump(everything, file, indent=0, sort_keys=True)
    print(len(everything), "plain cases,", len(kept), "valid")
