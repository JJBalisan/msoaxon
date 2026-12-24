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
    batch,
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
        [0.0, 2.0], [2.0, 2.0], criterion=k(1.0)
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


INF = float("inf")
NAN = float("nan")
T45 = np.linspace(0.0, 1.0, 11)
_RUNS = {}


def _multi_run():
    """A short run of the 45-compartment model, made once."""
    if not _RUNS:
        _RUNS["multi"] = run(Multi(), "step", 0.0, 1.0, 3000.0, 1.0)
    return _RUNS["multi"]


def _source(_delay, amp):
    return (Event(5.0, 1, amp),)


def _one_event():
    return [Event(5.0, 1, 30.0)]


def _trial():
    return [[Event(5.0, 1, 300.0)], [Event(5.0, 1, 1.0)]]


# What is no number and stays as it is (docs/port.md), by the kind of
# argument: name -> the maker of a value. Made anew for each call, as a
# generator and a NumPy Generator are used up.
SEEDS = {
    "int": lambda: 9,
    "np.int64": lambda: np.int64(9),
    "list of ints": lambda: [1, 2],
    "Generator": lambda: np.random.default_rng(9),
    "SeedSequence": lambda: np.random.SeedSequence(9),
    "PCG64": lambda: np.random.PCG64(9),
    "MT19937": lambda: np.random.MT19937(9),
    "RandomState": lambda: np.random.RandomState(9),
}
EVENTS = {
    "list": _one_event,
    "tuple": lambda: tuple(_one_event()),
    "iterator": lambda: iter(_one_event()),
    "generator": lambda: (e for e in _one_event()),
    "callable": lambda: _source,
    "PairSource": synaptic.PairSource,
    "PairSource pre and inh": lambda: synaptic.PairSource(
        pre=((-0.5, 10.0),), inh=synaptic.Inhibition(-0.3, 5.0)
    ),
    "Fixed": lambda: synaptic.Fixed(tuple(_one_event())),
    "None": lambda: None,
}
CRITERIA = {
    "float": lambda: 12.0,
    "int": lambda: 12,
    "np.float64": lambda: np.float64(12.0),
    "FACTOR": lambda: coincidence.FACTOR,
    "Relative": lambda: coincidence.Relative(0.5),
}
INHIBITIONS = {
    "None": lambda: None,
    "Inhibition": lambda: synaptic.Inhibition(-0.3, 5.0),
    "Inhibition made by ipsg's numbers": lambda: synaptic.Inhibition(
        dt=np.float64(-0.3), g=5, tau=[0.28, 1.5], node=np.int64(1)
    ),
}
SYNS = {
    "None": lambda: None,
    "SynParams": lambda: SynParams(t_end=6.0),
    "SynParams of events": lambda: SynParams(
        t_end=6.0, events=tuple(_one_event())
    ),
    "SynParams default t_end given back": lambda: SynParams(
        t_end=SynParams().t_end
    ),
}
NONE = {"None": lambda: None}
INFS = {
    "inf": lambda: INF,
    "np.inf": lambda: np.inf,
    "np.float64 inf": lambda: np.float64("inf"),
    "np.float32 inf": lambda: np.float32("inf"),
}
NANS = {**INFS, "nan": lambda: NAN, "np.float64 nan": lambda: np.float64("nan")}
FLAGS = {
    "True": lambda: True,
    "False": lambda: False,
    "np.True_": lambda: np.True_,
    "np.False_": lambda: np.False_,
}
# every form of each kind, at every argument that takes it:
# name -> (the forms, the call given one)
FORMS = {
    # seeds
    "spike_probability seed": (
        SEEDS,
        lambda s: coincidence.spike_probability(
            _cell(), [0.0], 100.0, n_trials=2, workers=1, seed=s
        ),
    ),
    "bilateral_spike_probability seed": (
        SEEDS,
        lambda s: coincidence.bilateral_spike_probability(
            _cell(), [0.0], n_trials=2, workers=1, seed=s
        ),
    ),
    "fibre_window seed": (
        SEEDS,
        lambda s: coincidence.fibre_window(
            _cell(), [0.0, 1.0], n_trials=2, repeats=1, workers=1, seed=s
        ),
    ),
    "itd_tuning seed": (
        SEEDS,
        lambda s: coincidence.itd_tuning(
            _cell(), [0.0, 1.0], n_trials=2, repeats=1, workers=1, seed=s
        ),
    ),
    "batch seed": (
        SEEDS,
        lambda s: [
            sorted(row)
            for row in batch(
                measure.passive_response, [_cell()], workers=1, seed=s
            )
        ],
    ),
    "fibre_events rng": (
        SEEDS,
        lambda s: synaptic.fibre_events(3, s, jitter=0.2),
    ),
    "fibre_events rng by name": (
        SEEDS,
        lambda s: synaptic.fibre_events(n=3, rng=s, g_sd=2.0, release_p=0.8),
    ),
    "bilateral_events rng": (
        SEEDS,
        lambda s: synaptic.bilateral_events(0.1, s, jitter=0.2),
    ),
    "bilateral_events rng by name": (
        SEEDS,
        lambda s: synaptic.bilateral_events(delay=0.1, rng=s, g_sd=2.0),
    ),
    "SynParams random_in": (
        SEEDS,
        lambda s: run(
            _cell(),
            "Synaptic",
            5.0,
            10.0,
            1.0,
            12.0,
            syn=SynParams(t_end=12.0, random_in=s),
        ),
    ),
    "initiation_fractions random_in": (
        SEEDS,
        lambda s: initiation.initiation_fractions(
            Multi(), t_end=6.0, random_in=s
        ),
    ),
    # None is a seed too: fresh entropy, so only the shape can be compared
    "a seed of None": (
        NONE,
        lambda s: [
            np.shape(
                coincidence.spike_probability(
                    _cell(), [0.0], 100.0, n_trials=2, workers=1, seed=s
                )
            ),
            np.shape(
                coincidence.bilateral_spike_probability(
                    _cell(), [0.0], n_trials=2, workers=1, seed=s
                )
            ),
            type(
                coincidence.fibre_window(
                    _cell(),
                    [0.0, 1.0],
                    n_trials=2,
                    repeats=1,
                    workers=1,
                    seed=s,
                )
            ).__name__,
            type(
                coincidence.itd_tuning(
                    _cell(),
                    [0.0, 1.0],
                    n_trials=2,
                    repeats=1,
                    workers=1,
                    seed=s,
                )
            ).__name__,
            len(synaptic.fibre_events(3, s, jitter=0.2)),
            len(synaptic.bilateral_events(0.1, s, jitter=0.2)),
            len(batch(measure.passive_response, [_cell()], workers=1, seed=s)),
        ],
    ),
    # events
    "coincident_threshold events": (
        EVENTS,
        lambda e: coincidence.coincident_threshold(_cell(), events=e, **FAST),
    ),
    "coincident_threshold_curve events": (
        EVENTS,
        lambda e: coincidence.coincident_threshold_curve(
            _cell(), [0.0], events=e, workers=1, **FAST
        ),
    ),
    "coincidence_window events": (
        EVENTS,
        lambda e: coincidence.coincidence_window(
            _cell(), 0.5, events=e, delay_tol=0.05, **FAST
        ),
    ),
    "coincidence_window_edges events": (
        EVENTS,
        lambda e: coincidence.coincidence_window_edges(
            _cell(), 0.5, events=e, delay_tol=0.05, **FAST
        ),
    ),
    "lowest_threshold events": (
        EVENTS,
        lambda e: coincidence.lowest_threshold(
            _cell(), events=e, delay_tol=0.2, **FAST
        ),
    ),
    "spike_probability events": (
        EVENTS,
        lambda e: coincidence.spike_probability(
            _cell(), [0.0], 100.0, n_trials=2, workers=1, events=e
        ),
    ),
    "rheobase_current events": (
        EVENTS,
        lambda e: somatic.rheobase_current(_cell(), events=e, **FAST),
    ),
    "step_fires events": (
        EVENTS,
        lambda e: somatic.step_fires(_cell(), 2000.0, events=e),
    ),
    "step_response events": (
        EVENTS,
        lambda e: somatic.step_response(_cell(), 2000.0, events=e),
    ),
    "as_source events": (EVENTS, lambda e: synaptic.as_source(e)(0.1, 2.0)),
    "check_events events": (
        EVENTS,
        lambda e: synaptic.check_events(e, 45, 12.0),
    ),
    "event_arrays events": (EVENTS, synaptic.event_arrays),
    "Fixed events": (EVENTS, lambda e: synaptic.Fixed(e)(0.1, 2.0)),
    "event_syn source": (
        EVENTS,
        lambda e: synaptic.event_syn(e, 0.1, 10.0, 12.0),
    ),
    "SynParams events": (
        EVENTS,
        lambda e: run(
            _cell(),
            "Events",
            0.0,
            1.0,
            1.0,
            6.0,
            syn=SynParams(t_end=6.0, events=e),
        ),
    ),
    "spiking_trials event_lists": (
        {
            "list of lists": _trial,
            "tuple of tuples": lambda: tuple(tuple(t) for t in _trial()),
            "list of tuples": lambda: [tuple(t) for t in _trial()],
        },
        lambda t: coincidence.spiking_trials(_cell(), t, workers=1),
    ),
    # criteria
    "spike_criterion criterion": (
        CRITERIA,
        lambda c: coincidence.spike_criterion(_cell(), c),
    ),
    "coincident_threshold criterion": (
        CRITERIA,
        lambda c: coincidence.coincident_threshold(
            _cell(), criterion=c, **FAST
        ),
    ),
    "coincident_threshold_curve criterion": (
        CRITERIA,
        lambda c: coincidence.coincident_threshold_curve(
            _cell(), [0.0, 0.2], criterion=c, workers=1, **FAST
        ),
    ),
    "coincidence_window criterion": (
        CRITERIA,
        lambda c: coincidence.coincidence_window(
            _cell(), 0.5, criterion=c, delay_tol=0.05, **FAST
        ),
    ),
    "coincidence_window_edges criterion": (
        CRITERIA,
        lambda c: coincidence.coincidence_window_edges(
            _cell(),
            0.5,
            events=synaptic.PairSource(),
            criterion=c,
            delay_tol=0.05,
            **FAST,
        ),
    ),
    "lowest_threshold criterion": (
        CRITERIA,
        lambda c: coincidence.lowest_threshold(
            _cell(), criterion=c, delay_tol=0.2, **FAST
        ),
    ),
    "prepulse_coincident_thresholds criterion": (
        CRITERIA,
        lambda c: coincidence.prepulse_coincident_thresholds(
            _cell(), [-1.0], g_pre=10.0, criterion=c, workers=1, **FAST
        ),
    ),
    "spike_probability criterion": (
        CRITERIA,
        lambda c: coincidence.spike_probability(
            _cell(), [0.0], 100.0, n_trials=2, workers=1, criterion=c
        ),
    ),
    "bilateral_spike_probability criterion": (
        CRITERIA,
        lambda c: coincidence.bilateral_spike_probability(
            _cell(), [0.0], n_trials=2, workers=1, criterion=c
        ),
    ),
    "fibre_window criterion": (
        CRITERIA,
        lambda c: coincidence.fibre_window(
            _cell(), [0.0, 1.0], n_trials=2, repeats=1, workers=1, criterion=c
        ),
    ),
    "itd_tuning criterion": (
        CRITERIA,
        lambda c: coincidence.itd_tuning(
            _cell(), [0.0, 1.0], n_trials=2, repeats=1, workers=1, criterion=c
        ),
    ),
    "spiking_trials criterion": (
        CRITERIA,
        lambda c: coincidence.spiking_trials(
            _cell(), _trial(), workers=1, criterion=c
        ),
    ),
    "ap_amplitude criterion": (
        CRITERIA,
        lambda c: somatic.ap_amplitude(_cell(), 3000.0, criterion=c),
    ),
    "rheobase_current criterion": (
        CRITERIA,
        lambda c: somatic.rheobase_current(_cell(), criterion=c, **FAST),
    ),
    "step_fires criterion": (
        CRITERIA,
        lambda c: somatic.step_fires(_cell(), 2000.0, criterion=c),
    ),
    "step_response criterion": (
        CRITERIA,
        lambda c: somatic.step_response(_cell(), 2000.0, criterion=c),
    ),
    # inhibition and SynParams objects
    "coincidence_window inh": (
        INHIBITIONS,
        lambda i: coincidence.coincidence_window(
            _cell(), 0.5, inh=i, delay_tol=0.05, **FAST
        ),
    ),
    "spike_probability inh": (
        INHIBITIONS,
        lambda i: coincidence.spike_probability(
            _cell(), [0.0], 100.0, n_trials=2, workers=1, inh=i
        ),
    ),
    "PairSource inh": (
        INHIBITIONS,
        lambda i: synaptic.PairSource(inh=i)(0.1, 10.0),
    ),
    "PairSource inh run": (
        INHIBITIONS,
        lambda i: coincidence.coincident_threshold(
            _cell(), events=synaptic.PairSource(inh=i), **FAST
        ),
    ),
    "run syn": (
        SYNS,
        lambda s: run(_cell(), "step", 0.0, 1.0, 100.0, 0.5, syn=s),
    ),
    "run syn EPSG": (
        SYNS,
        lambda s: run(_cell(), "EPSG", 5.0, 10.0, 30.0, 6.0, syn=s),
    ),
    "two_cpt syn": (
        SYNS,
        lambda s: two.two_cpt(
            "step", 0.0, 1.0, 100.0, 3, "active-full", 0.5, -68.0, 1, s
        ),
    ),
    "mso_axon syn": (
        SYNS,
        lambda s: multi.mso_axon(
            "step", 0.0, 1.0, 100.0, 3, "active-full", 0.2, -68.0, 1, syn=s
        ),
    ),
    "synaptic syn": (SYNS, synaptic.synaptic),
    # the markers: +inf for "no limit", a nan or inf threshold
    "Two max_step": (
        INFS,
        lambda x: run(_cell(), "step", 0.0, 1.0, 100.0, 0.5, max_step=x),
    ),
    "Multi max_step": (
        INFS,
        lambda x: run(Multi(), "step", 0.0, 1.0, 100.0, 0.2, max_step=x),
    ),
    "run stop": (
        INFS,
        lambda x: run(_cell(), "step", 0.0, x, 100.0, 0.5),
    ),
    "run stop_on_spike": (
        INFS,
        lambda x: run(_cell(), "step", 0.0, 1.0, 100.0, 0.5, stop_on_spike=x),
    ),
    "coincident_threshold ceiling": (
        INFS,
        lambda x: coincidence.coincident_threshold(_cell(), ceiling=x, **FAST),
    ),
    "spike_sites rise": (
        INFS,
        lambda x: initiation.spike_sites(*_multi_run(), rise=x),
    ),
    "spike_sites lead": (
        INFS,
        lambda x: initiation.spike_sites(*_multi_run(), lead=x),
    ),
    "with_dendrites klt_lambda": (
        INFS,
        lambda x: multi.with_dendrites(klt_lambda=x),
    ),
    "event_syn t_end": (
        INFS,
        lambda x: synaptic.event_syn(synaptic.PairSource(), 0.1, 10.0, x),
    ),
    "threshold_curve_width margin": (
        INFS,
        lambda x: coincidence.threshold_curve_width(
            [0.0, 0.1, 0.2], [80.0, 90.0, 120.0], x
        ),
    ),
    "threshold_curve_width thresholds": (
        NANS,
        lambda x: coincidence.threshold_curve_width(
            [0.0, 0.1, 0.2, 0.3], [80.0, 90.0, 120.0, x], 0.3
        ),
    ),
    "threshold_curve_width thresholds in an array": (
        NANS,
        lambda x: coincidence.threshold_curve_width(
            np.array([0.0, 0.1, 0.2, 0.3]),
            np.array([80.0, 90.0, 120.0, x]),
            0.3,
        ),
    ),
    "coincidence_window threshold0": (
        NANS,
        lambda x: coincidence.coincidence_window(
            _cell(), 0.5, threshold0=x, delay_tol=0.05
        ),
    ),
    "coincidence_window_edges reference": (
        NANS,
        lambda x: coincidence.coincidence_window_edges(
            _cell(),
            0.5,
            events=synaptic.PairSource(),
            reference=(0.0, x),
            delay_tol=0.05,
        ),
    ),
    # None where it is the default
    "Two tol": (
        NONE,
        lambda x: run(Two(tol=x), "step", 0.0, 1.0, 100.0, 0.5),
    ),
    "Multi max_step None": (
        NONE,
        lambda x: run(Multi(), "step", 0.0, 1.0, 100.0, 0.2, max_step=x),
    ),
    "run stop_on_spike None": (
        NONE,
        lambda x: run(_cell(), "step", 0.0, 1.0, 100.0, 0.5, stop_on_spike=x),
    ),
    "run input_node2": (
        NONE,
        lambda x: run(_cell(), "step", 0.0, 1.0, 100.0, 0.5, input_node2=x),
    ),
    "coincident_threshold None": (
        NONE,
        lambda x: coincidence.coincident_threshold(
            _cell(), input_node2=x, events=x, max_step=x, **FAST
        ),
    ),
    "coincidence_window None": (
        NONE,
        lambda x: coincidence.coincidence_window(
            _cell(),
            0.5,
            threshold0=x,
            input_node2=x,
            events=x,
            dt_inh=x,
            inh=x,
            max_step=x,
            delay_tol=0.05,
            **FAST,
        ),
    ),
    "coincidence_window_edges reference None": (
        NONE,
        lambda x: coincidence.coincidence_window_edges(
            _cell(),
            0.5,
            events=synaptic.PairSource(),
            reference=x,
            max_step=x,
            delay_tol=0.05,
            **FAST,
        ),
    ),
    "coincident_threshold_curve None": (
        NONE,
        lambda x: coincidence.coincident_threshold_curve(
            _cell(), [0.0, 0.2], workers=1, executor=x, input_node2=x, **FAST
        ),
    ),
    "spike_probability None": (
        NONE,
        lambda x: coincidence.spike_probability(
            _cell(),
            [0.0],
            100.0,
            n_trials=2,
            workers=1,
            executor=x,
            input_node2=x,
            dt_inh=x,
            inh_jitter=x,
            max_step=x,
        ),
    ),
    "itd_tuning itds None": (
        NONE,
        lambda x: coincidence.itd_tuning(
            _cell(), x, n_trials=1, repeats=1, workers=1
        ),
    ),
    "PairSource node2": (
        NONE,
        lambda x: synaptic.PairSource(node2=x, inh=x)(0.1, 10.0),
    ),
    "fibre_events rate": (
        NONE,
        lambda x: synaptic.fibre_events(3, 1, rate=x),
    ),
    "two_cpt None": (
        NONE,
        lambda x: two.two_cpt(
            "step",
            0.0,
            1.0,
            100.0,
            3,
            "active-full",
            0.5,
            -68.0,
            1,
            x,
            x,
            gC=x,
            klt1=x,
            klt_to_leak=x,
        ),
    ),
    "mso_axon None": (
        NONE,
        lambda x: multi.mso_axon(
            "step",
            0.0,
            1.0,
            100.0,
            3,
            "active-full",
            0.2,
            -68.0,
            1,
            x,
            x,
            x,
            x,
            x,
            x,
            tol=x,
        ),
    ),
    # option names, flags, the dicts of settings, a Morphology
    "get_params model_type": (
        {name: (lambda name=name: name) for name in ("active-full", "passive")},
        lambda m: two.get_params(-68.0, 3, 1, m),
    ),
    "membrane klt_to_leak": (
        {"chord": lambda: "chord", "None": lambda: None},
        lambda o: multi.membrane(-68.0, klt_to_leak=o),
    ),
    "membrane rebalance_rest": (
        FLAGS,
        lambda f: multi.membrane(-68.0, rebalance_rest=f),
    ),
    "ap_amplitude with_trace": (
        FLAGS,
        lambda f: somatic.ap_amplitude(_cell(), 3000.0, with_trace=f),
    ),
    "two_cpt stop_when_settled": (
        FLAGS,
        lambda f: two.two_cpt(
            "step",
            0.0,
            1.0,
            100.0,
            3,
            "active-full",
            0.5,
            -68.0,
            1,
            stop_on_spike=10.0,
            stop_when_settled=f,
        ),
    ),
    "Two params": (
        {
            "None": lambda: None,
            "dict": lambda: {"r1": 12.0},
            "dict of a NumPy number": lambda: {"r1": np.float64(12.0)},
            "dict of an int": lambda: {"gC": 30},
        },
        lambda p: run(Two(params=p), "step", 0.0, 1.0, 100.0, 0.5),
    ),
    "Multi membrane": (
        {
            "None": lambda: None,
            "dict": lambda: {"ih_density_scale": 1.5},
            "dict with a gate": lambda: {"ih_two_gate": GATE},
            "dict with a flag": lambda: {"rebalance_rest": True},
        },
        lambda m: run(Multi(membrane=m), "step", 0.0, 1.0, 100.0, 0.2),
    ),
    "Multi morph": (
        {
            "None": lambda: None,
            "with_dendrites": multi.with_dendrites,
            "with_axon": multi.with_axon,
        },
        lambda m: run(Multi(morph=m), "step", 0.0, 1.0, 100.0, 0.2),
    ),
    # the markers of count_rising_edges, which may be bools
    "count_rising_edges markers": (
        {
            "list of bools": lambda: [False, True, False, True],
            "tuple of bools": lambda: (False, True, True),
            "array of bools": lambda: np.array([False, True, False, True]),
            "list of np.bool_": lambda: [np.False_, np.True_],
            "list of ints": lambda: [0, 1, 0, 1],
        },
        spiking.count_rising_edges,
    ),
    # what msoaxon hands out, given back
    "membrane ih_two_gate": (
        {"TwoGateH": lambda: GATE, "as a tuple": lambda: tuple(GATE)},
        lambda g: multi.membrane(-68.0, ih_two_gate=g),
    ),
    "membrane ih_two_gate of its parts": (
        {
            "TwoGateH made again": lambda: type(GATE)(*GATE),
            "HTau made again": lambda: type(GATE)(
                *(
                    type(part)(*part) if isinstance(part, tuple) else part
                    for part in GATE
                )
            ),
        },
        lambda g: multi.membrane(-68.0, ih_two_gate=g),
    ),
    "soma_voltage of a SomaGrid": (
        {
            "SomaGrid": lambda: measure.soma_voltage(
                T45, np.zeros((len(T45), 45)), 0.0, 0.0, 1.0, 0.1
            )
        },
        lambda g: measure.soma_voltage(g.t, g.v[:, None], 0.0, 0.0, 0.5, 0.1),
    ),
    "a run's arrays given back": (
        {"t and x": lambda: run(_cell(), "step", 0.0, 1.0, 100.0, 0.5)},
        lambda tx: (
            spiking.count_rising_edges(tx[1][:, 0] > -60.0),
            synaptic.interp_g(tx[0], np.abs(tx[1][:, 0]), 0.25),
        ),
    ),
    "a threshold given back": (
        {
            "np.float64": lambda: coincidence.coincident_threshold(
                _cell(), **FAST
            )
        },
        lambda g: coincidence.spike_probability(
            _cell(), [0.0], g, n_trials=2, workers=1
        ),
    ),
}


# the calls whose holder holds no numbers: Event objects, which a run reads
# from any sequence or iterator, as before #431
NOT_NUMBERS = ("coincident_threshold events",)


def cases(plain=None):
    """Returns the cases' names: "holder | call | holder's kind".

    Args:
        plain: True for the cases with plain inputs only, False for the
            others, None for all.
    """
    found = (
        [
            (f"holder | {call} | {holder}", holder in PLAIN_HOLDERS)
            for call in CALLS
            for holder in HOLDERS
            if holder in PLAIN_HOLDERS or call not in NOT_NUMBERS
        ]
        + [
            (f"number | {call} | {kind}", kind in PLAIN_NUMBERS)
            for call in NUMBERS
            for kind in KINDS
        ]
        + [
            (f"form | {call} | {form}", True)
            for call, (forms, _) in FORMS.items()
            for form in forms
        ]
    )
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
            if table == "form":
                forms, fn = FORMS[call]
                return {"result": encode(fn(forms[how]()))}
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
