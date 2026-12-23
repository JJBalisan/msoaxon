"""Valid calls with every kind of holder and of number, and what they give.

For tests/test_holder_values.py (#431): a call that worked before the
checks of #431 gives the same values after them, whatever holds its numbers.
This module uses the public functions only, so the same file runs on the
code before #431: `python tests/holder_values.py out.json` writes what
every call gives there, and tests/holder_values_main.json is that record.
"""

import array
import collections
import collections.abc
import dataclasses
import decimal
import fractions
import hashlib
import json
import numbers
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


class Counted:
    """Counts how often it is read, each way of reading apart."""

    def __init__(self, value):
        self.value = value
        self.reads = collections.Counter()


class CountedFloat(Counted):
    """One number with only __float__, which counts its readings."""

    def __float__(self):
        self.reads["float"] += 1
        return float(self.value)


class CountedNumber(Counted):
    """One number that can be compared, made a float or made an array."""

    def __float__(self):
        self.reads["float"] += 1
        return float(self.value)

    def __array__(self, dtype=None, copy=None):
        self.reads["array"] += 1
        return np.asarray(self.value, dtype=dtype)

    def __lt__(self, other):
        return self.value < other

    def __le__(self, other):
        return self.value <= other

    def __gt__(self, other):
        return self.value > other

    def __ge__(self, other):
        return self.value >= other


class CountedFloatKind(float):
    """A float of the caller's own kind that counts its conversions."""

    def __new__(cls, value):
        made = super().__new__(cls, value)
        made.reads = collections.Counter()
        return made

    def __float__(self):
        self.reads["float"] += 1
        return super().__float__()


class CountedIntKind(int):
    """An int of the caller's own kind that counts its conversions."""

    def __new__(cls, value):
        made = super().__new__(cls, value)
        made.reads = collections.Counter()
        return made

    def __float__(self):
        self.reads["float"] += 1
        return float(int(self))


class CountedFraction(fractions.Fraction):
    """A Fraction of the caller's own kind that counts its conversions.

    Made of one value or of a numerator and a denominator, as a Fraction
    is: Python 3.11 compares one with a float by making a second one of
    its class from two whole numbers (Fraction.from_float).
    """

    def __new__(cls, numerator=0, denominator=None):
        made = super().__new__(cls, numerator, denominator)
        made.reads = collections.Counter()
        return made

    def __float__(self):
        self.reads["float"] += 1
        return super().__float__()


class CountedReal(CountedNumber):
    """A class of the caller's that is registered as a real number."""


numbers.Real.register(CountedReal)


class CountedArray(Counted):
    """Something NumPy makes an array of, with a shape; it counts both."""

    def __array__(self, dtype=None, copy=None):
        self.reads["array"] += 1
        return np.asarray(self.value, dtype=dtype)

    @property
    def shape(self):
        self.reads["shape"] += 1
        return np.shape(self.value)


class CountedSequence(Counted, collections.abc.Sequence):
    """A sequence that counts each way it is read."""

    def __len__(self):
        self.reads["len"] += 1
        return len(self.value)

    def __getitem__(self, at):
        self.reads["item"] += 1
        return self.value[at]

    def __iter__(self):
        self.reads["iter"] += 1
        return iter(list(self.value))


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
    "counted array": CountedArray,
    "counted sequence": CountedSequence,
}
# What the holders are compared with: the plain ones, and the same numbers
# in the order or the precision that a holder gives them in
PLAIN = {
    "tuple": tuple,
    "list": list,
    "float64": HOLDERS["float64"],
    "tuple, reversed": lambda v: tuple(reversed(v)),
    "list, reversed": lambda v: list(reversed(v)),
    "float32": HOLDERS["float32"],
    # what is left of a holder that was read once already
    "nothing": lambda v: (),
}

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
    "counted __float__": CountedFloat,
    "counted number": CountedNumber,
    "counted float subclass": CountedFloatKind,
    "counted int subclass": _whole(CountedIntKind),
    "counted Fraction subclass": CountedFraction,
    "counted registered Real": CountedReal,
}
PLAIN_KINDS = {
    "float": float,
    "np.float64": np.float64,
    "int": KINDS["int"],
    "np.float32": np.float32,
}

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
    except UnfitError:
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


def _number(x, view, kind=None):
    """One number in a view: its type and value, its value, or its type."""
    kind = kind or type(x).__name__
    if view == "kinds":
        return kind
    if isinstance(x, complex | np.complexfloating):
        value = [float(x.real).hex(), float(x.imag).hex()]
    else:
        value = float(x).hex()
    return ["number", value] if view == "values" else [kind, value]


def _array(x, view):
    """An array of numbers in a view."""
    data = np.ma.getdata(x)
    if view == "values":
        if data.ndim == 0:
            return _number(data[()], view)
        if data.size <= 64:
            return ["items", [_array(row, view) for row in data]]
        raw = np.ascontiguousarray(data, dtype=complex).tobytes()
        return ["numbers", list(data.shape), hashlib.sha256(raw).hexdigest()]
    kind = [type(x).__name__, str(x.dtype), list(x.shape)]
    if view == "kinds":
        return kind
    raw = np.ascontiguousarray(data).tobytes()
    return [
        *kind,
        raw.hex() if len(raw) <= 256 else hashlib.sha256(raw).hexdigest(),
    ]


def encode(x, view="exact"):  # noqa: PLR0911  (one return for each kind)
    """Returns a result as text and lists.

    Args:
        x: The result.
        view: "exact" for types and values, floats as hex and a long array
            as the hash of its bytes: bit for bit. "values" for the numbers
            alone, whatever holds them and whatever their type. "kinds" for
            the types alone.
    """
    if isinstance(x, np.ndarray):
        if not x.dtype.hasobject:
            return _array(x, view)
        if x.ndim == 0:
            return encode(x[()], view)
        items = [encode(item, view) for item in np.ma.getdata(x)]
        if view == "values":
            return ["items", items]
        return [type(x).__name__, str(x.dtype), list(x.shape), items]
    if isinstance(x, int | float | complex | np.number | np.bool_):
        return _number(x, view)
    if x is None or isinstance(x, str):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        fields = {
            f.name: encode(getattr(x, f.name), view)
            for f in dataclasses.fields(x)
        }
        return [type(x).__name__, fields]
    if isinstance(x, dict):
        return ["dict", {str(k): encode(v, view) for k, v in x.items()}]
    if isinstance(
        x, collections.abc.Sequence | collections.deque | array.array
    ):
        items = [encode(x[at], view) for at in range(len(x))]
        return ["items" if view == "values" else type(x).__name__, items]
    if isinstance(x, collections.abc.Set):
        return [type(x).__name__, sorted(map(repr, x))]
    if hasattr(type(x), "__float__"):
        return _number(x, view, "object " + type(x).__name__)
    return ["object", type(x).__name__]


VIEWS = ("exact", "values", "kinds")


def cases():
    """Returns every case's name: "holder | call | holder's kind"."""
    return [
        f"holder | {call} | {holder}" for call in CALLS for holder in HOLDERS
    ] + [f"number | {call} | {kind}" for call in NUMBERS for kind in KINDS]


def outcome(case):
    """Returns what a case gives, in every view.

    {"exact": ..., "values": ..., "kinds": ...} for a call that works,
    ["error", type, text] for one that is refused, and "unfit" where the
    holder cannot hold the call's numbers. With a holder or a number that
    counts its readings, a call that works also has "reads": how often it
    was read, each way apart.
    """
    table, call, how = case.split(" | ")
    if table == "holder":
        calls, makers = CALLS, HOLDERS | PLAIN
    else:
        calls, makers = NUMBERS, KINDS | PLAIN_KINDS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            made = []

            def make(value):
                made.append(makers[how](value))
                return made[-1]

            result = calls[call](make)
            reads = collections.Counter()  # before the result is read
            for held in made:
                reads.update(getattr(held, "reads", {}))
            got = {view: encode(result, view) for view in VIEWS}
            if any(hasattr(held, "reads") for held in made):
                got["reads"] = dict(sorted(reads.items()))
            return got
        except UnfitError:
            return "unfit"
        except Exception as error:  # noqa: BLE001  (any refusal is an outcome)
            return ["error", type(error).__name__, str(error)[:200]]


def reference(case):
    """Returns the plain cases that a case can be compared with."""
    table, call, how = case.split(" | ")
    plain = PLAIN if table == "holder" else PLAIN_KINDS
    return [f"{table} | {call} | {other}" for other in plain if other != how]


def worked(got):
    """Whether an outcome is a result."""
    return isinstance(got, dict)


def record():
    """Returns what the valid cases give here, for the test to hold.

    For each case that works, the first of these that holds:
    "same": the plain case that gives the same, bit for bit.
    "alike": the plain case that gives the same numbers, where the result
    keeps the caller's own holder or number; "kinds" is then the types of
    the result.
    "plain": it is a plain case itself, which the others are compared with.
    "value": the result itself, where no plain case gives it.
    With a holder or number that counts its readings, also "reads".
    """
    found = {case: outcome(case) for case in cases()}
    plain = {}

    def given(case):
        if case not in found and case not in plain:
            plain[case] = outcome(case)
        return found.get(case) or plain[case]

    out = {}
    for case, got in found.items():
        if not worked(got):
            continue
        how = case.split(" | ")[2]
        others = [o for o in reference(case) if worked(given(o))]
        same = [o for o in others if given(o)["exact"] == got["exact"]]
        alike = [o for o in others if given(o)["values"] == got["values"]]
        if same:
            out[case] = {"same": same[0]}
        elif alike:
            out[case] = {"alike": alike[0], "kinds": got["kinds"]}
        elif how in PLAIN or how in PLAIN_KINDS:
            out[case] = {"plain": True}
        else:
            out[case] = {"value": got["exact"]}
        if "reads" in got:
            out[case]["reads"] = got["reads"]
    return out, found


if __name__ == "__main__":
    kept, everything = record()
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(kept, file, indent=0, sort_keys=True)
    if len(sys.argv) > 2:  # every outcome, to compare two versions with
        with open(sys.argv[2], "w", encoding="utf-8") as file:
            json.dump(everything, file, indent=0, sort_keys=True)
    print(len(everything), "cases,", len(kept), "valid")
