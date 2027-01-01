"""Runs that set every setting of the models at least once (#28).

test_reference.py checks that no keyword of multi.membrane, with_axon,
with_dendrites, two.get_params, SynParams or Event, no stimulus and no model
type is missing, and that each changes what its case gives.
"""

import dataclasses
import functools
from typing import Any

import numpy as np

from msoaxon import constants, multi, synaptic, two
from reference import solve
from reference.inputs import Input
from reference.models import Multi, Two

T_END = 15.0  # [ms]
Kw = dict[str, Any]
PAIR = ("EPSGpair", 5.0, 5.2, 100.0)  # fires the default cells
EVENTS = ("Events", 0.0, 0.0, 1.0)  # I scales the events' peaks
REST = {"rebalance_rest": True}
E = synaptic.Event
# the fast time constant is 0 / 0 at -68 mV, where the runs start
TWO_GATES = constants.TwoGateH(
    0.4,
    constants.HTau(8e3, 6.0, -68.0, 1.5, 50.0, -50.0, 20.0),
    constants.HTau(9e5, 50.0, -55.0, 1.2, 0.3, 60.0, 18.0),
)
# the settings of the h presets one at a time (#246, #248)
H_SETTINGS: dict[str, dict[str, Any]] = {
    "two h gates": {"ih_two_gate": TWO_GATES},
    "h reversal": {"ih_reversal": -45.0},
    "h axon curve": {"ih_axon_curve": (-70.0, 8.0)},
}


@dataclasses.dataclass(frozen=True)
class Case:
    """One run: multi's with its membrane's knobs, two's with get_params'."""

    model: str
    stim: tuple[str, float, float, float] = PAIR
    knobs: Kw = dataclasses.field(default_factory=dict)
    morph: tuple[str, Kw] | None = None  # a builder in multi, its keywords
    syn: Kw = dataclasses.field(default_factory=dict)
    run: Kw = dataclasses.field(default_factory=dict)
    v0: float = -68.0
    node: int = 3
    model_type: str = "active-full"

    @functools.cached_property
    def built(self):
        """(arguments up to syn, the membrane or the parameters, keywords)."""
        run = dict(self.run)
        k = run.pop("input_node", 1)
        syn = synaptic.SynParams(**{"t_end": T_END, **self.syn})
        args = (*self.stim, self.node, self.model_type, T_END, self.v0, k, syn)
        if self.model == "two":
            cell = (self.v0, self.node, k, self.model_type)
            return args, two.get_params(*cell, **self.knobs), run
        morph = self.morph and getattr(multi, self.morph[0])(**self.morph[1])
        return args, multi.membrane(self.v0, morph=morph, **self.knobs), run

    def rhs(self, quiet=False):
        """The reference's right-hand side."""
        args, cell, run = self.built
        *stim, _, _, t_end, _, k, syn = args
        stim = ("none", 0.0, 0.0, 0.0) if quiet else stim
        if self.model == "two":
            return Two(cell, Input(*stim, t_end, syn))
        k2 = run.get("input_node2", 1) - 1
        return Multi(cell, Input(*stim, t_end, syn, k - 1, k2), self.model_type)

    @property
    def max_step(self):
        """The largest step the run may take [ms]."""
        default = 0.1 if self.model == "two" else 0.1 * T_END
        return self.run.get("max_step", default)

    def reference(self):
        """The reference's run."""
        rhs, two_cpt = self.rhs(), self.model == "two"
        x0 = rhs.start() if two_cpt else rhs.start(self.v0)
        stop = self.run.get("stop_on_spike")
        if stop is not None:
            stop = (1 if two_cpt else self.node - 1, stop)
        return solve.run(rhs, x0, self.max_step, self.run.get("tol"), stop)


MEMBRANES: dict[str, Kw] = {
    "soma klt": {"soma_klt_scale": 3.0, **REST},
    "ais klt": {"ais_klt_scale": 2.0, **REST},
    "scott 2010 na": dict(multi.SCOTT_2010_NA),
    "not rebalanced": {"soma_na_vhalf": -77.0, "temperature": 37.0},
    "klt to leak, chord": {"klt_to_leak": "chord", **REST},
    "klt to leak, slope": {"klt_to_leak": "slope", **REST},
    "h": {"ih_density_scale": 2.0, "ih_vhalf": -70.0, **REST},
    "h tau": {"ih_tau_scale": 0.1, **REST},
    "baumann 2013 h": dict(multi.BAUMANN_2013_VENTRAL_H),
    "khurana 2012 h": dict(multi.KHURANA_2012_H),
    "nabel 2019 kht": dict(multi.NABEL_2019_KHT),
    "khurana 2011 h": dict(multi.KHURANA_2011_H),
    "ko 2016 h": dict(multi.KO_2016_H),
    **H_SETTINGS,
    "na activation": {"na_act_vhalf": -48.0, "na_act_slope": 10.0, **REST},
    "25 C": {"temperature": 25.0, **REST},
    "25 C, q10": {
        "temperature": 25.0,
        "q10": 2.3,
        "q10_conductance": 1.4,
        **REST,
    },
    "m": {
        "soma_m_density": 0.1,
        "ais_m_density": 0.2,
        "node_m_density": 0.3,
        "temperature": 30.0,
        **REST,
    },
    "larger ais": {"ais_cap_scale": 1.5, "ais_leak_scale": 3.0, **REST},
    "everything": {
        "soma_klt_scale": 2.0,
        "ais_klt_scale": 1.4,
        "soma_na_vhalf": -70.0,
        "ih_density_scale": 1.5,
        "ih_vhalf": -75.0,
        "ih_slope": 9.0,
        "ih_tau_fit": (70.0, 300.0, -60.0, 750.0),
        "ih_tau_scale": 0.2,
        "na_act_vhalf": -45.0,
        "na_act_slope": 10.5,
        "kht_vhalf": -30.0,
        "kht_slope": 8.0,
        "kht_power": 2,
        "kht_tau": 0.6,
        "soma_kht_density": 0.04,
        "soma_m_density": 0.11,
        "temperature": 33.0,
        "q10": 2.5,
        "q10_conductance": 1.2,
        **REST,
    },
}
DENDRITES: dict[str, Kw] = {
    "default": {},
    "shape": {"length": 160.0, "diameter": 3.0, "n_seg": 8},
    "klt": {"klt_lambda": 140.0, "conserve_totals": False},
    "resistivity": {"dendrite_ra": 200.0},
}
AXONS: dict[str, Kw] = {
    "lengths": {
        "internode_length": 50.0,
        "node_length": 2.0,
        "ais_length": 28.0,
    },
    "hold ld": {"diameter": 1.0, "hold_ld": True},
    "myelin": {"diameter": 1.5, "myelin_cap": 0.02},
    "hillock": {"ais_start": 4.0},
    "hillock, no klt": {"ais_start": 4.0, "hillock_klt": False},
    "pair scales": {
        "internode_scale": tuple(np.linspace(1.0, 0.5, multi.N_PAIRS)),
        "node_scale": 1.5,
    },
    "more nodes": {"n_nodes": 30},
}
GOLDWYN = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
PARAMS: dict[str, Kw] = {
    "r1 and tau": {"r1": 8.0, "tau_est": 0.5},
    "gc": {"gC": 60.0},
    "couplings": {"couple12": 0.8, "couple21": 0.4, "area_ratio": 0.02},
    "shares": {"klt1": 0.3, "klt2": 0.35, "h1": 0.1, "h2": 0.4, "na1": 0.002},
    "densities": {"gNa2": 60.0, "gKHT": 300.0, "gKHT2": 40.0},
    "baumann 2013 h": dict(two.BAUMANN_2013_VENTRAL_H),
    "khurana 2012 h": dict(two.KHURANA_2012_H),
    "nabel 2019 kht": dict(two.NABEL_2019_KHT),
    "khurana 2011 h": dict(two.KHURANA_2011_H),
    "ko 2016 h": dict(two.KO_2016_H),
    **H_SETTINGS,
    "na inactivation": {"soma_na_vhalf": -77.0, "axon_na_vhalf": -67.0},
    "klt to leak, chord": {"klt_to_leak": "chord"},
    "klt to leak, slope": {"klt_to_leak": "slope"},
    "gm": {"gM1": 500.0, "gM2": 50.0},
    "klt to m": {"klt_to_m": True, "soma_klt_to_m": True},
    "larger axon": {
        "klt_to_m": True,
        "axon_cap_scale": 1.5,
        "axon_leak_scale": 3.0,
    },
    "everything": {
        "gKHT2": 20.0,
        "gM1": 300.0,
        "gM2": 30.0,
        "soma_na_vhalf": -70.0,
        "ih_vhalf": -75.0,
        "ih_slope": 9.0,
        "ih_tau_fit": (70.0, 300.0, -60.0, 750.0),
        "kht_vhalf": -35.0,
        "kht_slope": 8.0,
        "kht_power": 2,
        "kht_tau": 0.6,
    },
}
NOISE = {"syn_freq": 500.0, "gE": 8e6, "random_in": 7, "VsynE": -10.0}
# stimulus, SynParams keywords, the run's
INPUTS: dict[str, tuple[tuple[str, float, float, float], Kw, Kw]] = {
    "step": (("step", 5.0, 10.0, 4500.0), {}, {"input_node": 3}),
    "hyperpolarising step": (("step", 5.0, 10.0, -4000.0), {}, {}),
    "ramp": (("ramp", 4.0, 5.5, 9000.0), {}, {}),
    "ramp2": (("ramp2", 4.0, 5.5, 9000.0), {}, {}),
    "sine": (("sine", 5.0, 11.0, 5000.0), {"sine_freq": 400.0}, {}),
    "noise": (("Synaptic", 5.0, 9.0, 0.0), NOISE, {}),
    "noise, twice": (
        ("SynapticPair", 5.0, 14.5, 0.0),
        {**NOISE, "diff": 0.8, "t_end": 20.0},
        {},
    ),
    # the table ends before the run does: no input after it
    "noise, short": (("Synaptic", 5.0, 9.0, 0.0), {**NOISE, "t_end": 7.0}, {}),
    "epsg, cut off": (("EPSG", 5.0, 5.4, 120.0), {}, {}),
    "epsg, into the axon": (("EPSG", 5.0, 9.0, 60.0), {}, {"input_node": 3}),
    "pair, myoga": (
        ("EPSGpair", 5.0, 5.3, 60.0),
        {"epsg_tau": (0.1, 0.3)},
        {"input_node": 3},
    ),
    "stops on the spike": (PAIR, {}, {"stop_on_spike": 10.0}),
    "solver": (PAIR, {}, {"tol": 1e-10, "max_step": 0.05}),
}
LISTS: dict[str, tuple[synaptic.Event, ...]] = {
    "epsgs and an ipsg": (
        synaptic.ipsg(4.6, g=30.0),
        E(5.0, 1, 60.0),
        E(5.1, 1, 55.0),
    ),
    "kinetics, reversal, axon": (
        E(5.0, 1, 40.0, (0.1, 0.3)),
        E(5.3, 3, 35.0, (0.2, 1.0), -20.0),
        E(5.3, 1, 45.0),
    ),
    "at 0 and together": (E(0.0, 1, 10.0), E(6.0, 1, 30.0), E(6.0, 1, 35.0)),
}


def _cases():
    """Yields (name, Case)."""
    for name, knobs in MEMBRANES.items():
        # away from the axon's -68 mV, the rest has to be solved for
        v0 = -60.0 if name in ("everything", "m") else -68.0
        yield f"multi/{name}", Case("multi", knobs=knobs, v0=v0)
    # M's gate is held without KLT, and moves with it, not with sodium
    for mt in ("passive", "active-H", "active-KLT"):
        yield (
            f"multi/m, {mt}",
            Case("multi", knobs=MEMBRANES["m"], model_type=mt),
        )
    yield "multi/axon rest", Case("multi", knobs={"axon_rest": -66.0, **REST})
    yield "multi/-60 mV", Case("multi", knobs=REST, v0=-60.0)
    yield "multi/-60 mV, as msoAxon.m", Case("multi", v0=-60.0)
    # an unstable rest multiplies the solver's error, so a smaller one
    knobs, run = {"axon_rest": -58.0, **REST}, {"tol": 1e-10}
    yield "multi/unstable", Case("multi", knobs=knobs, run=run, v0=-58.0)
    yield (
        "multi/uniform rest",
        Case("multi", knobs={"axon_rest": -62.0, **REST}, v0=-62.0),
    )
    both = ("EPSGbilateral", 5.0, 5.1, 60.0)
    for name, kw in DENDRITES.items():
        middle = {"input_node": 48, "input_node2": 46 + kw.get("n_seg", 5)}
        morph = ("with_dendrites", kw)
        yield f"dendrites/{name}", Case("multi", both, REST, morph, run=middle)
    knobs = {
        "dendrite_klt_scale": 1.5,
        "dendrite_kht_scale": 0.054,
        "soma_m_density": 0.2,
        **REST,
    }
    events = {"events": (E(5.0, 48, 70.0), E(5.1, 53, 75.0))}
    yield (
        "dendrites/membrane, events",
        Case("multi", EVENTS, knobs, ("with_dendrites", {}), events, v0=-62.0),
    )
    for name, kw in AXONS.items():
        yield f"axon/{name}", Case("multi", PAIR, REST, ("with_axon", kw))
    for name, knobs in PARAMS.items():
        # a line between two steps of the upstroke is 0.007 mV off at 1e-8
        run = {"tol": 1e-10} if "khurana" in name else {}
        yield f"two/{name}", Case("two", knobs=knobs, run=run)
    # with the gates that come before the slow one in the state
    h = multi.KHURANA_2011_H | H_SETTINGS["h axon curve"]
    h |= {"soma_m_density": 0.2, "temperature": 30.0, "ih_tau_scale": 0.5}
    yield (
        "dendrites/two h gates",
        Case("multi", knobs=h, morph=("with_dendrites", {}), v0=-60.0),
    )
    h = two.KHURANA_2011_H | H_SETTINGS["h axon curve"]
    h |= {"gM1": 300.0, "gKHT2": 20.0}
    yield "two/two h gates, kht and m", Case("two", knobs=h, v0=-60.0)
    h = {k: v for kw in H_SETTINGS.values() for k, v in kw.items()}
    for mt in ("passive", "active-KLT"):  # both h gates are held
        yield f"multi/h settings, {mt}", Case("multi", knobs=h, model_type=mt)
    # and both move here, where sodium does not
    h = H_SETTINGS["two h gates"]
    yield (
        "multi/two h gates, active-H",
        Case("multi", knobs=h, model_type="active-H"),
    )
    yield "two/goldwyn", Case("two", knobs=GOLDWYN, v0=-58.0)
    yield "two/node 5", Case("two", node=5)
    yield "two/unstable", Case("two", node=32, v0=-65.0)
    for model in ("multi", "two"):
        yield f"{model}/default", Case(model)
        for name, (stim, syn, run) in INPUTS.items():
            yield f"{model}/{name}", Case(model, stim, syn=syn, run=run)
        for name, events in LISTS.items():
            yield f"{model}/{name}", Case(model, EVENTS, syn={"events": events})
        yield (
            f"{model}/events, scaled",
            Case(
                model,
                ("Events", 0.0, 0.0, 2.0),
                syn={"events": (E(5.0, 1, 55.0),)},
            ),
        )
        for mt in multi.ACTIVE_GATES:
            yield f"{model}/{mt}", Case(model, model_type=mt)
    yield "two/Active-sodium", Case("two", model_type="Active-sodium")


_ALL = list(_cases())
CASES = dict(_ALL)
assert len(CASES) == len(_ALL), "two cases have the same name"
