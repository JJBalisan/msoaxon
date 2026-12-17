"""The runs behind tests/settings_fixtures.json: every setting, off its default.

golden_traces.json and parity_fixtures.json hold the stimuli, the model types
and a few membranes. They leave out most keywords of multi.membrane,
with_axon, with_dendrites, two.get_params, SynParams and Event. These cases
set each of them at least once (test_settings_fixtures.py checks that none is
missing), so that the results of mode="exact" outlive it (#28, exit
conditions and D3a).

Add cases, but change none: the committed values belong to these names.
"""

import dataclasses
import functools
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np

import msoaxon
from msoaxon import coincidence, models, multi, somatic, synaptic, two

# [ms]; 0 is the rest the run starts from, 4.9 what is left of it just before
# the input. 8 to 14 ms are past the first spike
TIMES = (0.0, 2.0, 4.9, 5.2, 5.4, 5.8, 6.5, 8.0, 11.0, 14.0)

Kw = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class Case:
    """One run.

    Attributes:
        model: "multi" or "two".
        stim: The stimulus type, start, stop and I.
        knobs: Keywords of multi.membrane or two.get_params.
        morph: A builder's name in multi and its keywords, or None.
        syn: SynParams keywords.
        run: More keywords of mso_axon or two_cpt.
        v0: The rest [mV].
        node: two_cpt's axon compartment.
        model_type: The channels.
    """

    model: str
    stim: tuple[str, float, float, float]
    knobs: Kw = dataclasses.field(default_factory=dict)
    morph: tuple[str, Kw] | None = None
    syn: Kw = dataclasses.field(default_factory=dict)
    run: Kw = dataclasses.field(default_factory=dict)
    v0: float = -68.0
    node: int = 3
    model_type: str = "active-full"


PAIR = ("EPSGpair", 5.0, 5.2, 100.0)  # fires the default cells
STRONG = ("EPSGpair", 5.0, 5.2, 500.0)  # opens KHT
WEAK = ("EPSGpair", 5.0, 5.2, 25.0)  # does not
HYPER = ("step", 5.0, 10.0, -4000.0)  # opens Ih
EVENTS = ("Events", 0.0, 0.0, 1.0)  # I scales the events' peaks
REST = {"rebalance_rest": True}

# --- the 45-compartment membrane -------------------------------------------

MEMBRANES: dict[str, Kw] = {
    "soma-klt": {"soma_klt_scale": 3.0, **REST},
    "ais-klt": {"ais_klt_scale": 2.0, **REST},
    "scott-2010-na": dict(multi.SCOTT_2010_NA),
    "scott-2010-na, not rebalanced": {"soma_na_vhalf": -77.0},
    "klt-to-leak chord": {"klt_to_leak": "chord", **REST},
    "klt-to-leak slope": {"klt_to_leak": "slope", **REST},
    "ih-density": {"ih_density_scale": 2.0, **REST},
    "ih-vhalf": {"ih_vhalf": -70.0, **REST},
    "ih-tau": {"ih_tau_scale": 0.1, **REST},
    "na-act-vhalf": {"na_act_vhalf": -48.0, **REST},
    "na-act-slope": {"na_act_slope": 9.0, **REST},
    "25 C": {"temperature": 25.0, **REST},
    "37 C": {"temperature": 37.0, **REST},
    "37 C, not rebalanced": {"temperature": 37.0},
    "25 C, q10": {"temperature": 25.0, "q10": 2.3, **REST},
    "25 C, q10-conductance": {
        "temperature": 25.0,
        "q10_conductance": 1.4,
        **REST,
    },
    "soma-m": {"soma_m_density": 0.2, **REST},
    "ais-m": {"ais_m_density": 0.5, **REST},
    "node-m": {"node_m_density": 0.5, **REST},
    "m everywhere, 30 C": {
        "soma_m_density": 0.1,
        "ais_m_density": 0.2,
        "node_m_density": 0.2,
        "temperature": 30.0,
        **REST,
    },
    "ais-cap-and-leak": {
        "ais_cap_scale": 1.5,
        "ais_leak_scale": 1.5,
        **REST,
    },
    "ais-leak": {"ais_leak_scale": 20.0, **REST},
    "every gate knob": {
        "soma_klt_scale": 2.0,
        "soma_na_vhalf": -70.0,
        "ih_density_scale": 1.5,
        "ih_vhalf": -75.0,
        "ih_tau_scale": 0.2,
        "na_act_vhalf": -45.0,
        "na_act_slope": 10.0,
        "temperature": 33.0,
        **REST,
    },
}
# at a rest of its own, where the axon stays at -68 mV or at axon_rest
RESTS: dict[str, tuple[float, Kw]] = {
    "rest -60": (-60.0, REST),
    "rest -60, not rebalanced": (-60.0, {}),
    "rest -64, whole axon": (-64.0, {"axon_rest": -64.0, **REST}),
    "rest -62, axon -66, scott-2010-na": (
        -62.0,
        {"axon_rest": -66.0, **multi.SCOTT_2010_NA},
    ),
    "rest -60, klt-to-leak slope": (
        -60.0,
        {"klt_to_leak": "slope", **REST},
    ),
}
DENDRITE_MEMBRANES: dict[str, Kw] = {
    "klt": {"dendrite_klt_scale": 1.5, **REST},
    "kht": {"dendrite_kht_scale": 0.054, **REST},
    "kht, 30 C": {"dendrite_kht_scale": 0.1, "temperature": 30.0, **REST},
}

# --- morphologies ----------------------------------------------------------

DENDRITES: dict[str, Kw] = {
    "default": {},
    "length": {"length": 150.0},
    "diameter": {"diameter": 3.0},
    "n-seg": {"n_seg": 8},
    "klt-lambda": {"klt_lambda": 150.0},
    "soma density": {"conserve_totals": False},
    "resistivity": {"dendrite_ra": 200.0},
}
AXONS: dict[str, Kw] = {
    "internode-length": {"internode_length": 50.0},
    "diameter": {"diameter": 1.5},
    "node-length": {"node_length": 2.0},
    "ais-length": {"ais_length": 28.0},
    "hillock": {"ais_start": 4.0},
    "hillock, no klt": {"ais_start": 4.0, "hillock_klt": False},
    "myelin": {"myelin_cap": 0.02},
    "pair scales": {
        "internode_scale": tuple(np.linspace(1.0, 0.5, multi.N_PAIRS)),
        "node_scale": 1.5,
    },
    "hold-ld": {"diameter": 1.0, "hold_ld": True},
}

# --- event lists -----------------------------------------------------------

E = synaptic.Event
SYNS: dict[str, tuple[synaptic.Event, ...]] = {
    "one": (E(5.0, 1, 110.0),),
    "epsgs and an ipsg": (
        synaptic.ipsg(4.6, g=30.0),
        E(5.0, 1, 60.0),
        E(5.1, 1, 55.0),
    ),
    "kinetics and reversal": (
        E(5.0, 1, 40.0, (0.1, 0.3)),
        E(5.3, 1, 40.0, (0.2, 1.0), -20.0),
    ),
    "axon": (E(5.0, 3, 20.0), E(5.1, 1, 60.0)),
    "at 0 and together": (E(0.0, 1, 10.0), E(6.0, 1, 30.0), E(6.0, 1, 30.0)),
    "epsc train": synaptic.epsc_train(5, 600.0, 2500.0),
    "fibres": synaptic.bilateral_events(0.1, 7, g=20.0, g_sd=2.0, jitter=0.1),
}

# --- the two-compartment model ---------------------------------------------

GOLDWYN = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
PARAMS: dict[str, Kw] = {
    "r1": {"r1": 8.0},
    "tau-est": {"tau_est": 0.5},
    "gc": {"gC": 60.0},
    "couplings": {"couple12": 0.8, "couple21": 0.4, "area_ratio": 0.02},
    "klt shares": {"klt1": 0.3, "klt2": 0.4},
    "h shares": {"h1": 0.1, "h2": 0.4},
    "na1": {"na1": 0.002},
    "gna2": {"gNa2": 60.0},
    "gkht": {"gKHT": 300.0},
    "scott-2010-na": dict(two.SCOTT_2010_NA),
    "axon-na-vhalf": {"axon_na_vhalf": -67.0},
    "klt-to-leak chord": {"klt_to_leak": "chord"},
    "klt-to-leak slope": {"klt_to_leak": "slope"},
    "gm": {"gM1": 500.0, "gM2": 50.0},
    "klt-to-m": {"klt_to_m": True},
    "soma-klt-to-m": {"soma_klt_to_m": True},
    "jing-2025": {
        "klt_to_m": True,
        "axon_cap_scale": 1.5,
        "axon_leak_scale": 1.5,
    },
    "gkht2": {"gKHT2": 40.0},
    "gkht2 and gm": {"gKHT2": 20.0, "gM1": 300.0, "gM2": 20.0},
}

# --- stimuli and solver settings -------------------------------------------

NOISE = ("Synaptic", 5.0, 15.0, 0.0)
SYN_PARAMS: dict[str, tuple[tuple[str, float, float, float], Kw]] = {
    "epsg-tau": (PAIR, {"epsg_tau": (0.1, 0.3)}),
    "frequency and size": (NOISE, {"freq": 500.0, "gE": 8e6}),
    "seed and reversal": (NOISE, {"random_in": 7, "VsynE": -10.0}),
    "pair offset": (("SynapticPair", 5.0, 15.0, 0.0), {"diff": 0.4}),
    "sine frequency": (("sine", 5.0, 15.0, 3000.0), {"f": 400.0}),
}
RUN_KW: dict[str, Kw] = {
    "tolerance": {"tol": 1e-10},
    "max-step": {"max_step": 0.05},
    "stops on the spike": {"stop_on_spike": 10.0},
}


def _multi() -> dict[str, Case]:
    """The 45-compartment model's cases."""
    out = {}
    for (name, knobs), (size, stim) in itertools.product(
        MEMBRANES.items(), (("pair", PAIR), ("weak", WEAK))
    ):
        out[f"membrane/{name}/{size}"] = Case("multi", stim, knobs)
    for name in ("ih-density", "ih-vhalf", "ih-tau", "every gate knob"):
        out[f"membrane/{name}/hyper"] = Case("multi", HYPER, MEMBRANES[name])
    for name, (v0, knobs) in RESTS.items():
        out[f"membrane/{name}"] = Case("multi", PAIR, knobs, v0=v0)
    for mt in ("active-KLT", "active-KLT+H"):
        out[f"membrane/soma-m/{mt}"] = Case(
            "multi", WEAK, MEMBRANES["soma-m"], model_type=mt
        )
    for name, kw in DENDRITES.items():
        morph = ("with_dendrites", kw)
        middle = {"input_node": 48, "input_node2": 46 + kw.get("n_seg", 5)}
        out[f"dendrites/{name}"] = Case(
            *("multi", ("EPSGbilateral", 5.0, 5.1, 60.0)),
            morph=morph,
            run=middle,
        )
    for name, knobs in DENDRITE_MEMBRANES.items():
        out[f"dendrites/membrane {name}"] = Case(
            *("multi", ("EPSG", 5.0, 10.0, 120.0), knobs),
            morph=("with_dendrites", {}),
            run={"input_node": 48},
        )
    for name, kw in AXONS.items():
        out[f"axon/{name}"] = Case("multi", PAIR, REST, ("with_axon", kw))
    return out


def _two() -> dict[str, Case]:
    """The two-compartment model's cases."""
    out = {}
    for (name, knobs), (size, stim) in itertools.product(
        PARAMS.items(), (("pair", PAIR), ("weak", WEAK))
    ):
        out[f"params/{name}/{size}"] = Case("two", stim, knobs)
    out["params/gkht/strong"] = Case("two", STRONG, PARAMS["gkht"])
    out["params/h shares/hyper"] = Case("two", HYPER, PARAMS["h shares"])
    out["params/h2/into the axon"] = Case(
        *("two", ("step", 5.0, 10.0, -2000.0)),
        # so loosely coupled that the axon's own Ih shows
        {"h2": 0.4, "couple12": 0.5, "couple21": 0.3},
        node=5,
        run={"input_node": 5},
    )
    out["goldwyn at -58, gm"] = Case(
        "two", PAIR, {**GOLDWYN, "gM1": 400.0, "gM2": 20.0}, v0=-58.0
    )
    out["goldwyn at -58, scott-2010-na"] = Case(
        "two", PAIR, {**GOLDWYN, **two.SCOTT_2010_NA}, v0=-58.0
    )
    out["node 5, gkht2"] = Case("two", PAIR, {"gKHT2": 40.0}, node=5)
    for mt in ("active-KLT", "active-KLT+H"):
        out[f"params/gm/{mt}"] = Case("two", WEAK, PARAMS["gm"], model_type=mt)
    out["params/gkht2/active-KHT"] = Case(
        "two", WEAK, PARAMS["gkht2"], model_type="active-KHT"
    )
    return out


def _both() -> dict[str, Case]:
    """The inputs and the solver settings, which the two models share."""
    out = {}
    for model in ("multi", "two"):
        for name, events in SYNS.items():
            out[f"{model}/events/{name}"] = Case(
                model, EVENTS, syn={"events": events}
            )
        for name, (stim, syn) in SYN_PARAMS.items():
            out[f"{model}/syn/{name}"] = Case(model, stim, syn=syn)
        for name, run in RUN_KW.items():
            out[f"{model}/run/{name}"] = Case(model, PAIR, run=run)
        out[f"{model}/run/events scaled"] = Case(
            model, ("Events", 0.0, 0.0, 2.0), syn={"events": SYNS["one"]}
        )
    # events into a dendrite, with the M gate in the state
    out["multi/events/dendrites, soma-m"] = Case(
        *("multi", EVENTS, MEMBRANES["soma-m"], ("with_dendrites", {})),
        syn={"events": (E(5.0, 48, 70.0), E(5.1, 53, 70.0))},
    )
    return out


def cases() -> dict[str, Case]:
    """Every case by name."""
    return (
        {f"multi/{k}": v for k, v in _multi().items()}
        | {f"two/{k}": v for k, v in _two().items()}
        | _both()
        # The settings of #246 (the h and KHT presets) and #248 (two-gate h,
        # the h reversal, Khurana et al. 2011) go here once they are on main:
        # test_every_setting_has_a_case names those that are missing.
    )


CASES = cases()


def build(case: Case) -> tuple[Callable[..., Any], tuple[Any, ...], Kw]:
    """A case as (mso_axon or two_cpt, its arguments, its keywords)."""
    run = dict(case.run)
    input_node = run.pop("input_node", 1)
    syn = synaptic.SynParams(t_end=15.0, **case.syn)
    args = (*case.stim, case.node, case.model_type, 15.0, case.v0)
    if case.model == "two":
        return msoaxon.two_cpt, (*args, input_node, syn), {**case.knobs, **run}
    morph = None
    if case.morph is not None:
        builder, kw = case.morph
        morph = getattr(multi, builder)(**kw)
    mem = multi.membrane(case.v0, morph=morph, **case.knobs)
    return msoaxon.mso_axon, (*args, input_node, syn), {"mem": mem, **run}


def sample(name: str, mode: str | None = None) -> dict[str, Any]:
    """The end of the run, and the voltages at TIMES.

    The soma, the AIS (the second compartment of two_cpt) and, in the
    45-compartment model, the axon's last node and a dendrite's end.
    """
    case = CASES[name]
    fn, args, kw = build(case)
    t, x = fn(*args, **kw, mode=mode)
    columns = {"soma": 0, "axon": 1}
    if case.model == "multi":
        morph = kw["mem"].morph
        columns = {
            "soma": 0,
            "axon": 2,
            "end": max(i for i, x in enumerate(morph.labels) if x == "node"),
        }
        if morph.lateral is not None:
            columns["dendrite"] = int(morph.lateral[-1]) - 1
    times = [s for s in TIMES if s <= t[-1]]
    return {"t_last": float(t[-1])} | {
        key: [float(v) for v in np.interp(times, t, x[:, col])]
        for key, col in columns.items()
    }


# --- threshold searches through the new API ---------------------------------

# a cell's knobs and morphology by name, as in the cases above
CELLS: dict[str, models.Cell] = {
    **{
        f"multi/{name}": models.Multi(membrane=MEMBRANES[name])
        for name in ("scott-2010-na", "soma-m", "25 C", "every gate knob")
    },
    "multi/rest -60": models.Multi(v0=-60.0, membrane=REST),
    "multi/ais-length": models.Multi(morph=multi.with_axon(ais_length=28.0)),
    "multi/dendrites": models.Multi(morph=multi.with_dendrites()),
    **{
        f"two/{name}": models.Two(params=PARAMS[name])
        for name in ("scott-2010-na", "gkht2", "gm", "jing-2025")
    },
}
INHIBITED = synaptic.PairSource(
    pre=((-2.0, 15.0),), inh=synaptic.Inhibition(dt=-0.2, g=20.0)
)
SEARCHES: dict[str, Callable[[], float]] = {
    f"{cell}/{search}": functools.partial(fn, CELLS[cell], *args, **kw)
    for cell in CELLS
    for search, fn, args, kw in (
        ("pair [nS]", coincidence.coincident_threshold, (0.0,), {}),
        ("rheobase [pA]", somatic.rheobase_current, (), {}),
    )
} | {
    f"{cell}/inhibited pair [nS]": functools.partial(
        coincidence.coincident_threshold, CELLS[cell], 0.1, events=INHIBITED
    )
    for cell in ("multi/scott-2010-na", "two/scott-2010-na")
}

# Cases and searches that tests/settings_fixtures.json does not hold yet,
# because the "parity fixtures" workflow has not run since they were added.
# Empty this set when its file is committed; mode="exact" cannot go while a
# name is in it.
AWAITING: frozenset[str] = frozenset()
