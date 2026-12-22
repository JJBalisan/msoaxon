"""Writes the models as NeuroML 2 (#86).

Each variant in VARIANTS becomes a folder of its own: one cell with a segment
per compartment, its channels, and the networks and LEMS files of a few
protocols. Every number is read from the repo: the conductances and geometry
from two.get_params, multi.membrane and the Morphology, the gates from
msoaxon.constants, whose own functions are traced into LEMS expressions.
PYTHON.md, "NeuroML export", says how the models map onto NeuroML's types.

    uv run scripts/export_neuroml.py --out-dir neuroml

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import dataclasses
import functools
import importlib.util
import math
import pathlib
from collections.abc import Callable
from typing import Any, NamedTuple
from xml.sax import saxutils

import numpy as np

from msoaxon import constants, multi, synaptic, two

V0 = constants.V_REST_REF  # rest of the analyses and the golden traces [mV]
CHANNEL_FILE = "msoaxon.channels.nml"
TIME_STEP = 0.0005  # [ms]; the axon compartment's time constant is 4 us
# [mV]; from 1e16 on repr writes "e+16", and NeuroML's schema allows no "+"
MAX_REVERSAL = 1e15

# The parts of Na and of KLT's z that never inactivate: g m^4 (0.993 h +
# 0.007) and g w^4 (0.73 s + 0.27) are each two channels, with s = (z - 0.27)
# / 0.73, a Boltzmann with z's own time constant. At +1000 mV every
# Boltzmann is 0 to the last bit.
NA_FLOOR = constants.na_open(1.0, 0.0)
NA_REST = constants.na_open(1.0, 1.0) - NA_FLOOR
Z_FLOOR = constants.zinf(1000.0)


# the soma's axial resistivity with dendrites, as a share of multi.R_AXIAL:
# zero but for the simulators, which divide by it
SOMA_RA_SCALE = 1e-6


class Gate(NamedTuple):
    """A gate: its steady state (a Boltzmann above `floor`) and its tau."""

    name: str
    power: int
    inf: Callable
    tau: Callable
    floor: float = 0.0


_M = Gate("m", 4, constants.minf, constants.taum)
_H = Gate("h", 1, constants.hinf, constants.tauh)
_H_SCOTT = _H._replace(
    inf=functools.partial(constants.hinf, vhalf=-constants.NA_VHALF_SCOTT_2010)
)
_W = Gate("w", 4, constants.winf, constants.tauw)
_S = Gate("s", 1, constants.zinf, constants.tauz, Z_FLOOR)
# channel: (ion, gates)
CHANNELS = {
    "leak": ("non_specific", ()),
    "na_inactivating": ("na", (_M, _H)),
    "na_inactivating_scott": ("na", (_M, _H_SCOTT)),
    "na_persistent": ("na", (_M,)),
    "klt": ("k", (_W,)),
    "klt_inactivating": ("k", (_W, _S)),
    "kht": ("k", (Gate("p", 1, constants.pinf, constants.taup),)),
    "ih": ("non_specific", (Gate("a", 1, constants.ainf, constants.taua),)),
    "kv7": ("k", (Gate("u", 1, constants.uinf, constants.tauu),)),
}

# What the exporter does with the fields of the model's own classes. It
# raises for a field that is in neither of the first two and is not at its
# default: a setting that the package gains later is then refused, not left
# out of the files. A test fails until a new field is in one of the three.
EXPORTED = {
    "TwoCptParams": {
        *("gNa1", "gNa2", "gKLT1", "gKLT2", "gKHT", "gKHT2", "gM1", "gM2"),
        *("gh1", "gh2", "glk1", "glk2", "gC", "cap1", "cap2"),
        *("INa0_1", "INa0_2", "IKLT0_1", "IKLT0_2", "IKHT0", "IKHT0_2"),
        *("Ih0_1", "Ih0_2", "IM0_1", "IM0_2"),
        *("Vrest", "Elk", "VK", "EK", "Vh", "ENa"),
        *("z_rest", "na_vhalf1", "na_vhalf2"),
        "IappLoc",  # only checked: every exported input enters the soma
    },
    "Membrane": {
        *("morph", "g_na", "g_klt", "g_m", "na_vhalf", "vlk"),
        "key",  # its first entry is the resting potential, the files' start
        "y0_gates",  # only checked: NeuroML starts gates at steady state
        "fits",  # its own fields are checked, as GateFits's
    },
    "GateFits": {"e_h"},  # h's reversal; None is multi.V_H
    "Morphology": {
        *("key", "n", "sa", "cap", "g_kht", "g_h", "g_lk"),
        *("parent", "child", "g_ax", "labels"),
        "chain",  # only checked: axial_current then ignores the edges
    },
}
IRRELEVANT = {
    # The model's equations do not use them: get_params records what it built
    # gC, the leaks and the capacitances from, and the model runs on those.
    "TwoCptParams": {
        *("couple12", "couple21", "gTot1", "gTot2", "tau1", "tau2"),
    },
    # mso_axon compares it with morph.key, and caches use it
    "Membrane": {"morph_key"},
    "GateFits": set(),
    "Morphology": {
        # membrane() copies them into its own, which the model runs on
        *("g_na", "g_klt"),
        # the sparsity that the implicit solver takes its Jacobian to have
        "jac",
        # compartment numbers for callers; membrane() asks only whether there
        # are any, and protocols() takes its sites from DENDRITES
        *("lateral", "medial"),
        # which settings the arrays were built with, for membrane()
        "applied",
    },
}
# #246's and #248's gates are refused, and so are the presets that set them:
# CHANNELS has constants' default gates only
REFUSED = {  # field: why, for the message
    "TwoCptParams": {
        "ih_vhalf": "shifted gates",
        "ih_k": "another h slope",
        **dict.fromkeys(
            ("ih_tau_c", "ih_tau_a", "ih_tau_v", "ih_tau_w"),
            "another h time constant",
        ),
        "kht_vhalf": "shifted gates",
        "kht_k": "another KHT slope",
        "kht_power": "another KHT power",
        "kht_tau": "another KHT time constant",
        **dict.fromkeys(("ih_vhalf2", "ih_k2"), "another h curve in the axon"),
        "ih_two_gate": "two h gates",  # the subclass TwoGateParams's own
    },
    "Membrane": {
        "v_rest": "a rest that is not uniform",
        "na_act_vhalf": "shifted gates",
        "na_act_k": "shifted gates",
        "ih_vhalf": "shifted gates",
        "rate": "temperatures",
        "ih_rate": "temperatures and scaled time constants",
    },
    "GateFits": {
        "ih_k": "another h slope",
        "ih_tau": "another h time constant",
        "kht_vhalf": "shifted gates",
        "kht_k": "another KHT slope",
        "kht_power": "another KHT power",
        "kht_tau": "another KHT time constant",
        "two_gate": "two h gates",
        "ih_axon": "another h curve in the axon",
    },
    "Morphology": {},
}


def refuse_changed(x: object) -> None:
    """Raises ValueError for a changed field of x that is not exported.

    Args:
        x: A TwoCptParams, Membrane, Morphology or GateFits. A field that
            declares no default value counts as changed.
    """
    kind = next(  # TwoGateParams is checked as the TwoCptParams that it is
        c.__name__ for c in type(x).__mro__ if c.__name__ in EXPORTED
    )
    if isinstance(x, constants.GateFits):  # a NamedTuple
        defaults = {
            name: x._field_defaults.get(name, dataclasses.MISSING)
            for name in x._fields
        }
    else:
        defaults = {f.name: f.default for f in dataclasses.fields(x)}
    changed = []
    for name, default in defaults.items():
        value = getattr(x, name)
        same = (
            value is default
            if isinstance(value, np.ndarray)
            else bool(value == default)
        )
        if name not in EXPORTED[kind] | IRRELEVANT[kind] and not same:
            why = REFUSED[kind].get(name, "unknown to the exporter")
            changed.append(f"{name} ({why})")
    if changed:
        raise ValueError(
            f"not exported, and not at the default of {kind}: "
            + ", ".join(changed)
        )


class Protocol(NamedTuple):
    """A run, as the models take it: stimulus, times [ms] and amplitude."""

    stim: str
    start: float
    stop: float
    amp: float  # [pA] for "step", [nS] per EPSG otherwise
    nodes: tuple[int, int]  # where the two inputs enter, 1-indexed
    t_end: float


@dataclasses.dataclass(frozen=True)
class Variant:
    """One exported model: which one, its settings and its EPSG pairs.

    Attributes:
        family: "two", "multi" or "dendrites".
        pair: Amplitudes [nS per EPSG] of two coincident somatic pairs. The
            lower leaves the whole axon without a spike; the higher passes
            the models' criterion, 10 mV between axon and soma.
        knobs: Keywords of two.get_params or multi.membrane.
        node: The axon compartment of "two".
        v0: The resting potential [mV].
        bilateral: As pair, for one EPSG in each dendrite.
        setting: What the notes say about the setting, with a space ahead.
    """

    family: str
    pair: tuple[float, float]
    knobs: dict[str, Any] = dataclasses.field(default_factory=dict)
    node: int = 3
    v0: float = V0
    bilateral: tuple[float, float] = ()
    setting: str = ""

    @property
    def cell(self) -> str:
        """The cell's NeuroML id."""
        return {
            "two": "MSO_TwoCpt",
            "multi": "MSO_45Cpt",
            "dendrites": "MSO_45Cpt_dendrites",
        }[self.family]

    def membrane(self) -> multi.Membrane:
        """Returns multi's membrane (and, as its .morph, the morphology)."""
        morph = DENDRITES if self.family == "dendrites" else multi.LUMPED
        return multi.membrane(self.v0, morph=morph, **self.knobs)

    def params(self) -> two.TwoCptParams:
        """Returns two's parameters."""
        return two.get_params(
            self.v0, self.node, 1, "active-full", **self.knobs
        )

    def protocols(self) -> dict[str, Protocol]:
        """Returns the exported runs by name."""
        out = {
            "rest": Protocol("step", 5.0, 15.0, 0.0, (1, 1), 20.0),
            "step": Protocol("step", 5.0, 15.0, 1000.0, (1, 1), 20.0),
        }
        sites = (int(DENDRITES.lateral[2]), int(DENDRITES.medial[2]))
        for name, stim, nodes, amps in (
            ("pair", "EPSGpair", (1, 1), self.pair),
            ("bilateral", "EPSGbilateral", sites, self.bilateral),
        ):
            for side, amp in zip(("below", "above"), amps, strict=False):
                out[f"{name}_{side}"] = Protocol(
                    stim, 5.0, 5.0, amp, nodes, 15.0
                )
        return out


DENDRITES = multi.with_dendrites()
_GOLDWYN = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
_GOLDWYN_V0 = two.GOLDWYN_2019["v0"]
# two: the axon compartment's KLT swapped for M of the same maximal conductance
_TWO_M = {"klt_to_m": True}
_TWO_M_NOTE = (
    " Setting: axonal KLT-to-M substitution. It does not reproduce the "
    "deprivation scenario of msoaxon's scripts/kv7_deprivation.py, which also "
    "raises the capacitance and leak there."
)


def _jing_gm2() -> float:
    """Returns the AIS's M conductance of Jing et al. 2025's Table 1 [nS]."""
    spec = importlib.util.spec_from_file_location(
        "jing_deprivation",
        pathlib.Path(__file__).with_name("jing_deprivation.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GM2


def _kv7(density: float, source: str, other: str) -> dict[str, Any]:
    """Returns the knobs and the note of a deprivation variant of multi's.

    Jing et al. 2025's deprivation changes to the AIS (#85, #86).

    Args:
        density: M's maximal conductance density in the AIS [nS/um^2].
        source: Where it comes from, for the note.
        other: The other variant's ending and M, for the note.
    """
    ais = np.array(multi.LUMPED.labels) == "AIS"
    total = density * multi.LUMPED.sa[ais].sum()
    return {
        "knobs": {
            "ais_klt_scale": 0.0,
            "ais_m_density": density,
            "ais_cap_scale": 1.5,
            "ais_leak_scale": 1.5,
            "rebalance_rest": True,
        },
        "setting": (
            " Setting: Kv7 deprivation. In the axon initial segment (AIS), M "
            "replaces KLT, and the capacitance and leak are 1.5 times the "
            f"model's. M's maximal conductance is {total:.3g} nS in total "
            f"over the two AIS compartments, {density:.3g} nS/um2, {source} "
            f"The variant that ends in {other}. These are the deprivation "
            "changes of Jing et al. 2025 (doi:10.1007/s10827-025-00902-9) "
            "applied to msoaxon's cell, not a reproduction of their model, "
            "whose AIS is a much larger compartment (14.5 pF)."
        ),
    }


_M_KLT = float(constants.G_KLT[1])
_M_JING = float(
    _jing_gm2() / multi.LUMPED.sa[np.array(multi.LUMPED.labels) == "AIS"].sum()
)
_KV7_KLT = _kv7(
    _M_KLT,
    "the density of the KLT it replaces, as in msoaxon's "
    "scripts/kv7_deprivation.py. With so much M open at rest, the leak "
    "reversal that holds the AIS there is far above 0 mV; it follows from "
    "rebalancing the rest and is not a measured value.",
    f"jing_21.9nS has Jing et al.'s {_jing_gm2():g} nS instead",
)
_KV7_JING = _kv7(
    _M_JING,
    "the total being that of Jing et al. 2025's Table 1. It differs from "
    "msoaxon's scripts/kv7_deprivation.py, which gives M the density of the "
    "KLT it replaces.",
    f"klt_density has that density instead, {_M_KLT:g} nS/um2",
)
_SCOTT_TWO, _SCOTT_MULTI = two.SCOTT_2010_NA, multi.SCOTT_2010_NA
VARIANTS = {
    "two_node3": Variant("two", (45.0, 50.0)),
    "two_node5": Variant("two", (41.0, 46.0), node=5),
    "two_node3_goldwyn": Variant("two", (25.0, 28.0), _GOLDWYN, 3, _GOLDWYN_V0),
    "two_node5_goldwyn": Variant("two", (13.5, 15.0), _GOLDWYN, 5, _GOLDWYN_V0),
    "two_node3_scott_na": Variant("two", (50.0, 56.0), _SCOTT_TWO),
    "two_node5_scott_na": Variant("two", (45.0, 50.0), _SCOTT_TWO, 5),
    "two_node3_klt_to_m": Variant(
        "two", (44.0, 50.0), _TWO_M, setting=_TWO_M_NOTE
    ),
    "two_node5_klt_to_m": Variant(
        "two", (41.0, 46.0), _TWO_M, 5, setting=_TWO_M_NOTE
    ),
    "multi": Variant("multi", (43.0, 51.0)),
    "multi_scott_na": Variant("multi", (48.0, 58.0), _SCOTT_MULTI),
    "multi_kv7_deprivation_klt_density": Variant(
        "multi", (43.0, 51.0), **_KV7_KLT
    ),
    "multi_kv7_deprivation_jing_21.9nS": Variant(
        "multi", (43.0, 51.0), **_KV7_JING
    ),
    "dendrites": Variant("dendrites", (38.0, 45.0), bilateral=(53.0, 62.0)),
    "dendrites_scott_na": Variant(
        "dendrites", (44.0, 53.0), _SCOTT_MULTI, bilateral=(63.0, 77.0)
    ),
    "dendrites_kv7_deprivation_klt_density": Variant(
        "dendrites", (38.0, 45.0), bilateral=(53.0, 62.0), **_KV7_KLT
    ),
    "dendrites_kv7_deprivation_jing_21.9nS": Variant(
        "dendrites", (38.0, 45.0), bilateral=(53.0, 62.0), **_KV7_JING
    ),
}


@dataclasses.dataclass(frozen=True)
class Compartment:
    """One segment of the cell: a cylinder and its membrane.

    Attributes:
        region: The kind of compartment, "soma" or "node", say.
        parent: The segment it is attached to, 0-based; None for the soma.
        at: Where on the parent, from 0 to 1.
        length: [um].
        diameter: [um].
        cap: Specific capacitance [F/m^2], which is pF/um^2.
        ra: Axial resistivity [Ohm cm].
        channels: Channel name -> (density [nS/um^2], reversal [mV]).
    """

    region: str
    parent: int | None
    at: float
    length: float
    diameter: float
    cap: float
    ra: float
    channels: dict[str, tuple[float, float]]


def _na_channel(vhalf: float) -> str:
    """Returns the inactivating Na channel of a (negated) midpoint [mV]."""
    for name in ("na_inactivating", "na_inactivating_scott"):
        if CHANNELS[name][1][1].inf(-vhalf) == 0.5:
            return name
    raise ValueError(f"no channel with a Na inactivation midpoint of {-vhalf}")


def leak_reversal(part: str, glk: float, Elk: float, i0: float) -> float:
    """Returns the reversal with which the leak also carries -i0 [mV].

    glk (V - Elk) - i0 = glk (V - (Elk + i0 / glk)). A small leak puts it far
    from any ion's, which costs nothing: glk times it is i0 again, to the
    rounding of i0. A huge one moves it by less than a float resolves next to
    Elk, so the current is checked.

    Args:
        part: The compartment, for the message.
        glk: The leak conductance [nS].
        Elk: The model's leak reversal [mV].
        i0: The resting currents that get_params subtracts [pA].

    Raises:
        ValueError: If there is a current to carry and no leak, or one that
            cannot: so small that NeuroML cannot write the reversal, so large
            that the reversal loses the current, or negative, which rounding
            can leave (-1e-17 nS) of channel shares that add up to 1.
    """
    if i0 == 0:
        return Elk
    e_leak = Elk + i0 / glk if glk > 0 else math.inf
    if not (
        abs(e_leak) < MAX_REVERSAL
        and abs(glk * (e_leak - Elk) - i0) <= max(1e-6 * abs(i0), 1e-9)
    ):
        raise ValueError(
            f"the {part}'s leak of {glk} nS cannot carry the {i0} pA that "
            "its channels pass at rest"
        )
    return e_leak


def two_cell(P: two.TwoCptParams, node: int) -> list[Compartment]:
    """Returns the two-compartment cell.

    Two rewrites, exact in real arithmetic. get_params subtracts each
    current's value at rest; their sum is constant, so it moves into the
    leak's reversal: glk (V - Elk) - I0 = glk (V - (Elk + I0 / glk)). And the
    coupling conductance is the axial resistance between the centres of the
    two cylinders, which sets the resistivity.

    Raises:
        ValueError: For a setting that is not exported, input to the axon,
            or a leak that cannot carry the resting currents.
    """
    refuse_changed(P)
    if P.IappLoc != 1:
        raise ValueError("only input to the soma is exported")
    soma = {
        _na_channel(P.na_vhalf1): (P.gNa1 * NA_REST, P.ENa),
        "na_persistent": (P.gNa1 * NA_FLOOR, P.ENa),
        "klt": (P.gKLT1 * P.z_rest, P.EK),  # z is frozen at rest
        "kht": (P.gKHT, P.VK),
        "ih": (P.gh1, P.Vh),
        "kv7": (P.gM1, P.EK),
    }
    axon = {
        _na_channel(P.na_vhalf2): (P.gNa2 * NA_REST, P.ENa),
        "na_persistent": (P.gNa2 * NA_FLOOR, P.ENa),
        "klt": (P.gKLT2 * P.z_rest, P.EK),
        "kht": (P.gKHT2, P.VK),
        "ih": (P.gh2, P.Vh),
        "kv7": (P.gM2, P.EK),
    }
    rest1 = P.INa0_1 + P.IKLT0_1 + P.IKHT0 + P.Ih0_1 + P.IM0_1
    rest2 = P.INa0_2 + P.IKLT0_2 + P.IKHT0_2 + P.Ih0_2 + P.IM0_2
    soma["leak"] = (P.glk1, leak_reversal("soma", P.glk1, P.Elk, rest1))
    axon["leak"] = (P.glk2, leak_reversal("axon", P.glk2, P.Elk, rest2))
    half = [constants.L[i] / 2 / constants.XA[i] for i in (0, node - 1)]
    # 1 / (gC [nS] half [1/um]) is in GOhm um = 1e5 Ohm cm
    ra = 1e5 / (P.gC * sum(half))
    return [
        Compartment(
            region,
            parent,
            1.0,
            constants.L[i],
            2 * constants.R_CYL[i],
            cap / constants.SA[i],
            float(ra),
            {c: (g / constants.SA[i], e) for c, (g, e) in channels.items()},
        )
        for region, parent, i, cap, channels in (
            ("soma", None, 0, P.cap1, soma),
            ("axon", 0, node - 1, P.cap2, axon),
        )
    ]


def _check_start(mem: multi.Membrane) -> None:
    """Raises ValueError unless mem starts at the steady state, or the default.

    The default, None, is msoAxon.m's rounded gates. The files start at the
    steady state there too, and _notes says so.
    """
    if mem.y0_gates is None:
        return
    v = mem.key[0]
    steady = [
        constants.minf(v),
        constants.hinf(v, mem.na_vhalf),
        *(f(v) for f in (constants.pinf, constants.winf)),
        *(f(v) for f in (constants.zinf, constants.ainf)),
        *([] if mem.g_m is None else [constants.uinf(v)]),
    ]
    if not all(
        np.allclose(y0, inf, rtol=1e-12, atol=0)
        for y0, inf in zip(mem.y0_gates, steady, strict=True)
    ):
        raise ValueError("starting gates that are not at steady state")


def multi_cell(mem: multi.Membrane) -> list[Compartment]:
    """Returns the 45-compartment cell, or the dendritic one.

    The model couples each pair of neighbours by a conductance of its own,
    half a cylinder of each in series. Simulators do that too, but not where
    two branches leave one end of the soma, as the axon and the medial
    dendrite do: NEURON makes them share the soma's half. So with dendrites
    the soma has next to no resistance, and its children hold it instead.
    Their own next neighbours make up for that, and so on along each branch:
    every other compartment has the soma's half more than its own, the ones
    between that much less. Every pair then has the model's conductance,
    however a simulator joins the branches.

    Raises:
        ValueError: For a setting that is not exported (REFUSED, and any
            that the exporter does not know), starting gates other than
            the steady state's or the default's, a leak reversal that
            NeuroML cannot write, or a geometry whose edges are not its
            chain's, or whose lengths it cannot read or do not give the
            axial conductances.
    """
    for x in (mem, mem.fits, mem.morph):
        refuse_changed(x)
    morph = mem.morph
    _check_start(mem)
    for k in np.flatnonzero(~(np.abs(mem.vlk) < MAX_REVERSAL)):
        # rebalance_rest has already moved the resting currents into it
        raise ValueError(
            f"the leak of compartment {k + 1} ({morph.labels[k]}), "
            f"{morph.g_lk[k]} nS/um2, reverses at {mem.vlk[k]} mV, which "
            "cannot be written"
        )
    if morph.chain and not (
        np.array_equal(morph.parent, np.arange(morph.n - 1))
        and np.array_equal(morph.child, np.arange(1, morph.n))
    ):
        raise ValueError("the morphology is a chain, but its edges are not")
    n_d = morph.n - constants.N_CPT
    key = morph.key
    while key[0] == "ais":  # scaled AIS: the key holds the morphology's own
        key = key[1]
    if n_d and key[0] != "dendrites":
        raise ValueError(f"no dendrite lengths in the morphology's key {key}")
    length = np.r_[
        np.sqrt(morph.sa[0] / np.pi),  # as Constants.m and with_dendrites
        constants.L[1:],
        np.full(n_d, key[1] / key[3]) if n_d else [],
    ]
    diameter = morph.sa / (np.pi * length)
    half = length / 2 / (np.pi * diameter**2 / 4)  # [1/um]
    parent = dict(zip(morph.child.tolist(), morph.parent.tolist(), strict=True))
    ra = np.full(morph.n, multi.R_AXIAL)
    if n_d:
        ra[0] *= SOMA_RA_SCALE
        moved = (multi.R_AXIAL - ra[0]) * half[0]
        sign = {0: -1}
        for k in morph.child.tolist():  # parents come first
            sign[k] = -sign[parent[k]]
            ra[k] += sign[k] * moved / half[k]
    r = ra * half
    # the model's axial conductances are the cylinders' [S]
    axial = 1e-4 / (r[morph.parent] + r[morph.child])
    if not np.allclose(axial, morph.g_ax, rtol=1e-12, atol=0):
        raise ValueError("these lengths do not give the axial conductances")
    g_m = np.zeros(morph.n) if mem.g_m is None else mem.g_m
    e_h = multi.V_H if mem.fits.e_h is None else mem.fits.e_h
    cells = []
    for k, region in enumerate(morph.labels):
        channels = {
            "leak": (morph.g_lk[k], mem.vlk[k]),
            _na_channel(mem.na_vhalf[k]): (mem.g_na[k] * NA_REST, multi.V_NA),
            "na_persistent": (mem.g_na[k] * NA_FLOOR, multi.V_NA),
            "klt": (mem.g_klt[k] * Z_FLOOR, multi.V_K),
            "klt_inactivating": (mem.g_klt[k] * (1 - Z_FLOOR), multi.V_K),
            "kht": (morph.g_kht[k], multi.V_K),
            "ih": (morph.g_h[k], e_h),
            "kv7": (g_m[k], multi.V_K),
        }
        cells.append(
            Compartment(
                region.replace(" ", "_"),
                parent.get(k),
                0.0 if region == "lateral dendrite" and parent[k] == 0 else 1.0,
                length[k],
                diameter[k],
                morph.cap[k],
                float(ra[k]),
                channels,
            )
        )
    return cells


def _text(x: object) -> str:
    """Returns an operand's LEMS text; no unary minus, parsers differ on it."""
    if isinstance(x, _Traced):
        return x.text
    return repr(float(x)) if x >= 0 else f"(0 - {-float(x)!r})"


def _op(op: str, swap: bool = False) -> Callable:
    """Returns the method of _Traced that records `op`."""

    def method(a: object, b: object) -> "_Traced":
        a, b = (b, a) if swap else (a, b)
        return _Traced(f"({_text(a)} {op} {_text(b)})")

    return method


class _Traced:
    """A stand-in for V that records arithmetic as a LEMS expression.

    numpy's exp calls an object's method of that name, so the functions of
    msoaxon.constants run on it unchanged.
    """

    __add__, __radd__ = _op("+"), _op("+", swap=True)
    __sub__, __rsub__ = _op("-"), _op("-", swap=True)
    __mul__, __rmul__ = _op("*"), _op("*", swap=True)
    __truediv__, __rtruediv__ = _op("/"), _op("/", swap=True)

    def __init__(self, text: str) -> None:
        self.text = text

    def __neg__(self) -> "_Traced":
        return 0.0 - self

    def __pow__(self, n: int) -> "_Traced":
        if n != 2:
            raise NotImplementedError(f"power {n}")
        return self * self

    def exp(self) -> "_Traced":
        return _Traced(f"exp({self.text})")


def sigmoid(f: Callable, floor: float = 0.0) -> tuple[float, float]:
    """Reads the midpoint and scale [mV] of floor + (1 - floor) * Boltzmann."""
    a, b = (
        -np.log((1.0 - floor) / (f(v) - floor) - 1.0) for v in (-80.0, -40.0)
    )
    scale = 40.0 / (b - a)
    # the source has at most 4 significant decimals; drop the rounding error
    mid, scale = round(-80.0 - a * scale, 9), round(scale, 9)
    v = np.linspace(-120.0, 60.0, 181)
    fit = floor + (1 - floor) / (1 + np.exp(-(v - mid) / scale))
    if not np.allclose(f(v), fit, rtol=1e-12, atol=0):
        raise ValueError(f"{f} is not a Boltzmann")
    return float(mid), float(scale)


def _document(doc_id: str, body: str, notes: str) -> str:
    """Wraps body in a NeuroML 2.3.1 document."""
    ns = "http://www.neuroml.org/schema/neuroml2"
    xsd = (
        "https://raw.githubusercontent.com/NeuroML/NeuroML2/master/Schemas/"
        "NeuroML2/NeuroML_v2.3.1.xsd"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<neuroml xmlns="{ns}"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xsi:schemaLocation="{ns} {xsd}" id="{doc_id}">
<notes>{saxutils.escape(notes)}</notes>
{body}
</neuroml>
"""


def _gate(gate: Gate) -> str:
    """Returns a gate's NeuroML element."""
    mid, scale = sigmoid(gate.inf, gate.floor)
    where = f'midpoint="{mid!r} mV"'
    if gate.tau is not constants.tauu:
        return (
            f'  <gateHHtauInf id="{gate.name}" instances="{gate.power}">\n'
            f'    <timeCourse type="msoaxon_{gate.tau.__name__}"/>\n'
            f'    <steadyState type="HHSigmoidVariable" rate="1" {where} '
            f'scale="{scale!r} mV"/>\n  </gateHHtauInf>'
        )
    # M: the rates a and b behind uinf = a / (a + b) and tauu = 0.36 / (a +
    # b), which NeuroML has as a type, limit at the midpoint included
    rate = gate.inf(mid) / gate.tau(mid) * constants._U_TEMP
    return (
        f'  <gateHHrates id="{gate.name}" instances="{gate.power}">\n'
        f'    <q10Settings type="q10Fixed" '
        f'fixedQ10="{1 / constants._U_TEMP!r}"/>\n'
        + "".join(
            f'    <{way}Rate type="HHExpLinearRate" rate="{float(rate)!r} '
            f'per_ms" {where} scale="{k!r} mV"/>\n'
            for way, k in (("forward", scale), ("reverse", -scale))
        )
        + "  </gateHHrates>"
    )


def channels(used: list[str]) -> str:
    """Returns the channel file: ion channels and their time constants."""
    out, taus = [], {}
    for name in used:
        ion, gates = CHANNELS[name]
        # NEURON needs the ion here as well as on the densities
        species = "" if ion == "non_specific" else f' species="{ion}"'
        out.append(f'<ionChannelHH id="{name}"{species} conductance="1 nS">')
        out += [_gate(g) for g in gates]
        out.append("</ionChannelHH>")
        taus |= {g.tau.__name__: g.tau for g in gates}
    taus.pop("tauu", None)  # in its gate's rates
    for name, tau in taus.items():
        doc = tau.__doc__.splitlines()[0].rstrip(".")
        out.append(f"""<ComponentType name="msoaxon_{name}"
    extends="baseVoltageDepTime"
    description="{saxutils.escape(doc)}, at 35 C">
  <Constant name="MSEC" dimension="time" value="1 ms"/>
  <Constant name="MVOLT" dimension="voltage" value="1 mV"/>
  <Dynamics>
    <DerivedVariable name="V" dimension="none" value="v / MVOLT"/>
    <DerivedVariable name="t" exposure="t" dimension="time"
        value="{tau(_Traced("V")).text} * MSEC"/>
  </Dynamics>
</ComponentType>""")
    return _document(
        "msoaxon_channels",
        "\n".join(out),
        "Channels of the msoaxon models. The time constants "
        "are at 35 C and have no temperature dependence.",
    )


def cell(variant: Variant, cells: list[Compartment], v0: float) -> str:
    """Returns the cell file.

    Densities are given by region where every compartment of a region has
    the same membrane, else by compartment.

    Args:
        variant: What it is, for its name and notes.
        cells: From two_cell or multi_cell.
        v0: The voltage it starts from, the model's own rest [mV].
    """
    regions = [c.region for c in cells]
    names = [
        r if regions.count(r) == 1 else f"{r}_{k + 1}"
        for k, r in enumerate(regions)
    ]
    ends, segments, sections, members = [], [], [], {}
    for k, c in enumerate(cells):
        direction = {"lateral_dendrite": (-1, 0), "medial_dendrite": (1, 0)}
        x, y = (0.0, 0.0) if c.parent is None else ends[c.parent][int(c.at)]
        dx, dy = direction.get(c.region, (0, 1))
        far = (float(x + dx * c.length), float(y + dy * c.length))
        ends.append(((x, y), far))
        parent = (
            ""
            if c.parent is None
            else f'<parent segment="{c.parent}" fractionAlong="{c.at!r}"/>'
        )
        points = "".join(
            f'<{end} x="{px!r}" y="{py!r}" z="0" '
            f'diameter="{float(c.diameter)!r}"/>'
            for end, (px, py) in (("proximal", (x, y)), ("distal", far))
        )
        segments.append(
            f'<segment id="{k}" name="{names[k]}">{parent}{points}</segment>'
        )
        # sao864921383: a section, here of one compartment
        sections.append(
            f'<segmentGroup id="{names[k]}" neuroLexId="sao864921383">'
            '<property tag="numberInternalDivisions" value="1"/>'
            f'<member segment="{k}"/></segmentGroup>'
        )
        alike = all(
            (o.cap, o.ra, o.channels) == (c.cap, c.ra, c.channels)
            for o in cells
            if o.region == c.region
        )
        members.setdefault(c.region if alike else names[k], []).append(k)
    groups, dens, caps, axial = [], [], [], []
    for group, ks in members.items():
        # not the section's own group: jNeuroML's NEURON code cannot set
        # densities on a group that is itself a section
        groups.append(
            f'<segmentGroup id="{group}_group">'
            + "".join(f'<include segmentGroup="{names[k]}"/>' for k in ks)
            + "</segmentGroup>"
        )
        c = cells[ks[0]]
        dens += [
            f'<channelDensity id="{name}_{group}" ionChannel="{name}" '
            f'condDensity="{float(g * 1e3)!r} S_per_m2" '
            f'erev="{float(e)!r} mV" segmentGroup="{group}_group" '
            f'ion="{CHANNELS[name][0]}"/>'
            for name, (g, e) in c.channels.items()
            if g
        ]
        caps.append(
            f'<specificCapacitance value="{float(c.cap)!r} F_per_m2" '
            f'segmentGroup="{group}_group"/>'
        )
        axial.append(
            f'<resistivity value="{c.ra!r} ohm_cm" '
            f'segmentGroup="{group}_group"/>'
        )
    if len({c.ra for c in cells}) == 1:
        axial = [f'<resistivity value="{cells[0].ra!r} ohm_cm"/>']
    everything = "".join(f'<include segmentGroup="{n}"/>' for n in names)
    nl = "\n    "
    cell_id = variant.cell
    body = f"""<include href="{CHANNEL_FILE}"/>
<cell id="{cell_id}">
  <morphology id="morphology_{cell_id}">
    {nl.join(segments + sections + groups)}
    <segmentGroup id="all">{everything}</segmentGroup>
  </morphology>
  <biophysicalProperties id="biophysics_{cell_id}">
  <membraneProperties>
    {nl.join(dens)}
    <spikeThresh value="0 mV"/>
    {nl.join(caps)}
    <initMembPotential value="{float(v0)!r} mV"/>
  </membraneProperties>
  <intracellularProperties>
    {nl.join(axial)}
  </intracellularProperties>
  </biophysicalProperties>
</cell>"""
    return _document(cell_id, body, _notes(variant, cells[-1].ra, v0))


def _notes(variant: Variant, ra: float, v0: float) -> str:
    """Returns what a reader of the cell file has to know."""
    if variant.family == "two":
        what = (
            "Two-compartment MSO neuron: a soma and one axon compartment "
            f"(node {variant.node} of the 45-compartment model). The "
            f"resistivity, {ra:.4g} ohm cm, stands for the model's coupling "
            "conductance between the two segments. It is not a measured "
            "value of cytoplasm. The leak reversal potentials hold the "
            f"currents that flow at {v0} mV, so they are not "
            "measured values either."
        )
    else:
        what = (
            "45-compartment MSO neuron: a soma, two axon initial segment "
            "compartments and 21 internode and node pairs"
            + (
                ", with two dendrites of 5 compartments."
                if variant.family == "dendrites"
                else "."
            )
            + " Every compartment is a cylinder with the model's membrane "
            "area and length."
        )
        if variant.family == "dendrites":
            what += (
                " The axial resistivities carry the model's coupling between "
                "neighbours and are not measured values; the model itself "
                f"has {multi.R_AXIAL:g} ohm cm everywhere. Simulators differ "
                "in how branches that leave one end of the soma share its "
                "axial resistance, so here the soma has almost none, the "
                "compartments next to it hold it instead, and along each "
                "branch the resistivities are alternately above and below "
                "the model's, so that every pair of neighbours keeps the "
                "model's axial conductance."
            )
        if "rebalance_rest" in variant.knobs:
            what += (
                " The leak reversal potentials are set, compartment by "
                f"compartment, so that the cell rests at {v0} mV. "
                "Where the leak is small they lie far outside any ion's "
                "range, and they are not measured values."
            )
        else:
            what += (
                " NeuroML starts each gate at its steady state; the package "
                "starts this variant from rounded gates, so the two differ "
                "by up to 0.3 mV while they settle."
            )
    changed = variant.knobs | ({"v0": v0} if v0 != V0 else {})
    knobs = ", ".join(f"{k}={v}" for k, v in changed.items())
    return (
        f"{what}{variant.setting} Settings changed from the model's defaults: "
        f"{knobs or 'none'}. spikeThresh is a placeholder that NeuroML "
        "requires, not a way to detect spikes: the axon's spike need not "
        "reach it. The model reads a spike from the axon's voltage minus the "
        "soma's."
    )


def network(cell_id: str, name: str, p: Protocol) -> str:
    """Returns a network file: one cell and a protocol's inputs."""
    if p.amp == 0:
        inputs, sites = [], []
    elif p.stim == "step":
        sites = p.nodes[:1]
        inputs = [
            f'<pulseGenerator id="{name}_0" delay="{p.start!r} ms" '
            f'duration="{p.stop - p.start!r} ms" amplitude="{p.amp!r} pA"/>'
        ]
    else:
        sites = p.nodes
        rise, decay = synaptic.EPSG_TAU
        # NeuroML normalises the waveform to a peak of 1 itself; the model
        # divides by MATLAB's rounded EPSG_NORM, so its peak is 1.8 ppm above
        t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
        gbase = float(p.amp * synaptic.epsg_unitary(t_peak))
        # an id of its own: jNeuroML names NEURON's mod file after it
        syn = f"epsg_{name}"
        inputs = [
            f'<expTwoSynapse id="{syn}" gbase="{gbase!r} nS" erev="0 mV" '
            f'tauRise="{rise!r} ms" tauDecay="{decay!r} ms"/>',
            *(
                f'<timedSynapticInput id="{name}_{i}" synapse="{syn}" '
                f'spikeTarget="./{syn}"><spike id="0" time="{t!r} ms"/>'
                "</timedSynapticInput>"
                for i, t in enumerate((p.start, p.stop))
            ),
        ]
    lists = "\n".join(
        f'  <inputList id="list{i}" population="pop" component="{name}_{i}">'
        f'<input id="0" target="../pop/0/{cell_id}" segmentId="{node - 1}" '
        'fractionAlong="0.5" destination="synapses"/></inputList>'
        for i, node in enumerate(sites)
    )
    body = f"""<include href="{cell_id}.cell.nml"/>
{chr(10).join(inputs)}
<network id="net_{name}">
  <population id="pop" component="{cell_id}" type="populationList" size="1">
    <instance id="0"><location x="0" y="0" z="0"/></instance>
  </population>
{lists}
</network>"""
    return _document(f"{cell_id}_{name}", body, f"Protocol: {name}, {p}.")


def recorded(variant: Variant) -> list[int]:
    """Returns the compartments whose voltage the LEMS files save."""
    if variant.family == "two":
        return [1, 2]
    ends = [int(DENDRITES.lateral[-1]), int(DENDRITES.medial[-1])]
    return [1, 3, 5, 45] + (ends if variant.family == "dendrites" else [])


def simulation(variant: Variant, name: str, dt: float) -> str:
    """Returns the LEMS file that runs a network and saves the voltages."""
    cell_id = variant.cell
    columns = "\n".join(
        f'      <OutputColumn id="v{k}" quantity="pop/0/{cell_id}/{k - 1}/v"/>'
        for k in recorded(variant)
    )
    return f"""<Lems>
  <Target component="sim"/>
  <Include file="Cells.xml"/>
  <Include file="Networks.xml"/>
  <Include file="Simulation.xml"/>
  <Include file="{cell_id}_{name}.net.nml"/>
  <Simulation id="sim" length="{variant.protocols()[name].t_end!r} ms"
      step="{dt!r} ms" target="net_{name}">
    <OutputFile id="voltages" fileName="{name}.dat">
{columns}
    </OutputFile>
  </Simulation>
</Lems>
"""


def cell_files(
    variant: Variant, model: two.TwoCptParams | multi.Membrane
) -> dict[str, str]:
    """Returns the cell's and the channels' files, name -> text.

    Args:
        variant: What the model is, for names and notes.
        model: Its parameters or membrane, which every number comes from.
    """
    if isinstance(model, two.TwoCptParams):
        cells, v0 = two_cell(model, variant.node), model.Vrest
    else:
        cells, v0 = multi_cell(model), model.key[0]  # membrane()'s v0
    used = {n for c in cells for n, (g, _) in c.channels.items() if g}
    return {
        CHANNEL_FILE: channels([n for n in CHANNELS if n in used]),
        f"{variant.cell}.cell.nml": cell(variant, cells, v0),
    }


def export(
    out_dir: pathlib.Path, variant: Variant, dt: float = TIME_STEP
) -> None:
    """Writes one variant: its cell, channels and protocols.

    Args:
        out_dir: The variant's own folder; made if missing.
        variant: One of VARIANTS, or another with the same knobs.
        dt: The time step the LEMS files ask for [ms].
    """
    two_compartments = variant.family == "two"
    files = cell_files(
        variant, variant.params() if two_compartments else variant.membrane()
    )
    for name, protocol in variant.protocols().items():
        files[f"{variant.cell}_{name}.net.nml"] = network(
            variant.cell, name, protocol
        )
        files[f"LEMS_{name}.xml"] = simulation(variant, name, dt)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")


def run(argv: list[str] | None = None) -> None:
    """Runs the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=pathlib.Path, default="neuroml")
    ap.add_argument(
        "--variant", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
    args = ap.parse_args(argv)
    for name in args.variant:
        export(args.out_dir / name, VARIANTS[name])


if __name__ == "__main__":
    run()
