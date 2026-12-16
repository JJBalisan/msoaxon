"""Writes the two-compartment model as NeuroML 2 (#86).

The soma and the axon compartment become the two segments of one NeuroML
cell, at get_params's defaults ("active-full"). Every number is read from the
repo: the conductances from two.get_params, the geometry and the gates from
msoaxon.constants, whose own functions are traced into LEMS expressions.
PYTHON.md, "NeuroML export", says how the model maps onto NeuroML's types.

    uv run scripts/export_neuroml.py --out-dir neuroml
"""

import argparse
import dataclasses
import math
import pathlib
from collections.abc import Callable, Set
from xml.sax import saxutils

import numpy as np

from msoaxon import constants, synaptic, two

V0 = constants.V_REST_REF  # rest of the analyses and the golden traces [mV]
CELL = "MSO_TwoCpt"
CHANNEL_FILE = "msoaxon.channels.nml"
TIME_STEP = 0.0005  # [ms]; the axon compartment's time constant is 4 us
# [mV]; from 1e16 on repr writes "e+16", and NeuroML's schema allows no "+"
MAX_REVERSAL = 1e15

# channel: (reversal attribute of TwoCptParams, ion, gates), and a gate is
# (id, power, steady state, time constant)
_M = ("m", 4, constants.minf, constants.taum)
_H = ("h", 1, constants.hinf, constants.tauh)
CHANNELS = {
    "na_inactivating": ("ENa", "na", (_M, _H)),
    "na_persistent": ("ENa", "na", (_M,)),
    "klt": ("EK", "k", (("w", 4, constants.winf, constants.tauw),)),
    "kht": ("VK", "k", (("p", 1, constants.pinf, constants.taup),)),
    "ih": ("Vh", "non_specific", (("a", 1, constants.ainf, constants.taua),)),
}

# What cell() does with each field of TwoCptParams. A field that is in neither
# of the first two must be at its default, or cell() raises: a setting that
# the package gains later is then refused, not left out of the files. A test
# fails until a new field is in one of the three.
EXPORTED = {
    *("gNa1", "gNa2", "gKLT1", "gKLT2", "gKHT", "gh1", "gh2", "glk1", "glk2"),
    *("INa0_1", "INa0_2", "IKLT0_1", "IKLT0_2", "IKHT0", "Ih0_1", "Ih0_2"),
    *("gC", "cap1", "cap2", "z_rest"),
    *("Vrest", "Elk", "VK", "EK", "Vh", "ENa"),
    "IappLoc",  # only checked: every exported input enters the soma
}
# The model's equations do not use them: get_params records what it built gC,
# the leaks and the capacitances from, and the model runs on those.
IRRELEVANT = {"couple12", "couple21", "gTot1", "gTot2", "tau1", "tau2"}
REFUSED = {  # not mapped
    *("na_vhalf1", "na_vhalf2", "gM1", "gM2", "IM0_1", "IM0_2"),
    *("gKHT2", "IKHT0_2"),
}


def changed_fields(x: object, known: Set) -> list[str]:
    """Returns the fields of a dataclass that are not in known nor default.

    A field that declares no default value counts as changed.
    """
    out = []
    for f in dataclasses.fields(x):
        value = getattr(x, f.name)
        same = (
            value is f.default
            if isinstance(value, np.ndarray)
            else bool(value == f.default)
        )
        if f.name not in known and not same:
            out.append(f.name)
    return out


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


def sigmoid(f: Callable) -> tuple[float, float]:
    """Reads a Boltzmann's midpoint and scale [mV] off the function."""
    a, b = (-np.log(1.0 / f(v) - 1.0) for v in (-80.0, -40.0))
    scale = 40.0 / (b - a)
    # the source has at most 4 significant decimals; drop the rounding error
    mid, scale = round(-80.0 - a * scale, 9), round(scale, 9)
    v = np.linspace(-120.0, 60.0, 181)
    if not np.allclose(
        f(v), 1 / (1 + np.exp(-(v - mid) / scale)), rtol=1e-12, atol=0
    ):
        raise ValueError(f"{f.__name__} is not a Boltzmann")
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


def channels() -> str:
    """Returns the channel file: the ion channels and their time constants."""
    out, taus = [], {}
    for name, (_, ion, gates) in CHANNELS.items():
        # NEURON needs the ion here as well as on the densities
        species = "" if ion == "non_specific" else f' species="{ion}"'
        out.append(f'<ionChannelHH id="{name}"{species} conductance="1 nS">')
        for gate, power, inf, tau in gates:
            mid, scale = sigmoid(inf)
            taus[tau.__name__] = tau
            out.append(
                f'  <gateHHtauInf id="{gate}" instances="{power}">\n'
                f'    <timeCourse type="msoaxon_{tau.__name__}"/>\n'
                f'    <steadyState type="HHSigmoidVariable" rate="1" '
                f'midpoint="{mid!r} mV" scale="{scale!r} mV"/>\n'
                "  </gateHHtauInf>"
            )
        out.append("</ionChannelHH>")
    out.insert(0, '<ionChannelHH id="leak" conductance="1 nS"/>')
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
        "Channels of the msoaxon two-compartment model. The time constants "
        "are at 35 C and have no temperature dependence.",
    )


def cell(P: two.TwoCptParams, node: int) -> str:
    """Returns the cell file for get_params's default currents at a node.

    Raises:
        ValueError: If a field that is not exported is not at its default,
            the input enters the axon, or a leak cannot carry the resting
            currents.
    """
    if changed := changed_fields(P, EXPORTED | IRRELEVANT):
        raise ValueError(
            "only get_params's default currents are exported, and these "
            f"fields are not at their defaults: {', '.join(changed)}"
        )
    if P.IappLoc != 1:
        raise ValueError("only input to the soma is exported")
    na0 = constants.na_open(1.0, 0.0)  # the non-inactivating fraction
    na = (constants.na_open(1.0, 1.0) - na0, na0)
    # per segment: the conductances in CHANNELS' order [nS], the leak's, the
    # resting currents get_params subtracts [pA] and the capacitance [pF]
    soma = (P.gNa1 * na[0], P.gNa1 * na[1], P.gKLT1 * P.z_rest, P.gKHT, P.gh1)
    axon = (P.gNa2 * na[0], P.gNa2 * na[1], P.gKLT2 * P.z_rest, 0.0, P.gh2)
    i0_1 = P.INa0_1 + P.IKLT0_1 + P.IKHT0 + P.Ih0_1
    i0_2 = P.INa0_2 + P.IKLT0_2 + P.Ih0_2
    parts = (
        ("soma", 0, soma, P.glk1, i0_1, P.cap1),
        ("axon", node - 1, axon, P.glk2, i0_2, P.cap2),
    )
    segments, groups, dens, caps = [], [], [], []
    y = half = 0.0
    for k, (part, i, g_gated, glk, i0, cap) in enumerate(parts):
        area, diam = constants.SA[i], float(2 * constants.R_CYL[i])
        end = float(y + constants.L[i])
        half += constants.L[i] / 2 / constants.XA[i]  # [1/um]
        parent = '<parent segment="0"/>' if k else ""
        segments.append(
            f'<segment id="{k}" name="{part}">{parent}'
            f'<proximal x="0" y="{y!r}" z="0" diameter="{diam!r}"/>'
            f'<distal x="0" y="{end!r}" z="0" diameter="{diam!r}"/></segment>'
        )
        y = end
        # sao864921383: a section, here of one compartment
        groups.append(
            f'<segmentGroup id="{part}" neuroLexId="sao864921383">'
            '<property tag="numberInternalDivisions" value="1"/>'
            f'<member segment="{k}"/></segmentGroup>'
        )
        # the densities name this group: jNeuroML's NEURON code cannot set
        # them on a group that is itself a section
        groups.append(
            f'<segmentGroup id="{part}_group">'
            f'<include segmentGroup="{part}"/></segmentGroup>'
        )
        e_leak = leak_reversal(part, glk, P.Elk, i0)
        rows = [("leak", glk, e_leak, "non_specific")] if glk else []
        for (name, (e, ion, _)), g in zip(
            CHANNELS.items(), g_gated, strict=True
        ):
            if g:
                rows.append((name, g, getattr(P, e), ion))
        dens += [
            f'<channelDensity id="{name}_{part}" ionChannel="{name}" '
            f'condDensity="{float(g / area * 1e3)!r} S_per_m2" '
            f'erev="{float(e)!r} mV" segmentGroup="{part}_group" ion="{ion}"/>'
            for name, g, e, ion in rows
        ]
        caps.append(
            f'<specificCapacitance value="{float(cap / area)!r} F_per_m2" '
            f'segmentGroup="{part}_group"/>'
        )
    # 1 / (gC [nS] half [1/um]) is in GOhm um = 1e5 Ohm cm
    ra = float(1e5 / (P.gC * half))
    nl = "\n    "
    body = f"""<include href="{CHANNEL_FILE}"/>
<cell id="{CELL}">
  <morphology id="morphology_{CELL}">
    {nl.join(segments)}
    {nl.join(groups)}
    <segmentGroup id="all"><include segmentGroup="soma"/>
      <include segmentGroup="axon"/></segmentGroup>
  </morphology>
  <biophysicalProperties id="biophysics_{CELL}">
  <membraneProperties>
    {nl.join(dens)}
    <spikeThresh value="0 mV"/>
    {nl.join(caps)}
    <initMembPotential value="{float(P.Vrest)!r} mV"/>
  </membraneProperties>
  <intracellularProperties>
    <resistivity value="{ra!r} ohm_cm"/>
  </intracellularProperties>
  </biophysicalProperties>
</cell>"""
    return _document(
        CELL,
        body,
        f"Two-compartment MSO neuron: a soma and one axon compartment (node "
        f"{node} of the 45-compartment model). The resistivity, {ra:.4g} "
        "ohm cm, stands for the model's coupling conductance between the two "
        "segments. It is not a measured value of cytoplasm. The leak "
        f"reversal potentials hold the currents that flow at {P.Vrest} mV, so "
        "they are not measured values either. spikeThresh is a placeholder "
        "that NeuroML requires, not a way to detect spikes: at node 3 the "
        "axon's spike peaks near -19 mV. The model reads a spike from the "
        "axon's voltage minus the soma's.",
    )


def step_input(start: float, stop: float, amp: float) -> list[str]:
    """Returns two_cpt's "step" of amp [pA] as NeuroML inputs."""
    return [
        f'<pulseGenerator id="input0" delay="{start!r} ms" '
        f'duration="{stop - start!r} ms" amplitude="{amp!r} pA"/>'
    ]


def epsg_input(onsets: tuple[float, ...], amp: float) -> list[str]:
    """Returns one EPSG of amp [nS] per onset [ms]: two_cpt's "EPSGpair"."""
    rise, decay = synaptic.EPSG_TAU
    # NeuroML normalises the waveform to a peak of 1 itself; the model divides
    # by MATLAB's rounded EPSG_NORM, so its peak is 1.8 ppm above 1
    t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
    gbase = float(amp * synaptic.epsg_unitary(t_peak))
    # an id of its own: jNeuroML names NEURON's mod file after it
    syn = f"epsg_{amp:g}nS".replace(".", "_")
    return [
        f'<expTwoSynapse id="{syn}" gbase="{gbase!r} nS" erev="0 mV" '
        f'tauRise="{rise!r} ms" tauDecay="{decay!r} ms"/>',
        *(
            f'<timedSynapticInput id="input{i}" synapse="{syn}" '
            f'spikeTarget="./{syn}"><spike id="0" time="{t!r} ms"/>'
            "</timedSynapticInput>"
            for i, t in enumerate(onsets)
        ),
    ]


def network(name: str, inputs: list[str]) -> str:
    """Returns a network file: one cell, every input at its soma."""
    n = sum('id="input' in x for x in inputs)
    lists = "\n".join(
        f'  <inputList id="list{i}" population="pop" component="input{i}">'
        f'<input id="0" target="../pop/0/{CELL}" destination="synapses"/>'
        "</inputList>"
        for i in range(n)
    )
    body = f"""<include href="{CELL}.cell.nml"/>
{chr(10).join(inputs)}
<network id="net_{name}">
  <population id="pop" component="{CELL}" type="populationList" size="1">
    <instance id="0"><location x="0" y="0" z="0"/></instance>
  </population>
{lists}
</network>"""
    return _document(f"{CELL}_{name}", body, f"Protocol: {name}.")


def simulation(name: str, t_end: float, dt: float) -> str:
    """Returns the LEMS file that runs a network and saves both voltages."""
    path = f"pop/0/{CELL}"
    return f"""<Lems>
  <Target component="sim"/>
  <Include file="Cells.xml"/>
  <Include file="Networks.xml"/>
  <Include file="Simulation.xml"/>
  <Include file="{CELL}_{name}.net.nml"/>
  <Simulation id="sim" length="{t_end!r} ms" step="{dt!r} ms"
      target="net_{name}">
    <OutputFile id="voltages" fileName="{name}.dat">
      <OutputColumn id="soma" quantity="{path}/0/v"/>
      <OutputColumn id="axon" quantity="{path}/1/v"/>
    </OutputFile>
  </Simulation>
</Lems>
"""


def protocols() -> dict[str, tuple[list[str], float]]:
    """Returns the exported protocols: name -> (inputs, length [ms])."""
    # the pair's threshold: 47.76 nS per EPSG at node 3, 43.41 at node 5
    return {
        "rest": ([], 20.0),
        "step": (step_input(5.0, 15.0, 1000.0), 20.0),
        "epsg_pair_45nS": (epsg_input((5.0, 5.0), 45.0), 15.0),
        "epsg_pair_50nS": (epsg_input((5.0, 5.0), 50.0), 15.0),
    }


def export(out_dir: pathlib.Path, node: int = 3, dt: float = TIME_STEP) -> None:
    """Writes the model and its protocols.

    node 3 and 5 have a calibrated axonal Na density; dt is the time step
    [ms] the simulation files ask for.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    P = two.get_params(V0, node, 1, "active-full")
    files = {CHANNEL_FILE: channels(), f"{CELL}.cell.nml": cell(P, node)}
    for name, (inputs, t_end) in protocols().items():
        files[f"{CELL}_{name}.net.nml"] = network(name, inputs)
        files[f"LEMS_{name}.xml"] = simulation(name, t_end, dt)
    for name, text in files.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")


def run(argv: list[str] | None = None) -> None:
    """Runs the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=pathlib.Path, default="neuroml")
    ap.add_argument("--node", type=int, default=3, choices=(3, 5))
    args = ap.parse_args(argv)
    export(args.out_dir, node=args.node)


if __name__ == "__main__":
    run()
