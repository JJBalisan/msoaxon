"""The NeuroML export of the models (#86).

A reader of the written files against the models' own right-hand sides needs
nothing beyond the repo. The schema check, and the voltage traces of EDEN (a
simulator that shares no code with msoaxon) against msoaxon's runs, need the
`neuroml` dependency group:
uv run --group neuroml pytest tests/test_export_neuroml.py
"""

import collections
import dataclasses
import functools
import importlib.util
import inspect
import math
import os
import pathlib
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from typing import NamedTuple

import numpy as np
import pytest
from against_reference import multi_rates, two_rates
from scipy import sparse

from msoaxon import constants as C, multi, synaptic, two

NS = "{http://www.neuroml.org/schema/neuroml2}"
NA = "na_inactivating"
DENDRITES = multi.with_dendrites()
KV7 = {  # with M at the density of the KLT it replaces
    "ais_klt_scale": 0.0,
    "ais_m_density": 1.55,
    "ais_cap_scale": 1.5,
    "ais_leak_scale": 1.5,
    "rebalance_rest": True,
}
# Jing et al. 2025's 21.9 nS of M, in total over the two AIS compartments
KV7_JING = KV7 | {"ais_m_density": 21.9 / C.SA[1:3].sum()}


def two_model(node, v0=-68.0, **kw):
    """two_cpt's arguments for a variant, written apart from the exporter."""
    return {"node": node, "v0": v0, **kw}


def multi_model(morph=multi.LUMPED, **kw):
    """The membrane of a variant, likewise."""
    return multi.membrane(-68.0, morph=morph, **kw)


MODELS = {
    "two_node3": lambda: two_model(3),
    "two_node5": lambda: two_model(5),
    "two_node3_goldwyn": lambda: two_model(3, **two.GOLDWYN_2019),
    "two_node5_goldwyn": lambda: two_model(5, **two.GOLDWYN_2019),
    "two_node3_scott_na": lambda: two_model(3, soma_na_vhalf=-77.0),
    "two_node5_scott_na": lambda: two_model(5, soma_na_vhalf=-77.0),
    "two_node3_klt_to_m": lambda: two_model(3, klt_to_m=True),
    "two_node5_klt_to_m": lambda: two_model(5, klt_to_m=True),
    "multi": multi_model,
    "multi_scott_na": lambda: multi_model(**multi.SCOTT_2010_NA),
    "multi_kv7_deprivation_klt_density": lambda: multi_model(**KV7),
    "multi_kv7_deprivation_jing_21.9nS": lambda: multi_model(**KV7_JING),
    "dendrites": lambda: multi_model(DENDRITES),
    "dendrites_scott_na": lambda: multi_model(DENDRITES, **multi.SCOTT_2010_NA),
    "dendrites_kv7_deprivation_klt_density": lambda: multi_model(
        DENDRITES, **KV7
    ),
    "dendrites_kv7_deprivation_jing_21.9nS": lambda: multi_model(
        DENDRITES, **KV7_JING
    ),
}
# not in the deposit: every optional current of the two-compartment model
EXTRA = {
    "gM1": 3.0,
    "gM2": 21.9,
    "gKHT2": 150.0,
    "axon_cap_scale": 1.5,
    "axon_leak_scale": 1.5,
    "axon_na_vhalf": -77.0,
}


def value(text, unit):
    """The number of a NeuroML quantity, which must have the given unit."""
    number, found = text.split()
    assert found == unit
    return float(number)


def time_constants(doc):
    """The files' own ComponentTypes as functions, V [mV] to tau [ms].

    Nothing in them is taken for granted: their constants and their own
    conversion of the voltage are evaluated.
    """

    def tau(constants, variables, v):
        names = {"exp": math.exp, "v": v} | constants
        for name, text in variables:
            names[name] = eval(text, names)  # noqa: S307
        return names["t"]

    units = {"time": "ms", "voltage": "mV"}
    taus = {}
    for c in doc.iter(f"{NS}ComponentType"):
        assert c.get("extends") == "baseVoltageDepTime"
        assert [
            (k.get("name"), k.get("dimension")) for k in c.iter(f"{NS}Constant")
        ] == [("MSEC", "time"), ("MVOLT", "voltage")]
        constants = {
            k.get("name"): value(k.get("value"), units[k.get("dimension")])
            for k in c.iter(f"{NS}Constant")
        }
        variables = list(c.iter(f"{NS}DerivedVariable"))
        assert [
            (d.get("name"), d.get("dimension"), d.get("exposure"))
            for d in variables
        ] == [("V", "none", None), ("t", "time", "t")]
        # LEMS checks dimensions: a pure number in V, a time in t
        assert variables[0].get("value") == "v / MVOLT"
        assert variables[1].get("value").endswith(" * MSEC")
        taus[c.get("name")] = functools.partial(
            tau, constants, [(d.get("name"), d.get("value")) for d in variables]
        )
    return taus


def read_gates(folder):
    """Channel -> gate -> (power, inf(v), tau(v)), and channel -> ion."""
    doc = ET.parse(folder / "msoaxon.channels.nml").getroot()  # noqa: S314
    taus = time_constants(doc)

    def boltzmann(e):
        assert e.get("type") == "HHSigmoidVariable"
        assert e.get("rate") == "1"
        mid, scale = (value(e.get(k), "mV") for k in ("midpoint", "scale"))
        return lambda v: 1 / (1 + math.exp(-(v - mid) / scale))

    def explinear(e):
        assert e.get("type") == "HHExpLinearRate"
        rate = value(e.get("rate"), "per_ms")
        mid, scale = (value(e.get(k), "mV") for k in ("midpoint", "scale"))

        def f(v):
            x = (v - mid) / scale
            return rate * x / (1 - math.exp(-x)) if x else rate

        return f

    gates, ions = {}, {}
    for ch in doc.iter(f"{NS}ionChannelHH"):
        assert ch.get("conductance") == "1 nS"  # one channel's; LEMS needs it
        ions[ch.get("id")] = ch.get("species", "non_specific")
        mine = gates[ch.get("id")] = {}
        assert {e.tag for e in ch} <= {
            f"{NS}{kind}" for kind in ("notes", "gateHHtauInf", "gateHHrates")
        }
        for g in ch.iter(f"{NS}gateHHtauInf"):
            # nothing else, such as a Q10, changes the gate
            assert {e.tag for e in g} == {f"{NS}timeCourse", f"{NS}steadyState"}
            mine[g.get("id")] = (
                int(g.get("instances")),
                boltzmann(g.find(f"{NS}steadyState")),
                taus[g.find(f"{NS}timeCourse").get("type")],
            )
        for g in ch.iter(f"{NS}gateHHrates"):
            assert {e.tag for e in g} == {
                f"{NS}{kind}"
                for kind in ("q10Settings", "forwardRate", "reverseRate")
            }
            setting = g.find(f"{NS}q10Settings")
            assert setting.get("type") == "q10Fixed"
            q10 = float(setting.get("fixedQ10"))
            a = explinear(g.find(f"{NS}forwardRate"))
            b = explinear(g.find(f"{NS}reverseRate"))
            mine[g.get("id")] = (
                int(g.get("instances")),
                lambda v, a=a, b=b: a(v) / (a(v) + b(v)),
                lambda v, a=a, b=b, q10=q10: 1 / (a(v) + b(v)) / q10,
            )
    return gates, ions


class Segments(NamedTuple):
    """A cell file's segments, in order: index -> value."""

    groups: dict  # segment group -> its segments
    area: list  # [um^2]
    half: list  # axial resistance from the centre to either end [Ohm]
    joined: list  # (parent, where on it, segment)


def read_segments(cell):
    """Reads the segments, each a section of one cylinder."""
    groups = {}
    for g in cell.iter(f"{NS}segmentGroup"):
        groups[g.get("id")] = [
            int(m.get("segment")) for m in g.iter(f"{NS}member")
        ] + [
            k
            for i in g.iter(f"{NS}include")
            for k in groups[i.get("segmentGroup")]
        ]
    segments = list(cell.iter(f"{NS}segment"))
    assert [int(s.get("id")) for s in segments] == list(range(len(segments)))
    assert sorted(groups["all"]) == list(range(len(segments)))
    ra = np.full(len(segments), np.nan)
    for e in cell.iter(f"{NS}resistivity"):
        for k in groups[e.get("segmentGroup", "all")]:
            assert math.isnan(ra[k])  # each segment gets one
            ra[k] = value(e.get("value"), "ohm_cm")
    area, half, ends, joined = [], [], [], []
    for k, seg in enumerate(segments):
        near, far = (
            [float(seg.find(NS + e).get(c)) for c in "xyz"]
            for e in ("proximal", "distal")
        )
        (d,) = {
            float(seg.find(NS + e).get("diameter"))
            for e in ("proximal", "distal")
        }
        length = math.dist(near, far)
        area.append(math.pi * d * length)
        # 1 Ohm cm = 1e4 Ohm um
        half.append(ra[k] * 1e4 * (length / 2) / (math.pi * d**2 / 4))
        ends.append((near, far))
        parent = seg.find(f"{NS}parent")
        assert (parent is None) == (k == 0)
        if parent is not None:
            p, at = int(parent.get("segment")), parent.get("fractionAlong")
            assert near == ends[p][int(float(at))]
            joined.append((p, float(at), k))
    return Segments(groups, area, half, joined)


def eden_coupling(cell):
    """The conductances [nS] between segments under EDEN 0.2.3's rule.

    Eden.cpp sets inter_compartment_axial_resistance to the child's proximal
    half plus the parent's distal half, wherever the child is attached.
    Returned as a matrix G: the axial current out of segment i is G[i] @ V.
    """
    segments = read_segments(cell)
    out = np.zeros((len(segments.area),) * 2)
    for p, _, k in segments.joined:
        g = 1e9 / (segments.half[p] + segments.half[k])
        out[np.ix_([p, k], [p, k])] += [[g, -g], [-g, g]]
    return out


def neuron_coupling(cell):
    """As eden_coupling, under NEURON's rule.

    A section of one compartment has a node at its centre and a node without
    membrane at either end, half the section's resistance away. A child
    starts at the node it is connected to, 0, 0.5 or 1 on its parent, so its
    own start is that node and not a new one. The nodes without membrane
    carry no net current, which eliminates them.
    """
    segments = read_segments(cell)
    n = len(segments.area)
    node = {}  # (segment, 0 or 1) -> row
    start = {}  # segment -> the row of its 0 end

    def row(k, at):
        if at == 0.5:
            return k
        if at == 0 and k in start:
            return start[k]
        return node.setdefault((k, at), n + len(node))

    resistors = []
    for p, at, k in segments.joined:
        start[k] = row(p, at)
        resistors.append((start[k], k, segments.half[k]))
    for (k, _), end in node.items():
        resistors.append((k, end, segments.half[k]))
    full = np.zeros((n + len(node),) * 2)
    for i, j, ohm in resistors:
        g = 1e9 / ohm
        full[np.ix_([i, j], [i, j])] += [[g, -g], [-g, g]]
    a, b, c = full[:n, :n], full[:n, n:], full[n:, n:]
    return a - b @ np.linalg.solve(c, b.T)


def read_rhs(folder):
    """Returns the files' quiet right-hand side and their resting potential.

    The function takes V [mV] and gates (name -> one value per segment), and
    returns dV/dt and gate derivatives likewise, nan where a segment has no
    channel with that gate.
    """
    (path,) = folder.glob("*.cell.nml")
    cell = ET.parse(path).getroot()  # noqa: S314
    gates, ions = read_gates(folder)
    groups, area, *_ = read_segments(cell)
    axial = eden_coupling(cell)  # test_the_axial_coupling has NEURON's
    cap = np.full(len(area), np.nan)
    for c in cell.iter(f"{NS}specificCapacitance"):
        for k in groups[c.get("segmentGroup")]:
            assert math.isnan(cap[k])  # each segment gets one
            cap[k] = value(c.get("value"), "F_per_m2") * area[k]  # [pF]
    densities = [
        (
            k,
            d.get("ionChannel"),
            value(d.get("condDensity"), "S_per_m2") * area[k] * 1e-3,  # [nS]
            value(d.get("erev"), "mV"),
        )
        for d in cell.iter(f"{NS}channelDensity")
        for k in groups[d.get("segmentGroup")]
    ]
    for d in cell.iter(f"{NS}channelDensity"):  # NEURON refuses a mismatch
        assert d.get("ion") == ions[d.get("ionChannel")]
    (start,) = cell.iter(f"{NS}initMembPotential")  # of every segment
    assert start.get("segmentGroup") is None

    def rhs(v, held):
        current = axial @ v  # [pA]
        rates = {name: np.full(len(v), np.nan) for name in held}
        for k, channel, g, erev in densities:
            for name, (power, inf, tau) in gates[channel].items():
                g *= held[name][k] ** power  # noqa: PLW2901
                rate = (inf(v[k]) - held[name][k]) / tau(v[k])
                # channels that share a gate's name (Na's m, KLT's w) are one
                # channel of the model, split: their gates must be the same
                assert math.isnan(rates[name][k]) or rates[name][k] == rate
                rates[name][k] = rate
            current[k] += g * (v[k] - erev)
        return -current / cap, rates

    return rhs, value(start.get("value"), "mV")


def package_rhs(name):
    """The model's right-hand side in read_rhs's terms, its start and rest."""
    model = MODELS[name]()
    v0 = -68.0
    if name.startswith("two"):
        v0, node = model.pop("v0"), model.pop("node")
        model = two.get_params(v0, node, 1, "active-full", **model)
        return rhs_of(model), np.array(two.initial_state(model)), v0
    return rhs_of(model), multi.initial_state(model.morph, model, v0), v0


def rhs_of(model):
    """The right-hand side of a TwoCptParams or a Membrane, likewise."""
    if isinstance(model, two.TwoCptParams):
        P = model
        # the state: V1 V2 w1 h1 w2 m1 m2 h2 p1 a1 a2, then u1 u2
        where = {"w": (2, 4), "h": (3, 7), "m": (5, 6), "a": (9, 10)}
        if P.has_u:
            where["u"] = (11, 12)

        def rhs(x):
            d = two_rates(0.0, x, P, "none", None)
            held = {g: x[list(i)] for g, i in where.items()}
            rates = {g: np.take(d, i) for g, i in where.items()}
            p = [8, 13 if P.has_kht2 else 8]  # else the axon has no KHT
            held["p"], rates["p"] = x[p], np.take(d, p)
            return x[:2], held, d[:2], rates

        return rhs
    n, names = model.morph.n, "mhpwzau"[: model.blocks - 1]

    def rhs(x):
        d = multi_rates(0.0, x, "none", None, 1, (True,) * 6, model)
        v, *held = x.reshape(-1, n)
        dv, *rates = d.reshape(-1, n)
        held = dict(zip(names, held, strict=True))
        rates = dict(zip(names, rates, strict=True))
        # z = 0.27 + 0.73 s, constants.zinf
        held["s"] = (held.pop("z") - 0.27) / 0.73
        rates["s"] = rates.pop("z") / 0.73
        return v, held, dv, rates

    return rhs


@pytest.fixture
def ex(load_script):
    return load_script("export_neuroml")


def test_every_variant_is_tested(ex):
    assert list(ex.VARIANTS) == list(MODELS)


# with dendrites these were refused: a copy of the morphology hid the lengths
SCALED = {
    **{"klt_to_leak": "slope", "ih_density_scale": 2.0},
    **{"dendrite_kht_scale": 0.05, "soma_kht_density": 0.2},
    **{"ais_cap_scale": 1.5, "ais_leak_scale": 1.5, "rebalance_rest": True},
}


@pytest.mark.parametrize("name", [*MODELS, "two_extra", "dendrites_extra"])
def test_the_files_hold_the_right_hand_side(ex, tmp_path, monkeypatch, name):
    """Read back, the files give the model's _rhs at any state."""
    if name == "two_extra":
        monkeypatch.setitem(MODELS, name, lambda: two_model(3, **EXTRA))
        ex.export(tmp_path, ex.Variant("two", (), EXTRA))
    elif name == "dendrites_extra":
        monkeypatch.setitem(
            MODELS, name, lambda: multi_model(DENDRITES, **SCALED)
        )
        ex.export(tmp_path, ex.Variant("dendrites", (), SCALED))
    else:
        ex.run(["--out-dir", str(tmp_path), "--variant", name])
        tmp_path /= name
    written, v_init = read_rhs(tmp_path)
    model, start, v0 = package_rhs(name)
    assert v_init == v0
    v, held, _, _ = model(start)
    assert (v == v0).all()
    n = len(v)
    # a simulator starts every gate at its steady state, as the model does,
    # except multi's default, which starts at msoAxon.m's rounded values
    rounded = name in ("multi", "dendrites")
    _, rates = written(v, held)
    for r in rates.values():
        assert np.nanmax(np.abs(r), initial=0) < (np.inf if rounded else 1e-9)
    rng = np.random.default_rng(86)
    states = [
        np.r_[rng.uniform(-95, 40, n), rng.uniform(0, 1, len(start) - n)]
        for _ in range(20)
    ]
    for x in [start, *states]:
        v, held, dv, drift = model(x)
        got, rates = written(v, held)
        # atol: the sums cancel from ~1e6 mV/ms at the axon's 0.17 pF
        np.testing.assert_allclose(got, dv, rtol=1e-10, atol=1e-6)
        for gate, r in rates.items():
            has = np.isfinite(r)  # segments with a channel with the gate
            np.testing.assert_allclose(
                r[has], drift[gate][has], rtol=1e-9, atol=1e-9
            )


def test_the_inputs_are_the_models(ex):
    """Where, when and how much: the two EPSGs of a pair, and the step.

    NeuroML scales an expTwoSynapse by its own peak, not by EPSG_NORM.
    """
    p = ex.Protocol("EPSGbilateral", 5.0, 5.5, 50.0, (48, 53), 15.0)
    net = ET.fromstring(ex.network("cell", "x", p))  # noqa: S314
    (syn,) = net.iter(f"{NS}expTwoSynapse")
    assert value(syn.get("erev"), "mV") == 0.0
    rise, decay = (value(syn.get(k), "ms") for k in ("tauRise", "tauDecay"))

    def wave(t):
        return np.exp(-t / decay) - np.exp(-t / rise)

    # expTwoSynapse's definition, Synapses.xml
    peak = rise * decay / (decay - rise) * math.log(decay / rise)
    t = np.array([0.0, 0.01, 0.05, peak, 0.2, 0.5, 1.0, 3.0])
    got = value(syn.get("gbase"), "nS") * wave(t) / wave(peak)
    np.testing.assert_allclose(got, 50 * synaptic.epsg_unitary(t), rtol=1e-13)

    def placed(net):
        return {
            e.get("component"): int(e.find(f"{NS}input").get("segmentId"))
            for e in net.iter(f"{NS}inputList")
        }

    assert placed(net) == {"x_0": 47, "x_1": 52}
    times = {
        e.get("id"): value(e.find(f"{NS}spike").get("time"), "ms")
        for e in net.iter(f"{NS}timedSynapticInput")
    }
    assert times == {"x_0": 5.0, "x_1": 5.5}
    p = ex.Protocol("step", 5.0, 15.0, 1000.0, (1, 1), 20.0)
    net = ET.fromstring(ex.network("cell", "x", p))  # noqa: S314
    (pulse,) = net.iter(f"{NS}pulseGenerator")
    assert placed(net) == {"x_0": 0}
    assert value(pulse.get("delay"), "ms") == 5.0
    assert value(pulse.get("duration"), "ms") == 10.0
    assert value(pulse.get("amplitude"), "pA") == 1000.0


@pytest.mark.parametrize("rule", [eden_coupling, neuron_coupling])
@pytest.mark.parametrize("name", MODELS)
def test_the_axial_coupling_is_the_models(ex, tmp_path, name, rule):
    """Every pair of segments, neighbours or not, in either simulator."""
    ex.export(tmp_path, ex.VARIANTS[name])
    (path,) = tmp_path.glob("*.cell.nml")
    got = rule(ET.parse(path).getroot())  # noqa: S314
    model = MODELS[name]()
    if name.startswith("two"):
        v0, node = model.pop("v0"), model.pop("node")
        P = two.get_params(v0, node, 1, "active-full", **model)
        edges, g_ax = [(0, 1)], [P.gC]
    else:
        morph = model.morph
        edges = zip(morph.parent, morph.child, strict=True)
        g_ax = morph.g_ax * 1e9  # [S] to [nS]
    want = np.zeros_like(got)
    for (p, k), g in zip(edges, g_ax, strict=True):
        want[np.ix_([p, k], [p, k])] += [[g, -g], [-g, g]]
    # the soma of the dendritic cell keeps a millionth of its resistivity, so
    # in NEURON its axon and medial dendrite still share that much
    scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    np.testing.assert_allclose(got / scale, want / scale, rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    ("ending", "total", "reversal"),
    [
        ("klt_density", 1.55 * C.SA[1:3].sum(), 292.50),
        ("jing_21.9nS", 21.9, -201.42),
    ],
)
@pytest.mark.parametrize("family", ["multi", "dendrites"])
def test_the_deprived_ais(ex, tmp_path, family, ending, total, reversal):
    """The AIS's values against the default's and the rebalanced leak."""

    def ais(variant):
        ex.export(tmp_path / variant, ex.VARIANTS[variant])
        (path,) = (tmp_path / variant).glob("*.cell.nml")
        cell = ET.parse(path).getroot()  # noqa: S314
        groups, area, *_ = read_segments(cell)
        both = []
        for k in (1, 2):
            (cap,) = (
                value(c.get("value"), "F_per_m2")
                for c in cell.iter(f"{NS}specificCapacitance")
                if k in groups[c.get("segmentGroup")]
            )
            density = {
                d.get("ionChannel"): (
                    value(d.get("condDensity"), "S_per_m2"),
                    value(d.get("erev"), "mV"),
                )
                for d in cell.iter(f"{NS}channelDensity")
                if k in groups[d.get("segmentGroup")]
            }
            both.append((cap, density))
        assert both[0] == both[1]
        return *both[0], area[1] + area[2]

    cap, density, area = ais(f"{family}_kv7_deprivation_{ending}")
    cap0, density0, _ = ais(family)
    assert cap == pytest.approx(1.5 * cap0, rel=1e-12)
    assert density["leak"][0] == pytest.approx(
        1.5 * density0["leak"][0], rel=1e-12
    )
    m, erev = density["kv7"]
    assert m * 1e-3 * area == pytest.approx(total, rel=1e-12)  # [nS] in total
    assert erev == multi.V_K
    assert not {"klt", "klt_inactivating"} & density.keys()
    vlk = MODELS[f"{family}_kv7_deprivation_{ending}"]().vlk
    assert density["leak"][1] == vlk[1] == vlk[2]
    assert vlk[1] == pytest.approx(reversal, abs=0.01)


def test_what_has_no_mapping_is_refused(ex):
    for kw, why in (
        ({"temperature": 25.0}, "temperatures"),
        ({"na_act_vhalf": -50.0}, "shifted gates"),
        ({"soma_na_vhalf": -70.0}, "no channel"),
        ({"rebalance_rest": True, "axon_rest": -66.0}, "not uniform"),
    ):
        with pytest.raises(ValueError, match=why):
            ex.multi_cell(multi.membrane(-68.0, **kw))
    for f in (C.zinf, C.tauw):  # zinf has a floor, given to Gate apart
        with pytest.raises(ValueError, match="not a Boltzmann"):
            ex.sigmoid(f)


TWO_GATES = C.TwoGateH(  # near Khurana et al. 2011's
    0.65,
    C.HTau(1e4, 7.4, -60.0, 0.8, 65.0, -56.0, 23.0),
    C.HTau(1e6, 56.0, -59.0, 0.8, 0.24, 68.0, 16.0),
)
# Every argument of get_params and of membrane, with keywords that change it
# from its default, and others where it needs them to matter.
TWO_SETTINGS = {
    "v0": -60.0,
    "node": 5,
    "input_node": 2,
    "model_type": "passive",
    "r1": 8.5,
    "tau_est": 0.34,
    "gC": 30.0,
    "couple12": 0.8,
    "couple21": 0.3,
    "area_ratio": 0.01,
    "klt1": 0.4,
    "klt2": 0.4,
    "h1": 0.2,
    "h2": 0.2,
    "na1": 0.01,
    "gNa2": 500.0,
    "gKHT": 100.0,
    "soma_na_vhalf": -70.0,
    "axon_na_vhalf": -77.0,
    "klt_to_leak": "slope",
    "gM1": 3.0,
    "gM2": 3.0,
    "klt_to_m": True,
    "axon_cap_scale": 1.5,
    "axon_leak_scale": 1.5,
    "soma_klt_to_m": True,
    "gKHT2": 150.0,
    "ih_vhalf": -60.0,
    "ih_slope": 7.5,
    "ih_tau_fit": C.IH_TAU_VENTRAL_BAUMANN_2013,
    "kht_vhalf": -44.9,
    "kht_slope": 30.0,
    "kht_power": 2,
    "kht_tau": 0.8,
    "gh": 70.17,
    "ih_two_gate": TWO_GATES,
    "ih_reversal": -38.0,
    "ih_axon_curve": C.IH_AXON_KO_2016,
}
MULTI_SETTINGS = {
    "v0": {"v0": -60.0},
    "soma_klt_scale": {"soma_klt_scale": 2.0},
    "ais_klt_scale": {"ais_klt_scale": 0.5},
    "soma_na_vhalf": {"soma_na_vhalf": -70.0},
    "rebalance_rest": {"rebalance_rest": True},
    "morph": {"morph": multi.with_dendrites(length=150.0, n_seg=3)},
    "dendrite_klt_scale": {"dendrite_klt_scale": 2.0},
    "klt_to_leak": {"klt_to_leak": "slope"},
    "axon_rest": {"axon_rest": -66.0, "rebalance_rest": True},
    "ih_density_scale": {"ih_density_scale": 2.0},
    "ih_vhalf": {"ih_vhalf": -70.0},
    "ih_tau_scale": {"ih_tau_scale": 2.0},
    "na_act_vhalf": {"na_act_vhalf": -50.0},
    "na_act_slope": {"na_act_slope": 10.0},
    "dendrite_kht_scale": {"dendrite_kht_scale": 0.05},
    "temperature": {"temperature": 25.0},
    "q10": {"q10": 2.0, "temperature": 25.0},
    "q10_conductance": {"q10_conductance": 1.5, "temperature": 25.0},
    "soma_m_density": {"soma_m_density": 0.01},
    "ais_m_density": {"ais_m_density": 1.0},
    "node_m_density": {"node_m_density": 1.0},
    "ais_cap_scale": {"ais_cap_scale": 1.5},
    "ais_leak_scale": {"ais_leak_scale": 1.5},
    "ih_slope": {"ih_slope": 7.5},
    "ih_tau_fit": {"ih_tau_fit": C.IH_TAU_VENTRAL_BAUMANN_2013},
    "kht_vhalf": {"kht_vhalf": -44.9},
    "kht_slope": {"kht_slope": 30.0},
    "kht_power": {"kht_power": 2},
    "kht_tau": {"kht_tau": 0.8},
    "soma_kht_density": {"soma_kht_density": 0.2},
    "ih_two_gate": {"ih_two_gate": TWO_GATES},
    "ih_reversal": {"ih_reversal": -38.0, "rebalance_rest": True},
    "ih_axon_curve": {"ih_axon_curve": C.IH_AXON_KO_2016},
}


def field_names(cls):
    if cls is C.GateFits:  # a NamedTuple
        return list(cls._fields)
    return [f.name for f in dataclasses.fields(cls)]


def test_the_exporter_knows_every_field_and_setting(ex):
    """Fails when a model gains one, until the exporter deals with it.

    Map a new field in the exporter and add it to EXPORTED, or add it to
    REFUSED (or IRRELEVANT); give a new setting a value in TWO_SETTINGS or
    MULTI_SETTINGS. The tests below check what is then written.
    """
    told, has = {}, {}
    for kind, cls in (
        ("TwoCptParams", two.TwoGateParams),  # its subclass, with more fields
        ("Membrane", multi.Membrane),
        ("Morphology", multi.Morphology),
        ("GateFits", C.GateFits),
    ):
        told[kind] = {*ex.EXPORTED[kind], *ex.IRRELEVANT[kind]}
        told[kind] |= set(ex.REFUSED[kind])
        has[kind] = set(field_names(cls))
    for settings, build in (
        (TWO_SETTINGS, two.get_params),
        (MULTI_SETTINGS, multi.membrane),
    ):
        told[build.__name__] = set(settings)
        has[build.__name__] = set(inspect.signature(build).parameters)
    untold = {k: told[k] ^ has[k] for k in has if told[k] != has[k]}
    assert untold == {}


def test_a_gate_field_without_a_default_counts_as_changed(ex, monkeypatch):
    """_field_defaults does not name such a field of a NamedTuple."""
    later = collections.namedtuple(
        "GateFits", ("new", *C.GateFits._fields), defaults=C.GATE_FITS
    )
    monkeypatch.setattr(C, "GateFits", later)
    with pytest.raises(ValueError, match=r": new \(unknown to the exporter\)$"):
        ex.refuse_changed(later(0.0))


def is_refused(ex, folder, model, node=3):
    """Whether the cell is refused; if not, its files must give the _rhs.

    And the model's initial voltage, which is not in the _rhs.
    """
    if isinstance(model, two.TwoCptParams):
        family, n, start = "two", 2, two.initial_state(model)
    else:
        n = model.morph.n
        family = "dendrites" if n > 45 else "multi"
        start = multi.initial_state(model.morph, model, model.key[0])
    try:
        files = ex.cell_files(ex.Variant(family, (), node=node), model)
    except ValueError:
        return True
    for old in folder.iterdir():
        old.unlink()
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    written, v_init = read_rhs(folder)
    assert (start[:n] == v_init).all()
    of_the_model = rhs_of(model)
    rng = np.random.default_rng(86)
    for _ in range(3):
        v, held, dv, drift = of_the_model(
            np.r_[rng.uniform(-95, 40, n), rng.uniform(0, 1, len(start) - n)]
        )
        got, rates = written(v, held)
        np.testing.assert_allclose(got, dv, rtol=1e-10, atol=1e-6)
        for gate, r in rates.items():
            has = np.isfinite(r)
            np.testing.assert_allclose(
                r[has], drift[gate][has], rtol=1e-9, atol=1e-9
            )
    return False


def test_no_field_of_two_is_left_out_in_silence(ex, tmp_path):
    """Change one field at a time: the files follow, or it is refused."""
    P = two.get_params(-68.0, 3, 1, "active-full", **EXTRA)
    P = two.TwoGateParams(**vars(P))  # with one gate still: the same model
    assert not is_refused(ex, tmp_path, P)
    refused = set()
    for name in field_names(two.TwoGateParams):
        x = getattr(P, name)
        new = TWO_GATES if name == "ih_two_gate" else x * 1.01 + 0.1
        if is_refused(ex, tmp_path, dataclasses.replace(P, **{name: new})):
            refused.add(name)
    # only two midpoints have a channel
    assert refused == {
        *("na_vhalf1", "na_vhalf2", "IappLoc"),
        *ex.REFUSED["TwoCptParams"],
    }


def test_no_setting_of_two_is_left_out_in_silence(ex, tmp_path):
    plain = {"v0": -68.0, "node": 3, "input_node": 1}
    plain |= {"model_type": "active-full"}
    refused = set()
    for name, changed in TWO_SETTINGS.items():
        kw = plain | {name: changed}
        if is_refused(ex, tmp_path, two.get_params(**kw), kw["node"]):
            refused.add(name)
    assert refused == {
        *("soma_na_vhalf", "input_node"),  # input to the soma only
        *("ih_vhalf", "ih_slope", "ih_tau_fit", "ih_two_gate"),
        "ih_axon_curve",
        *("kht_vhalf", "kht_slope", "kht_power", "kht_tau"),
    }


# the whole-cell presets change gates that the channel file does not have
PRESETS = {
    "BAUMANN_2013_VENTRAL_H": "ih",
    "KHURANA_2012_H": "ih",
    "KHURANA_2011_H": "ih",
    "KO_2016_H": "ih",
    "NABEL_2019_KHT": "kht",
}


@pytest.mark.parametrize("name", PRESETS)
def test_the_whole_cell_presets_are_refused(ex, name):
    P = two.get_params(-68.0, 3, 1, "active-full", **getattr(two, name))
    why = rf"\b{PRESETS[name]}_vhalf .shifted gates"
    with pytest.raises(ValueError, match=why):
        ex.two_cell(P, 3)
    with pytest.raises(ValueError, match=why):
        ex.multi_cell(multi_model(**getattr(multi, name)))


NO_LEAK = {
    "soma": {"h1": 1.0, "klt1": 0.0, "na1": 0.0, "gKHT": 0.0},
    "axon": {"klt2": 1.0, "h2": 0.0, "gNa2": 0.0},
}


@pytest.mark.parametrize("part", NO_LEAK)
def test_a_cell_without_a_leak(ex, tmp_path, part):
    """The leak carries the resting currents: without one, only if they are 0.

    They are at h's reversal in the soma, and at K's in the axon.
    """

    def params(v0, **kw):
        return two.get_params(v0, 3, 1, "active-full", **NO_LEAK[part] | kw)

    P = params(-68.0)
    assert {"soma": P.glk1, "axon": P.glk2}[part] == 0.0
    with pytest.raises(ValueError, match=f"the {part}'s leak of 0.0 nS"):
        ex.two_cell(P, 3)
    balanced = params({"soma": -35.0, "axon": -90.0}[part])
    assert not is_refused(ex, tmp_path, balanced)
    cell = ET.parse(tmp_path / "MSO_TwoCpt.cell.nml")  # noqa: S314
    names = {d.get("id") for d in cell.iter(f"{NS}channelDensity")}
    assert {"leak_soma", "leak_axon"} - names == {f"leak_{part}"}
    # a small leak is exact, but not one that only rounding leaves
    h, klt = ("h1", "klt1") if part == "soma" else ("h2", "klt2")
    small = params(-68.0, **{h: 0.3, klt: 0.699999})
    assert not is_refused(ex, tmp_path, small)
    rounding = params(-68.0, **{h: 0.3, klt: 0.6999999999999998})
    with pytest.raises(ValueError, match=f"the {part}'s leak of .*e-1"):
        ex.two_cell(rounding, 3)


def test_the_leak_carries_the_resting_current(load_script):
    """The reversal gives the current back, or the leak is refused."""
    leak = load_script("export_neuroml").leak_reversal
    for glk in (1e-13, 1e-3, 20.0, 1e6):
        assert glk * (leak("axon", glk, -68.0, -1.8) + 68.0) == pytest.approx(
            -1.8, rel=1e-6
        )
    assert leak("axon", 20.0, -68.0, 1e-13) == pytest.approx(-68.0)  # rounding
    # lost next to Elk, past what NeuroML can write, negative by rounding
    for glk, Elk, i0 in (
        (1.9e16, -68.0, -1.8),
        (1.0, -68.0, -1e15 + 30),
        (-5.6e-17, -64.25, 0.01),
    ):
        with pytest.raises(ValueError, match="the axon's leak of"):
            leak("axon", glk, Elk, i0)


def nudged(x):
    """A field, changed; None where a change alone would make no sense."""
    if isinstance(x, tuple):
        ys = [nudged(y) if nudged(y) is not None else y for y in x]
        return getattr(x, "_make", tuple)(ys)
    if isinstance(x, (bool, str)):
        return not x if isinstance(x, bool) else f"{x}, changed"
    if isinstance(x, sparse.csc_matrix):
        return x * 0
    if isinstance(x, float) or (
        isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating)
    ):
        return x * 1.01 + 0.01
    return None


def test_no_field_of_multi_is_left_out_in_silence(ex, tmp_path):
    """As for two, on the dendritic cell with every current on.

    And one field of Membrane.fits at a time.
    """
    mem = multi_model(DENDRITES, soma_m_density=0.01, node_m_density=1.0, **KV7)
    refused, left = set(), set()
    for x in (mem, mem.morph):
        for name in field_names(type(x)):
            new = nudged(getattr(x, name))
            if name == "v_rest":  # None for a rest that is uniform
                new = np.linspace(-68.0, -66.0, mem.morph.n)
            if name in ("lateral", "medial"):
                new = getattr(x, name)[::-1]
            if new is None:
                left.add(name)
                continue
            changed = dataclasses.replace(x, **{name: new})
            if x is mem.morph:
                changed = dataclasses.replace(mem, morph=changed)
            if is_refused(ex, tmp_path, changed):
                refused.add(name)
    nones = {"two_gate": TWO_GATES, "e_h": -38.0, "ih_axon": C.IH_AXON_KO_2016}
    for name in field_names(C.GateFits):
        new = nones.get(name)
        fits = mem.fits._replace(
            **{name: new or nudged(getattr(mem.fits, name))}
        )
        if is_refused(ex, tmp_path, dataclasses.replace(mem, fits=fits)):
            refused.add(f"fits.{name}")
    assert refused == {
        *ex.REFUSED["Membrane"],
        "fits",
        *(f"fits.{name}" for name in ex.REFUSED["GateFits"]),
        "na_vhalf",  # only two midpoints
        *("sa", "g_ax", "key"),  # the cylinders no longer give g_ax
        *("y0_gates", "chain"),
    }
    # morph's fields are changed one by one; the others are its structure,
    # which test_the_axial_coupling_is_the_models compares
    assert left == {"morph", "n", "parent", "child"}


def test_a_chain_is_exported_only_along_its_edges(ex, tmp_path):
    """Morphology.chain makes axial_current ignore parent and child."""
    mem = multi_model()
    for morph, refused in (
        (dataclasses.replace(mem.morph, chain=False), False),  # the same
        (dataclasses.replace(DENDRITES, chain=True), True),
        (dataclasses.replace(mem.morph, parent=mem.morph.parent[::-1]), True),
    ):
        mem = multi_model(morph)
        assert is_refused(ex, tmp_path, mem) == refused
    with pytest.raises(ValueError, match="its edges are not"):
        ex.multi_cell(multi_model(dataclasses.replace(DENDRITES, chain=True)))


@pytest.mark.parametrize("morph", [multi.LUMPED, DENDRITES])
def test_a_leak_too_small_for_its_reversal(ex, tmp_path, morph):
    """rebalance_rest puts the resting currents into it, as for two."""
    kw = KV7 | {"ais_leak_scale": 1e-6}
    assert not is_refused(ex, tmp_path, multi_model(morph, **kw))
    with pytest.raises(ValueError, match=r"leak of compartment 2 \(AIS\)"):
        ex.multi_cell(multi_model(morph, **kw | {"ais_leak_scale": 1e-16}))
    # no leak in the AIS: without a rebalanced rest there is nothing to carry
    g_lk = np.where(np.isin(morph.labels, "AIS"), 0.0, morph.g_lk)
    none = dataclasses.replace(morph, g_lk=g_lk)
    assert not is_refused(ex, tmp_path, multi_model(none))
    vlk = np.where(g_lk, -68.0, np.inf)
    mem = dataclasses.replace(multi_model(none), vlk=vlk)
    with pytest.raises(ValueError, match=r"leak of compartment 2 \(AIS\)"):
        ex.multi_cell(mem)


@pytest.mark.parametrize("family", ["multi", "dendrites"])
def test_no_setting_of_multi_is_left_out_in_silence(ex, tmp_path, family):
    dendrites = family == "dendrites"
    morph = DENDRITES if dendrites else multi.LUMPED
    refused = set()
    for name, kw in MULTI_SETTINGS.items():
        if name.startswith("dendrite_") and not dendrites:
            continue  # membrane() itself refuses them
        mem = multi.membrane(**{"v0": -68.0, "morph": morph} | kw)
        if is_refused(ex, tmp_path, mem):
            refused.add(name)
    assert refused == {
        *("soma_na_vhalf", "axon_rest", "ih_vhalf", "ih_tau_scale"),
        *("na_act_vhalf", "na_act_slope", "ih_slope", "ih_tau_fit"),
        *("ih_two_gate", "kht_vhalf", "kht_slope", "kht_power", "kht_tau"),
        "ih_axon_curve",
        *("temperature", "q10", "q10_conductance"),
    }


def test_a_field_the_exporter_does_not_know_is_refused(ex):
    """As #246's h curve would be: at its default it is let through."""
    # the name of a class is how the exporter finds its fields
    Later = dataclasses.make_dataclass(
        "TwoCptParams",
        [("new_k", float, 0.1), ("new_fit", tuple, (79.0, 417.0))],
        bases=(two.TwoCptParams,),
        frozen=True,
        eq=False,
    )
    P = Later(**vars(two.get_params(-68.0, 3, 1, "active-full")))
    ex.two_cell(P, 3)
    for name, changed in (("new_k", 0.095), ("new_fit", (65.0, 292.0))):
        with pytest.raises(ValueError, match=f"{name} .unknown to the exp"):
            ex.two_cell(dataclasses.replace(P, **{name: changed}), 3)
    for cls in (multi.Membrane, multi.Morphology):
        Later = dataclasses.make_dataclass(
            cls.__name__,
            [("new", tuple, (0.1, (79.0, 417.0)))],
            bases=(cls,),
            frozen=True,
            eq=False,
        )
        for value, why in (
            ((0.1, (79.0, 417.0)), None),
            ((0.1, (65.0, 292.0)), "new .unknown to the exporter"),
        ):
            mem = multi_model()
            old = mem if cls is multi.Membrane else mem.morph
            new = Later(
                **{n: getattr(old, n) for n in field_names(cls)}, new=value
            )
            if cls is multi.Morphology:
                new = dataclasses.replace(mem, morph=new)
            if why is None:
                ex.multi_cell(new)
            else:
                with pytest.raises(ValueError, match=why):
                    ex.multi_cell(new)


def installed(name):
    """The folder of an optional package; skips the test without it."""
    # not imported: eden_simulator needs setuptools' former pkg_resources
    spec = importlib.util.find_spec(name)
    if spec is None:
        pytest.skip(f"needs {name}: uv run --group neuroml pytest ...")
    return pathlib.Path(spec.submodule_search_locations[0])


@pytest.mark.parametrize("name", MODELS)
def test_the_files_are_valid_neuroml(ex, tmp_path, name):
    schema = installed("neuroml") / "nml" / "NeuroML_v2.3.1.xsd"
    etree = pytest.importorskip("lxml.etree")
    xsd = etree.XMLSchema(etree.parse(schema))
    ex.export(tmp_path, ex.VARIANTS[name])
    files = sorted(tmp_path.glob("*.nml"))
    assert len(files) == 2 + len(ex.VARIANTS[name].protocols())
    for f in files:
        xsd.assertValid(etree.parse(f))


def eden(folder, name):
    """Runs LEMS_<name>.xml in EDEN; returns t [ms] and the voltages [mV]."""
    program = installed("eden_simulator") / "data/bin/eden"
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if shutil.which("gcc") is None:  # EDEN compiles the model with gcc
        installed("ziglang")
        if sys.platform != "win32":
            pytest.skip("needs gcc on PATH")
        (folder / "gcc.bat").write_text(
            f'@"{sys.executable}" -m ziglang cc %*\n'
        )
        env["PATH"] = f"{folder}{os.pathsep}{env['PATH']}"
        env["ZIG_GLOBAL_CACHE_DIR"] = str(folder.parent / "zig")
    r = subprocess.run(
        [program, "nml", f"LEMS_{name}.xml", "gcc"],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return np.loadtxt(folder / f"{name}.dat", unpack=True) * 1e3  # [s], [V]


def own_run(name, p):
    """The model's own run of a protocol: t and V of every compartment."""
    model = MODELS[name]()
    drive = (p.stim, p.start, p.stop, p.amp)
    if name.startswith("two"):
        node, v0 = model.pop("node"), model.pop("v0")
        t, x = two.two_cpt(
            *(*drive, node, "active-full", p.t_end, v0, 1),
            **model,
        )
        return t, x[:, :2]
    n = model.morph.n
    if model.y0_gates is None:
        # NeuroML starts the gates at their steady state, not rounded
        gates = multi._gates_at(np.full(n, -68.0), model.na_vhalf)
        model = dataclasses.replace(
            model, y0_gates=gates, key=("steady", *model.key)
        )
    first, second = p.nodes
    t, x = multi.mso_axon(
        *(*drive, 3, "active-full", p.t_end, -68.0, first),
        mem=model,
        input_node2=second if p.stim == "EPSGbilateral" else None,
    )
    return t, x[:, :n]


# EDEN steps at a fixed dt with a first-order method, in single precision. The
# difference of every run with EPSGs halves from 1 to 0.5 us, as the method's
# error does, and 2 v(dt/2) - v(dt) estimates the rest. Rest and the step are
# off by rounding too, which grows as the step shrinks: forward Euler on the
# model's own right-hand side does the same in single precision and not in
# double. The bounds [mV] are (soma and dendrites, axon) at 0.5 us and then
# for that estimate, about twice the largest that was measured over the
# variants. The axon's are wide for spikes only, whose steep rise EDEN has
# late, by the more the further down the axon.
BOUNDS = {
    "rest": ((0.01, 0.01), (0.02, 0.02)),
    "step": ((0.05, 0.06), (0.05, 0.02)),
    "below": ((0.15, 0.26), (0.025, 0.03)),
    "above": ((0.28, 37.0), (0.06, 10.0)),
}
RUNS = [
    (name, protocol)
    for name in MODELS
    for protocol in ("rest", "step", "pair_below", "pair_above")
    + ("bilateral_below", "bilateral_above") * name.startswith("dendrites")
]


@pytest.mark.parametrize(("name", "protocol"), RUNS)
def test_eden_agrees_with_msoaxon(ex, tmp_path, name, protocol):
    variant = ex.VARIANTS[name]
    t, x = own_run(name, variant.protocols()[protocol])
    axon = np.arange(1, 2 if name.startswith("two") else 45)
    kept = np.array(ex.recorded(variant)) - 1
    x, on_axon = x[:, kept], np.isin(kept, axon)
    runs = []
    for dt in (0.001, 0.0005):
        ex.export(tmp_path, variant, dt)
        te, *v = eden(tmp_path, protocol)
        # at the run's own times: its few points are not interpolated
        runs.append(np.transpose([np.interp(t, te, y) for y in v]))
    coarse, fine = runs

    def far(v):
        return np.abs(v - x).max(axis=0)

    kind = protocol.rpartition("_")[2]
    for v, (soma, along) in zip(
        (fine, 2 * fine - coarse), BOUNDS[kind], strict=True
    ):
        assert (far(v) < np.where(on_axon, along, soma)).all()
    if kind in ("below", "above"):
        for v in (x, coarse, fine):
            assert ((v[:, 1] - v[:, 0]).max() > 10.0) == (kind == "above")
            assert kind == "above" or v[:, on_axon].max() < -30.0
    if kind == "above":
        np.testing.assert_allclose(far(coarse) / far(fine), 2.0, atol=0.2)
