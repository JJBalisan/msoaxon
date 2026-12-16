"""The NeuroML export of the models (#86).

A reader of the written files against the models' own right-hand sides needs
nothing beyond the repo. The schema check, and the voltage traces of EDEN (a
simulator that shares no code with msoaxon) against mode="exact", need the
`neuroml` dependency group:
uv run --group neuroml pytest tests/test_export_neuroml.py
"""

import dataclasses
import importlib.util
import math
import os
import pathlib
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from msoaxon import constants as C, multi, synaptic, two

NS = "{http://www.neuroml.org/schema/neuroml2}"
NA = "na_inactivating"
DENDRITES = multi.with_dendrites()
M_AIS = {
    "ais_klt_scale": 0.0,
    "ais_m_density": C.G_KLT[1],
    "rebalance_rest": True,
}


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
    "two_node3_m": lambda: two_model(3, klt_to_m=True),
    "two_node5_m": lambda: two_model(5, klt_to_m=True),
    "multi": multi_model,
    "multi_scott_na": lambda: multi_model(**multi.SCOTT_2010_NA),
    "multi_m": lambda: multi_model(**M_AIS),
    "dendrites": lambda: multi_model(DENDRITES),
    "dendrites_scott_na": lambda: multi_model(DENDRITES, **multi.SCOTT_2010_NA),
    "dendrites_m": lambda: multi_model(DENDRITES, **M_AIS),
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


def read_gates(folder):
    """Channel -> gate -> (power, inf(v), tau(v)), and channel -> ion."""
    doc = ET.parse(folder / "msoaxon.channels.nml").getroot()  # noqa: S314
    taus = {
        c.get("name"): c.find(f".//{NS}DerivedVariable[@name='t']").get("value")
        for c in doc.iter(f"{NS}ComponentType")
    }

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

    def tabled(expr):
        names = {"exp": math.exp, "MSEC": 1.0}
        return lambda v: eval(expr, names | {"V": v})  # noqa: S307

    gates, ions = {}, {}
    for ch in doc.iter(f"{NS}ionChannelHH"):
        ions[ch.get("id")] = ch.get("species", "non_specific")
        mine = gates[ch.get("id")] = {}
        for g in ch.iter(f"{NS}gateHHtauInf"):
            mine[g.get("id")] = (
                int(g.get("instances")),
                boltzmann(g.find(f"{NS}steadyState")),
                tabled(taus[g.find(f"{NS}timeCourse").get("type")]),
            )
        for g in ch.iter(f"{NS}gateHHrates"):
            q10 = float(g.find(f"{NS}q10Settings").get("fixedQ10"))
            a = explinear(g.find(f"{NS}forwardRate"))
            b = explinear(g.find(f"{NS}reverseRate"))
            mine[g.get("id")] = (
                int(g.get("instances")),
                lambda v, a=a, b=b: a(v) / (a(v) + b(v)),
                lambda v, a=a, b=b, q10=q10: 1 / (a(v) + b(v)) / q10,
            )
    return gates, ions


def read_rhs(folder):
    """Returns the files' quiet right-hand side and their resting potential.

    The function takes V [mV] and gates (name -> one value per segment), and
    returns dV/dt and gate derivatives likewise, nan where a segment has no
    channel with that gate.
    """
    (path,) = folder.glob("*.cell.nml")
    cell = ET.parse(path).getroot()  # noqa: S314
    gates, ions = read_gates(folder)
    groups = {}
    for g in cell.iter(f"{NS}segmentGroup"):
        groups[g.get("id")] = [
            int(m.get("segment")) for m in g.iter(f"{NS}member")
        ] + [
            k
            for i in g.iter(f"{NS}include")
            for k in groups[i.get("segmentGroup")]
        ]
    ra = value(cell.find(f".//{NS}resistivity").get("value"), "ohm_cm")
    segments = list(cell.iter(f"{NS}segment"))
    assert [int(s.get("id")) for s in segments] == list(range(len(segments)))
    assert sorted(groups["all"]) == list(range(len(segments)))
    area, half, ends, edges = [], [], [], []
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
        area.append(math.pi * d * length)  # [um^2]
        # centre to end [Ohm]; 1 Ohm cm = 1e4 Ohm um
        half.append(ra * 1e4 * (length / 2) / (math.pi * d**2 / 4))
        ends.append((near, far))
        parent = seg.find(f"{NS}parent")
        assert (parent is None) == (k == 0)
        if parent is not None:
            p = int(parent.get("segment"))
            assert near == ends[p][int(float(parent.get("fractionAlong")))]
            edges.append((p, k, 1e9 / (half[p] + half[k])))  # [nS]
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
        current = np.zeros(len(v))  # [pA]
        rates = {name: np.full(len(v), np.nan) for name in held}
        for p, k, g in edges:
            current[p] += g * (v[p] - v[k])
            current[k] += g * (v[k] - v[p])
        for k, channel, g, erev in densities:
            for name, (power, inf, tau) in gates[channel].items():
                g *= held[name][k] ** power  # noqa: PLW2901
                rates[name][k] = (inf(v[k]) - held[name][k]) / tau(v[k])
            current[k] += g * (v[k] - erev)
        return -current / cap, rates

    return rhs, value(start.get("value"), "mV")


def package_rhs(name):
    """The model's right-hand side in read_rhs's terms, its start and rest."""
    model = MODELS[name]()
    if name.startswith("two"):
        v0, node = model.pop("v0"), model.pop("node")
        P = two.get_params(v0, node, 1, "active-full", **model)
        # the state: V1 V2 w1 h1 w2 m1 m2 h2 p1 a1 a2, then u1 u2
        where = {"w": (2, 4), "h": (3, 7), "m": (5, 6), "a": (9, 10)}
        if P.has_u:
            where["u"] = (11, 12)

        def rhs(x):
            d = two._rhs(0.0, x, P, "none", None)
            held = {g: x[list(i)] for g, i in where.items()}
            rates = {g: np.take(d, i) for g, i in where.items()}
            p = [8, 13 if P.has_kht2 else 8]  # else the axon has no KHT
            held["p"], rates["p"] = x[p], np.take(d, p)
            return x[:2], held, d[:2], rates

        return rhs, np.array(two.initial_state(P)), v0
    n, names = model.morph.n, "mhpwzau"[: model.blocks - 1]

    def rhs(x):
        d = multi._rhs(0.0, x, "none", None, 1, (True,) * 6, model, model.morph)
        v, *held = x.reshape(-1, n)
        dv, *rates = d.reshape(-1, n)
        held = dict(zip(names, held, strict=True))
        rates = dict(zip(names, rates, strict=True))
        # z = 0.27 + 0.73 s, constants.zinf
        held["s"] = (held.pop("z") - 0.27) / 0.73
        rates["s"] = rates.pop("z") / 0.73
        return v, held, dv, rates

    return rhs, multi.initial_state(model.morph, model, -68.0), -68.0


@pytest.fixture
def ex(load_script):
    return load_script("export_neuroml")


def test_every_variant_is_tested(ex):
    assert list(ex.VARIANTS) == list(MODELS)


@pytest.mark.parametrize("name", [*MODELS, "two_extra"])
def test_the_files_hold_the_right_hand_side(ex, tmp_path, monkeypatch, name):
    """Read back, the files give the model's _rhs at any state."""
    if name == "two_extra":
        monkeypatch.setitem(MODELS, name, lambda: two_model(3, **EXTRA))
        ex.export(tmp_path, ex.Variant("two", (), EXTRA))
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


def test_the_dendrites_leave_the_soma_at_opposite_ends(ex, tmp_path):
    """NEURON lets children at one end share half the soma's resistance.

    The model has no such sharing, so the file keeps it to the axon and the
    medial dendrite. read_rhs, which couples pairs as the model, cannot tell.
    """
    ex.export(tmp_path, ex.VARIANTS["dendrites"])
    cell = ET.parse(tmp_path / "MSO_45Cpt_dendrites.cell.nml")  # noqa: S314
    ends = {
        s.get("name"): float(s.find(f"{NS}parent").get("fractionAlong"))
        for s in cell.iter(f"{NS}segment")
        if s.find(f"{NS}parent") is not None
        and s.find(f"{NS}parent").get("segment") == "0"
    }
    assert ends == {
        "AIS_2": 1.0,
        "lateral_dendrite_46": 0.0,
        "medial_dendrite_51": 1.0,
    }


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


def exact(name, p):
    """The model's own run of a protocol: t and V of every compartment."""
    model = MODELS[name]()
    drive = (p.stim, p.start, p.stop, p.amp)
    if name.startswith("two"):
        node, v0 = model.pop("node"), model.pop("v0")
        t, x = two.two_cpt(
            *(*drive, node, "active-full", p.t_end, v0, 1),
            mode="exact",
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
        mode="exact",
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
def test_eden_agrees_with_exact_mode(ex, tmp_path, name, protocol):
    variant = ex.VARIANTS[name]
    t, x = exact(name, variant.protocols()[protocol])
    axon = np.arange(1, 2 if name.startswith("two") else 45)
    kept = np.array(ex.recorded(variant)) - 1
    x, on_axon = x[:, kept], np.isin(kept, axon)
    runs = []
    for dt in (0.001, 0.0005):
        ex.export(tmp_path, variant, dt)
        te, *v = eden(tmp_path, protocol)
        # at the exact run's own times: its few points are not interpolated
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
