"""The NeuroML export of the two-compartment model (#86).

A reader of the written files against two._rhs needs nothing beyond the repo.
The schema check, and the voltage traces of EDEN (a simulator that shares no
code with msoaxon) against mode="exact", need the `neuroml` dependency group:
uv run --group neuroml pytest tests/test_export_neuroml.py
"""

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

import numpy as np
import pytest

from msoaxon import constants as C, synaptic, two

NS = "{http://www.neuroml.org/schema/neuroml2}"
# The exported protocols as two_cpt's arguments. The coincident pair's exact
# threshold is 47.76 nS per EPSG, between the two amplitudes.
BELOW, ABOVE = "epsg_pair_45nS", "epsg_pair_50nS"
EXACT = {
    "rest": ("step", 5, 15, 0.0),
    "step": ("step", 5, 15, 1000.0),
    BELOW: ("EPSGpair", 5, 5, 45.0),
    ABOVE: ("EPSGpair", 5, 5, 50.0),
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


# two_cpt's gates in its state's order, from the third entry on: the segment,
# the channel and the gate. The axon has no KHT, so nothing asks for its p.
NA = "na_inactivating"
GATES = [
    *((0, "klt", "w"), (0, NA, "h"), (1, "klt", "w")),
    *((0, NA, "m"), (1, NA, "m"), (1, NA, "h")),
    *((0, "kht", "p"), (0, "ih", "a"), (1, "ih", "a")),
]


def read_rhs(folder):
    """Returns the quiet right-hand side, two_cpt's states, from the files."""
    doc = ET.parse(folder / "msoaxon.channels.nml").getroot()  # noqa: S314
    cell = ET.parse(folder / "MSO_TwoCpt.cell.nml").getroot()  # noqa: S314
    taus = time_constants(doc)
    gates = {ch.get("id"): {} for ch in doc.iter(f"{NS}ionChannelHH")}
    for ch in doc.iter(f"{NS}ionChannelHH"):
        assert ch.get("conductance") == "1 nS"  # one channel's; LEMS needs it
        for g in ch.iter(f"{NS}gateHHtauInf"):
            # nothing else, such as a Q10, changes the gate
            assert [e.tag for e in g] == [f"{NS}timeCourse", f"{NS}steadyState"]
            inf = g.find(f"{NS}steadyState")
            assert inf.get("type") == "HHSigmoidVariable"
            assert inf.get("rate") == "1"
            gates[ch.get("id")][g.get("id")] = (
                int(g.get("instances")),
                value(inf.get("midpoint"), "mV"),
                value(inf.get("scale"), "mV"),
                taus[g.find(f"{NS}timeCourse").get("type")],
            )
    # rhs gives both Na channels the one m: the same gate, bar its power
    assert gates["na_persistent"]["m"][1:] == gates[NA]["m"][1:]
    ions = {
        ch.get("id"): ch.get("species", "non_specific")
        for ch in doc.iter(f"{NS}ionChannelHH")
    }
    area, ohm = [], 0.0
    ra = value(
        cell.find(f".//{NS}resistivity").get("value"), "ohm_cm"
    )  # [Ohm cm]
    for seg in cell.iter(f"{NS}segment"):
        near, far = (seg.find(NS + e) for e in ("proximal", "distal"))
        d = float(near.get("diameter"))
        length = float(far.get("y")) - float(near.get("y"))
        area.append(math.pi * d * length)  # [um^2]
        ohm += ra * 1e4 * (length / 2) / (math.pi * d**2 / 4)
    caps = [
        value(c.get("value"), "F_per_m2") * a  # [pF]
        for c, a in zip(
            cell.iter(f"{NS}specificCapacitance"), area, strict=True
        )
    ]

    def rhs(x):
        held = dict(zip(GATES, x[2:], strict=True))
        for k in (0, 1):  # both Na channels have the one m
            held[k, "na_persistent", "m"] = held[k, NA, "m"]
        coupling = 1e9 / ohm * (x[0] - x[1])  # [pA]
        current = [coupling, -coupling]
        for d in cell.iter(f"{NS}channelDensity"):
            k = ("soma_group", "axon_group").index(d.get("segmentGroup"))
            ch = d.get("ionChannel")
            assert d.get("ion") == ions[ch]  # NEURON refuses a mismatch
            g = value(d.get("condDensity"), "S_per_m2") * area[k] * 1e-3  # [nS]
            for gate, (n, *_) in gates[ch].items():
                g *= held[k, ch, gate] ** n
            current[k] += g * (x[k] - value(d.get("erev"), "mV"))
        out = [-i / c for i, c in zip(current, caps, strict=True)]
        for k, ch, gate in GATES:
            _, mid, scale, tau = gates[ch][gate]
            inf = 1 / (1 + math.exp(-(x[k] - mid) / scale))
            out.append((inf - held[k, ch, gate]) / tau(x[k]))
        return out

    return rhs


@pytest.mark.parametrize("node", [3, 5])
def test_the_files_hold_the_right_hand_side(load_script, tmp_path, node):
    """Read back, the files give two._rhs at any state, not only at rest."""
    load_script("export_neuroml").run(
        ["--out-dir", str(tmp_path), "--node", str(node)]
    )
    rhs = read_rhs(tmp_path)
    P = two.get_params(-68.0, node, 1, "active-full")
    cell = ET.parse(tmp_path / "MSO_TwoCpt.cell.nml")  # noqa: S314
    (start,) = cell.iter(f"{NS}initMembPotential")  # of every segment
    assert start.get("segmentGroup") is None
    assert value(start.get("value"), "mV") == P.Vrest == -68.0
    rng = np.random.default_rng(86)
    states = [
        np.r_[rng.uniform(-95, 40, 2), rng.uniform(0, 1, 9)] for _ in range(50)
    ]
    for x in [two.initial_state(P), *states]:
        # atol: the sums cancel from ~1e6 mV/ms at the axon's 0.17 pF
        np.testing.assert_allclose(
            rhs(x), two._rhs(0.0, x, P, "none", None), rtol=1e-10, atol=1e-7
        )


def test_the_epsg_is_the_models(load_script):
    """NeuroML scales an expTwoSynapse by its own peak, not by EPSG_NORM."""
    text = load_script("export_neuroml").epsg_input((5.0,), 50.0)[0]
    syn = ET.fromstring(text)  # noqa: S314
    assert value(syn.get("erev"), "mV") == 0.0
    rise, decay = (value(syn.get(k), "ms") for k in ("tauRise", "tauDecay"))

    def wave(t):
        return np.exp(-t / decay) - np.exp(-t / rise)

    # expTwoSynapse's definition, Synapses.xml
    peak = rise * decay / (decay - rise) * math.log(decay / rise)
    t = np.array([0.0, 0.01, 0.05, peak, 0.2, 0.5, 1.0, 3.0])
    got = value(syn.get("gbase"), "nS") * wave(t) / wave(peak)
    np.testing.assert_allclose(got, 50 * synaptic.epsg_unitary(t), rtol=1e-13)


def test_only_the_default_currents_are_exported(load_script):
    ex = load_script("export_neuroml")
    for kw in ({"gM1": 1.0}, {"gKHT2": 1.0}, two.SCOTT_2010_NA):
        P = two.get_params(-68.0, 3, 1, "active-full", **kw)
        with pytest.raises(ValueError, match="default currents"):
            ex.cell(P, 3)
    with pytest.raises(ValueError, match="not a Boltzmann"):
        ex.sigmoid(C.zinf)  # its floor needs a type of its own


# every argument of get_params, with a value that is not its default
SETTINGS = {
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
    "soma_na_vhalf": -77.0,
    "axon_na_vhalf": -77.0,
    "klt_to_leak": "slope",
    "gM1": 3.0,
    "gM2": 3.0,
    "klt_to_m": True,
    "axon_cap_scale": 1.5,
    "axon_leak_scale": 1.5,
    "soma_klt_to_m": True,
    "gKHT2": 150.0,
}


def test_the_exporter_knows_every_field_and_setting(load_script):
    """Fails when the model gains one, until the exporter deals with it.

    Map a new field in the exporter and add it to EXPORTED, or add it to
    REFUSED (or IRRELEVANT); give a new setting a value in SETTINGS. The next
    two tests check what is then written.
    """
    ex = load_script("export_neuroml")
    told = {
        "fields": ex.EXPORTED | ex.IRRELEVANT | ex.REFUSED,
        "settings": set(SETTINGS),
    }
    has = {
        "fields": {f.name for f in dataclasses.fields(two.TwoCptParams)},
        "settings": set(inspect.signature(two.get_params).parameters),
    }
    untold = {k: told[k] ^ has[k] for k in has if told[k] != has[k]}
    assert untold == {}


def is_refused(ex, folder, params, node=3):
    """Whether the cell is refused; if not, its files must give two._rhs.

    And the model's initial voltage, which is not in two._rhs.
    """
    try:
        text = ex.cell(params, node)
    except ValueError:
        return True
    (start,) = ET.fromstring(text).iter(f"{NS}initMembPotential")  # noqa: S314
    v1, v2 = two.initial_state(params)[:2]
    assert value(start.get("value"), "mV") == v1 == v2
    (folder / "MSO_TwoCpt.cell.nml").write_text(text, encoding="utf-8")
    (folder / "msoaxon.channels.nml").write_text(
        ex.channels(), encoding="utf-8"
    )
    rhs = read_rhs(folder)
    rng = np.random.default_rng(86)
    for _ in range(5):
        x = np.r_[rng.uniform(-95, 40, 2), rng.uniform(0, 1, 9)]
        np.testing.assert_allclose(
            rhs(x),
            two._rhs(0.0, x, params, "none", None),
            rtol=1e-10,
            atol=1e-6,
        )
    return False


def test_no_field_is_left_out_in_silence(load_script, tmp_path):
    """Change one field at a time: the files follow, or it is refused."""
    ex = load_script("export_neuroml")
    P = two.get_params(-68.0, 3, 1, "active-full")
    refused = {
        f.name
        for f in dataclasses.fields(P)
        if is_refused(
            ex,
            tmp_path,
            dataclasses.replace(P, **{f.name: getattr(P, f.name) * 1.01 + 0.1}),
        )
    }
    assert refused == ex.REFUSED | {"IappLoc"}


def test_no_setting_is_left_out_in_silence(load_script, tmp_path):
    ex = load_script("export_neuroml")
    plain = {"v0": -68.0, "node": 3, "input_node": 1}
    plain |= {"model_type": "active-full"}
    refused = set()
    for name, changed in SETTINGS.items():
        kw = plain | {name: changed}
        if is_refused(ex, tmp_path, two.get_params(**kw), kw["node"]):
            refused.add(name)
    assert refused == {
        *("soma_na_vhalf", "axon_na_vhalf", "gM1", "gM2"),
        *("klt_to_m", "soma_klt_to_m", "gKHT2"),
        "input_node",  # the exported inputs enter the soma
    }


NO_LEAK = {
    "soma": {"h1": 1.0, "klt1": 0.0, "na1": 0.0, "gKHT": 0.0},
    "axon": {"klt2": 1.0, "h2": 0.0, "gNa2": 0.0},
}


@pytest.mark.parametrize("part", NO_LEAK)
def test_a_cell_without_a_leak(load_script, tmp_path, part):
    """The leak carries the resting currents: without one, only if they are 0.

    They are at h's reversal in the soma, and at K's in the axon.
    """
    ex = load_script("export_neuroml")

    def params(v0, **kw):
        return two.get_params(v0, 3, 1, "active-full", **NO_LEAK[part] | kw)

    P = params(-68.0)
    assert {"soma": P.glk1, "axon": P.glk2}[part] == 0.0
    with pytest.raises(ValueError, match=f"the {part}'s leak of 0.0 nS"):
        ex.cell(P, 3)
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
        ex.cell(rounding, 3)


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


def test_a_field_the_exporter_does_not_know_is_refused(load_script):
    """As #246's h curve would be: a default the model uses, and a change."""
    ex = load_script("export_neuroml")
    Later = dataclasses.make_dataclass(
        "Later",
        [("new_k", float, 0.1), ("new_fit", tuple, (79.0, 417.0))],
        bases=(two.TwoCptParams,),
        frozen=True,
        eq=False,
    )
    P = Later(**vars(two.get_params(-68.0, 3, 1, "active-full")))
    ex.cell(P, 3)
    for name, changed in (("new_k", 0.095), ("new_fit", (65.0, 292.0))):
        with pytest.raises(ValueError, match=f"defaults: {name}$"):
            ex.cell(dataclasses.replace(P, **{name: changed}), 3)


def installed(name):
    """The folder of an optional package; skips the test without it."""
    # not imported: eden_simulator needs setuptools' former pkg_resources
    spec = importlib.util.find_spec(name)
    if spec is None:
        pytest.skip(f"needs {name}: uv run --group neuroml pytest ...")
    return pathlib.Path(spec.submodule_search_locations[0])


@pytest.mark.parametrize("node", [3, 5])
def test_the_files_are_valid_neuroml(load_script, tmp_path, node):
    schema = installed("neuroml") / "nml" / "NeuroML_v2.3.1.xsd"
    etree = pytest.importorskip("lxml.etree")
    xsd = etree.XMLSchema(etree.parse(schema))
    load_script("export_neuroml").export(tmp_path, node=node)
    files = sorted(tmp_path.glob("*.nml"))
    assert len(files) == 6
    for f in files:
        xsd.assertValid(etree.parse(f))


def eden(folder, name):
    """Runs LEMS_<name>.xml in EDEN; returns t [ms], soma and axon [mV]."""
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
        env["ZIG_GLOBAL_CACHE_DIR"] = str(folder / "zig")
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


# EDEN steps at a fixed dt with a first-order method, in single precision. The
# spike's difference from exact mode about halves from 1 to 0.5 us, so it is
# consistent with the step's error, and 2 v(dt/2) - v(dt) estimates the rest.
# Below about 0.01 mV nothing halves: at 0.25 us rest and the step are further
# off than at 0.5 us. The bounds [mV] are (soma, axon) at 0.5 us and then for
# that estimate, about twice what was measured and at least 0.01. The axon's
# are wide for spikes only, whose steep rise EDEN has a few us late.
BOUNDS = {
    (3, "rest"): ((0.01, 0.01), (0.01, 0.01)),
    (3, "step"): ((0.015, 0.015), (0.02, 0.02)),
    (3, BELOW): ((0.1, 0.3), (0.02, 0.03)),
    (3, ABOVE): ((0.25, 6.0), (0.04, 1.0)),
    (5, "rest"): ((0.01, 0.01), (0.01, 0.01)),
    (5, "step"): ((0.015, 0.015), (0.02, 0.02)),
    (5, BELOW): ((0.1, 18.0), (0.02, 5.0)),  # a spike: 43.41 nS is node 5's
}


@pytest.mark.parametrize(("node", "name"), list(BOUNDS))
def test_eden_agrees_with_exact_mode(load_script, tmp_path, node, name):
    ex = load_script("export_neuroml")
    t_end = ex.protocols()[name][1]
    t, x = two.two_cpt(
        *EXACT[name], node, "active-full", t_end, -68.0, 1, mode="exact"
    )
    runs = []
    for dt in (0.001, 0.0005):
        ex.export(tmp_path, node=node, dt=dt)
        te, *v = eden(tmp_path, name)
        # at the exact run's own times: its few points are not interpolated
        runs.append(np.transpose([np.interp(t, te, y) for y in v]))
    coarse, fine = runs

    def far(v):
        return np.abs(v - x[:, :2]).max(axis=0)

    plain, extrapolated = BOUNDS[node, name]
    assert (far(fine) < plain).all()
    assert (far(2 * fine - coarse) < extrapolated).all()
    if name in (BELOW, ABOVE):
        spikes = node == 5 or name == ABOVE
        for v in (x, coarse, fine):
            assert ((v[:, 1] - v[:, 0]).max() > 10.0) == spikes
        np.testing.assert_allclose(far(coarse) / far(fine), 2.0, atol=0.2)
