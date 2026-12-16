"""The NeuroML export of the two-compartment model (#86).

A reader of the written files against two._rhs needs nothing beyond the repo.
The schema check, and the voltage traces of EDEN (a simulator that shares no
code with msoaxon) against mode="exact", need the `neuroml` dependency group:
uv run --group neuroml pytest tests/test_export_neuroml.py
"""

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

from msoaxon import constants as C, two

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


def value(text):
    """The number of a NeuroML quantity; the units are the writer's."""
    return float(text.split()[0])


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
    taus = {
        c.get("name"): c.find(f".//{NS}DerivedVariable[@name='t']").get("value")
        for c in doc.iter(f"{NS}ComponentType")
    }
    gates = {ch.get("id"): {} for ch in doc.iter(f"{NS}ionChannelHH")}
    for ch in doc.iter(f"{NS}ionChannelHH"):
        for g in ch.iter(f"{NS}gateHHtauInf"):
            inf = g.find(f"{NS}steadyState")
            gates[ch.get("id")][g.get("id")] = (
                int(g.get("instances")),
                value(inf.get("midpoint")),
                value(inf.get("scale")),
                taus[g.find(f"{NS}timeCourse").get("type")],
            )
    area, ohm = [], 0.0
    ra = value(cell.find(f".//{NS}resistivity").get("value"))  # [Ohm cm]
    for seg in cell.iter(f"{NS}segment"):
        near, far = (seg.find(NS + e) for e in ("proximal", "distal"))
        d = float(near.get("diameter"))
        length = float(far.get("y")) - float(near.get("y"))
        area.append(math.pi * d * length)  # [um^2]
        ohm += ra * 1e4 * (length / 2) / (math.pi * d**2 / 4)
    caps = [
        value(c.get("value")) * a  # [pF]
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
            k = ("soma", "axon").index(d.get("segmentGroup"))
            ch = d.get("ionChannel")
            g = value(d.get("condDensity")) * area[k] * 1e-3  # [nS]
            for gate, (n, *_) in gates[ch].items():
                g *= held[k, ch, gate] ** n
            current[k] += g * (x[k] - value(d.get("erev")))
        out = [-i / c for i, c in zip(current, caps, strict=True)]
        for k, ch, gate in GATES:
            _, mid, scale, tau = gates[ch][gate]
            inf = 1 / (1 + math.exp(-(x[k] - mid) / scale))
            names = {"exp": math.exp, "V": x[k], "MSEC": 1.0}
            out.append((inf - held[k, ch, gate]) / eval(tau, names))  # noqa: S307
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
    rng = np.random.default_rng(86)
    states = [
        np.r_[rng.uniform(-95, 40, 2), rng.uniform(0, 1, 9)] for _ in range(50)
    ]
    for x in [two.initial_state(P), *states]:
        # atol: the sums cancel from ~1e6 mV/ms at the axon's 0.17 pF
        np.testing.assert_allclose(
            rhs(x), two._rhs(0.0, x, P, "none", None), rtol=1e-10, atol=1e-7
        )


def test_only_the_default_currents_are_exported(load_script):
    ex = load_script("export_neuroml")
    for kw in ({"gM1": 1.0}, {"gKHT2": 1.0}, two.SCOTT_2010_NA):
        P = two.get_params(-68.0, 3, 1, "active-full", **kw)
        with pytest.raises(ValueError, match="default currents"):
            ex.cell(P, 3)
    with pytest.raises(ValueError, match="not a Boltzmann"):
        ex.sigmoid(C.zinf)  # its floor needs a type of its own


def installed(name):
    """The folder of an optional package; skips the test without it."""
    # not imported: eden_simulator needs setuptools' former pkg_resources
    spec = importlib.util.find_spec(name)
    if spec is None:
        pytest.skip(f"needs {name}: uv run --group neuroml pytest ...")
    return pathlib.Path(spec.submodule_search_locations[0])


def test_the_files_are_valid_neuroml(load_script, tmp_path):
    schema = installed("neuroml") / "nml" / "NeuroML_v2.3.1.xsd"
    etree = pytest.importorskip("lxml.etree")
    xsd = etree.XMLSchema(etree.parse(schema))
    load_script("export_neuroml").export(tmp_path)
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


# EDEN steps at a fixed dt with a first-order method, in single precision. Its
# distance from exact mode therefore halves with dt, down to about 0.01 mV,
# and 2 v(dt/2) - v(dt) removes the first-order part. The bounds [mV] are
# (soma, axon) at 0.5 us and then for that extrapolation, about twice what was
# measured. The axon's are wide above threshold only, where the spike rises
# steeply and EDEN has the rise 2 to 8 us late.
BOUNDS = {
    "rest": ((0.01, 0.01), (0.01, 0.01)),
    "step": ((0.015, 0.015), (0.02, 0.02)),
    BELOW: ((0.1, 0.3), (0.02, 0.03)),
    ABOVE: ((0.25, 6.0), (0.04, 1.0)),
}


@pytest.mark.parametrize("name", list(BOUNDS))
def test_eden_agrees_with_exact_mode(load_script, tmp_path, name):
    ex = load_script("export_neuroml")
    t_end = ex.protocols()[name][1]
    t, x = two.two_cpt(
        *EXACT[name], 3, "active-full", t_end, -68.0, 1, mode="exact"
    )
    runs = []
    for dt in (0.001, 0.0005):
        ex.export(tmp_path, dt=dt)
        te, *v = eden(tmp_path, name)
        # at the exact run's own times: its few points are not interpolated
        runs.append(np.transpose([np.interp(t, te, y) for y in v]))
    coarse, fine = runs

    def far(v):
        return np.abs(v - x[:, :2]).max(axis=0)

    plain, extrapolated = BOUNDS[name]
    assert (far(fine) < plain).all()
    assert (far(2 * fine - coarse) < extrapolated).all()
    if name in (BELOW, ABOVE):
        for v in (x, coarse, fine):
            assert ((v[:, 1] - v[:, 0]).max() > 10.0) == (name == ABOVE)
        # halving the step halves the difference: it is the time step's
        np.testing.assert_allclose(far(coarse) / far(fine), 2.0, atol=0.2)
