"""scripts/axon_geometry.py: the geometry sweeps' helpers and a quick run."""

import importlib.util
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from msoaxon import coincidence, initiation, multi

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "axon_geometry.py"


def _script():
    spec = importlib.util.spec_from_file_location("axon_geometry", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()


def test_the_readouts_are_found_by_label():
    flat, hillock = script.make_cell({}), script.make_cell({"ais_start": 4.0})
    assert (flat.node, hillock.node) == (3, 4)
    assert script.site(flat.morph, "node", -1) == 45
    assert script.site(hillock.morph, "node", -1) == 46
    assert hillock.morph.labels[3] == "AIS"
    assert flat.membrane is None
    assert dict(script.make_cell({}, True).membrane) == {"rebalance_rest": True}


def test_the_points_are_what_their_labels_say():
    default = script.make_cell(script.LEHNERT[script.DEFAULT]).morph
    assert default.sa.tobytes() == multi.LUMPED.sa.tobytes()
    assert next(iter(script.LEHNERT)) == script.DEFAULT
    first = script.make_cell(script.LEHNERT["first internode 50 um"]).morph
    ratio = first.sa / default.sa
    assert ratio[3] == pytest.approx(0.5)
    np.testing.assert_allclose(np.delete(ratio, 3), 1.0)
    for label, geometry in script.LD.items():
        length = geometry.get("internode_length", 100.0)
        ld = length / geometry.get("diameter", script.DIAM)
        assert ld == pytest.approx(float(label.split()[1]))


def test_node_span_is_the_distance_between_the_end_nodes():
    g = {"internode_length": 50.0, "diameter": 0.8, "node_length": 2.0}
    morph = script.make_cell(g).morph
    # 20 internodes, 19 nodes between the ends and half of each end
    assert script.node_span_mm(morph, g) == pytest.approx(1.04)


def _traces(delay, peak=40.0):
    t = np.arange(0.0, 10.0, 0.01)
    x = np.full((len(t), 45), -68.0)
    for k, at in ((4, 5.0), (44, 5.0 + delay)):
        x[:, k] += (68.0 + peak) / (1 + np.exp(-(t - at) / 0.05))
    return t, x


def test_conduction_time_is_first_to_last_node():
    t, x = _traces(0.4)
    got = script.conduction_ms(t, x, multi.LUMPED)
    assert got == pytest.approx(0.4, abs=0.011)
    # a repeated solver time does not divide by zero
    t, x = np.insert(t, 300, t[300]), np.insert(x, 300, x[300], axis=0)
    assert script.conduction_ms(t, x, multi.LUMPED) == pytest.approx(got)
    # 48 mV is no spike (initiation.RISE is 60)
    t, x = _traces(0.4, peak=-20.0)
    assert math.isnan(script.conduction_ms(t, x, multi.LUMPED))


def test_lead_scales_with_conduction_time(monkeypatch):
    times = {100.0: 0.4, 150.0: 0.6}
    leads = []

    def fake_map(fn, tasks, executor):
        if fn is script.measure:
            return [
                {
                    "threshold": 50.0,
                    "conduction_ms": times[g.get("internode_length", 100.0)],
                }
                for g, _ in tasks
            ]
        leads.extend(t[2] for t in tasks)
        return [{"pair_site": "AIS"} for _ in tasks]

    monkeypatch.setattr(script.msoaxon, "map_tasks", fake_map)
    points = {"default": {}, "long": {"internode_length": 150.0}}
    rows = script.geometry_rows(points, None, True)
    assert [r["label"] for r in rows] == ["default", "long"]
    assert rows[0]["lead"] == initiation.LEAD
    assert rows[1]["lead"] == pytest.approx(1.5 * initiation.LEAD)
    assert leads == [r["lead"] for r in rows]
    assert rows[1]["pair_site"] == "AIS" and rows[1]["threshold"] == 50.0


GAVE_UP = RuntimeError(
    "integration failed on [5.0, 200.0]: diffsol: ODE solver error: "
    f"{script.SOLVER_GAVE_UP} (51) at time = 198.2"
)


def _failing_run(monkeypatch, *errors):
    """Replaces msoaxon.run: raises each error in turn, then succeeds."""
    tols, left = [], list(errors)

    def fake_run(cell, *args, syn):
        tols.append(cell.tol)
        if left:
            raise left.pop(0)
        return "t", "x"

    monkeypatch.setattr(script.msoaxon, "run", fake_run)
    return tols


def test_a_run_the_solver_gives_up_on_is_repeated_finer(monkeypatch):
    tols = _failing_run(monkeypatch, GAVE_UP)
    geometry = {"myelin_cap": 0.02}
    t, x, (note,) = script.sustained_run(geometry, 5.2e7, 1396, 50.0)
    assert (t, x) == ("t", "x")
    assert tols == [multi.RTOL, multi.RTOL / 10]
    # the geometry, the drive, the seed and the solver's own words
    for part in ("'myelin_cap': 0.02", "5.2e+07", "seed 1396", str(GAVE_UP)):
        assert part in note
    assert script.sustained_run({}, 1e7, 1, 50.0)[2] == []


@pytest.mark.parametrize(
    "errors",
    [
        [RuntimeError("integration failed on [0, 5]: step size too small")],
        [RecursionError("deep")],
        [ValueError("bad")],
        [GAVE_UP, GAVE_UP],  # the repeat fails too
    ],
)
def test_any_other_failure_propagates(monkeypatch, errors):
    tols = _failing_run(monkeypatch, *errors)
    with pytest.raises(type(errors[-1])) as e:
        script.sustained_run({}, 1e7, 1, 50.0)
    assert e.value is errors[-1]
    assert len(tols) == len(errors)


def test_repeated_collects_every_note():
    record = {
        "a": [{"repeats": ["p", "q"], "n": 1}, {"sites": [{"repeats": ["r"]}]}],
        "b": 3.0,
    }
    assert sorted(script.repeated(record)) == ["p", "q", "r"]


@pytest.mark.parametrize(
    "geometry", [{}, script.LD["L/d 60 by length"]], ids=["default", "L/d 60"]
)
def test_the_conducted_threshold_conducts(geometry):
    cell = script.make_cell(geometry)
    threshold = coincidence.coincident_threshold(cell, rel_tol=1e-3)
    amp = script.conducted_threshold(cell, threshold, 1e-3)

    def arrives(amplitude):
        return script.reaches_end(
            script.pair_run(cell, amplitude)[1], cell.morph
        )

    assert arrives(amp)
    assert not arrives(amp * (1 - 2e-3))


def test_ten_mv_above_the_soma_is_not_arrival():
    # at L/d 60 a subthreshold pair meets it: the last node rises 7 mV and
    # the soma undershoots
    cell = script.make_cell(script.LD["L/d 60 by length"])
    _, x = script.pair_run(cell, 42.25)
    assert (x[:, 44] - x[:, 0]).max() > coincidence.FACTOR
    assert not script.reaches_end(x, cell.morph)


def _cylinder_mohm(length, diameter):
    """Axial resistance of a cylinder [um], 100 Ohm cm, in MOhm."""
    return 100 * length * 1e-4 / (np.pi * (diameter / 2) ** 2 * 1e-8) * 1e-6


@pytest.mark.parametrize("length, middle", [(20.0, 22.0), (40.0, 22.0)])
def test_axial_resistance_to_the_middle_of_the_ais(length, middle):
    start = middle - length / 2
    g = {"ais_length": length, "ais_start": start}
    morph = script.make_cell(g).morph
    # from the pieces: half the soma, the hillock, the whole proximal AIS as
    # the cylinder of its area
    soma = 8750 / (np.pi * np.sqrt(8750 / np.pi))
    slant = np.hypot(0.82 - 1.66 / 3, length / 2)
    proximal = np.pi * (0.82 + 0.33) * slant / (np.pi * length / 2)
    want = (
        _cylinder_mohm(np.sqrt(8750 / np.pi) / 2, soma)
        + _cylinder_mohm(start, 1.64)
        + _cylinder_mohm(length / 2, proximal)
    )
    got = script.axial_mohm(morph, length)
    assert got == pytest.approx(want, rel=1e-12)
    # and back from the distal compartment's centre, half a plain cylinder
    centre = np.sum(1e-6 / morph.g_ax[:3])
    assert got == pytest.approx(centre - _cylinder_mohm(length / 4, 0.66))
    if length == 20.0:
        assert got == pytest.approx(15.31, abs=0.005)


def test_slopes_recover_a_known_law():
    def v(length, x, klt):
        return -50 - (5 if klt else 6) * math.log(length) - 7 * math.log(x)

    points = [
        {
            "length": length,
            "middle": x,
            "hillock_klt": klt,
            "axial_MOhm": x**2,
            "AIS": v(length, x, klt),
            "conducted": v(length, x, klt) - 1.0,
        }
        for klt in (True, False)
        for length, x in dict.fromkeys(script.BY_LENGTH + script.BY_POSITION)
    ]
    fits = script.slopes(points)
    assert [(f["hillock_klt"], f["readout"]) for f in fits] == [
        (klt, name) for klt in (True, False) for name in ("AIS", "conducted")
    ]
    for fit in fits:
        by_length = 5.0 if fit["hillock_klt"] else 6.0
        assert fit["length"] == pytest.approx(by_length)
        assert fit["position"] == pytest.approx(7.0)
        assert fit["axial"] == pytest.approx(3.5)


def test_bisect_edge():
    below, above = script.bisect_edge(lambda c: c < 0.2, (0.01, 1.0), 1e-3)
    assert below < 0.2 <= above <= below * 1.001
    never = script.bisect_edge(lambda c: False, (0.01, 1.0), 1e-3)
    assert all(map(math.isnan, never))
    always = script.bisect_edge(lambda c: True, (0.01, 1.0), 1e-3)
    assert always == (math.inf, math.inf)


def test_table_formats_keys_functions_and_missing_values():
    columns = {"a": ("x", ".1f"), "b": lambda r: r["name"]}
    rows = [{"x": 1.26, "name": "p"}, {"x": None, "name": "q"}]
    want = "| a | b |\n| --- | --- |\n| 1.3 | p |\n| - | q |"
    assert script.table(columns, rows) == want


def test_a_voltage_threshold_point():
    p = script.voltage_threshold((20.0, 22.0, False, 1e-3))
    assert p["g_na_nS"] == pytest.approx(4 * multi.LUMPED.sa[1:3].sum())
    # the soma gets 14 mV above rest without a spike, and a spike reaches the
    # last node before the AIS meets the 10 mV criterion
    assert -55.0 < p["conducted"] < p["AIS"] < -53.0


@pytest.mark.slow
def test_quick_run(tmp_path):
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "--quick", "--workers", "2"]
        + ["--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "axon_geometry.json").read_text())
    assert set(res) == {*script.ROWS, "meta"}
    default, short = res["lehnert"]
    assert default["threshold"] == pytest.approx(48.0, rel=0.02)
    assert short["label"] == "AIS 14 um"
    assert short["threshold"] > default["threshold"]
    assert default["lead"] == initiation.LEAD
    assert all(row["pair_site"] == "AIS" for row in res["lehnert"])
    assert res["ld"][1]["conduction_ms"] < res["ld"][0]["conduction_ms"]
    assert all(f["length"] > f["position"] for f in res["goethals"]["slopes"])
    low, high = res["myelin"]["points"]
    assert high["conduction_ms"] > 2 * low["conduction_ms"]
    (edge,) = res["myelin"]["edges"]
    assert edge["edge"] > 0.0333  # 3x Lehnert's capacitance still conducts
