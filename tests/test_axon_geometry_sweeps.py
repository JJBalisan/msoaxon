"""scripts/axon_geometry.py: the geometry sweeps' helpers and a quick run."""

import importlib.util
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from msoaxon import initiation, multi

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
    assert script.conducted(flat).node == 45
    assert script.conducted(hillock).node == 46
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
        leads.extend((t[2], t[3]) for t in tasks)
        return [{"g_e": t[3]} for t in tasks]

    monkeypatch.setattr(script.msoaxon, "map_tasks", fake_map)
    points = {"default": {}, "long": {"internode_length": 150.0}}
    rows = script.geometry_rows(points, None, True)
    assert [r["label"] for r in rows] == ["default", "long"]
    assert rows[0]["lead"] == initiation.LEAD
    assert rows[1]["lead"] == pytest.approx(1.5 * initiation.LEAD)
    want = [(r["lead"], g) for r in rows for g in script.DRIVES]
    assert leads == want
    assert [s["g_e"] for s in rows[1]["sites"]] == list(script.DRIVES)


def test_a_failed_sustained_run_is_repeated_finer_and_counted(monkeypatch):
    tols = []

    def fake_run(cell, *args, syn):
        tols.append(cell.tol)
        if len(tols) == 1:
            raise RuntimeError("integration failed")
        return "t", "x"

    monkeypatch.setattr(script.msoaxon, "run", fake_run)
    cell = script.make_cell({})
    assert script.sustained_run(cell, 1e7, 1, 50.0) == ("t", "x", 1)
    assert tols == [cell.tol, cell.tol / 10]
    assert script.sustained_run(cell, 1e7, 1, 50.0)[2] == 0
    record = {"a": [{"repeats": 2}, {"sites": [{"repeats": 1}]}], "b": 3.0}
    assert script.repeated(record) == 3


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
    for klt, by_length in ((True, 5.0), (False, 6.0)):
        for fit in script.slopes(points, klt):
            assert fit["length"] == pytest.approx(by_length)
            assert fit["position"] == pytest.approx(7.0)
            assert fit["axial"] == pytest.approx(3.5)


def test_bisect_edge():
    edge = script.bisect_edge(lambda c: c < 0.2, (0.01, 1.0), 1e-3)
    assert 0.2 / 1.001 <= edge < 0.2
    assert math.isnan(script.bisect_edge(lambda c: False, (0.01, 1.0), 1e-3))
    assert script.bisect_edge(lambda c: True, (0.01, 1.0), 1e-3) == math.inf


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
    assert all(row["sites"][0]["pair"] == "AIS" for row in res["lehnert"])
    assert res["ld"][1]["conduction_ms"] < res["ld"][0]["conduction_ms"]
    assert all(f["length"] > f["position"] for f in res["goethals"]["slopes"])
    low, high = res["myelin"]["points"]
    assert high["conduction_ms"] > 2 * low["conduction_ms"]
    (edge,) = res["myelin"]["edges"]
    assert edge["edge"] > 0.0333  # 3x Lehnert's capacitance still conducts
