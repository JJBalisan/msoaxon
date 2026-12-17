"""scripts/coupling_plane_ref.py: g_Na^ref and the window per point (#84).

The statuses are checked with the searches replaced; one point and a tiny
grid run for real, in mode="exact".
"""

import importlib.util
import json
import math
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from msoaxon import _fast, coincidence, models, synaptic

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "coupling_plane_ref.py"


def _script():
    spec = importlib.util.spec_from_file_location("coupling_plane_ref", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()
TARGET = script.GOLDWYN_EPSG_PEAK_NS
TASK = (0.8, 0.2, "exact", TARGET, script.BRACKET, 1e-3, 1e-3)


def test_the_reference_input_is_goldwyns_unitary_epsg_peak():
    # 125.25 nS times the peak of e^{-t/0.18} - e^{-t/0.1}, 0.21317
    assert synaptic.EPSG_TAU == (0.1, 0.18)
    assert TARGET == pytest.approx(125.25 * 0.21317)  # noqa: SIM300
    assert round(TARGET, 2) == 26.70


def _model_kw(cell):
    """The cell's two_cpt keywords and the mode in force (MSOAXON_MODE)."""
    return {**dict(cell.params), "mode": os.environ.get(_fast.MODE_ENV)}


def _fake(monkeypatch, cal, height=90.0, window=0.2):
    seen = []

    def fake_cal(target, cell, **kw):
        kw = {**kw, "model_kw": _model_kw(cell)}
        seen.append(("cal", target, cell.node, cell.v0, kw))
        if isinstance(cal, Exception):
            raise cal
        return coincidence.GNa2Calibration(cal, target)

    def fake_height(cell, th):
        seen.append(("height", _model_kw(cell), th))
        if isinstance(height, Exception):
            raise height
        return height

    def fake_window(cell, margin, **kw):
        kw = {**kw, "model_kw": _model_kw(cell)}
        seen.append(("window", models._args(cell)[0], margin, kw))
        if isinstance(window, Exception):
            raise window
        return coincidence.Window(window, kw["threshold0"])

    monkeypatch.setattr(coincidence, "calibrated_gna2", fake_cal)
    monkeypatch.setattr(script.plane, "_spike_height", fake_height)
    monkeypatch.setattr(coincidence, "coincidence_window", fake_window)
    return seen


def test_a_point_that_fires_reports_gna_ref_and_the_window(monkeypatch):
    seen = _fake(monkeypatch, 596.0, window=0.1957)
    p = script.measure_point(TASK)
    assert p["status"] == "fires" and p["note"] == ""
    assert p["gna_ref"] == 596.0 and p["threshold"] == TARGET
    assert p["window_us"] == pytest.approx(195.7)
    (_, target, node, v0, ckw), (_, hkw, hth), (_, m, margin, wkw) = seen
    # the cell is TwoCpt.m's node 3 at -68 mV, the coupling and the mode go
    # in through model_kw, and the height and window run at g_Na^ref
    assert (target, node, v0) == (TARGET, 3, -68.0)
    assert ckw["model_kw"] == {
        "couple12": 0.8,
        "couple21": 0.2,
        "mode": "exact",
    }
    assert ckw["bracket"] == script.BRACKET and ckw["rel_tol"] == 1e-3
    assert hkw == wkw["model_kw"] == {**ckw["model_kw"], "gNa2": 596.0}
    assert hth == TARGET
    assert (m, margin) == ("two", script.plane.MARGIN)
    assert wkw["threshold0"] == TARGET and wkw["delay_tol"] == 1e-3


def test_no_crossing_in_the_bracket_is_unreferenced(monkeypatch):
    seen = _fake(monkeypatch, ValueError("no gNa2 in (1.0, 10000.0) nS ..."))
    p = script.measure_point(TASK)
    assert p["status"] == "unreferenced" and p["note"].startswith("no gNa2")
    assert math.isnan(p["gna_ref"]) and math.isnan(p["window_us"])
    assert len(seen) == 1


def test_a_run_that_raises_is_failed_not_unreferenced(monkeypatch):
    _fake(monkeypatch, ValueError("f(a) and f(b) must have different signs"))
    p = script.measure_point(TASK)
    assert p["status"] == "failed" and "different signs" in p["note"]


# msoaxon._solve and _fast raise RuntimeError("integration failed on ...")
# when the solver fails; the point is marked failed, not the sweep aborted
FAILED = RuntimeError("integration failed on [0.0, 5.0]: step size too small")


@pytest.mark.parametrize(
    "stage, kw",
    [
        ("calibration", {"cal": FAILED}),
        ("spike height", {"cal": 596.0, "height": FAILED}),
        ("window", {"cal": 596.0, "window": FAILED}),
    ],
)
def test_an_integration_failure_anywhere_in_the_point_is_failed(
    monkeypatch, stage, kw
):
    _fake(monkeypatch, **kw)
    p = script.measure_point(TASK)
    assert p["status"] == "failed", stage
    assert p["note"] == str(FAILED)
    assert math.isnan(p["window_us"])
    # what was found before the failing run is kept
    if stage != "calibration":
        assert p["gna_ref"] == 596.0 and p["threshold"] == TARGET
    if stage == "window":
        assert p["spike_height"] == 90.0


def _scipy_value_error():
    # the ValueError scipy's root finding raises when solve_ivp locates an
    # event (as mode="exact" did at 8 of 46 points before #275); from scipy
    try:
        brentq(lambda x: x, 1.0, 2.0)
    except ValueError as e:
        return e
    raise AssertionError("brentq did not raise")


@pytest.mark.parametrize("stage", ["spike height", "window"])
def test_a_scipy_value_error_after_calibration_is_failed(monkeypatch, stage):
    err = _scipy_value_error()
    assert "different signs" in str(err)
    kw = {"height": err} if stage == "spike height" else {"window": err}
    _fake(monkeypatch, 596.0, **kw)
    p = script.measure_point(TASK)
    assert p["status"] == "failed", stage
    assert p["note"] == str(err)
    assert p["gna_ref"] == 596.0 and math.isnan(p["window_us"])


@pytest.mark.parametrize("stage", ["spike height", "window"])
@pytest.mark.parametrize(
    "err",
    [
        ValueError("a bug of ours, not scipy's"),
        RecursionError("maximum recursion depth exceeded"),
        NotImplementedError("not written yet"),
    ],
    ids=["ValueError", "RecursionError", "NotImplementedError"],
)
def test_other_errors_after_calibration_propagate(monkeypatch, stage, err):
    kw = {"height": err} if stage == "spike height" else {"window": err}
    _fake(monkeypatch, 596.0, **kw)
    with pytest.raises(type(err)):
        script.measure_point(TASK)


def _raised(call):
    try:
        call()
    except ValueError as e:
        return e
    raise AssertionError("scipy did not raise")


# ValueErrors scipy raises while checking its inputs: our misuse of scipy,
# so a bug to stop on, not a run of the point failing (JJ, 7 Dec 2026)
SCIPY_INPUT_ERRORS = {
    "rhs of the wrong shape": lambda: solve_ivp(
        lambda t, y: np.zeros(3), (0, 1), [1.0, 2.0], method="BDF"
    ),
    "max_step=0": lambda: solve_ivp(
        lambda t, y: -y, (0, 1), [1.0], method="BDF", max_step=0
    ),
    "2-D y0": lambda: solve_ivp(lambda t, y: -y, (0, 1), [[1.0]], method="BDF"),
    "unknown method": lambda: solve_ivp(
        lambda t, y: -y, (0, 1), [1.0], method="XYZ"
    ),
    "invalid bracket": lambda: minimize_scalar(
        lambda x: x * x, bracket=(1, 0.5, 2)
    ),
}


@pytest.mark.parametrize("stage", ["spike height", "window"])
@pytest.mark.parametrize("case", list(SCIPY_INPUT_ERRORS))
def test_scipy_input_validation_after_calibration_propagates(
    monkeypatch, stage, case
):
    err = _raised(SCIPY_INPUT_ERRORS[case])
    kw = {"height": err} if stage == "spike height" else {"window": err}
    _fake(monkeypatch, 596.0, **kw)
    with pytest.raises(ValueError) as caught:
        script.measure_point(TASK)
    assert caught.value is err


@pytest.mark.parametrize("stage", ["spike height", "window"])
def test_the_event_location_message_outside_scipy_propagates(
    monkeypatch, stage
):
    # the message alone is not enough: it must be raised inside scipy
    err = ValueError("f(a) and f(b) must have different signs")
    kw = {"height": err} if stage == "spike height" else {"window": err}
    _fake(monkeypatch, 596.0, **kw)
    with pytest.raises(ValueError):
        script.measure_point(TASK)


@pytest.mark.parametrize(
    "err",
    [RecursionError("maximum recursion depth exceeded"), NotImplementedError()],
    ids=["RecursionError", "NotImplementedError"],
)
def test_runtime_error_subclasses_in_calibration_propagate(monkeypatch, err):
    _fake(monkeypatch, err)
    with pytest.raises(type(err)):
        script.measure_point(TASK)


def test_a_graded_response_at_gna_ref_has_no_window(monkeypatch):
    seen = _fake(monkeypatch, 50.0, height=18.0)
    p = script.measure_point(TASK)
    assert p["status"] == "graded" and p["gna_ref"] == 50.0
    assert math.isnan(p["window_us"]) and len(seen) == 2


def test_a_window_beyond_the_search_is_wide(monkeypatch):
    _fake(monkeypatch, 50.0, window=math.nan)
    assert script.measure_point(TASK)["status"] == "wide"


def _pt(c12, c21, window_us, status="fires"):
    return {
        "couple12": c12,
        "couple21": c21,
        "window_us": window_us,
        "status": status,
    }


def test_locate_uses_the_window_alone_and_only_spiking_points():
    pts = [
        _pt(0.3, 0.2, 157.0),
        _pt(0.5, 0.5, 201.1, status="wide"),  # never located
        _pt(0.8, 0.7, 200.2),
        _pt(0.9, 0.1, 202.0),
    ]
    best, d = script.locate(pts)
    assert (best["couple12"], best["couple21"]) == (0.8, 0.7)
    assert d == pytest.approx((200.2 - 201.1) / 201.1)  # signed: narrower
    with pytest.raises(ValueError, match="no point fires"):
        script.locate([_pt(0.1, 0.1, math.nan, status="unreferenced")])


def test_markdown_has_one_row_per_point():
    pts = [
        {**_pt(0.8, 0.2, 195.7), "gna_ref": 596.1, "spike_height": 93.0},
        {
            **_pt(0.1, 0.1, math.nan, "unreferenced"),
            "gna_ref": math.nan,
            "spike_height": math.nan,
        },
    ]
    rows = script.markdown(pts).splitlines()
    assert len(rows) == 4
    assert "| 0.1 | 0.1 |  | unreferenced | - | - | - | - |" in rows
    assert "| 596.1 | 93.0 | 195.7 | -0.027 |" in rows[3]


def test_one_point_for_real_reaches_the_reference():
    # Goldwyn's forward configuration needs less axonal Na than node 3's
    # lookup point; native mode gives 596.06 nS and 195.9 us
    p = script.measure_point(
        (0.8, 0.2, "exact", TARGET, script.BRACKET, 1e-3, 1e-3)
    )
    assert p["status"] == "fires"
    assert p["gna_ref"] == pytest.approx(596.06, rel=2e-3)
    assert p["threshold"] == pytest.approx(TARGET, rel=1e-3)
    assert p["window_us"] == pytest.approx(195.9, abs=2.0)


@pytest.mark.slow
def test_a_tiny_grid_runs_end_to_end(tmp_path):
    # a subprocess, as test_scripts.py runs scripts: the pool's workers
    # import measure_point from the script run as __main__
    args = ["--step", "0.8", "--mode", "exact", "--quick", "--workers", "2"]
    r = subprocess.run(  # noqa: S603  (this interpreter on the repo's script)
        [sys.executable, str(SCRIPT), *args, "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert "points: 6 fires, 1 unreferenced" in r.stdout
    res = json.loads((tmp_path / "coupling_plane_ref.json").read_text())
    by = {(p["couple12"], p["couple21"]): p for p in res["points"]}
    # the 0.8 grid is (0.1, 0.1), (0.9, 0.1) and (0.9, 0.9); the four
    # landmarks are added
    assert len(by) == 7
    assert by[(0.1, 0.1)]["status"] == "unreferenced"
    assert by[(0.1, 0.1)]["gna_ref"] is None
    for c in [(0.3, 0.2), (0.8, 0.2), (0.8, 0.7), (0.9, 0.1), (0.9, 0.9)]:
        assert by[c]["status"] == "fires"
        assert by[c]["threshold"] == pytest.approx(TARGET, rel=1e-3)
    # of Goldwyn's three, forward coupling needs the least Na ("few sodium
    # channels needed"), and the most forward-only point less still
    stars = [(0.3, 0.2), (0.8, 0.2), (0.8, 0.7)]
    assert min(stars, key=lambda c: by[c]["gna_ref"]) == (0.8, 0.2)
    assert by[(0.9, 0.1)]["gna_ref"] < by[(0.8, 0.2)]["gna_ref"]
    assert res["located"] is not None
    assert res["reference_input_peak_nS"] == pytest.approx(TARGET)
