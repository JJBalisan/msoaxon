"""scripts/random_sweep.py: native against exact mode on random runs (#28)."""

import importlib.util
import json
import os
import pathlib
import sys

import numpy as np
import pytest

from msoaxon import _fast

REPO = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    _fast.effective("native") != "native", reason="needs native mode"
)


@pytest.fixture
def rs(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "random_sweep", REPO / "scripts" / "random_sweep.py"
    )
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "random_sweep", mod)  # its dataclass
    spec.loader.exec_module(mod)
    return mod


def _main(rs, out, *args):
    """The exit status, and the JSON it wrote."""
    status = 0
    try:
        rs.main(["--workers", "1", "--out-dir", str(out), *args])
    except SystemExit as e:
        status = e.code
    return status, json.loads((out / "random_sweep.json").read_text())


def test_the_quick_sweep_agrees(rs, tmp_path):
    status, found = _main(rs, tmp_path, "--quick")
    assert status == 0
    assert (found["runs"], found["seed"]) == (10, rs.SEED)
    assert (found["stable"], found["unstable"]) == (8, 2)
    assert 0 < found["worst"] < 1
    assert found["past"] == found["failed"] == []


def test_the_seed_fixes_the_draws(rs):
    def drawn(seed):
        rng = np.random.default_rng(seed)
        return [rs.draw(rng).describe() for _ in range(20)]

    assert drawn(11) == drawn(11)
    assert drawn(11) != drawn(12)


@pytest.mark.parametrize(
    ("at_fine", "expected"),
    [(0.05, 0), (1.5, 1), (float("nan"), 1), ("native: too small", 1)],
)
def test_an_outlier_that_stays_at_a_finer_tolerance_fails(
    rs, tmp_path, monkeypatch, at_fine, expected
):
    """Beside it, an unstable rest may differ by any amount."""
    results = iter([(False, 0.5), (False, 2.5), (True, 1e9), (False, 0.1)])

    def compare(run, *limits):
        return (False, at_fine) if run.cell.tol == rs.FINE else next(results)

    monkeypatch.setattr(rs, "compare", compare)
    status, found = _main(rs, tmp_path, "--runs", "4")
    assert status == expected
    assert (found["stable"], found["unstable"]) == (3, 1)
    assert found["worst"] == 2.5
    (past,) = found["past"]
    assert past["times_tolerance"] == 2.5


def test_a_run_that_fails_is_reported_and_the_mode_put_back(rs, monkeypatch):
    real = rs.msoaxon.run

    def run(*args, **kw):
        if os.environ[_fast.MODE_ENV] == "native":
            raise RuntimeError("Step size is too small")
        return real(*args, **kw)

    monkeypatch.setattr(rs.msoaxon, "run", run)
    for before in (None, "fast"):
        if before is None:
            monkeypatch.delenv(_fast.MODE_ENV, raising=False)
        else:
            monkeypatch.setenv(_fast.MODE_ENV, before)
        found = rs.sweep(2, workers=1)
        assert os.environ.get(_fast.MODE_ENV) == before
    assert len(found["failed"]) == 2
    assert found["failed"][0]["error"] == "native: Step size is too small"


def _nan_between(times, t, x):
    """One soma sample that no comparison time is interpolated from."""
    i = np.searchsorted(t, times)
    free = set(range(1, len(t) - 1)) - set(i) - set(i - 1)
    x[min(free, key=lambda k: abs(t[k] - 8)), 0] = np.nan
    return t, x


def _cut_off(times, t, x):
    """np.interp holds the last voltage for the times after it."""
    return t[t < 12], x[t < 12]


@pytest.mark.parametrize(
    ("damage", "error"),
    [(_nan_between, "missing"), (_cut_off, "does not cover")],
)
def test_a_native_trace_with_a_gap_fails_the_sweep(
    rs, tmp_path, monkeypatch, damage, error
):
    """Both passed: the check came after the interpolation."""
    real = rs.msoaxon.run
    times = rs.golden().TIMES

    def run(cell, *args, **kw):
        t, x = (np.array(a) for a in real(cell, *args, **kw))
        native = os.environ[_fast.MODE_ENV] == "native"
        # a run that is repeated at FINE is whole there
        return damage(times, t, x) if native and cell.tol != rs.FINE else (t, x)

    monkeypatch.setattr(rs.msoaxon, "run", run)
    status, found = _main(rs, tmp_path, "--runs", "2")
    assert status == 1
    assert found["stable"] == 0
    assert len(found["failed"]) == 2
    for x in found["failed"]:
        assert x["error"].startswith("native: the trace")
        assert error in x["error"]


def test_a_fallback_to_exact_mode_is_an_error(rs, monkeypatch):
    """It would compare exact mode with itself and find no difference."""
    monkeypatch.setattr(_fast, "_ext", None)
    drawn = rs.Run(rs.Two(), "EPSGpair", 20.0, 1, 0)
    with pytest.raises(UserWarning, match="running mode"):
        rs.compare(drawn, np.arange(1.0, 20.0), 1e-3, 1e-3)


def test_an_unstable_rest_counts_in_every_run_of_the_cell(rs):
    """The cell's membrane is cached, and only its building warns."""
    cell = rs.Multi(-58.0, membrane=rs.MEMBRANES[2])
    run = rs.Run(cell, "EPSG", 10.0, 1, 0)
    limits = np.arange(1.0, 20.0), 1e-3, 1e-3
    assert [rs.compare(run, *limits)[0] for _ in range(2)] == [True, True]


def test_a_difference_between_the_modes_is_measured(rs, monkeypatch):
    """A shift of 1 mV in native mode, against a tolerance of 0.5 mV."""
    real = rs.msoaxon.run

    def run(*args, **kw):
        t, x = real(*args, **kw)
        return t, x + (os.environ[_fast.MODE_ENV] == "native")

    monkeypatch.setattr(rs.msoaxon, "run", run)
    drawn = rs.Run(rs.Two(), "EPSGpair", 20.0, 1, 0)
    bad, times = rs.compare(drawn, np.arange(1.0, 20.0), 0.0, 0.5)
    assert not bad
    assert times == pytest.approx(2.0, abs=0.01)
