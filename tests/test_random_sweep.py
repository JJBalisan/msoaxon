"""scripts/random_sweep.py: msoaxon against the reference (#28)."""

import importlib.util
import json
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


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


def test_the_cells_away_from_rest_get_one_line(tmp_path):
    # 440: each such cell printed a NotAtRestWarning of several lines. Only
    # a pool hands the warnings of its workers on, and its workers have to
    # import the script: so the script itself, with two workers
    done = subprocess.run(
        [
            sys.executable,
            *("-W", "default"),
            str(REPO / "scripts" / "random_sweep.py"),
            *("--quick", "--workers", "2", "--out-dir", str(tmp_path)),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    found = json.loads((tmp_path / "random_sweep.json").read_text())
    assert (found["runs"], found["unstable"]) == (10, 2)
    err = done.stderr.splitlines()
    (line,) = [x for x in err if "NotAtRestWarning" in x]
    # the pool hands each text on once: warnings, not cells (two here)
    assert line.startswith("1 distinct NotAtRestWarning(s), from cells")
    assert "the first: the 45-compartment cell starts at" in line
    # the others come through as they did
    assert sum("StimulusWarning: the ramp2 puts" in x for x in err) == 1


def test_other_warnings_are_issued_as_they_were(rs):
    def call():
        warnings.warn("one", rs._common.NotAtRestWarning, stacklevel=1)
        warnings.warn("two", rs._common.StimulusWarning, stacklevel=1)
        warnings.warn("three", rs._common.NotAtRestWarning, stacklevel=1)
        return 7

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert rs.away_from_rest(call) == (7, ["one", "three"])
    assert [(str(w.message), w.category) for w in caught] == [
        ("two", rs._common.StimulusWarning)
    ]
    assert caught[0].filename == __file__  # where it was issued, not here


@pytest.mark.parametrize("kind", ["NotAtRestWarning", "StimulusWarning"])
def test_a_warning_made_an_error_still_is_one(rs, kind):
    category = getattr(rs._common, kind)

    def call():
        warnings.warn("stop", category, stacklevel=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", category)
        with pytest.raises(category, match="stop"):
            rs.away_from_rest(call)


def test_the_seed_fixes_the_draws(rs):
    def drawn(seed):
        rng = np.random.default_rng(seed)
        return [rs.draw(rng).describe() for _ in range(20)]

    assert drawn(11) == drawn(11)
    assert drawn(11) != drawn(12)


@pytest.mark.parametrize(
    ("at_fine", "expected"),
    [(0.05, 0), (1.5, 1), (float("nan"), 1), ("msoaxon: too small", 1)],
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


@pytest.mark.parametrize("which", ["msoaxon", "reference"])
def test_a_run_that_fails_is_reported(rs, monkeypatch, which):
    def run(*args, **kw):
        raise RuntimeError("Step size is too small")

    module = rs.msoaxon if which == "msoaxon" else rs.against_reference
    monkeypatch.setattr(module, "run", run)
    found = rs.sweep(2, workers=1)
    assert [x["error"] for x in found["failed"]] == [
        f"{which}: Step size is too small"
    ] * 2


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
def test_a_trace_with_a_gap_fails_the_sweep(
    rs, tmp_path, monkeypatch, damage, error
):
    """Both passed: the check came after the interpolation."""
    real = rs.msoaxon.run
    times = rs.test_golden.TIMES

    def run(cell, *args, **kw):
        t, x = (np.array(a) for a in real(cell, *args, **kw))
        # a run that is repeated at FINE is whole there
        return damage(times, t, x) if cell.tol != rs.FINE else (t, x)

    monkeypatch.setattr(rs.msoaxon, "run", run)
    status, found = _main(rs, tmp_path, "--runs", "2")
    assert status == 1
    assert found["stable"] == 0
    assert len(found["failed"]) == 2
    for x in found["failed"]:
        assert x["error"].startswith("msoaxon: the trace")
        assert error in x["error"]


def test_an_unstable_rest_counts_in_every_run_of_the_cell(rs):
    """The cell's membrane is cached, and only its building warns."""
    cell = rs.Multi(-58.0, membrane=rs.MEMBRANES[2])
    run = rs.Run(cell, "EPSG", 10.0, 1, 0)
    limits = np.arange(1.0, 20.0), 1e-3, 1e-3
    assert [rs.compare(run, *limits)[0] for _ in range(2)] == [True, True]


def test_a_difference_from_the_reference_is_measured(rs, monkeypatch):
    """A shift of 1 mV, against a tolerance of 0.5 mV."""
    real = rs.msoaxon.run

    def run(*args, **kw):
        t, x = real(*args, **kw)
        return t, x + 1

    monkeypatch.setattr(rs.msoaxon, "run", run)
    drawn = rs.Run(rs.Two(), "EPSGpair", 20.0, 1, 0)
    bad, times = rs.compare(drawn, np.arange(1.0, 20.0), 0.0, 0.5)
    assert not bad
    assert times == pytest.approx(2.0, abs=0.01)
