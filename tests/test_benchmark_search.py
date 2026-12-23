"""benchmark_search.py --check must compare every yes/no the searches make.

The EPSG-pair, bilateral-dendrite, window and rheobase searches decide
through _dispatch.response, not spikes(), so
--check has to wrap response too or it reports "mismatches 0" without having
compared anything. A fake model whose spike decision depends on the settled
stop must be counted as a mismatch on both paths.
"""

import collections
import importlib.util
import json
import pathlib

import numpy as np
import pytest

from msoaxon import _dispatch, coincidence, models, synaptic

REPO = pathlib.Path(__file__).resolve().parents[1]
FACTOR = coincidence.FACTOR
T_END = 10.0


def _load_benchmark():
    """Imports scripts/benchmark_search.py as a module.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location(
        "benchmark_search", REPO / "scripts" / "benchmark_search.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_run(disagree, peak_differs=False):
    """Builds a _dispatch._run stand-in that never simulates anything.

    Args:
        disagree: If True, the run spikes with the settled stop on and does
            not spike with it off, so the two settings give different
            yes/no answers. If False, both settings spike.
        peak_differs: If True, the peak axon - soma differs between the two
            settings while the spike decision stays the same.

    Returns:
        A function with _run's signature returning (t, x) for a model
        whose soma is column 0 and axon is column 1 or node - 1.
    """

    def run(
        cell,
        stim,
        start,
        stop,
        amp,
        t_end,
        *,
        stop_on_spike,
        stop_when_settled,
        **kw,
    ):
        model, _, node, _ = models._resolve(cell)
        spiked = stop_when_settled or not disagree
        t = np.array([0.0, 1.0 if spiked else t_end])
        x = np.zeros((2, max(node, 2)))
        axon = node - 1 if model == "multi" else 1
        x[-1, axon] = stop_on_spike if spiked else 0.0
        if peak_differs and not stop_when_settled:
            x[0, axon] = 2 * stop_on_spike
        return t, x

    return run


@pytest.fixture
def instrumented(monkeypatch):
    """Runs benchmark_search.instrument on a fake model, undone afterwards.

    Yields:
        A function (disagree, peak_differs=False) -> stats that installs the
        fake model and the --check wrappers and returns the live stats dict.
    """
    bench = _load_benchmark()
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", True)
    monkeypatch.setattr(_dispatch, "_run", _dispatch._run)
    monkeypatch.setattr(_dispatch, "response", _dispatch.response)
    monkeypatch.setattr(_dispatch, "spikes", _dispatch.spikes)
    monkeypatch.setattr(_dispatch, "search", _dispatch.search)

    def install(disagree, peak_differs=False):
        monkeypatch.setattr(
            _dispatch, "_run", _fake_run(disagree, peak_differs)
        )
        stats = collections.defaultdict(float)
        bench.instrument(stats, True)
        return stats

    return install


def _epsg_pair_decision():
    """One yes/no of the EPSG-pair threshold search, through coincidence."""
    return coincidence._spikes(
        "multi",
        100.0,
        0.1,
        3,
        -68.0,
        synaptic.EPSG_TAU,
        ("EPSGpair", 1, None),
        {},
    )


def _spikes_decision():
    """One yes/no through _dispatch.spikes, as the BinarySearch.m port."""
    cell = models._Resolved("multi", -68.0, 3, {})
    return _dispatch.spikes(cell, "step", 0.0, 1.0, 100.0, T_END, factor=FACTOR)


def test_check_flags_disagreeing_response(instrumented):
    stats = instrumented(disagree=True)
    assert _epsg_pair_decision() is True  # the settled-stop answer is kept
    assert stats["mismatches"] == 1
    assert stats["runs"] == 1  # the check's own run is not counted


def test_check_flags_disagreeing_spikes(instrumented):
    stats = instrumented(disagree=True)
    assert _spikes_decision() is True
    assert stats["mismatches"] == 1
    assert stats["runs"] == 1


def test_check_passes_agreeing_model(instrumented):
    stats = instrumented(disagree=False)
    assert _epsg_pair_decision() is True
    assert _spikes_decision() is True
    assert stats["mismatches"] == 0
    assert stats["runs"] == 2
    assert stats["decisions"] == 2  # both were compared: check_published.py


def test_check_compares_spike_flag_not_peak(instrumented):
    stats = instrumented(disagree=False, peak_differs=True)
    assert _epsg_pair_decision() is True
    assert stats["mismatches"] == 0
    assert _dispatch.STOP_WHEN_SETTLED is True  # restored after the re-run


def _source(delay, amp):  # no PairSource: such a search stays in Python
    return synaptic.PairSource()(delay, amp)


def test_a_search_from_python_is_counted_by_its_probes(monkeypatch):
    run, calls = _dispatch._run, []

    def seen(*args, **kw):
        calls.append(kw.get("_decide"))
        return run(*args, **kw)

    monkeypatch.setattr(_dispatch, "_run", seen)
    for name in ("spikes", "response", "search"):
        monkeypatch.setattr(_dispatch, name, getattr(_dispatch, name))
    stats = collections.defaultdict(float)
    _load_benchmark().instrument(stats, False)
    coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.1, events=_source
    )
    assert "search" not in calls  # its first run checks the cell
    assert stats["runs"] == len(calls) > 1
    assert stats["sim_ms"] > 0


@pytest.fixture
def bench(monkeypatch):
    """The script as a module, with _dispatch's functions put back after."""
    for name in ("_run", "spikes", "response", "search", "STOP_WHEN_SETTLED"):
        monkeypatch.setattr(_dispatch, name, getattr(_dispatch, name))
    return _load_benchmark()


def test_a_whole_search_is_not_counted_and_the_pass_from_python_is(bench):
    """448: every search printed "runs 0": they run whole in Rust now."""
    stats = collections.defaultdict(float)
    bench.instrument(stats, False)
    assert stats["from_python"] == 0.0
    search = bench.cases()[6][2]  # EPSG pair two, delay 0.1
    whole = search(1e-3)
    assert stats["runs"] == 0  # no run of it comes back to Python
    stats["from_python"] = 1.0
    assert search(1e-3) == whole
    assert stats["runs"] > 1 and stats["sim_ms"] > stats["runs"]


def test_the_benchmark_prints_counts_that_are_not_zero(
    bench, monkeypatch, tmp_path, capsys
):
    two = [c for c in bench.cases() if c[0] == "EPSG pair two, delay 0.1"]
    monkeypatch.setattr(bench, "cases", lambda: two)
    monkeypatch.setattr(
        "sys.argv", ["benchmark_search.py", "--out", str(tmp_path)]
    )
    bench.main()
    saved = json.loads((tmp_path / "settled-stop_tol0.0001.json").read_text())
    (row,) = saved["rows"]
    assert row["runs"] > 1 and row["sim_ms"] > 0 and row["wall_s"] > 0
    assert row["counted_pass_same_value"] is True
    assert saved["total"]["runs"] == row["runs"]
    assert "second pass" in saved["counted"]
    out = capsys.readouterr().out
    assert f"runs {row['runs']:4d}" in out and "runs    0" not in out
    assert "returned the same value each time" in out


def test_the_help_says_which_pass_is_timed_and_which_is_counted(bench):
    text = " ".join(bench.__doc__.split())
    assert "whole in Rust" in text and "second pass" in text
    assert "are not counted" not in text


def test_check_without_the_settled_stop_is_refused(
    bench, monkeypatch, tmp_path, capsys
):
    # review of #480: both runs of each decision were then without the stop,
    # and "0 mismatches of 301 decisions" had compared nothing
    monkeypatch.setattr(bench, "cases", lambda: pytest.fail("ran a search"))
    monkeypatch.setattr(
        "sys.argv",
        [
            "benchmark_search.py",
            "--check",
            "--no-settled-stop",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert e.value.code == 2
    err = " ".join(capsys.readouterr().err.split())
    assert "With --no-settled-stop both runs would be without it" in err
    assert not (tmp_path / "out").exists()
    assert "--check with --no-settled-stop is refused" in " ".join(
        bench.__doc__.split()
    )


def test_check_compares_a_run_with_the_stop_and_one_without(
    bench, monkeypatch, tmp_path
):
    seen = []
    real = bench._dispatch._run

    def run(*a, **kw):
        seen.append(bench._dispatch.STOP_WHEN_SETTLED)
        return real(*a, **kw)

    monkeypatch.setattr(bench._dispatch, "_run", run)
    two = [c for c in bench.cases() if c[0] == "EPSG pair two, delay 0.1"]
    monkeypatch.setattr(bench, "cases", lambda: two)
    monkeypatch.setattr(
        "sys.argv", ["benchmark_search.py", "--check", "--out", str(tmp_path)]
    )
    bench.main()
    saved = json.loads((tmp_path / "settled-stop_tol0.0001.json").read_text())
    (row,) = saved["rows"]
    assert row["decisions"] > 1 and row["mismatches"] == 0
    # the counted pass: every decision once with the stop and once without
    assert seen.count(True) >= row["decisions"]
    assert seen.count(False) >= row["decisions"]
