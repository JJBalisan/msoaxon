"""scripts/combine_all.py: a saved run redrawn from its JSON."""

import numpy as np
import pytest


@pytest.mark.parametrize("digits", [6, 12])
def test_a_pulse_at_the_end_of_a_rounded_run_keeps_its_samples(
    digits, load_script
):
    # 1.14.0 rounded the times to 6 digits: 101.00045 became 101
    graph = {"start": 101.0001, "stop": 101.0004, "tEnd": 101.00045}
    t = np.array([float(f"{v:.{digits}g}") for v in (0.0, 50.0, 101.00045)])
    x = np.column_stack([t, -t])
    with_switches = load_script("combine_all").with_switches
    grid, states = with_switches(graph, t, x)
    assert ((grid > graph["start"]) & (grid < graph["stop"])).sum() >= 24
    assert grid[-1] <= graph["tEnd"] and np.all(np.diff(grid) > 0)
    assert states[-1] == pytest.approx([grid[-1], -grid[-1]], abs=1e-3)


class _RanError(Exception):
    """A model was run."""


@pytest.fixture
def combine(load_script, monkeypatch):
    """The script, with model runs that only say that they were asked for."""
    import msoaxon  # noqa: PLC0415

    def run(*a, **kw):
        raise _RanError

    monkeypatch.setattr(msoaxon, "mso_axon", run)
    monkeypatch.setattr(msoaxon, "two_cpt", run)
    return load_script("combine_all")


@pytest.mark.parametrize(
    "bad, said",
    [
        (["--graph", "Countour"], "invalid choice: 'Countour'"),
        (["--graph", "modelcomparison"], "invalid choice"),
        (["--window", "8", "4"], "--window needs two times with T0 < T1"),
        (["--window", "4", "4"], "T0 < T1"),
        (["--window", "nan", "4"], "T0 < T1"),
        (["--factor", "-30"], "--factor must be a number of 0 or more"),
        (["--factor=-0.5"], "--factor must be"),
        (["--factor", "nan"], "--factor must be"),
        (["--factor", "inf"], "--factor must be"),
    ],
)
def test_a_wrong_argument_is_refused_before_the_runs(
    combine, capsys, bad, said
):
    # #448, old: a wrong --graph failed in graphing(), after the three runs;
    # a reversed --window and a negative --factor were taken
    with pytest.raises(SystemExit) as e:  # not _RanError: no run was asked
        combine.main(bad)
    assert e.value.code == 2
    assert said in capsys.readouterr().err


def test_a_missing_output_folder_is_refused_before_the_runs(
    combine, capsys, tmp_path
):
    # #448, old: FileNotFoundError from savefig, after the three runs
    out = tmp_path / "no such folder" / "comparison.png"
    with pytest.raises(SystemExit) as e:
        combine.main(["--out", str(out)])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "does not exist" in err and "no such folder" in err
    assert not out.parent.exists()  # and it is not made either


@pytest.mark.parametrize(
    "good",
    [
        [],
        ["--factor", "0"],
        ["--window", "4", "8"],
        ["--window", "0", "20"],
        ["--graph", "ModelComparison2"],
    ],
)
def test_arguments_that_can_be_drawn_reach_the_runs(combine, tmp_path, good):
    with pytest.raises(_RanError):
        combine.main([*good, "--out", str(tmp_path / "comparison.png")])
    with pytest.raises(_RanError):  # a bare name: the working directory
        combine.main([*good, "--out", "comparison"])
    with pytest.raises(_RanError):  # no --out: the figure is shown
        combine.main(good)


def test_the_script_names_every_graph_that_can_be_drawn(combine):
    from msoaxon import plotting  # noqa: PLC0415

    assert sorted(combine.GRAPHS) == sorted(plotting._GRAPH_TYPES)
    assert combine.arguments([]).graph in combine.GRAPHS


def test_a_replot_is_not_held_to_the_checks_of_a_run(combine):
    # it draws from a file: --factor and --window are not used
    a = combine.arguments(["--replot", "x.json", "--factor", "-1"])
    assert a.replot == "x.json"
