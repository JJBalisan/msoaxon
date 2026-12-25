"""scripts/coincidence_window.py at a node without a calibrated gNa2 (#438).

`--node 7` made the output folder and the pool and ran jobs before it
failed, with a message about an argument of the Python call. It is refused
where the arguments are read now, and --gna2 gives the value.
"""

import argparse
import importlib.util
import json
import pathlib
import sys

import pytest

import msoaxon

pytestmark = pytest.mark.repository("scripts/")
SCRIPT = pathlib.Path(__file__).parents[1] / "scripts" / "coincidence_window.py"


class PoolAskedError(Exception):
    """Stops the script at the point where it makes its pool."""


@pytest.fixture
def start(monkeypatch, tmp_path):
    """Returns a function that starts the script; no pool is ever made."""
    spec = importlib.util.spec_from_file_location("window_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def process_pool(*args):
        raise PoolAskedError

    monkeypatch.setattr(msoaxon, "process_pool", process_pool)

    def go(*args):
        argv = ["coincidence_window.py", "--out-dir", str(tmp_path / "out")]
        monkeypatch.setattr(sys, "argv", [*argv, *args])
        script.main()

    go.script = script
    return go


@pytest.mark.parametrize("node", ["2", "4", "7", "45"])
def test_another_node_without_gna2_is_refused_first(
    start, node, tmp_path, capsys
):
    with pytest.raises(SystemExit) as e:
        start("--node", node)
    assert e.value.code == 2
    said = " ".join(capsys.readouterr().err.split())
    assert f"--node {node} needs --gna2" in said
    assert "params" not in said
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "args",
    [
        ("--node", "1", "--gna2", "140"),
        ("--node", "46", "--gna2", "140"),
        ("--node", "7", "--gna2", "-1"),
        ("--node", "7", "--gna2", "nan"),
        ("--node", "7", "--gna2", "inf"),
    ],
)
def test_a_value_no_run_takes_is_refused_first(start, args, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        start(*args)
    assert e.value.code == 2
    assert "error: " in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--node", "3"),
        ("--node", "5"),
        ("--node", "7", "--gna2", "140"),
        ("--node", "7", "--gna2", "0"),
        ("--node", "3", "--gna2", "118"),
    ],
)
def test_the_others_go_on_to_the_pool(start, args):
    with pytest.raises(PoolAskedError):
        start(*args)


def test_the_value_reaches_each_two_and_only_when_it_is_given(start):
    script = start.script
    multi, twocpt, goldwyn = script.CONFIGS
    for cname in (twocpt, goldwyn):
        plain = dict(script.make_cell(cname, 3).params or ())
        assert "gNa2" not in plain
        given = dict(script.make_cell(cname, 7, 90.0).params)
        assert given == {**plain, "gNa2": 90.0}
        assert msoaxon.run(
            script.make_cell(cname, 7, 90.0), "step", 0.2, 0.6, 50.0, 1.0
        )[0].size
    assert script.make_cell(multi, 7, 90.0) == script.make_cell(multi, 7)


def test_the_saved_arguments_name_gna2_only_when_it_is_given(start):
    given = start.script.saved_args
    old = {"node": 3, "quick": True}
    assert given(argparse.Namespace(**old, gna2=None)) == old
    new = given(argparse.Namespace(**old, gna2=90.0))
    assert json.loads(json.dumps(new)) == {**old, "gna2": 90.0}
