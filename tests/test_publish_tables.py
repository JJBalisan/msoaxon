"""scripts/publish_tables.py: a table that fails, the record, the paths (#177).

--out-dir resolves against the caller's working
directory, for the logs and the children's outputs alike.
"""

import importlib.util
import json
import pathlib
import textwrap

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "publish_tables", REPO / "scripts" / "publish_tables.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _child(tmp_path, body):
    """A stand-in table script: parses --out-dir, then body."""
    path = tmp_path / "child.py"
    path.write_text(
        textwrap.dedent(
            """\
            import argparse, pathlib, sys
            ap = argparse.ArgumentParser()
            ap.add_argument("--out-dir")
            a = ap.parse_args()
            out = pathlib.Path(a.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "ran").write_text(a.out_dir)
            """
        )
        + textwrap.dedent(body)
    )
    return path


@pytest.fixture
def pt():
    return _load()


@pytest.mark.repository("its git history")
def test_a_child_that_fails_fails_the_run(pt, tmp_path, monkeypatch):
    bad = _child(tmp_path, "print('stopped')\nsys.exit(3)\n")
    monkeypatch.setattr(pt, "TABLES", {"bad": str(bad), "later": str(bad)})
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out)])
    assert e.value.code == "failed: ['bad', 'later']"  # exit status 1
    records = json.loads((out / "provenance.json").read_text())
    assert [r["exit_status"] for r in records.values()] == [3, 3]
    assert (out / "bad.txt").read_text().strip() == "stopped"


@pytest.mark.repository("its git history")
def test_the_callers_mode_does_not_reach_a_table(pt, tmp_path, monkeypatch):
    child = _child(
        tmp_path, "import os\nprint(os.environ.get('MSOAXON_MODE'))\n"
    )
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    pt.main(["--out-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "t.txt").read_text().strip() == "None"


@pytest.mark.repository("its git history")
def test_a_run_is_recorded_with_absolute_paths(pt, tmp_path, monkeypatch):
    child = _child(tmp_path, "")
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    monkeypatch.chdir(tmp_path)
    pt.main(["--out-dir", "rel"])  # relative to the caller's directory
    out = tmp_path / "rel"
    assert (out / "t" / "ran").read_text() == str(out / "t")
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["exit_status"] == 0
    assert pathlib.Path(rec["output"]) == out / "t.txt"
    assert (out / "t.txt").exists()
    assert "tree" in rec  # the tree hash survives a squash merge
