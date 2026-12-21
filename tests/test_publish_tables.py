"""scripts/publish_tables.py records only a mode that actually ran (#177).

A table published as native must fail, not fall back to the reference:
the driver refuses to start when the asked-for mode cannot run here, a
child that falls back to mode="exact" fails the run, and the provenance
records the mode that ran. --out-dir resolves against the caller's working
directory, for the logs and the children's outputs alike.
"""

import importlib.util
import json
import pathlib
import textwrap

import pytest

from msoaxon import _fast

REPO = pathlib.Path(__file__).resolve().parents[1]
FALLBACK = (
    'mode="native" asked for, but the msoaxon-fast extension is not '
    'installed (uv sync --extra fast); running mode="exact"'
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "publish_tables", REPO / "scripts" / "publish_tables.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _child(tmp_path, body):
    """A stand-in table script: parses --out-dir and --mode, then body."""
    path = tmp_path / "child.py"
    path.write_text(
        textwrap.dedent(
            """\
            import argparse, pathlib, sys, warnings
            ap = argparse.ArgumentParser()
            ap.add_argument("--out-dir")
            ap.add_argument("--mode")
            a, _ = ap.parse_known_args()
            out = pathlib.Path(a.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "ran").write_text(a.out_dir)
            """
        )
        + textwrap.dedent(body)
    )
    return path


@pytest.fixture
def pt(monkeypatch):
    mod = _load()
    # the driver's own check sees "native" as runnable, whatever this
    # machine has; each test that wants otherwise patches it again
    monkeypatch.setattr(_fast, "effective", lambda mode: mode or "native")
    return mod


def test_refuses_a_mode_that_cannot_run(pt, tmp_path, monkeypatch):
    child = _child(tmp_path, "")
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    monkeypatch.setattr(_fast, "effective", lambda mode: "exact")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out), "--mode", "native"])
    assert e.value.code == 2
    assert not (out / "t" / "ran").exists()  # no table ran
    assert not (out / "provenance.json").exists()


@pytest.mark.repository("its git history")
def test_native_only_tables_run_in_native_mode_only(pt, tmp_path, monkeypatch):
    child = str(_child(tmp_path, ""))
    tables = {"t": child, "sweep": child}
    monkeypatch.setattr(pt, "TABLES", tables)
    monkeypatch.setattr(pt, "NATIVE_ONLY", frozenset({"sweep"}))
    for mode, ran in (
        ("exact", {"t"}),
        ("fast", {"t"}),
        ("native", set(tables)),
    ):
        out = tmp_path / mode
        pt.main(["--out-dir", str(out), "--mode", mode])
        assert set(json.loads((out / "provenance.json").read_text())) == ran
    out = tmp_path / "asked"
    with pytest.raises(SystemExit) as e:
        pt.main(
            ["--out-dir", str(out), "--mode", "exact", "--only", "t", "sweep"]
        )
    assert e.value.code == 2
    assert not out.exists()  # refused before the first table


@pytest.mark.repository("its git history")
def test_child_warning_fallback_fails_the_run(pt, tmp_path, monkeypatch):
    """The warning itself stops the child, before it can finish."""
    child = _child(
        tmp_path, f"warnings.warn({FALLBACK!r})\nprint('child finished')\n"
    )
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out)])
    assert e.value.code not in (0, None)
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["exit_status"] != 0
    assert rec["mode_asked"] == "native"
    assert rec["mode_ran"] != "native"
    log = (out / "t.txt").read_text()
    assert "Invalid -W option" not in log  # the filter parsed
    assert "child finished" not in log  # and raised


@pytest.mark.repository("its git history")
def test_printed_fallback_fails_the_run(pt, tmp_path, monkeypatch):
    """A fallback that is only logged, exit status 0, still fails it."""
    child = _child(tmp_path, f"print({FALLBACK!r}, file=sys.stderr)\n")
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out)])
    assert e.value.code not in (0, None)
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["exit_status"] != 0
    assert rec["mode_ran"] == "exact"


@pytest.mark.repository("its git history")
def test_native_run_records_mode_and_absolute_paths(pt, tmp_path, monkeypatch):
    child = _child(tmp_path, "")
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    monkeypatch.chdir(tmp_path)
    pt.main(["--out-dir", "rel"])  # relative to the caller's directory
    out = tmp_path / "rel"
    assert (out / "t" / "ran").read_text() == str(out / "t")
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["exit_status"] == 0
    assert rec["mode_asked"] == rec["mode_ran"] == "native"
    assert pathlib.Path(rec["output"]) == out / "t.txt"
    assert (out / "t.txt").exists()
    assert "tree" in rec  # the tree hash survives a squash merge
