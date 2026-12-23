"""scripts/planted_faults.py: its table fits the code, and it counts right.

The script itself runs by hand (it costs hours). What runs here is its
`check`, which says when a change of the code has moved the text a fault
is planted in, and its bookkeeping on a package of three lines.
"""

import importlib.util
import pathlib
import shutil
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
# the faults of the table at #440: 22 in Python, 23 in Rust, 8 in both
COUNTS = {"P": 22, "R": 23, "B": 8, "C": 1}


@pytest.fixture(scope="module")
def pf():
    spec = importlib.util.spec_from_file_location(
        "planted_faults", REPO / "scripts" / "planted_faults.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_table_has_the_faults_it_had(pf):
    faults = pf.table()["fault"]
    assert {k: sum(f[0] == k for f in faults) for k in COUNTS} == COUNTS
    assert "switch" not in faults["C00"] and "edit" not in faults["C00"]
    for fid, fault in faults.items():
        assert ("switch" in fault) == (fid[0] in "RB"), fid
        assert fault["text"]


@pytest.mark.repository("the Rust source")
def test_every_fault_fits_the_code(pf, capsys):
    # a failure names the entry of scripts/planted_faults.toml to move to
    # the code's new text
    assert pf.problems() == []
    assert pf.main(["check"]) == 0
    assert capsys.readouterr().out == "every fault fits\n"


@pytest.mark.repository("the Rust source")
def test_a_text_that_moved_is_named(pf, tmp_path):
    for folder in ("msoaxon", "rust/src", "rust/msoaxon-engine/src"):
        shutil.copytree(REPO / folder, tmp_path / folder)
    path = tmp_path / "msoaxon" / "multi.py"
    old = "g_klt[ais] *= klt_scales[1]"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(old, f"{old}  # {old}"), encoding="utf-8")
    assert pf.problems(tmp_path) == [
        f"P01: msoaxon/multi.py: 2 times, not 1: {old!r}"
    ]


@pytest.mark.repository("the Rust source")
def test_the_switches_go_in_once_and_keep_the_line_ends(pf, tmp_path):
    files = sorted({e["file"] for e in pf.table()["switch"]})
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        raw = (REPO / f).read_bytes().replace(b"\r\n", b"\n")
        # one file with the other kind of line end
        if f.endswith("two.rs"):
            raw = raw.replace(b"\n", b"\r\n")
        (tmp_path / f).write_bytes(raw)
    assert pf.switches_in(tmp_path) == set()
    assert pf.write_switches(tmp_path) == len(pf.table()["switch"])
    assert pf.switches_in(tmp_path) == {*range(1, 18), *range(19, 32)}
    for f in files:
        raw = (tmp_path / f).read_bytes()
        assert (b"\r\n" in raw) == f.endswith("two.rs")
        assert b"\r\r" not in raw
        assert b"mutant(" in raw
    before = {f: (tmp_path / f).read_bytes() for f in files}
    with pytest.raises(pf.PlantError, match="has the switches already"):
        pf.write_switches(tmp_path)
    assert before == {f: (tmp_path / f).read_bytes() for f in files}


TABLE = {
    "fault": {
        "C00": {"text": "control"},
        "P01": {
            "text": "one more",
            "edit": [
                {"file": "msoaxon/x.py", "old": "a + b", "new": "a + b + 1"}
            ],
        },
        "P02": {
            "text": "a line no test runs",
            "edit": [{"file": "msoaxon/x.py", "old": "a - b", "new": "b - a"}],
        },
    },
    "switch": [],
}


@pytest.fixture
def small(pf, tmp_path, monkeypatch):
    """A package of three lines with one test, and a table of two faults."""
    root = tmp_path / "copy"
    (root / "msoaxon").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "msoaxon" / "__init__.py").write_bytes(b"")
    (root / "msoaxon" / "x.py").write_bytes(
        b"def add(a, b):\r\n    return a + b\r\n\r\n\r\n"
        b"def sub(a, b):\r\n    return a - b\r\n"
    )
    (root / "tests" / "test_x.py").write_text(
        "from msoaxon import x\n\n\n"
        "def test_add():\n    assert x.add(1, 2) == 3\n"
    )
    monkeypatch.setattr(pf, "table", lambda: TABLE)
    return root


def test_a_run_counts_and_puts_the_files_back(pf, small, capsys):
    before = (small / "msoaxon" / "x.py").read_bytes()
    assert pf.main(["run", str(small), "--first"]) == 1  # one survived
    assert (small / "msoaxon" / "x.py").read_bytes() == before
    out = capsys.readouterr().out.splitlines()
    assert [ln.split("\t")[:2] for ln in out[:3]] == [
        ["C00", "survived"],
        ["P01", "caught"],
        ["P02", "survived"],
    ]
    assert "tests/test_x.py::test_add" in out[1]
    assert out[3] == "1 of 2 caught; survived: P02"
    log = small / "planted_faults_log"
    assert (log / "results.tsv").read_text().splitlines() == out[:3]
    assert "1 failed" in (log / "P01.txt").read_text()
    # without --first too
    assert pf.main(["run", str(small), "P01"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == "1 of 1 caught"


def test_a_control_that_fails_stops_the_run(pf, small, capsys):
    (small / "tests" / "test_x.py").write_text("def test_no():\n    assert 0\n")
    assert pf.main(["run", str(small)]) == 2
    got = capsys.readouterr()
    assert got.out.splitlines()[0].split("\t")[:2] == ["C00", "caught"]
    assert len(got.out.splitlines()) == 1
    assert "the control fails with no fault planted" in got.err


def test_a_fault_that_does_not_fit_is_not_counted(pf, small, capsys):
    path = small / "msoaxon" / "x.py"
    path.write_bytes(path.read_bytes().replace(b"a + b", b"b + a"))
    assert pf.main(["run", str(small), "P01"]) == 2
    got = capsys.readouterr()
    assert got.out == ""
    assert "P01: msoaxon/x.py: 0 times, not 1: 'a + b'" in got.err
    assert pf.main(["run", str(small), "P09"]) == 2
    assert "no such fault: P09" in capsys.readouterr().err


def test_another_checkout_s_package_is_refused(pf, small, capsys):
    # without the copy's own msoaxon no test could see a fault, and every
    # fault would count as one that survived
    shutil.rmtree(small / "msoaxon")
    assert pf.main(["run", str(small), "--python", sys.executable]) == 2
    err = capsys.readouterr().err
    assert "imports msoaxon from" in err and f"not {small}" in err


def test_a_rust_fault_needs_its_switch_in_the_copy(
    pf, small, monkeypatch, capsys
):
    table = {
        "fault": {"R01": {"text": "a Rust fault", "switch": 1}},
        "switch": [
            {
                "file": "msoaxon/x.py",
                "old": "a + b",
                "new": "a + b if not consts::mutant(1) else 0",
            }
        ],
    }
    monkeypatch.setattr(pf, "table", lambda: table)
    assert pf.main(["run", str(small), "R01"]) == 2
    assert "Rust source lacks the switches [1]" in capsys.readouterr().err
