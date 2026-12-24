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
# the faults of the table at #440 by their letter: 22 in Python, 23 in Rust,
# 8 that were in both (three of them are Rust only now)
COUNTS = {"P": 22, "R": 23, "B": 8, "C": 1}


@pytest.fixture(scope="module")
def pf():
    spec = importlib.util.spec_from_file_location(
        "planted_faults", REPO / "scripts" / "planted_faults.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mark(pf, root):
    """Marks root as `planted_faults.py copy` does."""
    (root / pf.OWN).mkdir()
    (root / pf.OWN / pf.MARK).write_text("a copy\n")


def test_the_table_has_the_faults_it_had(pf):
    faults = pf.table()["fault"]
    assert {k: sum(f[0] == k for f in faults) for k in COUNTS} == COUNTS
    assert "switch" not in faults["C00"] and "edit" not in faults["C00"]
    for fid, fault in faults.items():
        assert ("switch" in fault) == (fid[0] in "RB"), fid
        assert fault["text"]
    both = sorted(k for k, f in faults.items() if k[0] == "B" and "edit" in f)
    assert both == ["B14", "B24", "B25", "B26", "B30"]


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
    with pytest.raises(pf.PlantError, match="is not a copy made by"):
        pf.write_switches(pf.a_copy(tmp_path))
    _mark(pf, tmp_path)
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
    _mark(pf, root)
    monkeypatch.setattr(pf, "table", lambda: TABLE)
    # as if the copy were installed in the interpreter
    here = str(root / "msoaxon" / "__init__.py")
    monkeypatch.setattr(pf, "_probe", lambda *_: here)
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
    log = small / ".planted_faults" / "log"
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


@pytest.mark.parametrize(
    "where",
    [
        # another checkout's package
        "../other/msoaxon/__init__.py",
        # 484: a copy of the package installed inside the copy's folder:
        # child scripts would import it, without the planted faults
        ".venv/Lib/site-packages/msoaxon/__init__.py",
        "msoaxon/sub/__init__.py",
    ],
)
def test_only_the_copy_s_own_package_will_do(
    pf, small, monkeypatch, capsys, where
):
    # without the copy's own msoaxon no test could see a fault, and every
    # fault would count as one that survived
    path = small / where
    path.parent.mkdir(parents=True)
    path.write_text("")
    monkeypatch.setattr(pf, "_probe", lambda *_: str(path))
    assert pf.main(["run", str(small)]) == 2
    got = capsys.readouterr()
    assert got.out == ""
    assert f"imports msoaxon from {path.resolve()}, not {small}" in got.err
    assert "install the copy in it" in got.err


def test_the_interpreter_is_asked_as_a_test_s_child_would_be(
    pf, small, monkeypatch
):
    monkeypatch.undo()  # the real _probe
    # from a folder that is not the copy's top, and without PYTHONPATH
    monkeypatch.setenv("PYTHONPATH", str(small))
    code = "import os; print(os.getcwd()); print(os.environ.get('PYTHONPATH'))"
    cwd, path = pf._probe(sys.executable, small, code).splitlines()
    assert pathlib.Path(cwd).resolve() == (small / pf.OWN).resolve()
    assert path == "None"
    with pytest.raises(pf.PlantError, match="cannot run 'import no_such"):
        pf._probe(sys.executable, small, "import no_such_module_here")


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


def test_only_a_marked_copy_is_ever_changed(pf, small, capsys):
    # 484: a fault planted in a working tree could stay there after a kill
    (small / pf.OWN / pf.MARK).unlink()
    before = (small / "msoaxon" / "x.py").read_bytes()
    for command in ("run", "switches", "restore"):
        assert pf.main([command, str(small)]) == 2
        assert "is not a copy made by" in capsys.readouterr().err
    # nor this checkout, whatever is in it
    with pytest.raises(pf.PlantError, match="no file of a working tree"):
        pf.a_copy(REPO)
    assert (small / "msoaxon" / "x.py").read_bytes() == before
    assert pf.main(["copy", str(small)]) == 2
    assert "is there already" in capsys.readouterr().err


def test_a_killed_run_s_files_are_found_and_put_back(pf, small, capsys):
    path = small / "msoaxon" / "x.py"
    before = path.read_bytes()
    pf.plant(small, TABLE["fault"]["P01"]["edit"], "P01")  # and no restore
    assert b"a + b + 1" in path.read_bytes()
    assert b"\r\n" in path.read_bytes() and b"\r\r" not in path.read_bytes()
    assert [p.name for p in pf.leftover(small)] == ["x.py"]
    assert pf.main(["run", str(small), "P02"]) == 2
    assert "files of a run that did not end" in capsys.readouterr().err
    assert pf.main(["restore", str(small)]) == 0
    assert capsys.readouterr().out.startswith("1 files put back")
    assert path.read_bytes() == before and pf.leftover(small) == []
    assert not list(small.rglob("*.planted-new"))


@pytest.mark.parametrize("file", ["../outside.py", "msoaxon", "msoaxon/no.py"])
def test_a_file_outside_the_copy_is_refused(pf, small, file):
    (small.parent / "outside.py").write_text("a + b\n")
    edits = [{"file": file, "old": "a + b", "new": "a - b"}]
    with pytest.raises(pf.PlantError, match="not a file of its own inside"):
        pf.plant(small, edits, "P01")
    assert (small.parent / "outside.py").read_text() == "a + b\n"
    assert pf.leftover(small) == []


def test_a_link_out_of_the_copy_is_refused(pf, small):
    outside = small.parent / "elsewhere"
    outside.mkdir()
    (outside / "y.py").write_text("a + b\n")
    try:
        (small / "msoaxon" / "linked").symlink_to(outside, True)
    except OSError:
        pytest.skip("no right to make a link here")
    edits = [{"file": "msoaxon/linked/y.py", "old": "a + b", "new": "a"}]
    with pytest.raises(pf.PlantError, match="not a file of its own inside"):
        pf.plant(small, edits, "P01")
    assert (outside / "y.py").read_text() == "a + b\n"


CARGO_FAILS = """
running 3 tests
..F
failures:
    tests::holds

test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out
"""


def test_a_crate_that_does_not_compile_is_no_catch(pf):
    # 484: cargo test exits with 101 for a failed test and a failed build
    assert (
        pf.cargo_outcome(0, "test result: ok. 3 passed; 0 failed") == "passed"
    )
    assert pf.cargo_outcome(101, CARGO_FAILS) == "failed"
    for output in ("error[E0308]: mismatched types\n", "", "0 failed"):
        assert pf.cargo_outcome(101, output).startswith("error (cargo exit 101")
    none_failed = "test result: FAILED. 2 passed; 0 failed; 0 ignored"
    assert pf.cargo_outcome(101, none_failed).startswith("error")
    assert pf.cargo_outcome(1, CARGO_FAILS).startswith("error (cargo exit 1 ")


def test_only_a_named_failed_test_is_a_catch(pf):
    named = "FAILED tests/test_x.py::test_add - assert 4 == 3\n1 failed in 1s\n"
    stop = named + "!!! stopping after 1 failures !!!\n"
    assert pf.pytest_outcome(0, "3 passed", False) == "passed"
    assert pf.pytest_outcome(1, named, False) == "failed"
    assert pf.pytest_outcome(2, stop, True) == "failed"
    # a stopped run without -x, an exit 1 without a failed test, a crash
    assert pf.pytest_outcome(2, stop, False) == "error (pytest exit 2)"
    assert pf.pytest_outcome(2, "Interrupted: 1 error", True).startswith(
        "error"
    )
    assert pf.pytest_outcome(1, "no tests ran", False).startswith("error")
    assert pf.pytest_outcome(3, named, False) == "error (pytest exit 3)"


def test_without_rust_only_the_python_half_is_planted(
    pf, small, monkeypatch, capsys
):
    table = {
        "fault": {
            "C00": {"text": "control"},
            "B14": {
                "text": "both",
                "switch": 14,
                "edit": TABLE["fault"]["P01"]["edit"],
            },
            "R01": {"text": "a Rust fault", "switch": 1},
        },
        "switch": [],
    }
    monkeypatch.setattr(pf, "table", lambda: table)
    assert pf.main(["run", str(small), "--no-rust", "--first"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "--no-rust: not run, Rust only: R01"
    assert [ln.split("\t")[:2] for ln in out[1:3]] == [
        ["C00", "survived"],
        ["B14", "caught"],
    ]
    assert out[3] == "1 of 1 caught"


@pytest.mark.parametrize("at", [1, 2])
def test_a_kill_between_writing_a_file_and_moving_it(
    pf, small, monkeypatch, capsys, at
):
    # 484: a kill before the saved file was in place left `x.py.planted-new`
    # in the folder of saved files; restore took it for a saved file, found
    # no source for it and failed, and no run could start again
    path = small / "msoaxon" / "x.py"
    before = path.read_bytes()
    moves = []

    def killed(src, dst):
        moves.append(dst)
        if len(moves) == at:
            raise KeyboardInterrupt
        return os_replace(src, dst)

    os_replace = pf.os.replace
    monkeypatch.setattr(pf.os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        pf.plant(small, TABLE["fault"]["P01"]["edit"], "P01")
    monkeypatch.setattr(pf.os, "replace", os_replace)
    assert path.read_bytes() == before  # the source was not reached
    backup = small / pf.OWN / "backup" / "msoaxon"
    if at == 1:  # the saved file was written, not moved
        assert pf.leftover(small) == []
        assert pf.unfinished(small) == [backup / "x.py.planted-new"]
    else:  # saved; the planted source was written, not moved
        assert pf.leftover(small) == [backup / "x.py"]
        assert pf.unfinished(small) == [path.with_name("x.py.planted-new")]
    assert pf.main(["run", str(small), "P02"]) == 2
    assert "files of a run that did not end" in capsys.readouterr().err
    assert pf.main(["restore", str(small)]) == 0
    assert capsys.readouterr().out.startswith(f"{at - 1} files put back")
    assert path.read_bytes() == before
    assert pf.leftover(small) == pf.unfinished(small) == []
    assert not list(small.rglob("*.planted-new"))
    assert pf.main(["run", str(small), "P01", "--first"]) == 0


def test_the_saved_and_half_way_files_are_held_to_the_copy_too(pf, small):
    outside = small.parent / "elsewhere"
    outside.mkdir()
    edits = TABLE["fault"]["P01"]["edit"]
    before = (small / "msoaxon" / "x.py").read_bytes()
    try:
        (small / pf.OWN / "backup").symlink_to(outside, True)
    except OSError:
        pytest.skip("no right to make a link here")
    with pytest.raises(pf.PlantError, match="not a path of its own inside"):
        pf.plant(small, edits, "P01")
    assert list(outside.iterdir()) == []
    assert (small / "msoaxon" / "x.py").read_bytes() == before


def test_a_path_out_of_the_copy_is_no_place_for_any_file(pf, small):
    for path in (
        small / ".." / "x.py",
        small / pf.OWN / "backup" / ".." / ".." / ".." / "x.py",
        small.parent / "x.py.planted-new",
    ):
        with pytest.raises(pf.PlantError, match="not a path of its own"):
            pf._within(small, path)
        with pytest.raises(pf.PlantError, match="not a path of its own"):
            pf._replace(small, path, b"no")
    assert not (small.parent / "x.py").exists()
    assert not list(small.parent.glob("*.planted-new"))
    # a folder where the half-way file would go
    (small / "msoaxon" / "x.py.planted-new").mkdir()
    with pytest.raises(pf.PlantError, match="is in the way"):
        pf._replace(small, small / "msoaxon" / "x.py", b"no")
