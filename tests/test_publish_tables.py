"""scripts/publish_tables.py: a table that fails, the record, the paths (#177).

--out-dir resolves against the caller's working
directory, for the logs and the children's outputs alike.
"""

import importlib.util
import json
import os
import pathlib
import shlex
import subprocess
import sys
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


@pytest.mark.repository("its git history")
def test_a_command_with_spaces_can_be_replayed(pt, tmp_path, monkeypatch):
    # old: "uv run <script> --out-dir <dir with spaces>": not the interpreter
    # that ran, and it split at the space when replayed
    child = _child(tmp_path, "")
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    out = tmp_path / "out dir"
    pt.main(["--out-dir", str(out)])
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["executable"] == sys.executable == rec["argv"][0]
    assert rec["argv"][2:] == ["--out-dir", str(out / "t")]
    assert rec["shell"] in ("cmd", "posix")
    assert {"python", "msoaxon", "numpy", "scipy"} <= set(rec["versions"])
    assert rec["cwd"] == str(REPO)
    # both records run again, with the directory of the spaces
    for command in (
        rec["argv"],
        rec["command"]
        if sys.platform == "win32"
        else shlex.split(rec["command"]),
    ):
        (out / "t" / "ran").unlink()
        done = subprocess.run(command, cwd=rec["cwd"], check=False)
        assert done.returncode == 0
        assert (out / "t" / "ran").read_text() == str(out / "t")


@pytest.mark.skipif(sys.platform != "win32", reason="cmd is Windows'")
def test_a_command_keeps_its_arguments_in_cmd(pt, tmp_path):
    show = tmp_path / "show.py"
    show.write_text("import json, sys; print(json.dumps(sys.argv[1:]))")
    args = [r"D:\A&B", "D:\\A&B\\", "a (1)", "x^y", "plain", "D:\\C D\\"]
    line = pt.quoted([sys.executable, str(show), *args])
    batch = tmp_path / "run.cmd"
    batch.write_text(f"@echo off\n{line}\n")
    done = subprocess.run(
        ["cmd", "/d", "/c", str(batch)],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout) == args


def _no_run(pt, monkeypatch):
    """Fails the test if a table or git runs."""

    def never(*a, **kw):
        raise AssertionError(f"ran {a}")

    monkeypatch.setattr(pt, "run_one", never)
    monkeypatch.setattr(pt, "git", never)


def test_without_git_it_stops_with_a_message(pt, tmp_path, monkeypatch):
    # #448, old: FileNotFoundError and its traceback, from subprocess
    _no_run(pt, monkeypatch)
    monkeypatch.setattr(pt.shutil, "which", lambda name: None)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out)])
    assert "needs git" in e.value.code
    assert "none on the PATH" in e.value.code
    assert not out.exists()  # nothing was started


def test_a_source_package_in_another_repository_is_refused(
    pt, tmp_path, monkeypatch
):
    # #448, old: git answered from the folder above, with the commit of
    # that other repository
    if pt.shutil.which("git") is None:
        pytest.skip("needs git")
    outer = tmp_path / "other"
    unpacked = outer / "vendor" / "msoaxon-2.0.0"
    unpacked.mkdir(parents=True)
    (unpacked / "pyproject.toml").write_text('[project]\nname = "msoaxon"\n')
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "another project",
        ],
    ):
        subprocess.run(cmd, cwd=outer, check=True)  # noqa: S603
    # git does answer there: with the other repository's commit
    seen = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=unpacked,
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(seen.stdout.strip()) == 40
    _no_run(pt, monkeypatch)
    monkeypatch.setattr(pt, "REPO", unpacked)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out)])
    assert "is not one" in e.value.code
    assert str(unpacked) in e.value.code
    assert not out.exists()


def test_what_counts_as_the_checkout(pt, tmp_path):
    assert not pt.is_checkout(tmp_path)  # no .git, no pyproject
    (tmp_path / ".git").write_text("gitdir: elsewhere\n")  # as in a worktree
    assert not pt.is_checkout(tmp_path)  # no pyproject
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "other"\n')
    assert not pt.is_checkout(tmp_path)  # another project's checkout
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "msoaxon"\n')
    assert pt.is_checkout(tmp_path)


@pytest.mark.repository("its git history")
def test_the_repository_itself_is_a_checkout(pt):
    assert pt.is_checkout(pt.REPO)
    pt.need_git()


def _another_repository(folder):
    """Makes a repository with one commit; returns the commit."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "file.txt").write_text("another project\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    for cmd in (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "another project",
        ],
        ["git", "tag", "--no-sign", "v1.1.1"],
        ["git", "rev-parse", "HEAD"],
    ):
        done = subprocess.run(  # noqa: S603
            cmd, cwd=folder, env=env, capture_output=True, text=True, check=True
        )
    return done.stdout.strip()


@pytest.mark.repository("its git history")
def test_git_dir_of_another_checkout_is_not_recorded(pt, tmp_path, monkeypatch):
    # review of #480: with GIT_DIR and GIT_WORK_TREE at another checkout its
    # commit was recorded, with tree_clean true
    other = tmp_path / "other"
    theirs = _another_repository(other)
    ours = pt.git("rev-parse", "HEAD")
    tree = pt.git("rev-parse", "HEAD^{tree}")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / ".git" / "index"))
    monkeypatch.setenv("GIT_COMMON_DIR", str(other / ".git"))
    # git itself, asked plainly, answers for the other checkout
    plain = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607
        cwd=pt.REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert plain.stdout.strip() == theirs != ours
    assert pt.git("rev-parse", "HEAD") == ours
    assert os.path.samefile(pt.git_top(), pt.REPO)
    child = _child(tmp_path, "")
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    out = tmp_path / "out"
    pt.main(["--out-dir", str(out)])
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["commit"] == ours and rec["tree"] == tree
    assert set(pt.GIT_SELECTORS) >= {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_CEILING_DIRECTORIES",
    }
    assert not set(pt.GIT_SELECTORS) & set(pt.git_env())


@pytest.mark.parametrize("dot_git", ["an empty folder", "a file of no use"])
def test_a_git_folder_that_git_does_not_take_is_refused(
    pt, tmp_path, monkeypatch, dot_git
):
    # review of #480: an unpacked copy with an empty .git folder, inside
    # another repository, passed the check of the folder and recorded the
    # commit of the repository around it
    if pt.shutil.which("git") is None:
        pytest.skip("needs git")
    outer = tmp_path / "other"
    unpacked = outer / "vendor" / "msoaxon-2.0.0"
    unpacked.mkdir(parents=True)
    (unpacked / "pyproject.toml").write_text('[project]\nname = "msoaxon"\n')
    _another_repository(outer)
    if dot_git == "an empty folder":
        (unpacked / ".git").mkdir()
    else:
        (unpacked / ".git").write_text("not a gitdir line\n")
    monkeypatch.setattr(pt, "REPO", unpacked)
    assert pt.is_checkout(unpacked)  # the look of one
    monkeypatch.setattr(pt, "run_one", lambda *a, **kw: pytest.fail("ran"))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        pt.main(["--out-dir", str(out)])
    assert "would say nothing of these files" in e.value.code
    assert str(unpacked) in e.value.code
    assert not out.exists()
    top = pt.git_top()  # the repository around it, or none
    assert top is None or os.path.samefile(top, outer)


@pytest.mark.parametrize("name", ["caf\u00e9", "M\u0101ori"])
def test_a_checkout_in_a_folder_with_letters_beyond_ascii(
    pt, tmp_path, monkeypatch, name
):
    # fourth check of #480: git for Windows writes the folder in UTF-8,
    # and read in the code page it was another folder (or no text at all)
    if pt.shutil.which("git") is None:
        pytest.skip("needs git")
    top = tmp_path / name
    try:
        top.mkdir()
    except (OSError, UnicodeError):
        pytest.skip("this file system takes no such name")
    (top / "pyproject.toml").write_text('[project]\nname = "msoaxon"\n')
    _another_repository(top)
    monkeypatch.setattr(pt, "REPO", top)
    assert os.path.samefile(pt.git_top(), top)
    pt.need_git()


@pytest.mark.repository("its git history")
def test_a_table_s_own_version_is_not_another_checkout_s(
    pt, tmp_path, monkeypatch
):
    # re-check of #480: the commit recorded was ours, but the table script
    # was started with GIT_DIR and GIT_WORK_TREE as they were, and the
    # "version" in its own JSON was the other checkout's
    other = tmp_path / "other"
    _another_repository(other)  # tagged v1.1.1
    ours = pt.git("describe", "--tags", "--always", "--dirty")
    for name, value in (
        ("GIT_DIR", other / ".git"),
        ("GIT_WORK_TREE", other),
        ("GIT_INDEX_FILE", other / ".git" / "index"),
        ("GIT_COMMON_DIR", other / ".git"),
    ):
        monkeypatch.setenv(name, str(value))
    child = _child(
        tmp_path,
        """\
        import json, os
        from msoaxon import plotting
        (out / "t.json").write_text(json.dumps({
            "meta": plotting.meta(vars(a)),
            "git": sorted(k for k in os.environ if k.startswith("GIT_")),
        }))
        """,
    )
    monkeypatch.setattr(pt, "TABLES", {"t": str(child)})
    out = tmp_path / "out"
    pt.main(["--out-dir", str(out)])
    table = json.loads((out / "t" / "t.json").read_text())
    assert not set(table["git"]) & set(pt.GIT_SELECTORS)
    assert table["meta"]["version"] == ours
    assert "v1.1.1" not in table["meta"]["version"]
    rec = json.loads((out / "provenance.json").read_text())["t"]
    assert rec["exit_status"] == 0
    assert rec["commit"] == pt.git("rev-parse", "HEAD")
