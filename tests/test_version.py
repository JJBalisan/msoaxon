"""The package version matches pyproject.toml, the changelog and the crate."""

import pathlib
import tomllib

import pytest

import msoaxon

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    with (ROOT / "pyproject.toml").open("rb") as f:
        assert msoaxon.__version__ == tomllib.load(f)["project"]["version"]


def test_changelog_has_an_entry_for_this_version():
    heading = f"## {msoaxon.__version__} ("
    assert heading in (ROOT / "CHANGELOG.md").read_text()


@pytest.mark.repository("rust/")
def test_crate_version_matches_the_package():
    # msoaxon-fast carries msoaxon's version, bumped in the same release PR
    # (#57); the crate's pyproject.toml, Cargo.toml and Cargo.lock all say so.
    with (ROOT / "rust" / "pyproject.toml").open("rb") as f:
        assert tomllib.load(f)["project"]["version"] == msoaxon.__version__
    with (ROOT / "rust" / "Cargo.toml").open("rb") as f:
        assert tomllib.load(f)["package"]["version"] == msoaxon.__version__
    with (ROOT / "rust" / "Cargo.lock").open("rb") as f:
        crate = [
            p for p in tomllib.load(f)["package"] if p["name"] == "msoaxon-fast"
        ]
    assert [p["version"] for p in crate] == [msoaxon.__version__]


@pytest.mark.repository("rust/")
def test_the_crate_carries_the_repositorys_licence():
    # rust/ is packaged on its own, so it has a copy of the file
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert (ROOT / "rust" / "LICENSE").read_text(encoding="utf-8") == text
    projects = [
        tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        for path in (ROOT / "pyproject.toml", ROOT / "rust" / "pyproject.toml")
    ]
    for project in projects:
        assert project["license-files"] == ["LICENSE"]
        assert project["classifiers"] == projects[0]["classifiers"]
