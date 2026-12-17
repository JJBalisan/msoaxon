"""The package version matches pyproject.toml, the changelog and the crate."""

import pathlib
import tomllib

import msoaxon

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    with (ROOT / "pyproject.toml").open("rb") as f:
        assert msoaxon.__version__ == tomllib.load(f)["project"]["version"]


def test_changelog_has_an_entry_for_this_version():
    # between releases main's version is the next one's, with .dev0 (#325)
    release, dev, _ = msoaxon.__version__.partition(".dev")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert (f"## {release} (" in changelog) == (not dev)
    assert not dev or "## Unreleased" in changelog


def test_crate_version_matches_the_package():
    # msoaxon-fast carries msoaxon's version, bumped in the same release PR
    # (#57); the crate's pyproject.toml, Cargo.toml and Cargo.lock all say so.
    with (ROOT / "rust" / "pyproject.toml").open("rb") as f:
        assert tomllib.load(f)["project"]["version"] == msoaxon.__version__
    cargos = msoaxon.__version__.replace(".dev", "-dev.")  # its spelling
    with (ROOT / "rust" / "Cargo.toml").open("rb") as f:
        assert tomllib.load(f)["package"]["version"] == cargos
    with (ROOT / "rust" / "Cargo.lock").open("rb") as f:
        crate = [
            p for p in tomllib.load(f)["package"] if p["name"] == "msoaxon-fast"
        ]
    assert [p["version"] for p in crate] == [cargos]
