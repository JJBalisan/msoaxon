"""The package version matches pyproject.toml, the changelog and the crate."""

import pathlib
import re
import subprocess
import sys
import tomllib

import pytest

import msoaxon

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_version_matches_pyproject():
    with (ROOT / "pyproject.toml").open("rb") as f:
        assert msoaxon.__version__ == tomllib.load(f)["project"]["version"]


def test_version_is_the_source_s_not_the_metadata_s():
    """An editable install without a sync had an old one, or had none (#325)."""
    code = (
        "import importlib.metadata as m\n"
        "real = m.version\n"
        "def version(name):\n"
        "    if name != 'msoaxon': return real(name)\n"
        "    raise m.PackageNotFoundError(name)\n"
        "m.version = version\n"
        "import msoaxon\n"
        "print(msoaxon.__version__)"
    )
    r = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert r.stdout.strip() == msoaxon.__version__


def test_changelog_has_an_entry_for_this_version():
    # between releases main's version is the next one's, with .dev0 (#325)
    release, dev, _ = msoaxon.__version__.partition(".dev")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert (f"## {release} (" in changelog) == (not dev)
    assert not dev or "## Unreleased" in changelog


@pytest.mark.repository("rust/")
def test_crate_version_matches_the_package():
    # msoaxon-core carries msoaxon's version, bumped in the same release PR
    # (#57); the crate's pyproject.toml, Cargo.toml and Cargo.lock all say so.
    with (ROOT / "rust" / "pyproject.toml").open("rb") as f:
        assert tomllib.load(f)["project"]["version"] == msoaxon.__version__
    cargos = msoaxon.__version__.replace(".dev", "-dev.")  # its spelling
    with (ROOT / "rust" / "Cargo.toml").open("rb") as f:
        assert tomllib.load(f)["package"]["version"] == cargos
    with (ROOT / "rust" / "Cargo.lock").open("rb") as f:
        crate = [
            p for p in tomllib.load(f)["package"] if p["name"] == "msoaxon-core"
        ]
    assert [p["version"] for p in crate] == [cargos]


def test_msoaxon_requires_the_crate_of_its_own_version():
    """Always, and not only for the extra `fast`, which is empty now (#321)."""
    with (ROOT / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)["project"]
    core = [d for d in project["dependencies"] if d.startswith("msoaxon")]
    assert core == [f"msoaxon-core=={msoaxon.__version__}"]
    assert project["optional-dependencies"] == {"fast": []}


@pytest.mark.repository("rust/")
@pytest.mark.parametrize(
    "folder", [ROOT, ROOT / "rust"], ids=["msoaxon", "core"]
)
def test_the_readme_works_on_pypi(folder):
    """PyPI shows it without the repository: a relative link is dead there."""
    project = (folder / "pyproject.toml").read_text(encoding="utf-8")
    assert tomllib.loads(project)["project"]["readme"] == "README.md"
    text = (folder / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s]+)", text)
    assert links
    assert [x for x in links if not x.startswith("https://")] == []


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
