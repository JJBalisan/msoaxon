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


def cargos(version):
    """Returns Python's version as Cargo spells it, for all that we use."""
    m = re.fullmatch(
        r"(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?(?:\.dev(\d+))?", version
    )
    assert m, f"{version} is not written as Python's tools write it"
    base, kind, n, dev = m.groups()
    kind = {"a": "alpha", "b": "beta"}.get(kind, kind)
    tail = ([kind, n] if kind else []) + (["dev", dev] if dev else [])
    return base + ("-" + ".".join(tail) if tail else "")


@pytest.mark.parametrize(
    ("version", "cargo"),
    [
        ("2.0.0", "2.0.0"),
        ("2.0.0.dev0", "2.0.0-dev.0"),
        ("2.0.0rc1", "2.0.0-rc.1"),
        ("2.0.0rc2.dev0", "2.0.0-rc.2.dev.0"),  # main, after 2.0.0rc1
    ],
)
def test_cargos_spelling(version, cargo):
    assert cargos(version) == cargo


@pytest.mark.parametrize("version", ["2.0.0-rc.1", "2.0.0-rc1", "2.0.0.rc1"])
def test_a_version_has_one_spelling(version):
    """The metadata would hold 2.0.0rc1, and the import compares the text."""
    with pytest.raises(AssertionError):
        cargos(version)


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
    cargo = cargos(msoaxon.__version__)
    with (ROOT / "rust" / "Cargo.toml").open("rb") as f:
        assert tomllib.load(f)["package"]["version"] == cargo
    with (ROOT / "rust" / "Cargo.lock").open("rb") as f:
        crate = [
            p for p in tomllib.load(f)["package"] if p["name"] == "msoaxon-core"
        ]
    assert [p["version"] for p in crate] == [cargo]


@pytest.mark.repository("rust/ and .github")
def test_maturin_keeps_libpython_out_of_the_wheel_and_not_a_feature():
    """#464: pyo3's `extension-module` feature is deprecated and gone here.

    maturin sets PYO3_BUILD_EXTENSION_MODULE in its place from 1.9.4, so no
    older one may build the crate: its wheel would link libpython on Linux.
    The one that builds the release's files (.github/build-constraints.txt,
    and the same version in wheel-build.yml) is in the range too.
    """
    with (ROOT / "rust" / "pyproject.toml").open("rb") as f:
        project = tomllib.load(f)
    (requirement,) = project["build-system"]["requires"]
    low, high = re.fullmatch(r"maturin>=([\d.]+),<(\d+)", requirement).groups()

    def version(text):
        return tuple(int(x) for x in text.split("."))

    assert version(low) >= (1, 9, 4)
    assert "features" not in project["tool"]["maturin"]
    with (ROOT / "rust" / "Cargo.toml").open("rb") as f:
        cargo = tomllib.load(f)
    assert "extension-module" not in cargo["dependencies"]["pyo3"]["features"]
    assert not any(
        "extension-module" in str(v) for v in cargo.get("features", {}).values()
    )
    files = [
        *(ROOT / "rust" / n for n in ("pyproject.toml", "Cargo.toml")),
        ROOT / "rust" / "msoaxon-engine" / "Cargo.toml",
        *(ROOT / ".github" / "workflows").glob("*.yml"),
    ]
    for path in files:  # nor is it turned on from a command line
        text = path.read_text(encoding="utf-8")
        assert "pyo3/extension-module" not in text, path
        assert '"extension-module"' not in text, path
    pinned = (ROOT / ".github" / "build-constraints.txt").read_text("utf-8")
    (built,) = re.findall(r"^maturin==(\S+) ", pinned, re.M)
    assert version(low) <= version(built) < (int(high),)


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


def test_the_readme_links_to_the_release_it_installs():
    """PyPI keeps a release's README: a link to main shows later pages (#447).

    The links name the tag of the version in the pip line. Two stay on main:
    CONTRIBUTING.md, which is about work on main, and LICENSE.
    """
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    release = re.search(r"pip install msoaxon==(\S+)", text).group(1)
    links = re.findall(
        r"github\.com/JJBalisan/msoaxon/(?:blob|tree)/([^/)\s]+)/([^)\s]*)",
        text,
    )
    assert {path for ref, path in links if ref == "main"} == {
        "CONTRIBUTING.md",
        "LICENSE",
    }
    # v1.14.0 keeps the MATLAB files, and nothing else is read there
    old = {path for ref, path in links if ref == "v1.14.0"}
    assert old and all(path.endswith((".m", ".mat")) for path in old)
    assert {ref for ref, _ in links} == {"main", "v1.14.0", f"v{release}"}
    assert f"tree/v{release}/scripts)" in text


@pytest.mark.repository("docs/")
def test_the_pages_install_the_release_that_the_readme_installs():
    """A release changes the README's pip line: the pages' lines follow it."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    release = re.search(r"pip install msoaxon==(\S+)", readme).group(1)
    found = {
        page.name: re.findall(
            r"pip install msoaxon==(\S+)", page.read_text(encoding="utf-8")
        )
        for page in sorted((ROOT / "docs").glob("*.md"))
    }
    found = {name: versions for name, versions in found.items() if versions}
    assert found == {"index.md": [release], "quickstart.md": [release]}


@pytest.mark.repository("rust/")
def test_the_crates_readme_links_to_its_release():
    """As the README of msoaxon, whose pip line names the release (#549)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    release = re.search(r"pip install msoaxon==(\S+)", readme).group(1)
    text = (ROOT / "rust" / "README.md").read_text(encoding="utf-8")
    links = re.findall(
        r"github\.com/JJBalisan/msoaxon/(?:blob|tree)/([^/)\s]+)/([^)\s]*)",
        text,
    )
    assert {path for ref, path in links if ref == "main"} == {"LICENSE"}
    assert {ref for ref, _ in links} == {"main", f"v{release}"}


@pytest.mark.repository("rust/")
def test_the_crate_carries_the_repositorys_licence():
    # rust/ is packaged on its own, so it has a copy of the file
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert (ROOT / "rust" / "LICENSE").read_text(encoding="utf-8") == text
    projects = [
        tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        for path in (ROOT / "pyproject.toml", ROOT / "rust" / "pyproject.toml")
    ]
    assert projects[0]["license-files"] == ["LICENSE"]
    # and the licences of the crates compiled into it (test_third_party.py)
    notice = "THIRD-PARTY-LICENSES.txt"
    assert projects[1]["license-files"] == ["LICENSE", notice]
    for project in projects:
        # the field of PEP 639: no licence classifier may stand beside it
        assert project["license"] == "GPL-3.0-only"
        assert "classifiers" not in project
