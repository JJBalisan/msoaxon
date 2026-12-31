"""msoaxon cannot be imported without msoaxon-core of its own version (#321).

Up to 1.14.0 it warned and ran the numpy reference instead.
"""

import importlib.metadata
import pathlib
import subprocess
import sys
import types
import warnings

import pytest
import script_env

from msoaxon import _fast, _version

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLONE = "`uv sync --reinstall-package msoaxon-core`"


def missing(name):
    raise ModuleNotFoundError(f"No module named {name!r}", name=name)


def versions(**installed):
    """Stands in for importlib.metadata.version."""

    def version(package):
        try:
            return installed[package.replace("-", "_")]
        except KeyError:
            raise importlib.metadata.PackageNotFoundError(package) from None

    return version


def built_as(version, without=()):
    """Stands in for the extension; None: one that tells no version.

    `without`: the names that an older build of this version does not have.
    """
    told = {"SolverBuildError": ValueError, "SolverError": RuntimeError}
    if version is not None:
        told["__version__"] = version
    for name in without:
        del told[name]
    return types.SimpleNamespace(**told)


def refusal(import_module, version):
    with pytest.raises(ImportError) as err:
        _fast._import_ext(import_module, version)
    return str(err.value)


@pytest.fixture
def v2(monkeypatch):
    monkeypatch.setattr(_version, "__version__", "2.0.0")


@pytest.fixture
def clone(monkeypatch, tmp_path):
    """Returns a function that puts msoaxon in a clone, or not in one."""

    def place(there):
        if there:
            (tmp_path / "rust").mkdir()
            (tmp_path / "rust" / "Cargo.toml").touch()
        monkeypatch.setattr(
            _fast, "__file__", str(tmp_path / "msoaxon" / "_fast.py")
        )

    return place


def test_a_missing_extension_is_an_error(v2):
    assert refusal(missing, versions()).startswith(
        "msoaxon 2.0.0 needs its compiled part, msoaxon-core, which is not "
        "installed. "
    )


@pytest.mark.parametrize(
    "error",
    [
        ImportError("dlopen(msoaxon_core.abi3.so): symbol not found"),
        ModuleNotFoundError("No module named 'numpy.core'", name="numpy.core"),
    ],
)
def test_an_extension_that_does_not_load_is_an_error(v2, error):
    def broken(name):
        raise error

    message = refusal(broken, versions(msoaxon_core="2.0.0"))
    assert message.startswith(
        f"msoaxon 2.0.0 cannot load the installed msoaxon-core ({error}). "
    )


@pytest.mark.parametrize("theirs", ["1.15.0", "2.0.0.dev0", "2.0.0rc1", None])
def test_an_extension_of_another_version_is_an_error(v2, theirs):
    """The released wheel beside main's package gave a ValueError (#325).

    Also with 1.15.0 and its wheel installed, then newer source checked out:
    msoaxon's own version is the source's, not the metadata's.
    """
    installed = {"msoaxon": "1.15.0"}
    if theirs:
        installed["msoaxon_core"] = theirs
    for told in {theirs, None}:  # an older extension tells no version
        message = refusal(
            lambda name, v=told: built_as(v), versions(**installed)
        )
        assert message.startswith(
            "msoaxon 2.0.0 cannot use the installed msoaxon-core "
            f"{theirs or 'of unknown version'}: their versions must be equal. "
        )


@pytest.mark.parametrize("theirs", ["2.0.0rc1", None])
def test_a_module_loaded_before_an_update_is_an_error(v2, theirs):
    """The metadata is the new one's; the old binary ran unnoticed."""
    updated = versions(msoaxon_core="2.0.0")
    message = refusal(lambda name: built_as(theirs), updated)
    assert message.startswith(
        "msoaxon 2.0.0 cannot use the msoaxon-core that is loaded, built as "
        f"{theirs or 'a version it does not tell, so an older one'}, although "
        "2.0.0 is installed. Restart Python: "
    )


def test_a_module_of_this_version_needs_no_metadata(v2):
    ext = built_as("2.0.0")
    assert _fast._import_ext(lambda name: ext, versions()) is ext


def test_metadata_of_another_version_is_an_error(v2):
    """An update on disk under a module of this version: a new import of
    either would be of the other version."""
    message = refusal(
        lambda name: built_as("2.0.0"), versions(msoaxon_core="2.0.1")
    )
    assert "cannot use the installed msoaxon-core 2.0.1: their" in message


@pytest.mark.parametrize("there", [True, False])
@pytest.mark.parametrize(
    "without",
    [
        ("SolverError",),
        ("SolverBuildError",),
        ("SolverBuildError", "SolverError"),
    ],
)
def test_an_older_build_of_this_version_is_an_error(v2, clone, without, there):
    """Else the first solver failure was an AttributeError (#343)."""
    clone(there)
    ext = built_as("2.0.0", without)
    for installed in ({"msoaxon_core": "2.0.0"}, {}):
        message = refusal(lambda name: ext, versions(**installed))
        assert message.startswith(
            "msoaxon 2.0.0 cannot use the msoaxon-core 2.0.0 that is loaded: "
            "it was built from older source of the same version (it has no "
            f"{' and no '.join(without)}). Restart Python after the repair. "
        )
        # the advice is the one for an extension that is not there
        advice = refusal(missing, versions()).partition("not installed. ")[2]
        assert advice
        assert message.endswith(advice)


def test_the_real_extension_tells_its_version():
    assert _fast._ext.__version__ == _version.__version__


def test_a_release_candidate_needs_its_own_extension(monkeypatch):
    """2.0.0rc1 goes out before 2.0.0, and neither works with the other's."""
    ext = built_as("2.0.0rc1")
    monkeypatch.setattr(_version, "__version__", "2.0.0rc1")
    same = versions(msoaxon_core="2.0.0rc1")
    assert _fast._import_ext(lambda name: ext, same) is ext
    for theirs in ("2.0.0", "2.0.0rc2"):
        other = built_as(theirs)
        message = refusal(
            lambda name, v=other: v, versions(msoaxon_core=theirs)
        )
        assert f"2.0.0rc1 cannot use the installed msoaxon-core {theirs}" in (
            message
        )


def test_the_package_under_its_old_name_is_an_error(v2):
    """Without msoaxon-core, an old msoaxon-fast is named (#321)."""
    tried = []

    def look(name):
        tried.append(name)
        missing(name)

    message = refusal(look, versions(msoaxon_fast="1.14.0"))
    assert tried == ["msoaxon_core"]
    assert message.startswith(
        "msoaxon 2.0.0 cannot use the installed msoaxon-fast 1.14.0: "
        "it is now called msoaxon-core. "
    )


def test_the_old_package_beside_the_new_one_does_not_matter(v2):
    ext = built_as("2.0.0")
    both = versions(msoaxon_core="2.0.0", msoaxon_fast="1.14.0")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fast._import_ext(lambda name: ext, both) is ext


def test_in_a_clone_the_message_ends_with_the_clones_command(v2, clone):
    clone(True)
    message = refusal(missing, versions())
    assert message.endswith(
        f"In this clone, run {CLONE} "
        "(it compiles, which needs Rust: https://rustup.rs)."
    )
    assert "pip install" not in message


@pytest.mark.parametrize("version", ["2.0.0", "2.0.0rc1"])
def test_elsewhere_the_message_names_the_wheel(monkeypatch, clone, version):
    """msoaxon-core may not be on PyPI, and uv's environments have no pip."""
    clone(False)
    monkeypatch.setattr(_version, "__version__", version)
    message = refusal(missing, versions())
    assert message.endswith(
        f"Run `uv pip install --reinstall msoaxon-core=={version}` (without "
        "uv: `pip install --force-reinstall ...`). If it is not found, run "
        "`uv pip install --reinstall <wheel>` with the msoaxon_core wheel of "
        f"release {version} for your computer, from "
        "https://github.com/JJBalisan/msoaxon/releases"
    )
    assert "uv sync" not in message


HIDDEN = "import sys; sys.modules['msoaxon_core'] = None; "


def python(code, *args):
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        env=script_env.script_env(),
        check=False,
    )


@pytest.mark.parametrize(
    "code",
    [
        "import msoaxon",
        "import msoaxon.synaptic",  # no part of the package gets by it
        "import runpy; runpy.run_path(sys.argv[1], run_name='__main__')",
    ],
    ids=["package", "module", "script"],
)
def test_nothing_runs_without_the_extension(code):
    """In a process of its own: one plain error."""
    script = ROOT / "scripts" / "combine_all.py"
    r = python(HIDDEN + code, str(script))
    assert r.returncode == 1
    last = r.stderr.strip().splitlines()[-1]
    assert last.startswith(f"ImportError: msoaxon {_version.__version__} ")
    assert "msoaxon-core" in last


def test_the_version_can_be_read_without_the_extension():
    """From its file: `import msoaxon._version` imports the package first."""
    code = "import runpy; print(runpy.run_path(sys.argv[1])['__version__'])"
    r = python(HIDDEN + code, _version.__file__)
    assert r.stdout.strip() == _version.__version__, r.stderr
