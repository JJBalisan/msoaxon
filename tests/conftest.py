"""Fixtures shared by the test modules."""

import importlib.util
import pathlib
import sys

import pytest

from msoaxon import _fast, _solve

# Only an unpacked source package has this file. Not a check for the files
# themselves: one missing from the repository must still fail its test.
IN_SOURCE_PACKAGE = (pathlib.Path(__file__).parents[1] / "PKG-INFO").exists()

# Tests that build a forkserver context directly. Windows has no forkserver
# (the pool there spawns), so they cannot run; the other tests cover the
# spawn path.
NO_FORKSERVER_ON_WINDOWS = {
    "tests/test_analysis.py::test_pools_never_fork",
    "tests/test_fast.py::test_pool_workers_inherit_the_mode_env",
}


def pytest_addoption(parser):
    """Adds --skip-exact-equivalence, which CI sets outside nightly runs.

    An option and not `-m`: a second -m would replace the jobs' own.
    """
    parser.addoption(
        "--skip-exact-equivalence",
        action="store_true",
        help="leave out the tests marked exact_equivalence (#228)",
    )


def pytest_collection_modifyitems(config, items):
    """Drops what --skip-exact-equivalence leaves out, skips what cannot run.

    That is, the tests marked `repository` in an unpacked source package, and
    those that need a forkserver context on Windows.
    """
    if config.getoption("--skip-exact-equivalence"):
        marked = [i for i in items if i.get_closest_marker("exact_equivalence")]
        config.hook.pytest_deselected(items=marked)
        items[:] = [i for i in items if i not in marked]
    if IN_SOURCE_PACKAGE:
        for item in items:
            if marker := item.get_closest_marker("repository"):
                reason = f"needs the repository: {marker.args[0]}"
                item.add_marker(pytest.mark.skip(reason=reason))
    if sys.platform != "win32":
        return
    skip = pytest.mark.skip(reason="Windows has no forkserver start method")
    for item in items:
        if item.nodeid in NO_FORKSERVER_ON_WINDOWS:
            item.add_marker(skip)


@pytest.fixture
def fresh_quiet_cache():
    """Starts the test, and leaves it, with an empty quiet-prefix cache."""
    _solve.clear_quiet_cache()
    yield
    _solve.clear_quiet_cache()


@pytest.fixture
def load_script():
    """Returns a function that imports scripts/<name>.py as a module."""

    def load(name):
        path = pathlib.Path(__file__).parents[1] / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def native(monkeypatch):
    """Runs the test in native mode, which 2.0.0 keeps (exact mode goes)."""
    if _fast.effective("native") != "native":
        pytest.skip("no native extension")
    monkeypatch.setenv("MSOAXON_MODE", "native")
