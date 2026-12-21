"""Fixtures shared by the test modules."""

import importlib.util
import os
import pathlib
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest

from msoaxon import _fast, _solve, multi, two

if sys.platform == "win32":
    import winreg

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


def processor_name():
    """The processor's name as the system gives it, or what is left of it.

    Some numpy results depend on the processor (its SIMD code rounds
    differently: #28, tests/test_reference.py), so a log has to say which one
    ran them (#341). Never raises: a log line is no reason to fail a run.
    """
    try:
        if sys.platform == "win32":
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform == "darwin":
            out = subprocess.run(
                [shutil.which("sysctl"), "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            return out.stdout.strip()
        # Linux: the first of these lines. A model name is missing on arm,
        # where the implementer and the part identify the core.
        info = {}
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                key, _, value = line.partition(":")
                info.setdefault(key.strip().lower(), value.strip())
        for key in ("model name", "hardware", "cpu model"):
            if info.get(key):
                return info[key]
        implementer, part = info.get("cpu implementer"), info.get("cpu part")
        return f"CPU implementer {implementer} part {part}"
    except Exception as err:  # noqa: BLE001
        return f"unknown ({type(err).__name__})"


def numpy_simd():
    """The SIMD features that numpy uses on this processor, as one line."""
    try:
        cpu = np._core._multiarray_umath.__cpu_features__
        used = " ".join(sorted(name for name, on in cpu.items() if on))
    except Exception as err:  # noqa: BLE001
        used = f"unknown ({type(err).__name__})"
    off = os.environ.get("NPY_DISABLE_CPU_FEATURES")
    return f"numpy {np.__version__} SIMD: {used or 'none'}" + (
        f" (NPY_DISABLE_CPU_FEATURES={off})" if off else ""
    )


def pytest_sessionstart(session):
    """Names the processor in the log (#341), even with -q, which has no header.

    Only the process that prints the log: an xdist worker has no terminal.
    """
    terminal = session.config.pluginmanager.get_plugin("terminalreporter")
    if terminal is None:
        return
    terminal.write_line(
        f"processor: {processor_name()} ({platform.machine()}, "
        f"{os.cpu_count()} logical CPUs); {numpy_simd()}"
    )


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


# TODO(#321): the files whose tests still use exact or fast mode; the next
# pull request empties this
STILL_USE_OLD_MODES = {
    "test_checked_run",  # by scripts/random_sweep.py
    "test_fast",
    "test_initiation",
    "test_input_validation",
    "test_jing_deprivation",
    "test_kht2",
    "test_khurana_2011",
    "test_kv7",
    "test_late_spike",
    "test_measure",
    "test_model_kw",
    "test_no_scipy_integrate",
    "test_parity",
    "test_publish_tables",
    "test_random_sweep",
    "test_reference",
    "test_resonance",
    "test_rest",
    "test_scott_na",
    "test_scripts",
    "test_search_validation",
    "test_settled",
    "test_settled_cutoff",
    "test_settled_low_criterion",
    "test_solve",
    "test_somatic",
    "test_spike_edges",
    "test_spline",
    "test_stimulus",
    "test_text_numbers",
    "test_two_fixed_h",
    "test_two_gate_h",
    "test_two_knobs",
    "test_whole_cell_presets",
    "test_whole_runs",
}


@pytest.fixture(autouse=True)
def _only_native_mode(request, monkeypatch):
    """Fails a test that uses exact or fast mode without saying so (#321).

    The marker old_modes, or exact_equivalence, says so. Such tests are
    deleted with the two modes; every other test has to work without them. Not
    seen: what a module does when it is imported, and other processes.
    """
    if (
        os.environ.get(_fast.MODE_ENV) in ("exact", "fast")  # some CI jobs
        or request.node.get_closest_marker("old_modes")
        or request.node.get_closest_marker("exact_equivalence")
        or request.module.__name__ in STILL_USE_OLD_MODES
    ):
        return
    real = _fast.requested

    def requested(mode=None):
        got = real(mode)
        if got in ("exact", "fast"):
            pytest.fail(f"uses {got} mode without the marker old_modes (#321)")
        return got

    def equations(*args, **kw):
        pytest.fail("uses exact mode's equations without old_modes (#321)")

    monkeypatch.setattr(_fast, "requested", requested)
    # its self-check compares with exact mode's equations
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    for model in (multi, two):
        monkeypatch.setattr(model, "_rhs", equations)
        monkeypatch.setattr(model, "_dv", equations)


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
    """Runs the test in native mode, which 2.0.0 keeps (exact mode goes).

    The default, but some CI jobs set MSOAXON_MODE=exact.
    """
    monkeypatch.setenv("MSOAXON_MODE", "native")
