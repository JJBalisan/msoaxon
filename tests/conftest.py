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

from msoaxon import _solve, _watch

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


def pytest_collection_modifyitems(items):
    """Skips what cannot run.

    That is, the tests marked `repository` in an unpacked source package, and
    those that need a forkserver context on Windows. The slow ones are named
    in pytest's --junitxml: test.yml counts them there (#534).
    """
    for item in items:
        if item.get_closest_marker("slow"):
            item.user_properties.append(("slow", "yes"))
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
def unlocked():
    """Lets a test set a constant that msoaxon refuses (set up before and
    torn down after the monkeypatch that sets it)."""
    with _watch.unlocked():
        yield
