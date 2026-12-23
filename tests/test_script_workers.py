"""--workers of four scripts that had none (#448).

coincidence_window.py, dendrites.py, event_protocols.py and
inhibition_window.py started one worker for each CPU, whatever the machine
had free. They now take --workers, as the other scripts do, and pass it to
msoaxon.process_pool; without it the pool is as before.
"""

import importlib.util
import pathlib
import sys

import pytest

import msoaxon

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = (
    "coincidence_window",
    "dendrites",
    "event_protocols",
    "inhibition_window",
)


class _PoolAskedError(Exception):
    """Stops a script at the point where it makes its pool."""


def _pool_of(name, monkeypatch, tmp_path, *args):
    """Returns what the script passes to process_pool for these arguments."""
    spec = importlib.util.spec_from_file_location(
        f"script_{name}", REPO / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def process_pool(*a, **kw):
        raise _PoolAskedError(a, kw)

    monkeypatch.setattr(msoaxon, "process_pool", process_pool)
    argv = [f"{name}.py", "--out-dir", str(tmp_path), *args]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_PoolAskedError) as e:
        mod.main()
    return e.value.args


@pytest.mark.parametrize("name", SCRIPTS)
def test_workers_goes_to_the_pool(name, monkeypatch, tmp_path):
    assert _pool_of(name, monkeypatch, tmp_path, "--workers", "2") == ((2,), {})


@pytest.mark.parametrize("name", SCRIPTS)
def test_without_workers_the_pool_is_the_default_one(
    name, monkeypatch, tmp_path
):
    # None is process_pool's default: all CPUs this process may use
    assert _pool_of(name, monkeypatch, tmp_path) == ((None,), {})


@pytest.mark.parametrize("name", SCRIPTS)
def test_the_help_names_workers(name, monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        _pool_of(name, monkeypatch, tmp_path, "--help")
    assert e.value.code == 0
    assert "--workers" in capsys.readouterr().out
