"""The scripts that open worker pools must stay cheap to import and limitable.

Pool workers re-import the running script as __mp_main__ (spawn and
forkserver both do), so in particular the scripts import matplotlib only
where they draw, in the main process. somatic_spike.py opens no pool but
follows the same rule.
"""

import os
import pathlib
import runpy
import subprocess
import sys

import pytest
import script_env

REPO = pathlib.Path(__file__).resolve().parents[1]
PROBE = (
    "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__mp_main__'); "
    "print('matplotlib' in sys.modules)"
)


@pytest.mark.parametrize(
    "script",
    [
        "dendrites.py",
        "coincidence_window.py",
        "event_protocols.py",
        "inhibition_window.py",
        "making_threshold_graphs.py",
        "somatic_spike.py",
        "resonance.py",
        "na_availability.py",
        "phase0_harness.py",
        "coupling_plane.py",
        "coupling_plane_ref.py",
        "axon_geometry.py",
        "jing_deprivation.py",
        "kv7_deprivation.py",
        "checked_run.py",
        "random_sweep.py",
        "text_numbers.py",
    ],
)
def test_analysis_scripts_import_without_matplotlib(script):
    r = subprocess.run(
        [sys.executable, "-c", PROBE, str(REPO / "scripts" / script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "False"


# parity.py sets the variable itself, checked_run.py is only imported, and
# publish_tables.py runs its scripts without it (test_publish_tables.py)
KEEP_THE_MODE = {"parity.py", "checked_run.py", "publish_tables.py"}


@pytest.mark.parametrize(
    "script",
    sorted({p.name for p in (REPO / "scripts").glob("*.py")} - KEEP_THE_MODE),
)
def test_a_script_ignores_an_inherited_mode(script, monkeypatch, capsys):
    """Else random_sweep.py would compare numpy with numpy (#321)."""
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    monkeypatch.setattr(sys, "argv", [script, "--help"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(SystemExit) as end:
        runpy.run_path(str(REPO / "scripts" / script), run_name="__main__")
    assert end.value.code == 0 and "usage" in capsys.readouterr().out
    assert "MSOAXON_MODE" not in os.environ


def test_script_env_passes_the_limits_and_nothing_else(monkeypatch):
    limits = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "3",
        "PYTHON_CPU_COUNT": "4",
    }
    for name in limits:
        monkeypatch.delenv(name, raising=False)
    # what a shell may hold that would change a script's results
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    monkeypatch.setenv("PYTHONPATH", "elsewhere")
    bare = {"MPLBACKEND": "Agg", "PATH": ""}
    assert script_env.script_env() == bare  # as on CI, which sets no limit
    for name, value in limits.items():
        monkeypatch.setenv(name, value)
    assert script_env.script_env() == {**bare, **limits}


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="PYTHON_CPU_COUNT came with Python 3.13"
)
def test_cpu_limit_sizes_a_scripts_pool(monkeypatch):
    monkeypatch.setenv("PYTHON_CPU_COUNT", "3")
    code = (
        "import msoaxon, os; pool = msoaxon.process_pool(); "
        "print(os.cpu_count(), pool._max_workers)"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=script_env.script_env(),
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["3", "3"]
