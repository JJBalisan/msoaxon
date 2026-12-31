"""The scripts that open worker pools must stay cheap to import and limitable.

Pool workers re-import the running script as __mp_main__ (spawn and
forkserver both do), so in particular the scripts import matplotlib only
where they draw, in the main process. somatic_spike.py opens no pool but
follows the same rule.
"""

import os
import pathlib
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
        "franken_prepulse.py",
        "inhibition_window.py",
        "making_threshold_graphs.py",
        "somatic_spike.py",
        "resonance.py",
        "na_availability.py",
        "initiation_site.py",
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


def test_script_env_passes_the_limits_and_nothing_else(monkeypatch):
    """Besides them, only a folder of its own for matplotlib (#549)."""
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
    monkeypatch.setenv("MPLCONFIGDIR", "elsewhere")
    folder = script_env.script_env()["MPLCONFIGDIR"]
    assert folder != "elsewhere" and os.path.isdir(folder)
    bare = {"MPLBACKEND": "Agg", "MPLCONFIGDIR": folder, "PATH": ""}
    assert script_env.script_env() == bare  # as on CI, which sets no limit
    for name, value in limits.items():
        monkeypatch.setenv(name, value)
    assert script_env.script_env() == {**bare, **limits}


# Prints the folder, and whether it is there after each kind of forked child.
FORKS = """
import multiprocessing, os, sys
import script_env
folder = script_env.script_env()["MPLCONFIGDIR"]
print(folder, flush=True)  # or a forked child prints it once more
child = multiprocessing.get_context("fork").Process(target=int)
child.start()
child.join()
print(os.path.isdir(folder), flush=True)
pid = os.fork()
if pid == 0:
    sys.exit()  # runs what the parent registered with atexit
os.waitpid(pid, 0)
print(os.path.isdir(folder), flush=True)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
def test_only_the_process_that_made_the_folder_deletes_it():
    r = subprocess.run(
        [sys.executable, "-c", FORKS],
        cwd=pathlib.Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    folder, *there = r.stdout.splitlines()
    assert there == ["True", "True"]  # old: False, a child deleted it
    assert not os.path.exists(folder)  # its maker has ended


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
