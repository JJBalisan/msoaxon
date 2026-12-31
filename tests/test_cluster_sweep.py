"""scripts/cluster_sweep.py and the job scripts of docs/cluster.md (#346).

There is no Slurm here: the job scripts run in bash, with the variables that
Slurm sets. Dask is optional (the `dask` dependency group): without it the
tests marked DASK skip, and nightly.yml's `dask` job runs them.
"""

import importlib.util
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys

import numpy as np
import pytest
from test_batch_parts import bits

import msoaxon

pytestmark = pytest.mark.repository("scripts/")

REPO = pathlib.Path(__file__).resolve().parents[1]
BASH = pytest.mark.skipif(sys.platform == "win32", reason="a bash script")
DASK = pytest.mark.skipif(
    importlib.util.find_spec("distributed") is None,
    reason="needs Dask, which is optional: uv sync --group dask (nightly.yml)",
)


def draw(cell, *, seed):
    if cell.node == 5:
        raise ValueError("bad node")
    return np.random.default_rng(seed).normal(size=3)


def unseeded(cell):
    return float(np.random.default_rng().random())


def whole(script):
    """The sweep of the script's default size as one plain batch."""
    return msoaxon.batch(script.QUANTITY, script.cells(4), workers=1)


def job(name, folder, **slurm):
    """Runs a job script of the page in a folder as Slurm would, in bash.

    srun is replaced by a function that starts the command once, and dask by
    one that keeps to 127.0.0.1: all is on this computer, and on a Mac with
    a firewall a connection to its other address was never answered.
    """
    page = (REPO / "docs" / "cluster.md").read_text(encoding="utf-8")
    text = re.search(rf"`{name}`:\n\n```bash\n(.*?)```", page, re.S)[1]
    shutil.copy(REPO / "scripts" / "cluster_sweep.py", folder)
    (folder / name).write_text(text, encoding="utf-8")
    shims = (
        'srun() { while [[ $1 == --* ]]; do shift; done; "$@"; }\n'
        'dask() { exec dask "$@" --host 127.0.0.1; }\n'  # $! is dask
    )
    (folder / "shims.sh").write_text(shims, encoding="utf-8")
    path = f"{pathlib.Path(sys.executable).parent}{os.pathsep}/usr/bin:/bin"
    with subprocess.Popen(
        ["/bin/bash", name],
        cwd=folder,
        env={**os.environ, "PATH": path, "BASH_ENV": "shims.sh", **slurm},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,  # so that a timeout stops the workers too
    ) as done:
        try:
            out, err = done.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(done.pid, signal.SIGKILL)
            raise
    assert done.returncode == 0, err
    return out


def test_the_parts_are_the_batch(load_script, tmp_path, capsys):
    script = load_script("cluster_sweep")
    folder = ["--folder", str(tmp_path / "sweep"), "--workers", "1"]
    for k in (2, 0):
        script.main(["part", str(k), "3", *folder])
    with pytest.raises(ValueError, match="1 of 3 parts .* 1. Call batch_part"):
        script.main(["join", *folder])
    capsys.readouterr()
    script.main(["part", "1", "3", *folder])
    said = capsys.readouterr().out
    want = whole(script)
    assert all(row["error"] is None for row in want)
    assert bits(msoaxon.join_batch(tmp_path / "sweep")) == bits(want)
    # a finished part that is started again computes nothing
    sizes = {p: p.stat().st_size for p in (tmp_path / "sweep").iterdir()}
    script.main(["part", "1", "3", *folder])
    assert capsys.readouterr().out == said
    after = {p: p.stat().st_size for p in (tmp_path / "sweep").iterdir()}
    assert after == sizes


@BASH
@pytest.mark.repository("docs/")
def test_the_job_array_is_the_batch(load_script, tmp_path):
    for k in range(4):
        job("parts.sh", tmp_path, SLURM_ARRAY_TASK_ID=str(k),
            SLURM_CPUS_PER_TASK="1")  # fmt: skip
    want = whole(load_script("cluster_sweep"))
    assert bits(msoaxon.join_batch(tmp_path / "sweep")) == bits(want)


@BASH
@DASK
@pytest.mark.repository("docs/")
def test_the_dask_job_is_the_batch(load_script, tmp_path):
    slurm = {"SLURM_NTASKS": "1", "SLURM_CPUS_PER_TASK": "2"}
    job("dask.sh", tmp_path, SLURM_JOB_ID="7", **slurm)
    want = whole(load_script("cluster_sweep"))
    assert bits(msoaxon.join_batch(tmp_path / "sweep-dask")) == bits(want)


@DASK
def test_dask_on_this_computer(load_script, tmp_path):
    script = load_script("cluster_sweep")
    folder = tmp_path / "sweep"
    script.main(["dask", "--folder", str(folder), "--workers", "2"])
    assert bits(msoaxon.join_batch(folder)) == bits(whole(script))


@DASK
def test_batch_on_a_dask_executor(load_script):
    from dask import distributed  # noqa: PLC0415  (optional)

    script = load_script("cluster_sweep")
    cells = [msoaxon.Two(node=i % 4 + 2) for i in range(8)]
    with distributed.Client(
        n_workers=2, threads_per_worker=1, dashboard_address=":0"
    ) as client:
        pool = client.get_executor(pure=False)
        rows = msoaxon.batch(script.QUANTITY, script.cells(4), executor=pool)
        assert bits(rows) == bits(whole(script))
        # seeds, and rows whose run raised
        rows = msoaxon.batch(draw, cells, seed=3, executor=pool)
        assert bits(rows) == bits(msoaxon.batch(draw, cells, seed=3, workers=1))
        assert [row["error"] for row in rows].count(None) == 6
        # equal cells are not one task, as they are without pure=False
        rows = msoaxon.batch(unseeded, [msoaxon.Two()] * 4, executor=pool)
        assert len({row["value"] for row in rows}) == 4
