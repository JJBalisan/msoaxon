"""Faults that a review found in batch parts, each as a test (#346)."""

import errno
import functools
import inspect
import os
import subprocess
import sys
import time
from concurrent import futures

import numpy as np
import pytest

import msoaxon as m
from msoaxon import multi


def part(folder, k, n, quantity, cells, **kw):
    return m.batch_part(quantity, cells, folder, k, n, **kw)


def join(folder, *_):
    return m.join_batch(folder)


class Scale:
    def __init__(self, by):
        self.by = by

    def run(self, cell):
        return self.by * cell.v0

    __call__ = run


def times(cell, *, by):
    return by(cell) if callable(by) else by * cell.v0


def odd_array(cell):
    return np.arange(12.0).reshape(3, 4)[:, ::2]


def node(cell):
    return cell.node


CELLS = [m.Two(node=i % 40 + 2, params={"gNa2": 200.0}) for i in range(6)]


@pytest.mark.parametrize("where", ["quantity", "keyword", "partial"])
def test_another_instance_is_never_mixed_in(tmp_path, where):
    folder = tmp_path / "sweep"

    def run(k, by):
        method = Scale(by).run
        if where == "quantity":
            return part(folder, k, 2, method, CELLS, workers=1)
        if where == "keyword":
            return part(folder, k, 2, times, CELLS, workers=1, by=method)
        bound = functools.partial(times, by=method)
        return part(folder, k, 2, bound, CELLS, workers=1)

    with pytest.raises(TypeError, match="top level"):
        run(0, 1)
        run(1, 10)
    assert not folder.exists()


def test_a_callable_object_is_refused_in_words(tmp_path):
    folder = tmp_path / "sweep"
    with pytest.raises(TypeError, match="top level"):
        part(folder, 0, 1, Scale(1), CELLS, workers=1)
    assert not folder.exists()


SWEEP = """
import sys
import test_batch_parts_faults as t

def helper(x):
    return x
{pad}
def work(cell, scale=1.0):
    return {body}

if sys.argv[2] == "join":
    print(len(t.join(sys.argv[1], 2, work, t.CELLS)))
else:
    t.part(sys.argv[1], int(sys.argv[2]), 2, work, t.CELLS, workers=1)
"""


def script(tmp_path, k, body="cell.v0", pad="", seed="1"):
    path = tmp_path / "sweep.py"
    path.write_text(SWEEP.format(body=body, pad=pad))
    env = dict(
        os.environ,
        PYTHONPATH=os.path.dirname(__file__),
        PYTHONHASHSEED=seed,
        PYTHONDONTWRITEBYTECODE="1",
    )
    return subprocess.run(
        [sys.executable, path, tmp_path / "saved", str(k)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize("body", ["cell.v0 * 2", "(lambda: cell.v0 + 1)()"])
def test_an_edited_body_is_refused(tmp_path, body):
    assert script(tmp_path, 0).returncode == 0
    again = script(tmp_path, 0, body)
    assert again.returncode != 0 and "ValueError" in again.stderr
    script(tmp_path, 1, body)
    joined = script(tmp_path, "join", body)
    assert joined.returncode != 0 and "ValueError" in joined.stderr


def test_a_moved_function_is_the_same(tmp_path):
    """Nor does the order of a set's items, which each process draws anew."""
    body = "cell.v0 if cell.model_type in {'a', 'b', 'active-full'} else 0"
    for k, pad, seed in [(0, "", "1"), (0, "\n\n# moved\n", "2"), (1, "", "3")]:
        done = script(tmp_path, k, body, pad, seed)
        assert done.returncode == 0, done.stderr
    joined = script(tmp_path, "join", body)
    assert joined.stdout == "6\n", joined.stderr


@pytest.mark.parametrize("workers", [1, 2])
def test_a_saved_array_is_the_one_batch_returns(tmp_path, workers):
    want = m.batch(odd_array, CELLS, workers=workers)
    args = (odd_array, CELLS)
    first = part(tmp_path, 0, 1, *args, workers=workers)
    again = part(tmp_path, 0, 1, *args, workers=workers)
    joined = join(tmp_path, 1, *args)
    for rows in (first, again, joined):
        for got, row in zip(rows, want, strict=True):
            assert got["value"].dtype.str == row["value"].dtype.str
            assert got["value"].tobytes() == row["value"].tobytes()


TWO_WRITERS = """
import sys, time, pathlib
import msoaxon as m
import test_batch_parts_faults as t

def work(cell):
    here = pathlib.Path(sys.argv[1])
    if sys.argv[2] == "bad":
        (here / "started").touch()
        while not (here / "good").exists():
            time.sleep(0.01)
        raise MemoryError("late")
    return cell.v0

t.part(sys.argv[1] + "/saved", 0, 1, work, t.CELLS[:1], workers=1)
if sys.argv[2] == "good":
    pathlib.Path(sys.argv[1], "good").touch()
else:
    row, = t.join(sys.argv[1] + "/saved", 1, work, t.CELLS[:1])
    print(row["error"])
"""


def test_a_late_failure_does_not_replace_a_good_row(tmp_path):
    path = tmp_path / "two.py"
    path.write_text(TWO_WRITERS)
    env = dict(os.environ, PYTHONPATH=os.path.dirname(__file__))
    cmd = [sys.executable, path, tmp_path]
    with subprocess.Popen(
        [*cmd, "bad"], env=env, stdout=subprocess.PIPE, text=True
    ) as late:
        try:
            limit = time.monotonic() + 60  # s
            while not (tmp_path / "started").exists():
                assert late.poll() is None
                assert time.monotonic() < limit
                time.sleep(0.01)
            subprocess.run([*cmd, "good"], env=env, check=True, timeout=60)
            assert late.communicate(timeout=60)[0] == "None\n"
        finally:
            late.kill()


def test_a_part_needs_few_files(tmp_path):
    part(tmp_path, 0, 1, node, CELLS * 50, workers=1)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert len(files) <= 2


def test_batch_takes_no_keyword_of_a_quantity():
    assert "parts" not in inspect.signature(m.batch).parameters


@pytest.mark.parametrize("workers", [0, -1, 1.5, "2", True, float("nan")])
def test_workers_are_checked_before_a_file_is_made(tmp_path, workers):
    folder = tmp_path / "sweep"
    with pytest.raises((TypeError, ValueError), match="workers"):
        part(folder, 0, 1, node, CELLS, workers=workers)
    assert not folder.exists()


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    def full(src, dst):
        raise OSError(errno.ENOSPC, "no space left on device")

    for name in ("rename", "link", "replace"):  # each way to name the draft
        monkeypatch.setattr(os, name, full)
    with pytest.raises(OSError, match="no space"):
        part(tmp_path / "sweep", 0, 1, node, CELLS, workers=1)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_nothing_is_added_to_a_folder_of_other_files(tmp_path):
    (tmp_path / "results.csv").touch()
    with pytest.raises(ValueError, match="unexpected file"):
        part(tmp_path, 0, 1, node, CELLS, workers=1)
    assert [p.name for p in tmp_path.iterdir()] == ["results.csv"]


@pytest.mark.parametrize("where", ["workers", "executor"])
def test_a_constant_that_cannot_be_sent_is_refused_first(
    tmp_path, monkeypatch, where
):
    class Local(float):  # defined in a function, so pickle refuses it
        pass

    monkeypatch.setattr(multi, "V_NA", Local(74.0))
    folder = tmp_path / "sweep"
    with futures.ThreadPoolExecutor(2) as pool:
        kw = {"workers": 2} if where == "workers" else {"executor": pool}
        with pytest.raises(TypeError, match=r"multi\.V_NA was rebound"):
            part(folder, 0, 1, node, CELLS, **kw)
    assert not folder.exists()
    # nothing is sent with one worker, or for the one row of a part
    assert len(part(folder, 0, 1, node, CELLS, workers=1)) == len(CELLS)
    other = tmp_path / "other"
    assert len(part(other, 0, 6, node, CELLS, workers=2)) == 1
