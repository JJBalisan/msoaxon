"""Queue jobs can finish out of order or stop during a write."""

import hashlib
import json
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

import msoaxon as m
from msoaxon import measure


def draw(cell, *, seed, gain=1):
    if cell.node == 5:
        raise ValueError("bad node")
    return gain * np.random.default_rng(seed).normal(size=(2, 3))


@pytest.mark.parametrize("model", [m.Multi, m.Two])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_join(tmp_path, model, n):
    cells = [model(node=i % 5 + 2) for i in range(10)]
    for fn, kw in [(measure.passive_response, {"n_grid": 2001}), (draw, {})]:
        root = tmp_path / fn.__name__
        expected = m.batch(fn, cells, workers=1, seed=42, **kw)
        sizes = []
        for k in reversed(range(n)):
            part = m.batch(
                fn,
                iter(cells),
                workers=2 if n == 1 else 1,
                seed=42,
                parts=(root, k, n),
                **kw,
            )
            sizes.append(len(part))
        assert max(sizes) - min(sizes) <= 1
        rows = m.batch(fn, cells, seed=42, parts=(root, None, n), **kw)
        for got, want in zip(rows, expected, strict=True):
            assert list(got) == list(want)
            for key, value in want.items():
                if isinstance(value, np.ndarray):
                    assert got[key].dtype == value.dtype
                    assert got[key].shape == value.shape
                    assert got[key].tobytes() == value.tobytes()
                elif isinstance(value, float):
                    assert struct.pack("d", got[key]) == struct.pack("d", value)
                else:
                    assert got[key] == value


@pytest.mark.parametrize(
    "k,n", [(-1, 1), (1, 1), (True, 2), (0, 0), (None, -1), (0, 1.5)]
)
def test_invalid(tmp_path, k, n):
    with pytest.raises(ValueError, match="part"):
        m.batch(draw, [], parts=(tmp_path, k, n))


def test_refusals(tmp_path, monkeypatch):
    original = (m.Two(),)

    def run(k=None, n=2, cells=original, **kw):
        return m.batch(draw, cells, workers=1, parts=(tmp_path, k, n), **kw)

    run(0)
    with pytest.raises(ValueError, match="missing"):
        run()
    assert run(1) == []
    for kw in [{"seed": 2}, {"gain": 2}, {"cells": [m.Multi()]}, {"n": 1}]:
        with pytest.raises(ValueError, match="inputs|count"):
            run(**kw)
    with monkeypatch.context() as patch:
        patch.setattr(m._version, "__version__", "different")
        with pytest.raises(ValueError, match="version"):
            run()
    shutil.copytree(tmp_path / "0", tmp_path / "copy")
    with pytest.raises(ValueError, match="duplicate|unexpected"):
        run()
    shutil.rmtree(tmp_path / "copy")
    row = tmp_path / "0" / "0.json"
    row.write_bytes(row.read_bytes()[:-3])
    for k in (None, 0):
        with pytest.raises(ValueError, match="damaged"):
            run(k)


def test_interrupt(tmp_path):
    def stop(cell):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        m.batch(stop, [m.Two()], workers=1, parts=(tmp_path, 0, 1))
    with pytest.raises(ValueError, match="missing"):
        m.batch(stop, [m.Two()], parts=(tmp_path, None, 1))


def test_kill_during_publish(tmp_path):
    script = """
import os
import pathlib
import sys
import time
import msoaxon as m

root = pathlib.Path(sys.argv[1])
def work(cell):
    print(cell.node, flush=True)
    return cell.v0

replace = os.replace
def pause(src, dst):
    if pathlib.Path(dst).name == "1.json":
        print("writing", flush=True)
        time.sleep(60)
    replace(src, dst)

if len(sys.argv) > 2:
    os.replace = pause
m.batch(work, [m.Two(node=i) for i in (2, 3)], workers=1, parts=(root, 0, 1))
"""
    cmd = [sys.executable, "-c", script, str(tmp_path)]
    with subprocess.Popen(
        [*cmd, "pause"], stdout=subprocess.PIPE, text=True
    ) as child:
        try:
            assert [child.stdout.readline().strip() for _ in range(3)] == [
                "2",
                "3",
                "writing",
            ]
        finally:
            child.kill()
    assert subprocess.check_output(cmd, text=True, timeout=30) == "3\n"


@pytest.mark.parametrize(
    "value",
    [
        ["array", "|O", [1], "00" * 8],
        ["array", "<f8", [-1], "00" * 8],
        ["array", "<f8", [2], "00" * 8],
        ["array", "<f8", [True], "00" * 8],
        ["scalar", "<f8", [1], "00" * 8],
        ["float", "ff"],
        ["unknown", []],
    ],
)
def test_invalid_payload_even_with_checksum(tmp_path, value):

    parts = (tmp_path, 0, 1)
    m.batch(draw, [m.Multi()], parts=parts)
    folder = tmp_path / "0"
    header = (folder / "manifest.json").read_bytes()
    body = ["dict", [["value", value], ["error", None]]]
    payload = json.dumps(body, separators=(",", ":")).encode()
    checksum = hashlib.sha256(header + b"0" + payload).hexdigest().encode()
    (folder / "0.json").write_bytes(checksum + b"\n" + payload)
    with pytest.raises(ValueError, match="damaged"):
        m.batch(draw, [m.Multi()], parts=(tmp_path, None, 1))


def test_wrong_row_and_size(tmp_path):
    cells = [m.Multi(), m.Two()]
    m.batch(draw, cells, parts=(tmp_path, 0, 1), workers=1)
    folder = tmp_path / "0"
    row = folder / "1.json"
    shutil.copyfile(folder / "0.json", row)
    with pytest.raises(ValueError, match="damaged"):
        m.batch(draw, cells, parts=(tmp_path, None, 1))
    with row.open("wb") as f:
        f.truncate(64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="oversized"):
        m.batch(draw, cells, parts=(tmp_path, None, 1))


def test_nested_data_and_resume(tmp_path):
    calls = []

    def values(cell):
        calls.append(cell)
        return {"a": (np.int32(-1), [True, None, -0.0])}

    cells = [m.Two(params={"gC": 56.4})]
    parts = (tmp_path, 0, 1)
    expected = m.batch(values, cells, parts=parts)
    saved = m.batch(values, cells, parts=parts)
    assert calls == cells
    assert saved == expected
    integer, items = saved[0]["value"]["a"]
    assert type(integer) is np.int32
    assert np.signbit(items[-1])
