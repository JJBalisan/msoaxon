"""batch_part and join_batch: a batch in saved parts (#346)."""

import dataclasses
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent import futures

import numpy as np
import pytest
import test_unusual_inputs as unusual

import msoaxon as m
from msoaxon import (
    _checks,
    _parts,
    coincidence,
    constants,
    measure,
    multi,
    synaptic,
)


def draw(cell, *, seed, gain=1):
    if cell.node == 5:
        raise ValueError("bad node")
    return gain * np.random.default_rng(seed).normal(size=(2, 3))


def value(cell, value=None, n=0, folder=""):
    return value


def failing_once(cell, *, flag):
    if not os.path.exists(flag):
        raise MemoryError("busy")
    return 1.0


def bits(x):
    """A value with its types and every bit, to compare exactly."""
    if isinstance(x, np.ndarray | np.generic):
        return type(x), x.dtype.str, np.shape(x), x.tobytes()
    if isinstance(x, float):
        return type(x), x.hex()
    if isinstance(x, dict):
        return [(k, bits(v)) for k, v in x.items()]
    if isinstance(x, tuple | list):
        return type(x), [bits(v) for v in x]
    if dataclasses.is_dataclass(x):
        fields = dataclasses.fields(x)
        return type(x), [(f.name, bits(getattr(x, f.name))) for f in fields]
    if hasattr(x, "indptr"):
        return type(x), [bits(v) for v in (x.data, x.indices, x.indptr)]
    return type(x), x


def in_parts(fn, cells, folder, n, **kw):
    """Runs all parts, the last first; returns the join, checked."""
    sizes, own = [], []
    for k in reversed(range(n)):
        rows = m.batch_part(fn, iter(cells), folder, k, n, **kw)
        sizes.append(len(rows))
        own += rows
    assert max(sizes) - min(sizes) <= 1
    joined = m.join_batch(folder)
    assert sorted(map(repr, own)) == sorted(map(repr, joined))
    again = m.batch_part(fn, cells, folder, 0, n, **kw)
    assert bits(again) == bits(own[len(own) - len(again) :])
    return joined


@pytest.mark.parametrize("model", [m.Multi, m.Two])
@pytest.mark.parametrize("n", [1, 2, 7, 13])
def test_the_join_is_the_batch(tmp_path, model, n):
    cells = [model(node=i % 5 + 2) for i in range(10)]
    for fn, kw in [(measure.passive_response, {"n_grid": 2001}), (draw, {})]:
        want = m.batch(fn, cells, workers=1, seed=42, **kw)
        for workers in (1, 2) if n == 1 else (1,):
            folder = tmp_path / f"{fn.__name__}{workers}"
            got = in_parts(fn, cells, folder, n, seed=42, workers=workers, **kw)
            assert bits(got) == bits(want)


@pytest.mark.parametrize("n", [1, 3])
def test_no_cells(tmp_path, n):
    assert in_parts(draw, [], tmp_path, n) == []


@pytest.mark.parametrize("kind", ["process", "thread"])
def test_a_pool_of_ones_own(tmp_path, kind):
    cells = [m.Two(node=3)] * 9
    pool = m.process_pool if kind == "process" else futures.ThreadPoolExecutor
    with pool(2) as executor:
        got = in_parts(draw, cells, tmp_path, 2, executor=executor)
        assert bits(got) == bits(m.batch(draw, cells, executor=executor))


def test_cells_and_results_of_every_kind(tmp_path):
    branched = multi.with_dendrites()
    cells = [
        m.Multi(morph=branched),
        m.Multi(morph=branched, membrane={"rebalance_rest": True}),
        m.Multi(morph=multi.with_axon(internode_length=60.0)),
        m.Multi(membrane={"ih_two_gate": constants.IH_TWO_GATE_KHURANA_2011}),
        m.Two(v0=np.float64(-60.0), params={"r1": 10.0}),
        m.Two(tol=None),
    ]
    window = coincidence.Window(*range(len(coincidence.Window._fields)))
    given = {
        "a": (np.int32(-1), [True, None, -0.0, float("nan"), 2**80, "\ud800"]),
        "b": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        "c": [np.empty((0, 3)), np.array(1 + 2j), np.zeros((2, 0), "i2")],
        3: [window, synaptic.Event(1.0), synaptic.SynParams()],
    }
    kw = {"workers": 1, "value": given}
    joined = in_parts(value, cells, tmp_path, 2, **kw)
    assert bits(joined) == bits(m.batch(value, cells, **kw))
    assert joined[0]["morph"] == branched
    assert joined[0]["morph"] == joined[1]["morph"]
    assert not joined[0]["morph"].g_na.flags.writeable
    b = joined[0]["value"]["b"]
    assert b.flags.fnc and b.flags.writeable
    # a cell made of a row again gives the same result
    again = m.Multi(morph=joined[0]["morph"])
    got = measure.passive_response(again, n_grid=2001)
    assert bits(got) == bits(measure.passive_response(cells[0], n_grid=2001))


def test_the_packages_results_are_known():
    kinds = _parts._classes()
    for module, name in [
        ("coincidence", "LowestThreshold"),
        ("measure", "Passive"),
        ("resonance", "Scan"),
        ("somatic", "SpikeAmplitude"),
        ("initiation", "Spike"),
        ("constants", "TwoGateH"),
        ("synaptic", "PairSource"),
    ]:
        assert f"msoaxon.{module}.{name}" in kinds


def test_every_keyword_is_the_quantitys(tmp_path):
    kw = {"value": 1, "n": 2, "folder": "x"}
    (row,) = m.batch_part(value, [m.Two()], tmp_path, 0, 1, workers=1, **kw)
    assert row["value"] == 1


@pytest.mark.parametrize(
    "k,n", [(-1, 1), (1, 1), (True, 2), (0, 0), (None, 1), (0, 1.5), (0, True)]
)
def test_a_part_that_is_none(tmp_path, k, n):
    with pytest.raises((TypeError, ValueError), match="batch_part|part k"):
        m.batch_part(draw, [], tmp_path / "x", k, n)
    assert not (tmp_path / "x").exists()


# the sweep of test_unusual_inputs.py gives arguments by keyword, and the first
# five of batch_part have none: its values are tried here by position
BAD = {
    **unusual.OTHER_NUMBERS,
    **{
        name: lambda x, holder=holder: holder([x])
        for name, holder in unusual.OTHER_HOLDERS.items()
    },
    # classes that call themselves plain, that say they equal a plain one,
    # and whose methods must not run
    **{f"pretends: {k}": v for k, v in unusual.PRETENDERS.items()},
    **{
        f"equals: {c.__name__}": lambda x, c=c: unusual.same_as(c)()
        for c in unusual.LOOKED_FOR
    },
    **{f"tripwire: {k}": v for k, v in unusual.TRIPWIRES.items()},
}


def refusal(folder, arg, bad):
    """The error of batch_part for one bad number, given before any file."""
    given = {"k": 0, "n": 1, "seed": 0, "workers": 1, arg: bad}
    k, n = given.pop("k"), given.pop("n")
    with pytest.raises((TypeError, ValueError)) as e:
        m.batch_part(value, [m.Two()], folder / "x", k, n, **given)
    assert not (folder / "x").exists()
    return e.value


@pytest.mark.parametrize("arg", ["k", "n", "seed", "workers"])
@pytest.mark.parametrize("kind", BAD)
def test_a_number_that_is_not_plain(tmp_path, arg, kind):
    del unusual.CALLED[:]
    error = refusal(tmp_path, arg, BAD[kind](1))
    assert unusual.CALLED == []
    unusual.assert_not_taken(error, arg, "batch_part")
    if arg == "seed":  # which can be a list of numbers
        error = refusal(tmp_path, arg, [1, BAD[kind](1)])
        assert unusual.CALLED == []
        unusual.assert_not_taken(error, arg, "batch_part")


@pytest.mark.parametrize("arg", ["k", "n", "seed", "workers"])
@pytest.mark.parametrize("bad", [True, np.True_, np.nan, np.inf, -np.inf])
def test_a_bool_and_what_is_not_finite(tmp_path, arg, bad):
    error = refusal(tmp_path, arg, bad)
    assert str(error).startswith(f"{arg} must be ")
    if isinstance(bad, bool | np.bool_):
        assert _checks.is_bool(error)


@pytest.mark.parametrize("whole", [1.0, np.int64(1), np.array(1)])
def test_a_whole_number_of_another_type(tmp_path, whole):
    assert m.batch_part(value, [m.Two()], tmp_path, whole, 2, workers=1) == []
    assert (tmp_path / "1.json").exists()


class SubTwo(m.Two):
    pass


def nested():
    return lambda cell: cell.v0


@functools.wraps(value)
def decorated(cell):
    return cell.v0


@functools.lru_cache
def cached(cell):
    return cell.v0


def odd_default(cell, x=object()):  # noqa: B008
    return cell.v0


@pytest.mark.parametrize(
    "change,match",
    [
        ({"quantity": lambda cell: 1.0}, "top level"),
        ({"quantity": nested()}, "top level"),
        ({"quantity": decorated}, "top level"),
        ({"quantity": cached}, "top level"),
        ({"quantity": functools.partial(value, value=nested())}, "top level"),
        ({"quantity": functools.partial(value, value={1})}, "set"),
        ({"quantity": odd_default}, r"odd_default\.__defaults__\[0\]: "),
        ({"value": [nested()]}, "top level"),
        ({"value": object()}, "object"),
        ({"value": np.array([None])}, "ndarray"),
        ({"cells": [SubTwo()]}, "SubTwo"),
        ({"cells": [1]}, "Multi, Two or Cell"),
        ({"quantity": draw, "seed": None}, "seed"),
        ({"seed": -1}, "seed"),
        ({"other": 1}, "other"),
        ({"executor": 3}, "executor"),
    ],
)
def test_refused_before_a_file_is_made(tmp_path, change, match):
    kw = {"quantity": value, "cells": [m.Two()]} | change
    folder = tmp_path / "x"
    quantity, cells = kw.pop("quantity"), kw.pop("cells")
    with pytest.raises((TypeError, ValueError), match=match):
        m.batch_part(quantity, cells, folder, 0, 1, **{"workers": 1} | kw)
    assert not folder.exists()


def test_another_batch_is_refused(tmp_path, monkeypatch):
    pair = (m.Two(node=3), m.Two())

    def run(k=0, n=2, cells=pair, **kw):
        return m.batch_part(draw, cells, tmp_path, k, n, workers=1, **kw)

    run()
    for name, kw in {
        "arguments": {"seed": 2},
        "arguments ": {"gain": 2},
        "cells": {"cells": [m.Two(), m.Multi()]},
        "rows": {"cells": [m.Two()]},
        "count": {"n": 1},
    }.items():
        with pytest.raises(ValueError, match=rf"0\.json.*{name.strip()}"):
            run(**kw)
    run(1, seed=2)
    with pytest.raises(ValueError, match=r"1\.json.*arguments"):
        m.join_batch(tmp_path)
    (tmp_path / "1.json").unlink()
    for path in tmp_path.glob("1-*"):
        path.unlink()
    run(1)
    assert len(m.join_batch(tmp_path)) == 2
    monkeypatch.setattr(m._version, "__version__", "different")
    with pytest.raises(ValueError, match="version"):
        run()
    with pytest.raises(ValueError, match="different: join it with"):
        m.join_batch(tmp_path)


def test_missing_parts_are_named(tmp_path):
    with pytest.raises(ValueError, match="no part"):
        m.join_batch(tmp_path)
    cells = [m.Two()] * 3
    for k in (0, 3):  # 3 has no row, and still has to have run
        m.batch_part(value, cells, tmp_path, k, 5, workers=1)
    with pytest.raises(ValueError, match=r"3 of 5 parts .*: 1, 2, 4\. Call"):
        m.join_batch(tmp_path)
    for k in (1, 2, 4):
        m.batch_part(value, cells, tmp_path, k, 5, workers=1)
    assert len(m.join_batch(tmp_path)) == 3
    next(tmp_path.glob("1-*")).unlink()
    with pytest.raises(ValueError, match=r"1 of 5 parts .*finished: 1\. "):
        m.join_batch(tmp_path)
    m.batch_part(value, cells, tmp_path / "many", 7, 2**32, workers=1)
    with pytest.raises(ValueError, match=r": 0, 1, .*, 6, 8, 9, 10, \.\.\."):
        m.join_batch(tmp_path / "many")


def test_a_failed_row_is_kept_and_a_good_one_beats_it(tmp_path):
    flag = tmp_path / "flag"
    args = (failing_once, [m.Two()])
    kw = {"workers": 1, "flag": str(flag)}
    one, two = tmp_path / "one", tmp_path / "two"
    m.batch_part(*args, one, 0, 1, **kw)
    flag.touch()
    (row,) = m.batch_part(*args, one, 0, 1, **kw)
    assert row["error"] == "MemoryError: busy"  # not tried again
    m.batch_part(*args, two, 0, 1, **kw)
    for name in ("0-" + "0" * 16, "0-" + "f" * 16):  # read first, and last
        shutil.copy(next(two.glob("*.rows")), one / f"{name}.rows")
        (row,) = m.join_batch(one)
        assert (row["value"], row["error"]) == (1.0, None)
        assert m.batch_part(*args, one, 0, 1, **kw) == [row]
        (one / f"{name}.rows").unlink()


def noise(cell):
    return os.urandom(4).hex()


def test_two_good_rows(tmp_path):
    for name in "ab":
        m.batch_part(noise, [m.Two()], tmp_path / name, 0, 1, workers=1)
    a, b = tmp_path / "a", tmp_path / "b"
    want = m.join_batch(a)
    shutil.copy(next(a.glob("*.rows")), a / f"0-{'0' * 16}.rows")
    assert m.join_batch(a) == want
    shutil.copy(next(b.glob("*.rows")), a / f"0-{'1' * 16}.rows")
    with pytest.raises(ValueError, match="row 0 was saved twice"):
        m.join_batch(a)


@pytest.fixture
def saved(tmp_path):
    cells = [m.Two(node=3), m.Two(node=4), m.Two()]
    folder = tmp_path / "saved"
    m.batch_part(value, cells, folder, 0, 2, workers=1, value=2.0)
    m.batch_part(value, cells, folder, 1, 2, workers=1, value=2.0)
    return folder


@pytest.mark.parametrize("name", ["0.json", "0-*.rows"])
def test_every_changed_byte_is_an_error(saved, name):
    (path,) = saved.glob(name)
    whole = path.read_bytes()
    for i in range(len(whole)):
        path.write_bytes(whole[:i] + bytes([whole[i] ^ 1]) + whole[i + 1 :])
        with pytest.raises(ValueError, match="is damaged") as e:
            m.join_batch(saved)
        assert str(path) in str(e.value)


def test_a_file_cut_off_anywhere(saved):
    """A cut journal lost rows, which the join says; a cut manifest is bad."""
    (path,) = saved.glob("0-*.rows")
    whole = path.read_bytes()
    for i in range(len(whole)):
        path.write_bytes(whole[:i])
        with pytest.raises(ValueError, match=r"not finished: 0\."):
            m.join_batch(saved)
    path.write_bytes(whole)
    manifest = saved / "0.json"
    text = manifest.read_bytes()
    for i in range(len(text)):
        manifest.write_bytes(text[:i])
        with pytest.raises(ValueError, match="is damaged"):
            m.join_batch(saved)


def test_foreign_and_swapped_files(saved):
    (path,), (other,) = saved.glob("0-*.rows"), saved.glob("1-*.rows")
    mine, theirs = path.read_bytes(), other.read_bytes()
    for data in (theirs, b"x" * 100, mine + bytes(28)):
        path.write_bytes(data)
        with pytest.raises(ValueError, match="is damaged"):
            m.join_batch(saved)
    path.write_bytes(mine)
    (saved / ".nfs01").touch()  # the file system's own
    assert len(m.join_batch(saved)) == 3
    shutil.copy(saved / "0.json", saved / "1.json")
    with pytest.raises(ValueError, match=r"1\.json is damaged"):
        m.join_batch(saved)
    (saved / "0 copy.json").touch()
    with pytest.raises(ValueError, match="unexpected file .*0 copy"):
        m.join_batch(saved)


@pytest.mark.parametrize("name", ["0.json", "0-*.rows"])
def test_no_link_is_followed(saved, name):
    (path,) = saved.glob(name)
    path.rename(saved.parent / "elsewhere")
    try:
        path.symlink_to(saved.parent / "elsewhere")
    except OSError:
        pytest.skip("no right to make a link here")
    with pytest.raises(ValueError, match="no file of a batch part"):
        m.join_batch(saved)


def test_a_row_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(_parts, "_LIMIT", 2000)
    with pytest.raises(ValueError, match="row 0 is over"):
        m.batch_part(
            value, [m.Two()], tmp_path, 0, 1, workers=1, value="x" * 2000
        )
    m.batch_part(value, [m.Two()], tmp_path / "b", 0, 1, workers=1)
    monkeypatch.setattr(_parts, "_LIMIT", 50)
    with pytest.raises(ValueError, match="is damaged"):
        m.join_batch(tmp_path / "b")


@pytest.mark.parametrize(
    "bad",
    [
        ["array", "|O", [1], "C", "00" * 8],
        ["array", "<f8", [-1], "C", "00" * 8],
        ["array", "<f8", [2], "C", "00" * 8],
        ["array", "<f8", [True], "C", "00" * 8],
        ["scalar", "<f8", [1], "C", "00" * 8],
        ["float", "zz"],
        ["float", "00"],
        ["complex", "00"],
        ["os.system", ["true"]],
        ["msoaxon.synaptic.Event", [1]],
        ["unknown", []],
    ],
)
def test_wrong_data_under_a_good_seal(tmp_path, bad):
    m.batch_part(value, [m.Two()], tmp_path, 0, 1, workers=1)
    (path,) = tmp_path.glob("*.rows")
    body = (tmp_path / "0.json").read_bytes().split(b"\n", 1)[1]
    key = hashlib.sha256(body).digest()
    row = ["dict", [["model", "two"], ["value", bad], ["error", None]]]
    payload = json.dumps(row).encode()
    head = _parts._HEAD.pack(0, len(payload))
    head += _parts._seal(key, head)
    path.write_bytes(head + payload + _parts._seal(key, head + payload))
    with pytest.raises(ValueError, match="is damaged"):
        m.join_batch(tmp_path)


def unsaved(cell):
    return {1} if cell.node == 4 else cell.v0


@pytest.mark.parametrize("workers", [1, 2])
def test_a_result_that_cannot_be_saved(tmp_path, workers):
    cells = [m.Two(node=3), m.Two(node=4)]
    with pytest.raises(TypeError, match=r"row 1: a builtins\.set cannot"):
        m.batch_part(unsaved, cells, tmp_path, 0, 1, workers=workers)
    with pytest.raises(ValueError, match="not finished"):
        m.join_batch(tmp_path)


def test_a_full_disk_leaves_a_journal_that_can_be_read(tmp_path, monkeypatch):
    class Full:
        def __init__(self, file):
            self.file, self.left = file, 2

        def write(self, data):
            self.left -= 1
            if not self.left:
                self.file.write(data[:50])
                raise OSError("no space left")
            self.file.write(data)

        def __getattr__(self, name):
            return getattr(self.file, name)

    cells = [m.Two()] * 3
    opened = _parts.pathlib.Path.open
    with monkeypatch.context() as patch:
        patch.setattr(
            _parts.pathlib.Path,
            "open",
            lambda path, mode: (
                Full(opened(path, mode))
                if path.suffix == ".rows"
                else opened(path, mode)
            ),
        )
        with pytest.raises(OSError, match="no space"):
            m.batch_part(noise, cells, tmp_path, 0, 1, workers=1)
    assert len(list(tmp_path.iterdir())) == 2
    first = m.batch_part(noise, cells, tmp_path, 0, 1, workers=1)
    assert m.join_batch(tmp_path) == first


KILLED = """
import os, pathlib, signal, sys
import msoaxon as m

def work(cell, *, here):
    path = pathlib.Path(here, f"{cell.node}.ran")
    with path.open("a") as f:
        f.write("x")
    if cell.node == 9 and path.read_text() == "x":
        os.kill(int(pathlib.Path(here, "pid").read_text()), signal.SIGKILL)
    return cell.v0

if __name__ == "__main__":
    pathlib.Path(sys.argv[1], "pid").write_text(
        str(os.getpid()) if sys.argv[2] == "1" else "0"
    )
    cells = [m.Two(node=i, params={"gNa2": 200.0}) for i in range(2, 14)]
    m.batch_part(work, cells, sys.argv[1] + "/saved", 0, 1,
                 workers=int(sys.argv[2]), here=sys.argv[1])
    print(len(m.join_batch(sys.argv[1] + "/saved")))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs SIGKILL")
def test_a_killed_run_loses_only_the_row_in_flight(tmp_path):
    path = tmp_path / "killed.py"
    path.write_text(KILLED)
    cmd = [sys.executable, path, tmp_path, "1"]
    assert subprocess.run(cmd, timeout=60, check=False).returncode == -9
    assert subprocess.check_output(cmd, timeout=60, text=True) == "12\n"
    ran = {p.stem: p.read_text() for p in tmp_path.glob("*.ran")}
    assert ran.pop("9") == "xx" and set(ran.values()) == {"x"}


def dies(cell, *, here):
    path = os.path.join(here, f"{cell.node}.ran")
    first = not os.path.exists(path)
    with open(path, "a") as f:
        f.write("x")
    if cell.node == 13 and first:
        os._exit(1)
    return cell.v0


def test_a_killed_worker_loses_no_finished_row(tmp_path):
    cells = [m.Two(node=i, params={"gNa2": 200.0}) for i in range(2, 14)]
    args = (dies, cells, tmp_path / "saved", 0, 1)
    kw = {"workers": 2, "here": str(tmp_path)}
    with pytest.raises(futures.process.BrokenProcessPool):
        m.batch_part(*args, **kw)
    m.batch_part(*args, **kw)
    ran = sorted(p.read_text() for p in tmp_path.glob("*.ran"))
    assert ran.count("xx") <= 2  # the one that died, and its neighbour's
    assert len(m.join_batch(tmp_path / "saved")) == 12


def test_the_digest_is_of_the_code_alone():
    """Not of what a run leaves in it, such as the interpreter's caches."""
    before = _parts._function(draw)
    for _ in range(5000):
        draw(m.Two(), seed=1)
    assert _parts._function(draw) == before
    seen = []
    sys.settrace(lambda *a: seen.append(a[1]))
    try:
        draw(m.Two(), seed=1)
        assert _parts._function(draw) == before
    finally:
        sys.settrace(None)
    own = _parts._function(measure.passive_response)
    assert own[1:3] == ["msoaxon.measure", "passive_response"]
