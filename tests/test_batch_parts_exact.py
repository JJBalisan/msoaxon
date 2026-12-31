"""Batch parts take only what they save and compare exactly (#346).

Two families of faults: two calls that a function can tell apart and the
saved batch cannot, and a row that differs between this process and a pool.
"""

import collections
import enum
import functools
import importlib
import math
import os
import pickle
import struct
import subprocess
import sys
import time
from concurrent import futures

import numpy as np
import pytest
from test_batch_parts import bits

import msoaxon as m
from msoaxon import multi, synaptic

CELLS = [m.Two(node=i % 40 + 2) for i in range(100)]
F = np.asfortranarray


def kept(cell, x=None, **more):
    return 1.0


def total(cell, x):
    return np.sum(x, axis=0)


def plus(cell):
    return cell.v0 + 1


def minus(cell):
    return cell.v0 - 1


def with_defaults(cell, x=None, *, y=None):
    return 1.0


def as_keyword(folder, x, **kw):
    return m.batch_part(kept, [], folder, 0, 1, x=x, **kw)


def in_a_partial(folder, x):
    return m.batch_part(functools.partial(kept, x=x), [], folder, 0, 1)


def in_a_list(folder, x):
    return as_keyword(folder, [{"a": (x,)}])


def as_a_default(folder, x):
    with_defaults.__defaults__ = (x,)
    return m.batch_part(with_defaults, [], folder, 0, 1)


def as_a_keyword_default(folder, x):
    with_defaults.__kwdefaults__ = {"y": x}
    return m.batch_part(with_defaults, [], folder, 0, 1)


def as_an_attribute(folder, x):
    with_defaults.level = x
    return m.batch_part(with_defaults, [], folder, 0, 1)


PLACES = [
    as_keyword,
    in_a_partial,
    in_a_list,
    as_a_default,
    as_a_keyword_default,
    as_an_attribute,
]


@pytest.fixture(autouse=True)
def _clean():
    yield
    with_defaults.__defaults__ = (None,)
    with_defaults.__kwdefaults__ = {"y": None}
    vars(with_defaults).clear()


ONE = struct.pack(">d", 1.0).hex()
NAN = struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0]
# all of a group are equal, or look alike as text, and none is another
ALIKE = {
    "one": [
        *(True, 1, 1.0, "1", "1.0", "True", [1], (1,), [1.0], [True]),
        *(np.bool_(True), np.int8(1), np.int32(1), np.int64(1), np.uint64(1)),
        *(np.float32(1), np.float64(1), np.complex128(1)),
        *(np.array(1), np.array(1.0), np.array([1]), np.array([[1]])),
        *(["float", ONE], ("float", ONE), {"float": ONE}),
        *({1: 1}, {1: True}, {True: 1}, {1.0: 1}, {"1": 1}, [[1, 1]]),
    ],
    "zero": [
        *(0, 0.0, -0.0, False, None, "", [], (), {}, [None], [[]], [()]),
        *(np.float64(0.0), np.float64(-0.0), np.array(0.0), np.array(-0.0)),
        *(np.zeros(0), np.zeros((0, 2)), np.zeros((2, 0))),
    ],
    "nan": [
        *(math.nan, -math.nan, NAN, None, "nan"),
        *(np.float64(math.nan), np.float64(-math.nan), np.float32(math.nan)),
    ],
    "text": ["\U0001f600", "\ud83d\ude00", "\\ud83d\\ude00", "\xe9", "e\u0301"],
    "pair": [
        *((1, 2), [1, 2], np.array([1, 2]), np.array([1.0, 2.0])),
        *(np.array([[1, 2]]), np.array([[1], [2]]), [np.int64(1), 2]),
        *(np.array([1, 2], np.int32), {1: 2}, [[1, 2]], [[1], 2], [1, [2]]),
    ],
    "order": [
        *({"a": 1, "b": 2}, {"b": 2, "a": 1}, {"a": 1, "b": 2.0}),
        *([("a", 1), ("b", 2)], [["a", 1], ["b", 2]]),
    ],
    "layout": [
        *(np.eye(2), F(np.eye(2)), np.eye(2, dtype=bool), np.eye(2).tolist()),
    ],
    "own": [
        *(5.0, synaptic.DefaultTEnd(5.0), np.float64(5.0), 5),
        *(synaptic.Event(5.0), synaptic.Event(5), (5.0,), {"t": 5.0}),
        *(["msoaxon.synaptic.Event", [5.0]], synaptic.SynParams()),
    ],
    "function": [
        *(kept, plus, minus, functools.partial(kept), "kept"),
        *(functools.partial(kept, x=1), functools.partial(kept, x=True)),
        *(functools.partial(kept, x=1.0), functools.partial(kept, 1)),
    ],
}


@pytest.mark.parametrize("group", ALIKE)
@pytest.mark.parametrize("place", PLACES)
def test_two_values_a_function_can_tell_apart(tmp_path, group, place):
    values = ALIKE[group]
    for i in range(len(values)):
        place(tmp_path / str(i), values[i])
        for j in range(len(values)):
            if i == j:
                place(tmp_path / str(i), values[j])
                continue
            with pytest.raises(ValueError, match="different inputs"):
                place(tmp_path / str(i), values[j])
                pytest.fail(f"{values[j]!r} was taken for {values[i]!r}")


@pytest.mark.parametrize(
    "one,other",
    [
        (m.Two(v0=-60), m.Two(v0=-60.0)),
        (m.Two(v0=np.float64(-60)), m.Two(v0=-60.0)),
        (m.Two(params={"r1": 10}), m.Two(params={"r1": 10.0})),
        (m.Multi(v0=-60.0), m.Two(v0=-60.0)),
        (
            m.Multi(morph=multi.with_axon(internode_length=60.0)),
            m.Multi(morph=multi.with_axon(internode_length=61.0)),
        ),
    ],
)
def test_two_cells_a_function_can_tell_apart(tmp_path, one, other):
    m.batch_part(plus, [m.Two(), one], tmp_path, 1, 3, workers=1)
    with pytest.raises(ValueError, match="cells"):
        m.batch_part(plus, [m.Two(), other], tmp_path, 1, 3, workers=1)


class Text(str):
    __slots__ = ()


class Level(enum.IntEnum):
    ONE = 1


Pair = collections.namedtuple("Pair", "a b")
GRID = np.arange(12.0).reshape(3, 4)


def fixed(array):
    array.setflags(write=False)
    return array


def noted():
    return np.zeros(2, np.dtype("f8", metadata={"unit": "mV"}))


# what a worker process would get as another value, or a file as another type
REFUSED = {
    "a view with gaps": lambda: GRID[:, ::2],
    "a view of a transposed one": lambda: np.tile(GRID[0], (4, 1)).T[:, ::2],
    "backwards": lambda: np.arange(3.0)[::-1],
    "broadcast": lambda: np.broadcast_to(np.arange(3.0), (2, 3)),
    "read only": lambda: fixed(np.arange(3.0)),
    "not aligned": lambda: np.frombuffer(bytearray(17), "f8", 2, offset=1),
    "other byte order": lambda: np.arange(3.0).astype(
        np.dtype(float).newbyteorder("S")
    ),
    "metadata": noted,
    "objects": lambda: np.array([None]),
    "a subclass of an array": lambda: np.ma.array([1.0]),
    "longdouble": lambda: np.longdouble(1),
    "numpy.str_": lambda: np.str_("a"),
    "str": lambda: Text("a"),
    "enum": lambda: Level.ONE,
    "named tuple": lambda: Pair(1, 2),
    "ordered": lambda: collections.OrderedDict(a=1),
    "default": lambda: collections.defaultdict(int),
    "bytes": lambda: b"a",
    "set": lambda: {1},
    "complex": lambda: 1j,
    "range": lambda: range(2),
}
# two names of one width: NumPy reads one of them back as the other
TWINS = [c for c in "lqLQ" if np.dtype(np.dtype(c).str).char != c]


@pytest.mark.parametrize("kind", [*REFUSED, *TWINS])
@pytest.mark.parametrize("place", PLACES)
def test_refused_before_the_folder(tmp_path, kind, place):
    values = [REFUSED[kind]()] if kind in REFUSED else twins(kind)
    for value in values:
        with pytest.raises(TypeError, match="cannot be saved"):
            place(tmp_path / "x", value)
        assert not (tmp_path / "x").exists()


def twins(char):
    return [np.dtype(char).type(4), np.arange(3, dtype=char)]


@pytest.mark.parametrize("char", [c for c in TWINS if c.islower()])
def test_a_cell_of_a_type_that_is_not_kept(tmp_path, char):
    cell = m.Two(v0=np.dtype(char).type(-60))
    with pytest.raises(TypeError, match="cannot be saved"):
        m.batch_part(plus, [cell], tmp_path / "x", 0, 1, workers=1)
    assert not (tmp_path / "x").exists()


def give(cell, char):
    return twins(char)[cell.node == 3]


@pytest.mark.parametrize("char", TWINS)
def test_a_result_of_a_type_that_is_not_kept(tmp_path, char):
    for node in (2, 3):
        with pytest.raises(TypeError, match="row 0: .* cannot be saved"):
            args = (give, [m.Two(node=node)], tmp_path / str(node), 0, 1)
            m.batch_part(*args, workers=1, char=char)


def told(x):
    """All that a function can see of a value, but for where it lies."""
    if isinstance(x, np.ndarray):
        f = x.flags
        flags = (f.c_contiguous, f.f_contiguous, f.writeable, f.aligned)
        kind = (x.dtype.char, x.dtype.byteorder, str(x.dtype.metadata))
        return ["array", *flags, *kind, *map(str, x.shape), x.tobytes().hex()]
    if isinstance(x, np.generic):
        return [type(x).__name__, x.dtype.char, x.tobytes().hex()]
    if isinstance(x, dict):
        return [type(x).__name__, [[told(k), told(v)] for k, v in x.items()]]
    if isinstance(x, tuple | list):
        return [type(x).__name__, [told(v) for v in x]]
    if isinstance(x, float):
        return [type(x).__name__, struct.pack(">d", x).hex()]
    if isinstance(x, multi.Morphology):
        return [told(x.g_na), told(x.jac.indices), told(x.labels)]
    if callable(x):
        return ["function", getattr(x, "__qualname__", "partial")]
    return [type(x).__name__, ascii(x)]


def tell(cell, x):
    return told(x)


@pytest.fixture(scope="module")
def pool():
    with m.process_pool(1) as made:
        yield made


GIVEN = [
    *(v for group in ALIKE.values() for v in group),
    *(GRID, F(GRID), GRID[:2], GRID[:, :1].copy(), F(GRID.astype("f4"))),
    *(np.ones(3, dtype=c) for c in np.typecodes["AllInteger"] + "?efdFD"),
    multi.with_dendrites(),
    *(make() for make in REFUSED.values()),
]


def test_a_value_is_the_same_in_a_pool(tmp_path, pool):
    """Or it is refused, in both: the one row of a part needs no pool."""
    taken = 0
    for i, x in enumerate(GIVEN):
        rows = []
        for name, kw in (("a", {"workers": 1}), ("b", {"executor": pool})):
            folder = tmp_path / f"{i}{name}"
            try:
                rows += m.batch_part(tell, CELLS[:1], folder, 0, 1, x=x, **kw)
            except TypeError:
                assert not folder.exists()
        assert len(rows) in (0, 2)
        if rows:
            taken += 1
            assert rows[0]["error"] is None
            assert rows[0]["value"] == rows[1]["value"], repr(x)
            for protocol in (4, 5):  # of a pool before Python 3.14, and now
                sent = pickle.loads(pickle.dumps(x, protocol))  # noqa: S301
                assert told(sent) == told(x), repr(x)
    assert taken > 100


def test_a_float_sum_is_that_of_the_batch(tmp_path):
    a = np.array([1e16, 1.0, -1e16, 1.0, 1e-3, 1e16, 1.0, -1e16] * 4)
    x = np.tile(a, (4, 1)).T
    with pytest.raises(TypeError, match="cannot be saved"):
        m.batch_part(total, CELLS[:2], tmp_path / "x", 0, 2, x=x[:, ::2])
    for i, good in enumerate((x[:, ::2].copy(), F(x[:, ::2]))):
        want = m.batch(total, CELLS[:2], workers=2, x=good)
        for k in (0, 1):
            m.batch_part(total, CELLS[:2], tmp_path / str(i), k, 2, x=good)
        assert bits(m.join_batch(tmp_path / str(i))) == bits(want)


BUFFER = np.zeros((3, 4))


def views(cell):
    BUFFER[:] = cell.node
    BUFFER[0] = 1.0
    return [BUFFER, BUFFER[:, ::2], F(BUFFER)[::2], F(BUFFER), BUFFER.T]


def test_the_rows_returned_are_the_rows_saved(tmp_path, pool):
    """A quantity may return a view, or one buffer again and again."""
    cells, seen = CELLS[:3], []
    for i, kw in enumerate(({"workers": 1}, {"executor": pool})):
        first = m.batch_part(views, cells, tmp_path / str(i), 0, 1, **kw)
        again = m.batch_part(views, cells, tmp_path / str(i), 0, 1, **kw)
        for rows in (first, again, m.join_batch(tmp_path / str(i))):
            seen.append([[told(x) for x in row["value"]] for row in rows])
    assert all(rows == seen[0] for rows in seen)
    want = m.batch(views, cells, executor=pool)
    assert bits(first) == bits(want)
    assert seen[0] == [[told(x) for x in row["value"]] for row in want]


def growing(cell, x):
    x.append(1)
    return len(x)


def remembering(cell, x=[]):  # noqa: B006
    x.append(1)
    return len(x)


def counting(cell):
    counting.runs = getattr(counting, "runs", 0) + 1
    return counting.runs


@pytest.mark.parametrize("fn", [growing, remembering, counting])
@pytest.mark.parametrize("where", ["here", "pool"])
def test_a_run_that_changes_what_the_next_one_gets(tmp_path, fn, where):
    """Every row that is saved is one of the arguments as they were given."""
    remembering.__defaults__[0].clear()
    vars(counting).clear()
    kw = {"x": []} if fn is growing else {}
    with m.process_pool(1) as executor:
        kw |= {"workers": 1} if where == "here" else {"executor": executor}
        args = (fn, CELLS[:3], tmp_path, 0, 1)
        if fn is growing and where == "pool":  # each task has its own copy
            assert [r["value"] for r in m.batch_part(*args, **kw)] == [1] * 3
            return
        with pytest.raises(ValueError, match="row 1 was not run"):
            m.batch_part(*args, **kw)
    (path,) = tmp_path.glob("*.rows")
    assert path.read_bytes().count(b'"value"') == 1


SCRIPT = """
import sys
import msoaxon as m

def work(cell, x=1.5):
    return cell.v0 * x

if __name__ == "__main__":
    cells = [m.Two(node=i) for i in range(2, 8)]
    rows = m.batch_part(work, cells, sys.argv[1], 0, 1, workers=2)
    print(rows == m.batch(work, cells, workers=1))
"""


def test_a_function_of_the_script_itself(tmp_path):
    """Its module has another name in a worker, and is the same."""
    path = tmp_path / "sweep.py"
    path.write_text(SCRIPT)
    cmd = [sys.executable, path, tmp_path / "saved"]
    assert subprocess.check_output(cmd, timeout=60, text=True) == "True\n"


OLD = "def work(cell, x=1, *, y=0):\n    return x\n"


@pytest.mark.parametrize(
    "new",
    [
        "def work(cell, x=1, *, y=0):\n    return x + 221\n",
        "def work(cell, x=2, *, y=0):\n    return x\n",
        "def work(cell, x=1, *, y=0.0):\n    return x\n",
    ],
)
@pytest.mark.parametrize("among", ["quantity", "partial", "keyword"])
def test_a_warm_worker_with_the_old_function(tmp_path, monkeypatch, new, among):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = tmp_path / "swept_346.py"
    path.write_text(OLD)
    swept = importlib.import_module("swept_346")

    def run(folder, executor):
        args = [CELLS[:4], tmp_path / folder, 0, 1]
        kw = {"executor": executor}
        if among == "keyword":
            return m.batch_part(call, *args, fn=swept.work, **kw)
        fn = swept.work
        if among == "partial":
            fn = functools.partial(fn, y=3)
        return m.batch_part(fn, *args, **kw)

    try:
        with m.process_pool(1) as executor:
            assert [r["value"] for r in run("old", executor)] == [1] * 4
            path.write_text(new)
            os.utime(path, (1, 1))  # so that no cached code is of the same time
            importlib.invalidate_caches()
            importlib.reload(swept)
            with pytest.raises(ValueError, match="row 0 was not run"):
                run("new", executor)
            assert [p.name for p in (tmp_path / "new").iterdir()] == ["0.json"]
        with m.process_pool(1) as executor:  # a new pool has the new one
            assert len(run("new", executor)) == 4
        assert len(m.join_batch(tmp_path / "new")) == 4
    finally:
        del sys.modules["swept_346"]


def call(cell, fn):
    return fn(cell)


class Inline(futures.Executor):
    """Runs a task as it is submitted; `stop` is the one that is killed."""

    def __init__(self, stop):
        self.left = stop

    def submit(self, fn, /, *args):
        self.left -= 1
        if self.left < 0:
            raise KeyboardInterrupt
        future = futures.Future()
        future.set_result(fn(*args))
        return future


def test_a_finished_row_is_saved_before_more_are_sent(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        m.batch_part(plus, CELLS, tmp_path, 0, 1, executor=Inline(30))
    ran = []
    m.batch_part(plus, CELLS, tmp_path, 0, 1, executor=Counted(ran))
    assert len(ran) == 70


class Counted(Inline):
    def __init__(self, ran):
        super().__init__(10**6)
        self.ran = ran

    def submit(self, fn, /, *args):
        self.ran.append(1)
        return super().submit(fn, *args)


def slow(cell):
    time.sleep(0.002)
    return cell.node


def test_few_tasks_are_in_flight(tmp_path):
    sent, most = [], []

    class Pool(futures.ThreadPoolExecutor):
        def submit(self, fn, /, *args):
            sent.append(super().submit(fn, *args))
            most.append(sum(not future.done() for future in sent))
            return sent[-1]

    cells = CELLS * 3
    with Pool(2) as executor:
        rows = m.batch_part(slow, cells, tmp_path, 0, 1, executor=executor)
    assert max(most) <= 64
    assert [r["value"] for r in rows] == [c.node for c in cells]


def fails(cell):
    if cell.node == 6:
        raise SystemExit("gone")  # not an Exception: no row of its own
    return cell.node


def test_a_task_that_ends_the_run_loses_no_other(tmp_path):
    args = (fails, CELLS[:40], tmp_path, 0, 1)
    with (
        futures.ThreadPoolExecutor(3) as executor,
        pytest.raises(SystemExit, match="gone"),
    ):
        m.batch_part(*args, executor=executor)
    with pytest.raises(SystemExit):
        m.batch_part(*args, workers=1)
    assert list(tmp_path.glob("*.rows"))


@pytest.mark.parametrize("cells", [[], CELLS[:2]])
@pytest.mark.parametrize("seed", [[1, -1], [1, "x"], [[1], -2]])
def test_a_bad_seed_is_refused_first(tmp_path, cells, seed):
    folder = tmp_path / "x"
    with pytest.raises((TypeError, ValueError)):
        m.batch_part(plus, cells, folder, 0, 1, seed=seed, workers=1)
    assert not folder.exists()


def test_a_journal_of_no_part(tmp_path):
    for k in (0, 1):
        m.batch_part(plus, CELLS[:4], tmp_path, k, 2, workers=1)
    (path,) = tmp_path.glob("1-*.rows")
    for name in ("2", "7"):  # outside n
        extra = tmp_path / path.name.replace("1-", f"{name}-", 1)
        extra.write_bytes(path.read_bytes())
        with pytest.raises(ValueError, match=extra.name):
            m.join_batch(tmp_path)
        extra.unlink()
    assert len(m.join_batch(tmp_path)) == 4
    text = (tmp_path / "1.json").read_bytes()
    (tmp_path / "1.json").unlink()
    with pytest.raises(ValueError, match=path.name):
        m.join_batch(tmp_path)
    with pytest.raises(ValueError, match=path.name):  # nor is one made
        m.batch_part(plus, CELLS[:4], tmp_path, 1, 2, workers=1, seed=9)
    assert not (tmp_path / "1.json").exists()
    (tmp_path / "1.json").write_bytes(text)
    assert len(m.join_batch(tmp_path)) == 4
