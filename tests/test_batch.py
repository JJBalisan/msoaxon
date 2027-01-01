"""msoaxon.batch (#88; plan row 15b, API8 (a) and API9 (a)).

Each row must hold exactly what calling the quantity on its cell returns,
whatever the workers, with seeds spawned from one base seed.
"""

import itertools
import os
import pickle
import sys
from concurrent import futures
from typing import NamedTuple
from unittest.mock import sentinel

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _parallel,
    coincidence,
    initiation,
    measure,
    somatic,
)

CELLS = [
    Multi(),
    Two(),
    Multi(v0=-58.0, membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True}),
    Two(params={"gC": 56.4, "r1": 10.0}),
    Two(node=5),
]
BAD = Multi()  # passive_response raises ValueError for it
# no cell is made with this node (#438): it is set behind the cell's back,
# as an old pickle could hold it, and refused at each use as it always was
object.__setattr__(BAD, "node", 99)


class Draws(NamedTuple):
    """The stand-in's result."""

    first: float
    mean: float


def noisy(cell, *, seed, scale=1.0):
    """A cheap seeded stand-in quantity."""
    rng = np.random.default_rng(seed)
    x = cell.v0 + scale * rng.standard_normal(4)
    return Draws(float(x[0]), float(x.mean()))


def fussy(cell):
    """A cheap stand-in quantity that fails on BAD."""
    if cell == BAD:
        raise ValueError(f"node {cell.node}")
    return cell.v0


def fields(row, cell):
    """The row's result part: what follows the cell's fields and seed."""
    head = {"model", "seed", "error", *type(cell).__dataclass_fields__}
    assert row["model"] == ("multi" if isinstance(cell, Multi) else "two")
    assert all(
        row[k] == getattr(cell, k) for k in type(cell).__dataclass_fields__
    )
    return {k: v for k, v in row.items() if k not in head}


@pytest.mark.parametrize("given", [(), ("amp",), ("guess",), ("amp", "guess")])
@pytest.mark.parametrize("base", [{}, {"seed": 0}, {"seed": 7}])
@pytest.mark.parametrize("seeded", [True, False])
def test_a_row_is_one_call_of_the_quantity(seeded, base, given, monkeypatch):
    # no model runs: what each call gets, and the whole row made of it
    cells = [
        Multi(-60.0, 5, "passive", None, {"soma_na_vhalf": -70.0}, 1e-6),
        Two(-61.0, 7, "passive", {"gC": 56.4}, 1e-5),
        Two(),
        Two(node=4),
        Two(node=5),
    ]
    results = [Draws(1.0, 2.0), sentinel.result, None, KeyError("k"), 0.0]
    calls = []

    def answer(cell, **kw):
        calls.append((cell, kw))
        r = results[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return r

    def takes_seed(cell, *, seed, **kw):
        return answer(cell, seed=seed, **kw)

    quantity = takes_seed if seeded else answer
    kw = {"amp": sentinel.amp, "guess": 0.0}  # 0.0: not to be dropped
    kw = {k: kw[k] for k in given}
    # by name: the signature is public
    rows = msoaxon.batch(
        quantity=quantity, cells=cells, workers=1, **base, **kw
    )
    seeds = [None] * 5
    if seeded:  # from 0 without a seed
        spawned = np.random.SeedSequence(base.get("seed", 0)).spawn(5)
        seeds = [int(s.generate_state(1)[0]) for s in spawned]
    assert calls == [
        (c, {**kw, "seed": s} if seeded else kw)
        for c, s in zip(cells, seeds, strict=True)
    ]
    multi_fields = ["v0", "node", "model_type", "morph", "membrane", "tol"]
    two_fields = ["v0", "node", "model_type", "params", "tol"]
    knobs, params = (("soma_na_vhalf", -70.0),), (("gC", 56.4),)
    heads = [
        ("multi", multi_fields, [-60.0, 5, "passive", None, knobs, 1e-6]),
        ("two", two_fields, [-61.0, 7, "passive", params, 1e-5]),
        ("two", two_fields, [-68.0, 3, "active-full", None, 1e-8]),
        ("two", two_fields, [-68.0, 4, "active-full", None, 1e-8]),
        ("two", two_fields, [-68.0, 5, "active-full", None, 1e-8]),
    ]
    tails = [
        {"first": 1.0, "mean": 2.0, "error": None},
        {"value": sentinel.result, "error": None},
        {"value": None, "error": None},
        {"error": "KeyError: 'k'"},
        {"value": 0.0, "error": None},
    ]
    for row, (model, names, values), seed, tail in zip(
        rows, heads, seeds, tails, strict=True
    ):
        head = dict(zip(names, values, strict=True))
        want = {"model": model, **head, "seed": seed, **tail}
        assert list(row.items()) == list(want.items())


@pytest.mark.parametrize("given", [(), ("amp",), ("guess",), ("amp", "guess")])
@pytest.mark.parametrize("base", [{}, {"seed": 0}, {"seed": 1}, {"seed": 7}])
@pytest.mark.parametrize("seeded", [True, False])
def test_the_pool_arguments_reach_map_tasks(seeded, base, given, monkeypatch):
    calls = []

    def map_tasks(fn, tasks, workers=None, executor=None, chunksize=1):
        calls.append((workers, executor, chunksize))
        return [fn(t) for t in tasks]

    def takes_seed(cell, *, seed, **kw):
        return cell, seed, kw

    def takes_none(cell, **kw):
        return cell, None, kw

    quantity = takes_seed if seeded else takes_none
    monkeypatch.setattr(_parallel, "map_tasks", map_tasks)
    spawned = np.random.SeedSequence(base.get("seed", 0)).spawn(len(CELLS))
    seeds = [int(s.generate_state(1)[0]) if seeded else None for s in spawned]
    for value, workers, executor, n in itertools.product(
        (sentinel.value, 0.0, 1),
        (None, 0, 1, 2, 1000),  # a plain number that no default is
        (None, sentinel.executor),
        (0, 1, 5),
    ):
        kw = dict.fromkeys(given, value)
        want = [(c, s, kw) for c, s in zip(CELLS, seeds, strict=True)]
        pools = {"workers": workers, "executor": executor}
        pools = {k: v for k, v in pools.items() if v is not None}
        calls.clear()
        rows = msoaxon.batch(quantity, CELLS[:n], **pools, **base, **kw)
        assert calls == [(workers, executor, 1)]
        assert [r["value"] for r in rows] == want[:n]
        assert [r["seed"] for r in rows] == seeds[:n]


def test_workers_and_pools_do_not_change_stand_in_rows():
    # test_workers_and_pools_do_not_change_rows without the model runs
    cells = [*CELLS, BAD]
    serial = msoaxon.batch(fussy, cells, workers=1)
    assert [r["error"] for r in serial] == [None] * 5 + ["ValueError: node 99"]
    seeded = msoaxon.batch(noisy, cells, seed=3, workers=1)
    assert msoaxon.batch(fussy, cells, workers=2) == serial
    with _parallel.process_pool(2) as pool:
        assert msoaxon.batch(fussy, cells, executor=pool) == serial
        assert msoaxon.batch(noisy, cells, seed=3, executor=pool) == seeded


def test_rows_equal_direct_calls():
    rows = msoaxon.batch(
        measure.passive_response, CELLS, workers=1, n_grid=2001
    )
    for row, cell in zip(rows, CELLS, strict=True):
        assert row["error"] is None and row["seed"] is None
        res = measure.passive_response(cell, n_grid=2001)
        assert fields(row, cell) == res._asdict()
    two = [Two(), Two(node=5)]
    rows = msoaxon.batch(somatic.rheobase_current, two, workers=1)
    assert [fields(r, c) for r, c in zip(rows, two, strict=True)] == [
        {"value": somatic.rheobase_current(c)} for c in two
    ]
    amps = [1.5 * r["value"] for r in rows]
    rows = msoaxon.batch(somatic.ap_amplitude, [Two()], workers=1, amp=amps[0])
    assert (
        fields(rows[0], Two()) == somatic.ap_amplitude(Two(), amps[0])._asdict()
    )
    rows = msoaxon.batch(somatic.ap_amplitude, [Two()], workers=1, amp=1.0)
    silent = somatic.ap_amplitude(Two(), 1.0)  # does not fire
    assert not silent.fired
    np.testing.assert_equal(fields(rows[0], Two()), silent._asdict())


def test_errors_are_rows():
    cells = [CELLS[0], BAD, CELLS[1]]
    rows = msoaxon.batch(
        measure.passive_response, cells, workers=1, n_grid=2001
    )
    assert (
        rows[1]["error"] == "ValueError: node must be 1..45 (1-indexed), got 99"
    )
    assert fields(rows[1], BAD) == {}
    for i in (0, 2):
        res = measure.passive_response(cells[i], n_grid=2001)
        assert (
            rows[i]["error"] is None
            and fields(rows[i], cells[i]) == res._asdict()
        )
    with pytest.raises(TypeError, match="Multi, Two or Cell"):
        msoaxon.batch(measure.passive_response, ["multi"])
    with pytest.raises(TypeError, match="amp"):  # before any run
        msoaxon.batch(measure.passive_response, CELLS, amps=1.0)


def test_seeds_spawned_and_rerunnable():
    rows = msoaxon.batch(noisy, CELLS, seed=7, workers=1, scale=2.0)
    spawned = np.random.SeedSequence(7).spawn(len(CELLS))
    assert [r["seed"] for r in rows] == [
        int(s.generate_state(1)[0]) for s in spawned
    ]
    assert len({r["seed"] for r in rows}) == len(CELLS)
    assert all(type(r["seed"]) is int for r in rows)
    for row, cell in zip(rows, CELLS, strict=True):
        assert (
            fields(row, cell)
            == noisy(cell, seed=row["seed"], scale=2.0)._asdict()
        )
    # a row's seed depends on its index only, not on the batch around it
    assert msoaxon.batch(noisy, CELLS[:2], seed=7, workers=1) == [
        {**r, **noisy(c, seed=r["seed"])._asdict()}
        for r, c in zip(rows[:2], CELLS, strict=False)
    ]
    assert msoaxon.batch(noisy, CELLS, seed=7, workers=1, scale=2.0) == rows
    other = msoaxon.batch(noisy, CELLS, seed=8, workers=1, scale=2.0)
    assert all(a["seed"] != b["seed"] for a, b in zip(rows, other, strict=True))
    same = msoaxon.batch(noisy, [Two(), Two()], workers=1)  # repeats differ
    assert same[0]["mean"] != same[1]["mean"]


@pytest.mark.parametrize(
    ("quantity", "cell", "kw"),
    [
        (somatic.rheobase_current, Two(), {"rel_tol": 1e-2}),
        (initiation.initiation_fractions, Multi(), {"t_end": 40.0, "g_e": 5e6}),
        (
            coincidence.spike_probability,
            Two(),
            {"delays": [0.1], "amp": 50, "n_trials": 4, "amp_cv": 0.2},
        ),
    ],
)
def test_a_row_is_rerun_as_the_docstring_says(quantity, cell, kw):
    # seed= only if the row has one: the first two quantities take none
    (row,) = msoaxon.batch(quantity, [cell], workers=1, seed=3, **kw)
    assert row["error"] is None
    seed = {} if row["seed"] is None else {"seed": row["seed"]}
    assert bool(seed) == (quantity is coincidence.spike_probability)
    again = quantity(cell, **seed, **kw)
    want = again._asdict() if hasattr(again, "_asdict") else {"value": again}
    np.testing.assert_equal(fields(row, cell), want)


@pytest.mark.parametrize(
    ("quantity", "at"),
    [
        (coincidence.fibre_window, "delays"),
        (coincidence.itd_tuning, "itds"),
    ],
)
def test_window_and_tuning_rows_are_seeded(quantity, at, monkeypatch):
    # they took seed= through a ** that batch cannot see: one seed for all
    def drawn(cell, delays, *args, seed=0, **kw):
        """Stands in for the runs: one draw per delay."""
        return np.random.default_rng(seed).random((1, len(delays)))

    monkeypatch.setattr(coincidence, "_bilateral_probability", drawn)
    kw = {at: [-0.2, -0.1, 0.0, 0.1, 0.2]}
    cells = [Two(), Two()]
    rows = [
        *msoaxon.batch(quantity, cells, seed=1, workers=1, **kw),
        *msoaxon.batch(quantity, cells, seed=2, workers=1, **kw),
    ]
    assert [r["error"] for r in rows] == [None] * 4
    assert len({r["seed"] for r in rows}) == 4
    assert len({r["probability"].tobytes() for r in rows}) == 4
    for row in rows:
        alone = quantity(Two(), seed=row["seed"], **kw)
        assert np.array_equal(row["probability"], alone.probability)


def test_spike_probability_rows_rerun_alone_whatever_the_workers():
    # #219: a real seeded quantity. Under 17 trials a row is one task, so
    # spike_probability opens no pool of its own inside a row
    cells = [Two(), Two()]
    kw = {"delays": [0.2, 0.3], "amp": 75.0, "n_trials": 5}
    kw["amp_cv"] = 0.1
    rows, pooled = (
        msoaxon.batch(
            coincidence.spike_probability, cells, seed=5, workers=n, **kw
        )
        for n in (1, 2)
    )
    alone = [
        coincidence.spike_probability(c, seed=r["seed"], **kw)
        for r, c in zip(rows, cells, strict=True)
    ]
    for row, other, p in zip(rows, pooled, alone, strict=True):
        assert row["error"] is None and other["error"] is None
        assert row["seed"] == other["seed"]
        assert np.array_equal(row["value"], p)
        assert np.array_equal(other["value"], p)
    # the seed matters here: the same cell twice, under two seeds
    assert not np.array_equal(rows[0]["value"], rows[1]["value"])


class Refuses(futures.Executor):
    """Stands in for process_pool: no pool may start."""

    def __init__(self, workers):
        raise AssertionError(f"a pool of {workers}")


def poolless(cell, *, seed, **kw):
    """spike_probability, failing (an error row) if it starts a pool."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(_parallel, "process_pool", Refuses)
        return coincidence.spike_probability(cell, seed=seed, **kw)


@pytest.mark.parametrize("own", [False, True])
def test_a_quantity_starts_no_pool_inside_a_batch_worker(own):
    # #241: 17 trials are two tasks, which spike_probability maps over a
    # pool of its own by default. own: the caller's plain executor, whose
    # workers do not run worker_init
    cells = [Two(), Two()]
    kw = {"delays": [0.2], "amp": 75.0, "n_trials": 17, "amp_cv": 0.1}
    if own:
        with futures.ProcessPoolExecutor(
            2, mp_context=_parallel.pool_context()
        ) as pool:
            rows = msoaxon.batch(poolless, cells, executor=pool, **kw)
    else:
        rows = msoaxon.batch(poolless, cells, workers=2, **kw)
    assert [r["error"] for r in rows] == [None, None]
    for row, cell in zip(rows, cells, strict=True):
        p = coincidence.spike_probability(
            cell, seed=row["seed"], workers=1, **kw
        )
        assert np.array_equal(row["value"], p)


def test_only_a_default_call_inside_a_worker_runs_in_process(monkeypatch):
    made = []

    def pool(workers):
        made.append(workers)
        return futures.ThreadPoolExecutor(workers)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    monkeypatch.setattr(_parallel, "_cpus", lambda: 2)
    tasks = [-1, -2, -3]
    assert _parallel.map_tasks(abs, tasks) == [1, 2, 3]
    assert made == [2]  # a top-level call keeps its pool
    monkeypatch.setattr(_parallel.multiprocessing, "parent_process", object)
    assert _parallel.map_tasks(abs, tasks) == [1, 2, 3]
    assert made == [2]
    assert _parallel.map_tasks(abs, tasks, workers=3) == [1, 2, 3]
    assert made == [2, 3]  # asked for


def test_a_pool_has_the_cpus_this_process_may_use(monkeypatch):
    """A cluster's job got one process for each CPU of the computer."""
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _: {4, 7, 9})
    if hasattr(os, "process_cpu_count"):
        monkeypatch.setattr(os, "process_cpu_count", lambda: 3)
    elif not hasattr(os, "sched_getaffinity"):
        pytest.skip("Python 3.11 and 3.12 cannot tell here")
    monkeypatch.setattr(os, "cpu_count", lambda: 8)  # the computer's
    with _parallel.process_pool() as pool:
        assert pool._max_workers == 3
    made = []

    def threads(workers):
        made.append(workers)
        return futures.ThreadPoolExecutor(workers)

    monkeypatch.setattr(_parallel, "process_pool", threads)
    assert _parallel.map_tasks(abs, [-1] * 9) == [1] * 9
    assert made == [3]


def test_a_computer_with_many_cpus(monkeypatch):
    """Windows allows 61 processes: 62 tasks on 64 CPUs raised ValueError."""
    monkeypatch.setattr(_parallel, "_cpus", lambda: 64)
    most = 61 if sys.platform == "win32" else 64
    with _parallel.process_pool() as pool:  # starts none before its first task
        assert pool._max_workers == most
    with _parallel.process_pool(64) as pool:
        assert pool._max_workers == most


def test_workers_and_pools_do_not_change_rows():
    cells = [*CELLS, BAD]
    serial = msoaxon.batch(
        measure.passive_response, cells, workers=1, n_grid=2001
    )
    pooled = msoaxon.batch(
        measure.passive_response, cells, workers=2, n_grid=2001
    )
    assert pooled == serial
    seeded = msoaxon.batch(noisy, cells, seed=3, workers=1)
    with _parallel.process_pool(3) as pool:  # cells, rows and errors pickle
        assert (
            msoaxon.batch(
                measure.passive_response, cells, executor=pool, n_grid=2001
            )
            == serial
        )
        assert msoaxon.batch(noisy, cells, seed=3, executor=pool) == seeded
    assert pickle.loads(pickle.dumps(serial)) == serial  # noqa: S301


def nested(cell):
    """A quantity that maps tasks of its own; a node of 9 raises after it."""
    total = sum(_parallel.map_tasks(abs, [-1, -2]))
    if cell.node == 9:
        raise RuntimeError("node 9")
    return total


def test_one_worker_means_no_pool_by_default(monkeypatch):
    """The quantity's own trials opened one pool per cell (#303)."""
    made = []

    def pool(workers):
        made.append(workers)
        return futures.ThreadPoolExecutor(workers)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    monkeypatch.setattr(_parallel, "_cpus", lambda: 2)
    rows = msoaxon.batch(nested, [Two(), Two(node=9)], workers=1)
    assert rows[0]["value"] == 3 and "node 9" in rows[1]["error"]
    assert made == []
    with pytest.raises(RuntimeError):
        _parallel.map_tasks(nested, [Two(node=9)], workers=1)
    assert made == []
    assert nested(Two()) == 3
    assert made == [2]  # outside batch a quantity keeps its own pool


def two_workers(cell):
    return sum(_parallel.map_tasks(abs, [-1, -2], workers=2))


def test_a_quantity_that_asks_for_workers_gets_them(monkeypatch):
    """Only the default follows an outer workers=1 (#303)."""
    made = []

    def pool(workers):
        made.append(workers)
        return futures.ThreadPoolExecutor(workers)

    monkeypatch.setattr(_parallel, "process_pool", pool)
    rows = msoaxon.batch(two_workers, [Two()], workers=1)
    assert rows[0]["value"] == 3 and made == [2]


class Estimate(NamedTuple):
    """A result with three of a row's own names."""

    node: int
    seed: int
    error: float
    mean: float


def estimate(cell, *, seed):
    mean = np.random.default_rng(seed).random()
    return Estimate(cell.node + 1, seed + 1, 0.03, mean)


class Params(NamedTuple):
    """A field that a Two has and a Multi has not."""

    params: int


def test_a_result_cannot_replace_the_rows_own_names():
    """It did: the cell's node, the seed that reruns it, and its own error."""
    rows = msoaxon.batch(estimate, [Two(), Two(node=5)], workers=1)
    for row, node in zip(rows, (3, 5), strict=True):
        assert row["node"] == node and row["error"] is None
        assert "mean" not in row
        assert row["value"] == estimate(Two(node=node), seed=row["seed"])
    multi_row, two_row = msoaxon.batch(
        lambda cell: Params(1), [Multi(), Two()], workers=1
    )
    assert multi_row["params"] == 1 and "value" not in multi_row
    assert two_row["params"] is None and two_row["value"] == Params(1)
