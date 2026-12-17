"""msoaxon.batch (#88; plan row 15b, API8 (a) and API9 (a)).

Each row must hold exactly what calling the quantity on its cell returns,
whatever the workers, with seeds spawned from one base seed.
"""

import pickle
from concurrent import futures
from typing import NamedTuple

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _fast,
    _parallel,
    coincidence,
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
BAD = Multi(node=99)  # passive_response raises ValueError for it


@pytest.fixture(params=["native", "exact"])
def mode(request, monkeypatch):
    if request.param == "native" and _fast.effective("native") != "native":
        pytest.skip("no native extension")
    monkeypatch.setenv("MSOAXON_MODE", request.param)
    return request.param


class Draws(NamedTuple):
    """The stand-in's result."""

    first: float
    mean: float


def noisy(cell, *, seed, scale=1.0):
    """A cheap seeded stand-in quantity."""
    rng = np.random.default_rng(seed)
    x = cell.v0 + scale * rng.standard_normal(4)
    return Draws(float(x[0]), float(x.mean()))


def fields(row, cell):
    """The row's result part: what follows the cell's fields and seed."""
    head = {"model", "seed", "error", *type(cell).__dataclass_fields__}
    assert row["model"] == ("multi" if isinstance(cell, Multi) else "two")
    assert all(
        row[k] == getattr(cell, k) for k in type(cell).__dataclass_fields__
    )
    return {k: v for k, v in row.items() if k not in head}


def test_rows_equal_direct_calls(mode):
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
    assert fields(rows[0], Two()) == {"value": None}  # does not fire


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
    with pytest.raises(TypeError, match="Multi or Two"):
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


def test_spike_probability_rows_rerun_alone_whatever_the_workers():
    # #219: a real seeded quantity. Under 17 trials a row is one task, so
    # spike_probability opens no pool of its own inside a row
    cells = [Two(), Two()]
    kw = {"delays": [0.2, 0.3], "amplitude": 75.0, "n_trials": 5}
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
    kw = {"delays": [0.2], "amplitude": 75.0, "n_trials": 17, "amp_cv": 0.1}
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
    monkeypatch.setattr(_parallel.os, "cpu_count", lambda: 2)
    tasks = [-1, -2, -3]
    assert _parallel.map_tasks(abs, tasks) == [1, 2, 3]
    assert made == [2]  # a top-level call keeps its pool
    monkeypatch.setattr(_parallel.multiprocessing, "parent_process", object)
    assert _parallel.map_tasks(abs, tasks) == [1, 2, 3]
    assert made == [2]
    assert _parallel.map_tasks(abs, tasks, workers=3) == [1, 2, 3]
    assert made == [2, 3]  # asked for


def test_workers_and_pools_do_not_change_rows(mode):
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
