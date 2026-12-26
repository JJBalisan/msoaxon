"""ShortInputWarning: the 20 ms conductance table of a longer run (#281)."""

import copy
import dataclasses
import inspect
import os
import pickle
import subprocess
import sys
import warnings
from concurrent import futures

import pytest

import msoaxon
from msoaxon import Multi, SynParams, Two, _common, _parallel, synaptic

CELL = Two(tol=1e-4)
LONG = (0.0, 30.0, 0.0, 30.0)  # start, stop, amp, t_end


def caught(fn, action="default"):
    """Returns the ShortInputWarnings fn() issues under `action`."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.simplefilter(action, msoaxon.ShortInputWarning)
        fn()
    return record


@pytest.mark.parametrize("cell", [CELL, Multi(tol=1e-4)], ids=["two", "multi"])
@pytest.mark.parametrize("stim", ["Synaptic", "SynapticPair"])
def test_a_left_out_t_end_warns_when_the_input_is_cut_short(cell, stim):
    record = caught(
        lambda: msoaxon.run(cell, stim, *LONG, syn=SynParams(gE=1e7))
    )
    assert [w.category for w in record] == [msoaxon.ShortInputWarning]
    assert record[0].filename == __file__  # the caller, not msoaxon
    text = str(record[0].message)
    assert "SynParams(t_end=" in text and "ShortInputWarning" in text


@pytest.mark.parametrize(
    ("stim", "args", "syn"),
    [
        ("Synaptic", LONG, None),  # the run's own length
        ("Synaptic", LONG, SynParams(t_end=20.0)),  # meant
        ("Synaptic", LONG, SynParams(t_end=20)),
        ("Synaptic", LONG, dataclasses.replace(SynParams(), t_end=20.0)),
        ("Synaptic", (0.0, 20.0, 0.0, 30.0), SynParams()),  # covers it
        ("Synaptic", (0.0, 30.0, 0.0, 20.0), SynParams()),  # covers the run
        ("step", (0.0, 30.0, 10.0, 30.0), SynParams()),  # no table
    ],
)
def test_no_warning_when_nothing_is_lost_or_t_end_is_given(stim, args, syn):
    assert not caught(lambda: msoaxon.run(CELL, stim, *args, syn=syn))


def test_the_default_t_end_is_still_20_and_survives_copies():
    syn = SynParams(gE=1e7)
    assert syn == SynParams(t_end=20.0, gE=1e7)
    assert repr(syn) == repr(SynParams(t_end=20.0, gE=1e7))
    same = synaptic.synaptic(SynParams(t_end=20.0, gE=1e7))
    assert synaptic.synaptic(syn)[1] is same[1]  # one table for both
    for other in (
        copy.deepcopy(syn),
        pickle.loads(pickle.dumps(syn)),  # noqa: S301
        dataclasses.replace(syn, syn_freq=300.0),
    ):
        assert caught(
            lambda o=other: msoaxon.run(CELL, "Synaptic", *LONG, syn=o)
        )


def test_one_warning_per_call_site():
    def sweep():
        for k in range(3):
            stop = 30.0 + k
            msoaxon.run(CELL, "Synaptic", 0, stop, 0, stop, syn=SynParams())

    assert len(caught(sweep)) == 1


BATCH = {
    "stim": "Synaptic",
    "start": 0.0,
    "stop": 30.0,
    "amp": 0.0,
    "t_end": 30.0,
    "syn": SynParams(),
}


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_warns_once_at_its_caller(workers):
    cells = [CELL, dataclasses.replace(CELL, node=5), CELL]
    record = caught(
        lambda: msoaxon.batch(msoaxon.run, cells, workers=workers, **BATCH)
    )
    assert len(record) == 1
    assert record[0].filename == __file__


def test_a_pool_the_caller_made_warns_in_the_parent_too():
    with msoaxon.process_pool(2) as pool:
        record = caught(
            lambda: msoaxon.batch(
                msoaxon.run, [CELL] * 3, executor=pool, **BATCH
            )
        )
        quiet = caught(
            lambda: msoaxon.batch(
                msoaxon.run, [CELL] * 3, executor=pool, **BATCH
            ),
            action="ignore",
        )
    assert len(record) == 1 and record[0].filename == __file__
    assert not quiet


def peak(cell):
    """A run whose input is cut short, for the cells at node 3 only."""
    if cell.node == 3:
        _, x = msoaxon.run(cell, **BATCH)
    else:
        _, x = msoaxon.run(cell, "step", 1.0, 2.0, 50.0, 3.0)
    return float(x.max())


@pytest.mark.parametrize("where", [{"workers": 2}, "executor"])
def test_as_an_error_it_fails_its_own_rows_wherever_they_run(where):
    """With a pool it used to raise here, and the whole batch was lost."""
    cells = [CELL, dataclasses.replace(CELL, node=5), CELL]
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.ShortInputWarning)
        want = msoaxon.batch(peak, cells, workers=1)
        if where == "executor":
            with msoaxon.process_pool(2) as pool:
                got = msoaxon.batch(peak, cells, executor=pool)
        else:
            got = msoaxon.batch(peak, cells, **where)
    assert got == want
    assert [bool(row["error"]) for row in got] == [True, False, True]
    assert got[0]["error"].startswith("ShortInputWarning: the synaptic input")


def logged(cell, *, log):
    """Notes when it starts and when its run is over, in the cell's own file."""
    path = log / f"node {cell.node}"
    with path.open("a") as f:
        f.write("start\n")
    _, x = msoaxon.run(cell, **BATCH)
    with path.open("a") as f:
        f.write("end\n")
    return float(x.max())


@pytest.mark.parametrize("pool", ["processes", "threads"])
def test_as_an_error_it_stops_the_one_call_where_it_is_due(pool, tmp_path):
    cells = [CELL, dataclasses.replace(CELL, node=5)]
    make = {
        "processes": msoaxon.process_pool,
        "threads": futures.ThreadPoolExecutor,
    }[pool]
    with make(2) as executor, warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.ShortInputWarning)
        rows = msoaxon.batch(logged, cells, executor=executor, log=tmp_path)
    assert all(r["error"].startswith("ShortInputWarning") for r in rows)
    notes = {path.name: path.read_text() for path in tmp_path.iterdir()}
    assert notes == {"node 3": "start\n", "node 5": "start\n"}


CONTEXT = """
import warnings
from concurrent import futures

import msoaxon
from msoaxon import SynParams, Two, _common, _parallel

ours = msoaxon.ShortInputWarning
run = dict(stim="Synaptic", start=0.0, stop=30.0, amp=0.0, t_end=30.0)
cells = [Two(tol=1e-4), Two(node=5, tol=1e-4)]
with warnings.catch_warnings():
    warnings.simplefilter("error", ours)
    assert not any(f[2] is ours for f in warnings.filters)  # in the context
    assert _common.short_input_is_error()
    assert _parallel.warning_filters()[0][::2] == ("error", ours, 0)
    for make in (msoaxon.process_pool, futures.ThreadPoolExecutor):
        with make(2) as pool:
            rows = msoaxon.batch(
                msoaxon.run, cells, executor=pool, syn=SynParams(), **run
            )
        assert all(r["error"].startswith("ShortInputW") for r in rows), rows
    warnings.resetwarnings()  # here only: the global filters don't count
    assert not _common.short_input_is_error()
"""


@pytest.mark.skipif(
    sys.version_info < (3, 14), reason="warning contexts are new in 3.14"
)
def test_a_filter_in_a_warning_context_counts():
    """warnings.filters lacks it, and the whole batch was lost."""
    done = subprocess.run(
        [sys.executable, "-X", "context_aware_warnings=1", "-c", CONTEXT],
        env=os.environ | {"PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("filters", "error"),
    [
        ([{"action": "error"}], True),
        ([{"action": "error", "category": msoaxon.ShortInputWarning}], True),
        ([{"action": "error", "category": DeprecationWarning}], False),
        ([{"action": "error", "message": "the synaptic input"}], True),
        ([{"action": "error", "message": "something else"}], False),
        ([{"action": "error", "module": __name__.replace(".", r"\.")}], True),
        ([{"action": "error", "module": "elsewhere"}], False),
        ([{"action": "error", "lineno": 1}], False),
        ([{"action": "error"}, {"action": "ignore"}], False),
        ([{"action": "ignore"}, {"action": "error"}], True),
        ([], False),
    ],
)
def test_the_parent_knows_beforehand_whether_it_is_an_error(filters, error):
    """It decides as warnings.warn does; the last filter added is first."""
    with warnings.catch_warnings():
        warnings.resetwarnings()
        for f in filters:
            warnings.filterwarnings(**f)
        assert _common.short_input_is_error() == error
        with warnings.catch_warnings(record=True):
            try:
                _common.issue_short_input()
            except msoaxon.ShortInputWarning:
                assert error
            else:
                assert not error


def test_a_filter_for_the_callers_line_counts():
    with warnings.catch_warnings():
        warnings.resetwarnings()
        here = inspect.currentframe().f_lineno
        warnings.filterwarnings("error", lineno=here + 2)
        assert _common.short_input_is_error()
        assert not _common.short_input_is_error()


@pytest.mark.parametrize("workers", [1, 2])
def test_as_an_error_it_raises_from_map_tasks(workers):
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.ShortInputWarning)
        with pytest.raises(msoaxon.ShortInputWarning, match="t_end="):
            _parallel.map_tasks(peak, [CELL, CELL], workers=workers)


def test_pool_workers_get_the_filters_for_it():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.ShortInputWarning)
        assert _parallel.warning_filters()[0][2] is _common.ShortInputWarning
