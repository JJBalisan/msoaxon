"""ShortInputWarning: the 20 ms conductance table of a longer run (#281)."""

import copy
import dataclasses
import pickle
import warnings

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
        dataclasses.replace(syn, freq=300.0),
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
