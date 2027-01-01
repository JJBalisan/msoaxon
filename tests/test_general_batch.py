"""Many general cells at once: batch, a chain and a population (#622).

batch and batch_part ask a cell's kind, not its class. Each result is
checked against a count made here from a trace of _general.General: a
compartment above its own voltage at the start of the run (#621).
"""

import dataclasses

import numpy as np
import pytest
import test_general_kind as kind

import msoaxon
from msoaxon import (
    _general_cell,
    chains,
    models,
    populations,
    somatic,
    synaptic,
    trains,
)

FIBRES = trains.Train("a", "fibres", (5.0, 5.2, 12.0))
data, cell = kind.data, kind.cell  # the fixtures: the cell at rest
direct, spiked = kind.direct, kind.spiked


def links(*strengths):
    return [
        chains.Link("a", name, delay=1.0, strength=g)
        for name, g in zip("cd", strengths, strict=False)
    ]


def rises(trace, node=3, criterion=10.0):
    """How often compartment `node` rises above its start by the criterion.

    It counts again once it has been below its start, as a spike does.
    """
    _, y = trace
    count, armed = 0, True
    for rise in y[:, node - 1] - y[0, node - 1]:
        if armed and rise > criterion:
            count, armed = count + 1, False
        elif rise < 0:
            armed = True
    return count


def test_a_batch_in_two_workers_gives_each_cell_its_own_rheobase(cell, data):
    near = dataclasses.replace(cell, node=2)  # read at the initial segment
    rows = msoaxon.batch(somatic.rheobase_current, [cell, near], workers=2)
    assert [row["model"] for row in rows] == [_general_cell.KIND] * 2
    assert [row["node"] for row in rows] == [3, 2]
    assert [row["error"] for row in rows] == [None, None]
    found = [row["value"] for row in rows]
    assert found[0] != found[1]
    step = ("step", somatic.START, somatic.STOP)
    for node, amp in zip((3, 2), found, strict=True):
        assert 0 < amp < np.inf
        for factor, fires in ((0.99, False), (1.01, True)):
            trace = direct(data, *step, factor * amp, somatic.T_END)
            assert spiked(trace, somatic.START, node) is fires


def test_a_chain_and_a_population_count_the_spikes_of_the_cell_s_own_run(
    cell, data
):
    run = chains.Chain({"a": FIBRES, "c": cell}, links(400.0)).run(20.0)["c"]
    syn = synaptic.SynParams(t_end=20.0, events=run.events)
    trace = direct(data, "Events", 0.0, 0.0, 1.0, 20.0, syn)
    assert np.array_equal(run.x, trace[1])
    assert len(run.train.times_ms) == rises(trace) > 0
    rates = populations.Population(
        {"c": cell, "d": cell},
        {"c": "left", "d": "right"},
        [FIBRES],
        links(400.0, 1.0),
    ).run(20.0, workers=2)
    assert rates.spikes[0].times_ms == run.train.times_ms
    assert rates.spikes[1].times_ms == ()  # 1 nS fires nothing
    weak = dataclasses.replace(
        syn, events=tuple(dataclasses.replace(e, g=1.0) for e in run.events)
    )
    assert rises(direct(data, "Events", 0.0, 0.0, 1.0, 20.0, weak)) == 0


def test_a_batch_in_parts_says_that_it_cannot_save_a_general_cell(
    cell, tmp_path
):
    with pytest.raises(TypeError, match="^batch_part saves a cell's fields"):
        msoaxon.batch_part(
            somatic.rheobase_current, [cell], tmp_path / "parts", 0, 1
        )
    assert not (tmp_path / "parts").exists()


def test_what_is_no_cell_is_refused_as_before(cell):
    with pytest.raises(TypeError, match="^cells must be Multi or Two, got 3"):
        msoaxon.batch(somatic.rheobase_current, [cell, 3], workers=1)


@pytest.mark.parametrize(
    ("made", "model"),
    [(models.Multi, "multi"), (models.Two, "two")],
)
def test_a_row_names_the_kind_of_a_cell_of_a_derived_class_too(made, model):
    class Mine(made):
        pass

    rows = msoaxon.batch(lambda c: 1.0, [made(), Mine()], workers=1)
    assert [row["model"] for row in rows] == [model, model]
