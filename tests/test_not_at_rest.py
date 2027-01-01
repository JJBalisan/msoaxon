"""NotAtRestWarning: a Multi started away from its rest drifts first (B2).

Without rebalance_rest, multi.membrane(v0) makes only the leak reversal v0;
the cell goes back toward about -68 mV, and from a v0 of about -62 mV up its
start fires a spike in the far axon. That start is msoAxon.m's and stays: the
results do not change, the cell only warns, once a call as #317's
UnstableRestWarning does.
"""

import dataclasses
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _parallel, coincidence, measure, models, multi

OFF = Multi(v0=-60.0)
# off rest too, but its start fires no spike: a search takes it (#430 refuses
# one on OFF, whose far axon fires before the input)
DRIFTS = Multi(v0=-63.0)
RUN = ("step", 5.0, 6.0, 0.0, 6.0)


def caught(fn, action="always"):
    """Returns the NotAtRestWarnings fn() issues under `action`."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.simplefilter(action, msoaxon.NotAtRestWarning)
        fn()
    return record


def test_a_multi_away_from_minus_68_warns_once_at_its_caller():
    (w,) = caught(lambda: msoaxon.run(OFF, *RUN))
    assert w.filename == __file__
    text = str(w.message)
    assert "starts at -60 mV" in text
    assert "far axon" in text
    assert "with the default channels" in text  # a passive cell fires not
    assert "Multi(v0=-60.0, membrane={'rebalance_rest': True})" in text


def test_its_advice_keeps_the_cells_other_fields_and_is_quiet():
    cell = Multi(v0=-62.0, node=9, membrane={"soma_klt_scale": 0.5})
    (w,) = caught(lambda: msoaxon.run(cell, *RUN))
    advice = (
        "Multi(v0=-62.0, node=9, membrane={'soma_klt_scale': 0.5, "
        "'rebalance_rest': True})"
    )
    assert advice in str(w.message)
    pasted = eval(advice, {"Multi": Multi})  # noqa: S307
    assert pasted == dataclasses.replace(
        cell, membrane={"soma_klt_scale": 0.5, "rebalance_rest": True}
    )
    assert not caught(lambda: msoaxon.run(pasted, *RUN))


@pytest.mark.parametrize(
    "cell",
    [
        Multi(),
        Multi(v0=-68.0, node=9, membrane={"soma_klt_scale": 0.5}),
        Multi(v0=-60.0, membrane={"rebalance_rest": True}),
        Multi(v0=-75.0, membrane={"rebalance_rest": True}),
        Multi(morph=multi.with_dendrites()),
        Two(v0=-60.0),
    ],
    ids=["default", "knobs", "rebalanced", "rebalanced-75", "dend", "two"],
)
def test_a_cell_at_rest_does_not_warn(cell):
    assert not caught(lambda: msoaxon.run(cell, *RUN))


def test_a_multi_warns_at_every_use_and_once_a_search():
    uses = [
        lambda: msoaxon.run(OFF, *RUN),
        lambda: measure.passive_response(OFF, n_grid=2001),
        lambda: coincidence.coincident_threshold_curve(
            DRIFTS, [0.0, 0.1], rel_tol=0.05, workers=1
        ),
    ]
    for use in uses:
        assert len(caught(use)) == 1


@pytest.mark.parametrize("workers", [1, 2])
def test_workers_warn_once_in_the_parent(workers):
    record = caught(
        lambda: coincidence.coincident_threshold_curve(
            DRIFTS, [0.0, 0.1, 0.2], rel_tol=0.05, workers=workers
        )
    )
    assert len(record) == 1
    assert record[0].filename == __file__


def test_a_batch_warns_once_a_cell_in_the_parent():
    cells = [OFF, Multi(v0=-62.0), OFF, Multi()]
    record = caught(
        lambda: msoaxon.batch(measure.passive_response, cells, workers=2),
    )
    assert sorted(str(w.message)[:40] for w in record) == [
        "the 45-compartment cell starts at -60 mV",
        "the 45-compartment cell starts at -62 mV",
    ]
    assert {w.filename for w in record} == {__file__}


@pytest.mark.parametrize("workers", [1, 2])
def test_as_an_error_it_fails_the_rows_of_those_cells(workers):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.simplefilter("error", msoaxon.NotAtRestWarning)
        rows = msoaxon.batch(
            measure.passive_response, [OFF, Multi()], workers=workers
        )
    assert rows[0]["error"].startswith("NotAtRestWarning")
    assert not rows[1].get("error")


def direct(mem=None, v0=-60.0):
    """mso_axon called directly, as a user's own function would."""
    return multi.mso_axon(
        "step", 5.0, 6.0, 0.0, 3, "active-full", 6.0, v0, 1, mem=mem
    )


def test_mso_axon_called_directly_warns_with_the_membrane_to_pass():
    (w,) = caught(direct)
    assert w.filename == __file__
    advice = "mem=multi.membrane(-60.0, rebalance_rest=True)"
    assert advice in str(w.message)
    mem = multi.membrane(-60.0, soma_klt_scale=0.5)
    (w,) = caught(lambda: direct(mem))
    assert (
        "mem=multi.membrane(-60.0, soma_klt_scale=0.5, rebalance_rest=True)"
        in str(w.message)
    )
    # built at -60 mV and started at -68 mV: not at rest either
    assert len(caught(lambda: direct(multi.membrane(-60.0), -68.0))) == 1


def test_a_part_with_no_short_form_is_said_not_to_be_code():
    morph = multi.with_dendrites()
    note = "with your own value in place of each part in <angle brackets>"
    uses = [
        lambda: msoaxon.run(dataclasses.replace(OFF, morph=morph), *RUN),
        lambda: multi.mso_axon(
            *RUN[:4], 3, "active-full", 6.0, -60.0, 1, morph=morph
        ),
    ]
    for use in uses:
        (w,) = caught(use)
        assert "morph=<your morphology>" in str(w.message)
        assert note in str(w.message)
    (w,) = caught(lambda: msoaxon.run(OFF, *RUN))
    assert note not in str(w.message)


def test_mso_axon_at_rest_does_not_warn():
    assert not caught(lambda: direct(v0=-68.0))
    assert not caught(lambda: direct(multi.membrane(-68.0), -68.0))
    rested = multi.membrane(-60.0, rebalance_rest=True)
    assert not caught(lambda: direct(rested))
    # a uniform rebalanced rest started elsewhere is not at it
    uniform = multi.membrane(-75.0, rebalance_rest=True, axon_rest=-75.0)
    assert uniform.v_rest is None
    assert not caught(lambda: direct(uniform, -75.0))
    assert len(caught(lambda: direct(uniform, -68.0))) == 1


def _direct_task(v0):
    _, x = direct(v0=v0)
    return float(x[-1, 0])


@pytest.mark.parametrize("workers", [1, 2])
def test_a_users_own_tasks_warn_once_in_the_parent(workers):
    record = caught(
        lambda: _parallel.map_tasks(
            _direct_task, [-60.0, -60.0, -60.0], workers=workers
        ),
        action="default",
    )
    assert len(record) == 1
    assert record[0].filename == __file__


def test_msoaxons_own_runs_of_a_cell_warn_once_not_per_run():
    """The searches call mso_axon many times: only _resolve warns."""
    record = caught(
        lambda: coincidence.coincident_threshold(DRIFTS, 0.0, rel_tol=0.05)
    )
    assert len(record) == 1


def test_the_results_are_those_of_the_same_start():
    """The warning changes nothing: the run is msoAxon.m's start at v0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        t, x = msoaxon.run(OFF, "step", 0.0, 0.1, 0.0, 6.0)
        t2, x2 = direct(v0=-60.0)
    assert np.array_equal(x[0], np.r_[np.full(45, -60.0), x[0, 45:]])
    assert x[:, 44].max() > 40.0  # the far axon's spike, with no input
    assert x[-1, 0] == pytest.approx(-68.0, abs=0.1)
    assert np.array_equal(x2[0], x[0])


def test_the_warning_is_re_exported_and_reaches_pool_workers():
    assert msoaxon.NotAtRestWarning is models._common.NotAtRestWarning
    assert "NotAtRestWarning" in msoaxon.__all__
    assert msoaxon.NotAtRestWarning in _parallel._OURS
