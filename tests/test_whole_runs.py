"""A run without a stop rule is whole, or it raises (#28).

measure and resonance read their runs with np.interp, which holds the last
value of a trace that stops too early. So every run they make is checked here:
from 0 to t_end exactly, finite, the times increasing, every state there. The
scripts' own runs pass through scripts/checked_run.py.

The other ways to end are tests of their own: test_fast.py's
test_a_solver_failure_is_a_runtime_error_in_every_mode, test_analysis.py's
test_solver_failure_is_reported, and in the crate (integrate.rs)
a_run_starts_at_y0_and_ends_on_t1_exactly and its two-compartment twin.
"""

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _dispatch, _fast, measure, resonance, synaptic

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.DriftWarning")

needs_ext = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)
MODES = [
    "exact",
    pytest.param("fast", marks=needs_ext),
    pytest.param("native", marks=needs_ext),
]
CELLS = {"two": Two(), "multi": Multi()}
# each with the stimulus of its runs, and how many it makes
MEASURES = {
    "step": (measure.passive_response, 2),
    "sine": (lambda cell: resonance.soma_impedance(cell, 300.0), 1),
    "Events": (lambda cell: measure.train_resistance(cell, rate=500.0), 4),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", CELLS)
@pytest.mark.parametrize("stim", MEASURES)
def test_every_run_a_measurement_reads_is_whole(
    load_script, monkeypatch, mode, model, stim
):
    checked = load_script("checked_run")
    real, seen = _dispatch.run_model, []

    def run_model(*args, **kw):
        t, x = real(*args, **kw)
        checked.whole(t, x, args[6], checked.states(CELLS[model]))
        seen.append(args[:2])
        return t, x

    monkeypatch.setenv(_fast.MODE_ENV, mode)
    monkeypatch.setattr(_dispatch, "run_model", run_model)
    measured, runs = MEASURES[stim]
    measured(CELLS[model])
    assert seen == [(model, stim)] * runs


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", CELLS)
@pytest.mark.parametrize("stim", MEASURES)
def test_a_run_that_the_solver_cannot_finish_raises(
    monkeypatch, mode, model, stim
):
    monkeypatch.setenv(_fast.MODE_ENV, mode)
    events = (synaptic.Event(5.0, 1, 1e60),)
    syn = synaptic.SynParams(t_end=12.0, f=200.0, events=events)
    with (
        np.errstate(all="ignore"),
        pytest.raises(RuntimeError, match="integration failed"),
    ):
        msoaxon.run(CELLS[model], stim, 5.0, 8.0, 1e60, 12.0, syn=syn)
