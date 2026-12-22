"""A run without a stop rule is whole, or it raises (#28).

And one with a stop rule that a measurement reads whole, raises if it stops
(#323): soma_impedance (and so subthreshold_resonance_scan and
best_frequency, in a pool too), measure.passive_response,
measure.train_resistance and initiation.initiation_fractions take
stop_on_spike, as 1.x's names took it in model_kw. A run it ended early read
as a whole one there and gave a wrong number silently, such as an impedance
of about 0; now it is a ValueError naming the function, the value, when the
run stopped and when it should have ended. A value that stops nothing gives
the same bits as none.

measure and resonance read their runs with np.interp, which holds the last
value of a trace that stops too early. So every run they make is checked here:
from 0 to t_end exactly, finite, the times increasing, every state there. The
scripts' own runs pass through scripts/checked_run.py.

The other ways to end are tests of their own: test_fast.py's
test_a_solver_failure_is_a_runtime_error, test_analysis.py's
test_solver_failure_is_reported, and in the crate (integrate.rs)
a_run_starts_at_y0_and_ends_on_t1_exactly and its two-compartment twin.
"""

import re

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _dispatch,
    initiation,
    measure,
    models,
    resonance,
    synaptic,
)

CELLS = {"two": Two(), "multi": Multi()}
# each with the stimulus of its runs, and how many it makes
MEASURES = {
    "step": (measure.passive_response, 2),
    "sine": (lambda cell: resonance.soma_impedance(cell, 300.0), 1),
    "Events": (lambda cell: measure.train_resistance(cell, rate=500.0), 4),
}


@pytest.mark.parametrize("model", CELLS)
@pytest.mark.parametrize("stim", MEASURES)
def test_every_run_a_measurement_reads_is_whole(
    load_script, monkeypatch, model, stim
):
    checked = load_script("checked_run")
    real, seen = _dispatch._run, []

    def run(*args, **kw):
        t, x = real(*args, **kw)
        checked.whole(t, x, args[5], checked.states(CELLS[model]))
        seen.append((models._kind(args[0]), args[1]))
        return t, x

    monkeypatch.setattr(_dispatch, "_run", run)
    measured, runs = MEASURES[stim]
    measured(CELLS[model])
    assert seen == [(model, stim)] * runs


@pytest.mark.parametrize("model", CELLS)
@pytest.mark.parametrize("stim", MEASURES)
def test_a_run_that_the_solver_cannot_finish_raises(model, stim):
    events = (synaptic.Event(5.0, 1, 1e60),)
    syn = synaptic.SynParams(t_end=12.0, f=200.0, events=events)
    with (
        np.errstate(all="ignore"),
        pytest.raises(RuntimeError, match="integration failed"),
    ):
        msoaxon.run(CELLS[model], stim, 5.0, 8.0, 1e60, 12.0, syn=syn)


WARM = Two(v0=-55.0)  # its axon stands 0.01 mV above the soma at once
FREQS = (300.0, 400.0)


def stopped(fn, value, end):
    return (
        rf"^{fn}: stop_on_spike={re.escape(repr(value))} stopped the run at "
        rf"[0-9.e+-]+ ms, before its end at {re.escape(end)} ms, so it has no "
        "result; leave stop_on_spike out or raise it$"
    )


CUT = {
    "soma_impedance": (
        lambda: resonance.soma_impedance(WARM, 350.0, stop_on_spike=0.01),
        0.01,
        "63.5714",
    ),
    "passive_response": (
        lambda: measure.passive_response(Two(), amp=-100.0, stop_on_spike=1e-6),
        1e-6,
        "50",
    ),
    "train_resistance": (
        lambda: measure.train_resistance(Two(), stop_on_spike=0.001),
        0.001,
        "48.3333",
    ),
    "initiation_fractions": (
        lambda: initiation.initiation_fractions(Multi(), stop_on_spike=5.0),
        5.0,
        "100",
    ),
}


@pytest.mark.parametrize("fn", CUT)
def test_a_run_cut_short_is_an_error(fn):
    call, value, end = CUT[fn]
    with pytest.raises(ValueError, match=stopped(fn, value, end)):
        call()


@pytest.mark.parametrize("pooled", [False, True], ids=["workers=1", "pool"])
def test_a_scan_of_runs_cut_short_is_an_error(pooled):
    with msoaxon.process_pool(1) as pool:
        ways = {"executor": pool} if pooled else {"workers": 1}
        with pytest.raises(ValueError, match="^soma_impedance: stop_on_spike"):
            resonance.subthreshold_resonance_scan(
                WARM, freqs=FREQS, stop_on_spike=0.01, **ways
            )
        with pytest.raises(ValueError, match="^soma_impedance: stop_on_spike"):
            resonance.best_frequency(
                resonance.soma_impedance,
                WARM,
                FREQS,
                maximum=True,
                kw={"stop_on_spike": 0.01},
                key=abs,
                **ways,
            )


SAME = {
    "soma_impedance": lambda **kw: resonance.soma_impedance(WARM, 350.0, **kw),
    "subthreshold_resonance_scan": lambda **kw: (
        resonance.subthreshold_resonance_scan(
            WARM, freqs=FREQS, workers=1, **kw
        )
    ),
    "passive_response": lambda **kw: measure.passive_response(
        Two(), amp=-100.0, **kw
    ),
    "train_resistance": lambda **kw: measure.train_resistance(Two(), **kw),
    "initiation_fractions": lambda **kw: initiation.initiation_fractions(
        Multi(), t_end=30.0, **kw
    ),
}


@pytest.mark.parametrize("fn", SAME)
def test_a_stop_that_stops_nothing_changes_nothing(fn):
    plain = SAME[fn]()
    assert repr(SAME[fn](stop_on_spike=1000.0)) == repr(plain)
    assert repr(SAME[fn](stop_on_spike=None)) == repr(plain)
