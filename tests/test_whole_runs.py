"""A run without a stop rule is whole, or it raises (#28).

The measurements that read their runs whole take no stop_on_spike (#323):
soma_impedance (and so subthreshold_resonance_scan and best_frequency, in a
pool too), measure.passive_response, measure.train_resistance and
initiation.initiation_fractions. 1.x's names took it in model_kw, and a run
it ended early read as a whole one and gave a wrong number silently, such as
an impedance of about 0. Now it is a TypeError that says why, before any run.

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
    _removed,
    initiation,
    measure,
    models,
    multi,
    resonance,
    synaptic,
)

CELLS = {"two": Two(), "multi": Multi()}
# each with the stimulus of its runs, and how many it makes
MEASURES = {
    "step": (measure.passive_response, 2),
    "sine": (lambda cell: resonance.soma_impedance(cell, 300.0), 1),
    "Events": (lambda cell: measure.train_resistance(cell, freq=500.0), 4),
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
    syn = synaptic.SynParams(t_end=12.0, sine_freq=200.0, events=events)
    with (
        np.errstate(all="ignore"),
        pytest.raises(RuntimeError, match="integration failed"),
    ):
        msoaxon.run(CELLS[model], stim, 5.0, 8.0, 1e60, 12.0, syn=syn)


WARM = Two(v0=-55.0)  # its axon stands 0.01 mV above the soma at once
FREQS = (300.0, 400.0)


# each measurement that reads its runs whole, called with a keyword
TAKE_NO_STOP = {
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


def refused(fn):
    return (
        rf"^{fn}\(\) got an unexpected keyword argument 'stop_on_spike'\. "
        "stop_on_spike= was removed in msoaxon 2.0; this function reads its "
        "runs whole, which a stop on a spike would cut short "
        rf"\(see {re.escape(_removed.GUIDE)}\)\. "
        "The keywords are: "
    )


@pytest.mark.parametrize("fn", TAKE_NO_STOP)
@pytest.mark.parametrize("value", [0.01, 1000.0, None])
def test_a_measurement_takes_no_stop_on_spike(fn, value, monkeypatch):
    def ran(*_a, **_kw):
        pytest.fail("a model ran before the keyword was refused")

    monkeypatch.setattr(_dispatch, "_run", ran)
    monkeypatch.setattr(multi, "mso_axon", ran)
    with pytest.raises(TypeError, match=refused(fn)) as err:
        TAKE_NO_STOP[fn](stop_on_spike=value)
    assert "stop_on_spike" not in str(err.value).split("The keywords are: ")[1]


@pytest.mark.parametrize("pooled", [False, True], ids=["workers=1", "pool"])
def test_a_scan_takes_no_stop_on_spike_either(pooled):
    with msoaxon.process_pool(1) as pool:
        ways = {"executor": pool} if pooled else {"workers": 1}
        scan = "subthreshold_resonance_scan"
        with pytest.raises(TypeError, match=refused(scan)):
            resonance.subthreshold_resonance_scan(
                WARM, freqs=FREQS, stop_on_spike=0.01, **ways
            )
        with pytest.raises(TypeError, match=refused("soma_impedance")):
            resonance.best_frequency(
                resonance.soma_impedance,
                WARM,
                FREQS,
                maximum=True,
                kw={"stop_on_spike": 0.01},
                key=abs,
                **ways,
            )
