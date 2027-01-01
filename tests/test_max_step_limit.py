"""A max_step that needs over 10 million steps is refused (#664).

A run keeps every step, so a max_step of 1e-9 ms filled the memory: 4.8 GB
after 22 s, and growing. Now the run is refused before it starts. The
limit is on t_end / max_step, the least number of steps the run can take.

The solver is patched to fail the test if it is reached, so a passing test
also shows that the refusal comes before any integration. No test here
runs at the limit: the check is called on its own.
"""

import math

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _common,
    _solve,
    coincidence,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    threshold,
    two,
)

TINY = 1e-9  # the issue's max_step [ms]
REFUSAL = r"max_step=1e-09 ms needs .* more than 10 million"
STEP = ("step", 5.0, 15.0, 3000.0)
EPSG = ("EPSG", 5.0, 9.0, 60.0, 3, "active-full", 20.0, -68.0, 1)


def _reached(*args, **kw):
    raise AssertionError("the solver was reached")


@pytest.fixture
def no_solver(monkeypatch):
    monkeypatch.setattr(_solve, "integrate", _reached)


def test_the_issues_call_ends_at_once(no_solver):
    with pytest.raises(ValueError, match=REFUSAL) as refused:
        msoaxon.run(Two(), *STEP, 20.0, max_step=TINY)
    text = str(refused.value)
    # max_step, the run's length and the number of steps
    assert "max_step=1e-09 ms" in text
    assert "t_end=20.0 ms" in text
    assert "2e+10 steps" in text
    assert "(max_step of msoaxon.run())" in text


# --- the check itself: exactly 10 million steps are allowed ------------------


@pytest.mark.parametrize(
    ("t_end", "max_step"),
    [
        (5e6, 0.5),  # exactly 10 million, and exact in binary
        (1.0, 1e-7),  # rounds to exactly 10 million
        (20.0, 0.1),
        (20.0, math.inf),
        (1e300, math.inf),
        (1e300, None),  # a Multi's default: ten steps, whatever t_end is
        (np.float64(5e6), np.float64(0.5)),
    ],
)
def test_the_check_allows(t_end, max_step):
    assert _common.check_steps(t_end, max_step) is None


@pytest.mark.parametrize(
    ("t_end", "max_step"),
    [
        (5e6 + 1, 0.5),  # two steps over
        (5e6, math.nextafter(0.5, 0)),  # the next smaller max_step
        (20.0, TINY),
        (1e300, 1e-300),  # the count overflows to inf
    ],
)
def test_the_check_refuses(t_end, max_step):
    with pytest.raises(ValueError, match="more than 10 million") as refused:
        _common.check_steps(t_end, max_step)
    assert f"max_step={max_step!r} ms" in str(refused.value)
    assert f"t_end={t_end!r} ms" in str(refused.value)


def test_the_limit_is_ten_million():
    assert _common.MAX_STEPS == 10_000_000


# --- every way a max_step reaches a run ---------------------------------------

ENTRIES = {
    "run, Two": lambda: msoaxon.run(Two(), *STEP, 20.0, max_step=TINY),
    "run, Multi": lambda: msoaxon.run(Multi(), *STEP, 20.0, max_step=TINY),
    "mso_axon": lambda: multi.mso_axon(*EPSG, max_step=TINY),
    "two_cpt": lambda: two.two_cpt(*EPSG, max_step=TINY),
    "a run that decides": lambda: somatic.step_fires(
        Two(), 3000.0, max_step=TINY
    ),
    "step_response": lambda: somatic.step_response(
        Multi(), 100.0, max_step=TINY
    ),
    "a search": lambda: somatic.rheobase_current(Two(), max_step=TINY),
    "a search, Multi": lambda: somatic.rheobase_current(
        Multi(), max_step=TINY
    ),
    "ap_amplitude": lambda: somatic.ap_amplitude(Two(), max_step=TINY),
    "passive_response": lambda: measure.passive_response(
        Two(), n_grid=2001, max_step=TINY
    ),
    "train_resistance": lambda: measure.train_resistance(
        Two(), max_step=TINY
    ),
    "soma_impedance": lambda: resonance.soma_impedance(
        Two(), 200.0, max_step=TINY
    ),
    "a sine search": lambda: resonance.sine_threshold_current(
        Two(), 200.0, max_step=TINY
    ),
    "a train search": lambda: resonance.epsg_train_threshold_conductance(
        Two(), 200.0, max_step=TINY
    ),
    "a pair search": lambda: coincidence.coincident_threshold(
        Two(), max_step=TINY
    ),
    "axon_spike_height": lambda: coincidence.axon_spike_height(
        Two(), max_step=TINY
    ),
    "trials": lambda: coincidence.spike_probability(
        Two(), [0.0], 60.0, n_trials=2, workers=1, max_step=TINY
    ),
    "initiation_fractions": lambda: initiation.initiation_fractions(
        Multi(), t_end=20.0, max_step=TINY
    ),
    "a sweep's model_kw": lambda: threshold.halving_threshold(
        "step", 2, 3, 7.5, 4000.0, workers=1, model_kw={"max_step": TINY}
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
def test_each_entry_point_refuses_before_the_solver(no_solver, entry):
    with pytest.raises(ValueError, match=REFUSAL):
        ENTRIES[entry]()


def test_a_functions_own_max_step_counts_for_its_own_run_length(no_solver):
    # rheobase_current's run is 110 ms long: 0.00001 ms is 11 million steps
    with pytest.raises(ValueError, match="more than 10 million"):
        somatic.rheobase_current(Two(), max_step=1e-5)


def test_batch_gives_the_refusal_as_the_rows_error(no_solver):
    (row,) = msoaxon.batch(
        somatic.step_fires, [Two()], workers=1, amp=3000.0, max_step=TINY
    )
    assert row["error"].startswith("ValueError: max_step=1e-09 ms needs")


def _refused_in_a_worker(max_step):
    _solve.integrate = _reached  # this worker's own copy
    try:
        msoaxon.run(Two(), *STEP, 20.0, max_step=max_step)
    except ValueError as refused:
        return str(refused)
    return "not refused"


def test_a_pools_worker_refuses_before_the_solver():
    with msoaxon.process_pool(2) as pool:
        texts = msoaxon.map_tasks(
            _refused_in_a_worker, [TINY, TINY], executor=pool
        )
    assert all("more than 10 million" in text for text in texts), texts


# --- nothing else changes ------------------------------------------------------


@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_no_limit_and_the_default_run_as_before(model):
    t, x = model(*EPSG, max_step=math.inf)
    assert t[-1] == 20.0
    assert len(t) < 10_000
    t, x = model(*EPSG)
    assert t[-1] == 20.0


def test_a_multis_default_step_is_never_refused(no_solver):
    # ten steps of 0.1 * t_end, however long the run: the solver is reached
    with pytest.raises(AssertionError, match="the solver was reached"):
        multi.mso_axon(*EPSG[:6], 1e9, -68.0, 1)


OLD_ERRORS = {
    "stim": (lambda m: m("nope", *EPSG[1:], max_step=TINY), "nope"),
    "node": (
        lambda m: m(*EPSG[:8], 99, max_step=TINY),
        "node must be",
    ),
    "stop before start": (
        lambda m: m("step", 9.0, 5.0, *EPSG[3:], max_step=TINY),
        "stop must be >= start",
    ),
    "v0": (
        lambda m: m(*EPSG[:7], 500.0, 1, max_step=TINY),
        "v0 must be",
    ),
    "tol": (lambda m: m(*EPSG, max_step=TINY, tol=-1.0), "tol must be > 0"),
    "amp": (
        lambda m: m(*EPSG[:3], math.nan, *EPSG[4:], max_step=TINY),
        "amp",
    ),
}


@pytest.mark.parametrize("case", OLD_ERRORS)
@pytest.mark.parametrize("model", [multi.mso_axon, two.two_cpt])
def test_a_call_refused_before_keeps_its_error(no_solver, model, case):
    call, text = OLD_ERRORS[case]
    with pytest.raises(ValueError, match=text) as refused:
        call(model)
    assert "10 million" not in str(refused.value)
