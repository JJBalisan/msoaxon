"""A solver failure reaches the user as a plain RuntimeError (#343).

The compiled part raises its own SolverError. That class is for msoaxon's own
code: what a call raises, and the text of a failed row of batch(), are as they
were before it. Each type is compared with `is`, as a subclass shows its name.
"""

import math

import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _bisect, _dispatch, _fast, coincidence

HUGE = 1e30  # nS: the solver's step size underflows
SILENT = Two(model_type="active-H", node=9)
CELLS = {"two": SILENT, "multi": Multi()}
FAILED = "integration failed on ["
LISTS = [[Event(5.0, g=HUGE)], [Event(5.0, g=50.0)]]

TRIALS = {
    "spiking_trials": (coincidence.spiking_trials, {"event_lists": LISTS}),
    "spike_probability": (
        coincidence.spike_probability,
        {"delays": [0.0], "amp": HUGE, "n_trials": 3},
    ),
    "spike_probability of events": (
        coincidence.spike_probability,
        {
            "delays": [0.0],
            "amp": 1.0,
            "n_trials": 3,
            "events": (Event(5.0, g=HUGE),),
        },
    ),
}


def check_plain(error):
    """The error is as the solver's was when it had no class of its own."""
    assert type(error) is RuntimeError
    assert str(error).startswith(FAILED)
    assert "diffsol: " in str(error)
    assert error.args == (str(error),)
    assert not hasattr(error, "__notes__")
    assert error.__cause__ is None
    assert error.__context__ is None
    assert not error.__suppress_context__


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("name", TRIALS)
def test_trials_raise_a_plain_runtime_error(name, cell):
    trials, given = TRIALS[name]
    with pytest.raises(RuntimeError) as caught:
        trials(CELLS[cell], **given)
    check_plain(caught.value)


@pytest.mark.parametrize("name", ["spiking_trials", "spike_probability"])
def test_trials_in_a_pool_raise_a_plain_runtime_error(name):
    trials, given = TRIALS[name]
    if name == "spiking_trials":
        given = {"event_lists": LISTS * 20}  # more than one task
    else:
        given = {**given, "n_trials": 40}
    with pytest.raises(RuntimeError) as caught:
        trials(SILENT, workers=2, **given)
    assert type(caught.value) is RuntimeError
    assert str(caught.value).startswith(FAILED)


def test_a_window_raises_a_plain_runtime_error():
    """Its delay search runs in Rust, at (1 + margin) times the threshold."""
    with pytest.raises(RuntimeError) as caught:
        coincidence.coincidence_window(Two(), 1e28)
    check_plain(caught.value)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    ("quantity", "given"),
    [
        *(TRIALS[name] for name in ("spiking_trials", "spike_probability")),
        (coincidence.coincidence_window, {"margin": 1e28}),
    ],
    ids=["spiking_trials", "spike_probability", "coincidence_window"],
)
def test_a_failed_row_of_batch_names_runtime_error(quantity, given, workers):
    rows = msoaxon.batch(quantity, [Two(), Multi()], workers=workers, **given)
    for row in rows:
        with pytest.raises(RuntimeError) as caught:
            quantity(
                CELLS["multi"] if row["model"] == "multi" else Two(),
                **given,
                **({"seed": row["seed"]} if row["seed"] is not None else {}),
            )
        assert row["error"] == f"RuntimeError: {caught.value}"


class _Fails:
    """An integrator whose every search fails, as Rust's does."""

    def __init__(self, amplitude=None):
        self.amplitude = amplitude

    def _fail(self, *args, scan=False, **kw):  # noqa: ARG002
        error = _fast._ext.SolverError(f"{FAILED}5.0, 6.0]: diffsol: x")
        error.from_solver = True  # as lib.rs marks what it makes
        if self.amplitude is not None:
            error.amplitude = self.amplitude  # as lib.rs notes it
        error.add_note("a note")
        raise error

    smallest_crossing = halving = delay_crossing = pair_trials = _fail


def _failing_search(own=None, amplitude=None):
    search = _fast.NativeSearch(
        _Fails(amplitude),
        np.zeros(1),
        [5.0, 6.0],
        (1e-6, 1e-6, 0.1),
        (1, 10.0),
        None,
        -math.inf,
    )
    search.quiet = (None, np.zeros(1))
    search.own = own
    return search


SEARCHES = {
    "threshold": lambda search: search(1.0, 2.0, 1e-3),
    "scan": lambda search: search(1.0, 2.0, 1e-3, scan=True),
    "halving": lambda search: search.halving(2.0, 1.0),
    "delay": lambda search: search.delay(5.0, (0.1, 0.18), 1.0, 1e-3),
    "pairs": lambda search: search.pair_trials(
        (0.1, 0.18), [(1.0, 5.0, 5.0)], True
    ),
}


@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_in_rust_raises_a_plain_error_with_its_marks(name):
    with pytest.raises(RuntimeError) as caught:
        SEARCHES[name](_failing_search(amplitude=1.5))
    error = caught.value
    assert type(error) is RuntimeError
    assert str(error) == f"{FAILED}5.0, 6.0]: diffsol: x"
    assert _bisect.solver_failed(error)
    assert error.amplitude == 1.5
    assert error.__notes__ == ["a note"]
    assert error.__cause__ is None
    assert error.__context__ is None


@pytest.mark.parametrize("name", ["threshold", "scan", "halving"])
def test_a_plain_error_is_still_the_searchs_own(name):
    own = _bisect.Own()
    with pytest.raises(RuntimeError) as caught:
        SEARCHES[name](_failing_search(own))
    assert own.failed(caught.value)


@pytest.mark.parametrize("ceiling", [2.0, math.inf])
def test_a_search_that_raises_rusts_error_itself_raises_a_plain_one(ceiling):
    """unbounded() raises it unchanged in these cases.

    With a ceiling, a failure with no amplitude; with none, one of a cell
    that spikes on the way up.
    """
    own = _bisect.Own()
    search = _failing_search(own)
    probes = _bisect.Probes(lambda x: (True, 20.0), own)
    with pytest.raises(RuntimeError) as caught:
        _dispatch.unbounded(
            lambda top: search(1.0, top, 1e-3), probes, 1.0, ceiling, 10.0, "nS"
        )
    assert type(caught.value) is RuntimeError
    assert str(caught.value) == f"{FAILED}5.0, 6.0]: diffsol: x"
