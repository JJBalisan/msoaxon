"""A sine so fast that it forces a million steps warns first (#449).

While a sine is on, each solver step is at most a quarter of its period, and
each step is a row of the result. The limit is lowered here so that the runs
stay short; one test holds the real one.
"""

import math
import warnings

import pytest

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    Two,
    _common,
    _parallel,
    resonance,
)

F = 1e8  # [Hz]: a step of at most 2.5e-6 ms


def caught(fn, action="always"):
    """Returns the StimulusWarnings fn() issues under `action`."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.simplefilter(action, msoaxon.StimulusWarning)
        fn()
    return record


def sine(cell, f=F, start=5.0, stop=5.05, amp=100.0, t_end=6.0, **kw):
    syn = SynParams(sine_freq=f)
    return msoaxon.run(cell, "sine", start, stop, amp, t_end, syn=syn, **kw)


@pytest.fixture
def low(monkeypatch):
    """The limit at 10,000 steps: 0.05 ms at 1e8 Hz are 20,000."""
    monkeypatch.setattr(_common, "MANY_STEPS", 10_000)


@pytest.mark.parametrize(
    ("cell", "size"),
    [
        (Two(), "1.92 MB"),  # a time and 11 states, 8 bytes each
        (Multi(), "50.6 MB"),  # a time and 7 x 45 states
    ],
)
def test_it_names_the_frequency_the_steps_and_the_memory(cell, size, low):
    (w,) = caught(lambda: sine(cell))
    assert w.filename == __file__
    text = str(w.message)
    assert "a sine of 1e+08 Hz" in text
    assert "about 20,000 steps or more" in text
    assert f"about {size}" in text


@pytest.mark.parametrize("cell", [Two(), Multi()])
def test_the_steps_and_the_memory_are_the_runs(cell, low):
    record = []
    record += caught(lambda: record.append(sine(cell)))
    (t, x), w = record
    assert 20_000 <= len(t) < 1.1 * 20_000
    said = float(str(w.message).split("each: about ")[1].split(" MB")[0])
    assert said == pytest.approx((t.nbytes + x.nbytes) / 1e6, rel=0.1)


def test_the_limit_is_a_million_steps():
    assert _common.MANY_STEPS == 1_000_000

    def text(f, on):
        return _common.fast_sine(f, 5.0, 5.0 + on, 1e9, 12)

    # 4 steps a period: 250 periods a ms at 250 kHz are 1,000 steps
    assert text(250e3, 1000.0) is not None
    assert text(249e3, 1000.0) is None
    assert text(-250e3, 1000.0) is not None  # as the solver's limit


def test_it_warns_before_the_run(low, monkeypatch):
    def solver(*args, **kw):
        raise AssertionError("the run started")

    monkeypatch.setattr(_common, "integrate", solver)
    for cell in (Two(), Multi()):
        with (
            pytest.warns(msoaxon.StimulusWarning, match="about 20,000 steps"),
            pytest.raises(AssertionError, match="the run started"),
        ):
            sine(cell)


@pytest.mark.parametrize("cell", [Two(), Multi()])
@pytest.mark.parametrize(
    "kw",
    [
        {"f": 1e6},  # 200 steps
        {"amp": 0.0},  # no input: the solver's own steps
        {"stop": 5.02},  # 8,000 steps
        {"stop": math.inf, "t_end": 5.02},  # on until the run ends
        {"start": 7.0, "stop": 9.0},  # after the run
    ],
)
def test_a_run_of_fewer_steps_does_not_warn(cell, kw, low):
    record = []
    assert not caught(lambda: record.append(sine(cell, **kw)))
    assert len(record[0][0]) < 10_000


def test_another_stimulus_does_not_warn(low):
    syn = SynParams(sine_freq=F, t_end=6.0)
    for stim in ("step", "ramp2", "EPSG", "Synaptic"):
        assert not caught(
            lambda s=stim: msoaxon.run(Two(), s, 5, 5.9, 1.0, 6, syn=syn)
        )


def test_a_loop_of_runs_warns_once(low):
    record = caught(
        lambda: [sine(Two(), amp=a) for a in (1.0, 2.0, 3.0)], action="default"
    )
    assert len(record) == 1


@pytest.mark.parametrize("cell", [Two(), Multi()])
def test_a_search_warns_once_however_many_runs_it_makes(cell, monkeypatch):
    monkeypatch.setattr(_common, "MANY_STEPS", 50)
    record = caught(
        lambda: resonance.sine_threshold_current(
            cell, 1000.0, dur=20.0, rel_tol=1e-2
        )
    )
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "about 80 steps or more" in str(record[0].message)


def _peak(amp):
    # a worker has a limit of its own: 0.05 ms of the real one's sine
    _common.MANY_STEPS = 10_000
    try:
        _, x = sine(Two(), amp=amp)
    finally:
        _common.MANY_STEPS = 1_000_000
    return float(x[:, 0].max())


@pytest.mark.parametrize("workers", [1, 2])
def test_tasks_in_workers_warn_once_in_the_parent(workers):
    record = caught(
        lambda: _parallel.map_tasks(_peak, [10.0, 20.0, 30.0], workers=workers),
        action="default",
    )
    assert len(record) == 1
    assert record[0].filename == __file__


def _first_peak(cell, amps):
    return [_peak(a) for a in amps][0]


@pytest.mark.parametrize("workers", [1, 2])
def test_batch_warns_once(workers):
    record = caught(
        lambda: msoaxon.batch(
            _first_peak,
            [Two(), Two(v0=-67.0)],
            workers=workers,
            amps=(1.0, 2.0),
        ),
        action="default",
    )
    assert len(record) == 1


@pytest.mark.parametrize(
    ("f", "start", "stop"),
    [
        (2.5e9, 5.0, 5.1),  # 5.1 - 5 is a little under 0.1 as a float
        (2.5e9, 1000.0, 1000.1),
        (2.5e6, 0.3, 100.3),
    ],
)
def test_the_limit_itself_warns_wherever_the_sine_starts(f, start, stop):
    """Review of #575: each is a million steps, by the numbers as written."""
    text = _common.fast_sine(f, start, stop, stop, 11)
    assert text is not None
    assert "about 1,000,000 steps or more" in text
    # and a millionth less does not
    assert _common.fast_sine(f * (1 - 1e-6), start, stop, stop, 11) is None


def test_a_run_at_the_limit_warns():
    """Review of #575: 1,000,095 rows, and no warning."""
    record = []
    (w,) = caught(lambda: record.append(sine(Two(), 2.5e9, 5.0, 5.1, 1.0, 5.1)))
    assert "about 1,000,000 steps or more" in str(w.message)
    assert len(record[0][0]) >= 1_000_000


@pytest.mark.parametrize(
    ("f", "said"),
    [
        (50_300_000, "1,000,000"),  # 1,006,000 steps
        (50_600_000, "1,010,000"),  # 1,012,000
        (99_999_999, "1,990,000"),
        (100_000_000, "2,000,000"),
    ],
)
def test_the_steps_are_rounded_down(f, said):
    """Review of #575: 1,006,000 steps were "at least 1,010,000"."""
    text = _common.fast_sine(f, 5.0, 10.0, 10.0, 11)
    assert f"about {said} steps or more" in text


def test_steps_near_the_rounding_of_the_times_are_an_estimate():
    """Second review of #575: "at least 1,000,000" for 999,649 rows."""
    record = []
    start, stop = 100.0, 100.00001
    (w,) = caught(
        lambda: record.append(sine(Two(), 2.5e13, start, stop, 1.0, stop))
    )
    rows = len(record[0][0])
    assert rows == pytest.approx(1e6, rel=0.01)
    assert "about 1,000,000 steps or more" in str(w.message)
    assert "at least" not in str(w.message)


def test_the_largest_frequency_has_a_text():
    assert "steps" in _common.fast_sine(1e308, 0.0, 1e3, 1e3, 11)
