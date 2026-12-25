"""ap_amplitude always returns a SpikeAmplitude (#438).

A step that does not fire gave None, and a spike with no distinct
inflection had None in three fields. Both are nan now, as every derived
number without a value is in msoaxon, and `fired` says whether the step
fired. The numbers of a step that fires are as they were.
"""

import math
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, somatic

FIELDS = (
    *("amplitude", "distinct", "peak_above_rest", "t_spike"),
    *("t_inflection", "v_inflection", "trace", "fired"),
)
NUMBERS = (
    *("amplitude", "peak_above_rest", "t_spike"),
    *("t_inflection", "v_inflection"),
)
OF_THE_INFLECTION = ("amplitude", "t_inflection", "v_inflection")
# [pA], with rheobases of 3784 (Multi) and 3851 (Two)
SILENT, SMOOTH, CLEAR = 100.0, 38000.0, 7700.0
CELLS = pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])


def test_fired_is_the_last_field_and_the_others_keep_their_places():
    # so r[0] to r[6] are what they were
    assert somatic.SpikeAmplitude._fields == FIELDS


@CELLS
@pytest.mark.parametrize("with_trace", [False, True])
def test_a_step_that_does_not_fire(cell, with_trace):
    r = somatic.ap_amplitude(cell, SILENT, with_trace=with_trace)
    assert type(r) is somatic.SpikeAmplitude
    assert r.fired is False and r.distinct is False
    for name in NUMBERS:
        assert math.isnan(getattr(r, name)), name
    assert r.trace is None  # there is no spike to sample finely


@CELLS
def test_a_spike_without_a_distinct_inflection(cell):
    r = somatic.ap_amplitude(cell, SMOOTH)
    assert r.fired is True and r.distinct is False
    for name in OF_THE_INFLECTION:
        assert math.isnan(getattr(r, name)), name
    assert r.peak_above_rest > 60 and 5.0 < r.t_spike < 6.0


@CELLS
def test_a_spike_with_a_distinct_inflection(cell):
    r = somatic.ap_amplitude(cell, CLEAR)
    assert r.fired is True and r.distinct is True
    assert all(math.isfinite(getattr(r, name)) for name in NUMBERS)
    assert 10 < r.amplitude < 19
    assert 5.0 < r.t_inflection < 6.0 and 5.0 < r.t_spike < 6.0


@CELLS
def test_the_trace_is_none_only_when_not_asked_for_or_no_spike(cell):
    for amp in (SMOOTH, CLEAR):
        assert somatic.ap_amplitude(cell, amp).trace is None
        t, x = somatic.ap_amplitude(cell, amp, with_trace=True).trace
        assert len(t) == len(x) > 0


@pytest.mark.parametrize("amp", [SILENT, SMOOTH, CLEAR])
def test_the_same_call_gives_an_equal_result(amp):
    # nan is not equal to nan, but a tuple's == asks for the same object
    # first, and msoaxon puts one nan in every such field
    one, other = (somatic.ap_amplitude(Two(), amp) for _ in range(2))
    assert one == other


@pytest.mark.parametrize("amp", [SILENT, SMOOTH, CLEAR])
def test_it_survives_a_pickle(amp):
    r = somatic.ap_amplitude(Two(), amp)
    back = pickle.loads(pickle.dumps(r))  # noqa: S301
    assert type(back) is somatic.SpikeAmplitude
    np.testing.assert_equal(tuple(back), tuple(r))


def test_every_row_of_a_batch_has_the_same_columns():
    # a step that does not fire was {"value": None}
    for amp in (SILENT, SMOOTH, CLEAR):
        (row,) = msoaxon.batch(
            somatic.ap_amplitude, [Two()], workers=1, amp=amp
        )
        assert row["error"] is None and "value" not in row
        assert set(FIELDS) <= row.keys()
        assert row["fired"] is (amp != SILENT)


def test_a_sweep_plots_without_a_check():
    # what nan is for: an array of floats with gaps, not one of objects
    amps = [SILENT, SMOOTH, CLEAR]
    y = np.array([somatic.ap_amplitude(Two(), a).amplitude for a in amps])
    assert y.dtype == float
    assert np.isnan(y).tolist() == [True, True, False]
