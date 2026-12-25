"""A run with stop_on_spike stops on a crossing before its stimulus.

The stretch before the stimulus is solved once, without the spike event,
and kept for every run of the cell. A run whose node passed the criterion
in that stretch went on to t_end (the final review's numbers-1). It needs
a cell that moves with no input: a Multi that is not at rest.
"""

import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _bisect, _solve, coincidence, somatic

FIRES = {"v0": -60.0}  # not a rest of this cell: it fires by itself


def run(cell, start, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        return msoaxon.run(cell, "step", start, 15.0, 0.0, 20.0, **kw)


@pytest.mark.parametrize("node", [20, 40])
def test_a_run_stops_on_a_spike_before_its_stimulus(node):
    cell = Multi(node=node, **FIRES)
    whole = run(cell, 5.0)
    over = whole[1][:, node - 1] - whole[1][:, 0]
    assert whole[0][-1] == 20.0 and over.max() > 100.0  # a spike, at 0.4 ms
    at_0 = run(cell, 0.0, stop_on_spike=10.0)
    at_5 = run(cell, 5.0, stop_on_spike=10.0)
    assert 0.2 < at_0[0][-1] < 0.3
    # the same run, stopped at the same crossing
    assert np.array_equal(at_5[0], at_0[0])
    assert np.array_equal(at_5[1], at_0[1])
    last = at_5[1][-1]
    assert last[node - 1] - last[0] == pytest.approx(10.0, abs=1e-9)


@pytest.mark.parametrize("cell", [Multi(node=20, **FIRES), Multi(), Two()])
def test_the_kept_stretch_gives_what_an_empty_cache_gives(cell):
    _solve.clear_quiet_cache()
    first = run(cell, 5.0, stop_on_spike=10.0)
    again = run(cell, 5.0, stop_on_spike=10.0)  # the stretch is kept now
    without = run(cell, 5.0)  # and this one shares it
    again_2 = run(cell, 5.0, stop_on_spike=10.0)
    _solve.clear_quiet_cache()
    for other in (again, again_2):
        assert np.array_equal(other[0], first[0])
        assert np.array_equal(other[1], first[1])
    assert without[0][-1] == 20.0


@pytest.mark.parametrize("cell", [Multi(), Multi(node=20), Two()])
def test_a_quiet_start_is_the_kept_stretch_row_for_row(cell):
    # no crossing before the stimulus: the run is as it was, the kept
    # stretch and then the stimulus, up to its stop
    plain = msoaxon.run(cell, "step", 5.0, 6.0, 9000.0, 8.0)
    stops = msoaxon.run(cell, "step", 5.0, 6.0, 9000.0, 8.0, stop_on_spike=10.0)
    n = len(stops[0]) - 1
    assert 5.0 < stops[0][-1] < 8.0
    assert np.array_equal(stops[0][:n], plain[0][:n])
    assert np.array_equal(stops[1][:n], plain[1][:n])


def test_the_default_multi_stops_on_its_own_small_rise():
    # Multi() is not exactly at rest: its node rises 0.042 mV above the
    # soma at 0.02 ms. A criterion under that is met there
    t, x = msoaxon.run(Multi(), "step", 5.0, 6.0, 0.0, 8.0)
    rise = (x[:, 2] - x[:, 0])[t <= 5.0].max()
    assert 0.042 < rise < 0.0422
    under = msoaxon.run(Multi(), "step", 5.0, 6.0, 0.0, 8.0, stop_on_spike=0.04)
    assert 0.0 < under[0][-1] < 0.02
    over = msoaxon.run(Multi(), "step", 5.0, 6.0, 0.0, 8.0, stop_on_spike=0.05)
    assert np.array_equal(over[0], t)
    assert np.array_equal(over[1], x)


def test_a_search_still_refuses_a_cell_that_fires_by_itself():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        with pytest.raises(_bisect.FiresWithoutInputError):
            somatic.rheobase_current(Multi(node=20, **FIRES))
        with pytest.raises(_bisect.FiresWithoutInputError):
            coincidence.coincident_threshold(Multi(node=20, **FIRES))


# ap_amplitude's first run asks where the step's spike is, so it starts to
# look at the step, as the searches do: a crossing before the step is not
# the spike it measures (review of #510). The values are main's (29a2a1e4,
# Windows, x86-64), where the two agree to the bit: tests of a run's bits
# belong to one platform, so the comparison here is to 1e-6 of each.
# (cell's keywords, criterion or None for the default, amp) -> main's
# amplitude, peak_above_rest, t_spike, t_inflection, v_inflection (hex)
AMPLITUDES = {
    ("fires", None, 100.0): None,
    ("fires", None, 8000.0): (
        "0x1.bdc470354e4b8p+3",
        "0x1.5733caf7b60aap+5",
        "0x1.5a99d39b27efap+2",
        "0x1.521aa7e56ffb0p+2",
        "-0x1.3898f664c457ep+5",
    ),
    ("default", 0.04, 100.0): None,
    ("default", 0.04, 8000.0): (
        "0x1.c1c1c8744e26cp+3",
        "0x1.58ec104c3ae5fp+5",
        "0x1.4a0d5921c48cbp+2",
        "0x1.522ee0125ba83p+2",
        "-0x1.378461d0d8a3cp+5",
    ),
}
AMPLITUDE_CELLS = {"fires": {"node": 20, **FIRES}, "default": {}}


@pytest.mark.parametrize("case", AMPLITUDES, ids=str)
def test_ap_amplitude_measures_the_steps_spike_as_before(case):
    cell, criterion, amp = case
    kw = {} if criterion is None else {"criterion": criterion}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        got = somatic.ap_amplitude(Multi(**AMPLITUDE_CELLS[cell]), amp, **kw)
    want = AMPLITUDES[case]
    if want is None:
        assert not got.fired and np.isnan(got[0:1] + got[2:6]).all()
        return
    assert got.distinct and got.trace is None
    assert got[0:1] + got[2:6] == pytest.approx(
        tuple(float.fromhex(x) for x in want), rel=1e-6
    )
    assert type(got.t_spike) is np.float64  # as a run's last time was
