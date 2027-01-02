"""A spike before the input counts in peak, not in spiked: for a Cell too.

step_response's docstring says so (#280), and a Multi and a Two did it.
A Cell, whose criterion is measured from its voltage at the start of the
run (#621), said spiked at 0 pA for a crossing before the step. A search
still refuses a cell that fires with no input.
"""

import pytest
import test_cell as made
import test_spike_base as base

import msoaxon
from msoaxon import coincidence, somatic

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

HEIGHT = 23.5  # a Cell's own criterion [mV]
STRONG = 500.0  # [pA]
kinds = base.kinds  # the kinds of test_spike_base, for drifting()
QUIET = ("step", somatic.START, somatic.STOP, 0.0, somatic.T_END)


@pytest.fixture
def alone():
    """A cell that fires by itself 0.3 ms into a run, and then is quiet."""
    cell = made.small(v0=-55.0)
    t, x = msoaxon.run(cell, *QUIET)
    rise = x[:, 3] - x[0, 3]
    above = t[rise >= HEIGHT]
    assert 0 < above[0] < above[-1] < 1.0 < somatic.START
    return cell, float(rise.max())


@pytest.mark.parametrize("amp", [0.0, 1e-6])
def test_a_spike_before_the_step_is_in_peak_and_not_in_spiked(alone, amp):
    cell, top = alone
    found = somatic.step_response(cell, amp)
    assert found.spiked is False
    assert found.peak == pytest.approx(top, abs=0.05)
    assert found.peak > HEIGHT
    assert somatic.step_fires(cell, amp) is False


def test_the_step_s_own_spike_is_still_told(alone):
    cell, _ = alone
    t, x = msoaxon.run(cell, "step", somatic.START, somatic.STOP, STRONG, 40.0)
    rise = x[:, 3] - x[0, 3]
    assert (rise[t > somatic.START] >= HEIGHT).any()  # the step fires it
    assert somatic.step_fires(cell, STRONG) is True
    assert somatic.step_response(cell, STRONG).spiked is True


def test_a_search_still_refuses_a_cell_that_fires_alone(alone):
    cell, _ = alone
    with pytest.raises(msoaxon.FiresWithoutInputError):
        somatic.rheobase_current(cell)
    with pytest.raises(msoaxon.FiresWithoutInputError):
        coincidence.coincident_threshold(cell, 0.1)
    with pytest.raises(msoaxon.FiresWithoutInputError):
        somatic.ap_amplitude(cell, STRONG)


def test_a_drift_that_stays_above_the_criterion_is_in_peak_alone():
    # a kind that measures from its start: this cell rises 5 mV within
    # 0.3 ms with no input, and stays above
    cell, level = base.drifting(-80.0), 5.0
    assert base.drift_of(cell, level) < somatic.START - 2.0
    for amp in (0.0, 1e-6):
        found = somatic.step_response(cell, amp, criterion=level)
        assert found.spiked is False
        assert found.peak >= level
        assert somatic.step_fires(cell, amp, criterion=level) is False
    with pytest.raises(msoaxon.FiresWithoutInputError, match="drifts above"):
        somatic.rheobase_current(cell, criterion=level)


def test_a_drift_that_crosses_after_the_step_s_start_has_spiked():
    # with no input, this cell first stands 10 mV above its start at 14 ms
    cell = made.small(v0=-88.0)
    t, x = msoaxon.run(cell, *QUIET)
    rise = x[:, 3] - x[0, 3]
    assert t[rise >= 10.0][0] > somatic.START + 5.0
    assert somatic.step_fires(cell, 0.0, criterion=10.0) is True


@pytest.mark.parametrize("cell", [msoaxon.Multi(), msoaxon.Two()])
def test_a_multi_and_a_two_answer_as_before(cell):
    quiet = somatic.step_response(cell, 0.0)
    assert quiet.spiked is False
    assert quiet.peak < 10.0
    assert somatic.step_fires(cell, 2.0 * somatic.rheobase_current(cell))
