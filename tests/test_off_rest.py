"""A Multi that starts away from its rest: its start-up spike and its peak.

Without rebalance_rest a Multi with another v0 than -68 mV drifts back first
(NotAtRestWarning), and from about -62 mV up that start fires a spike in the
far axon. Two results were misleading (#430). The check for "fires with no
input" looked only at the cell's node, where that spike is 5 mV high, so a
search answered for the cell as the spike left it. And ap_amplitude measured
peak_above_rest from v0, which the soma has left when the step starts.
"""

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _bisect,
    _solve,
    coincidence,
    models,
    resonance,
    run,
    somatic,
)

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

OFF = Multi(v0=-60.0)  # fires in the far axon at its start
REST = {"rebalance_rest": True}
SEARCHES = {
    "coincident_threshold": lambda c: coincidence.coincident_threshold(c, 0.0),
    "coincident_threshold_curve": lambda c: (
        coincidence.coincident_threshold_curve(c, [0.0, 0.1], workers=1)
    ),
    "lowest_threshold": coincidence.lowest_threshold,
    "coincidence_window": lambda c: coincidence.coincidence_window(c, 0.03),
    "rheobase_current": somatic.rheobase_current,
    "sine_threshold_current": lambda c: resonance.sine_threshold_current(
        c, 300.0
    ),
    "epsg_train_threshold_conductance": lambda c: (
        resonance.epsg_train_threshold_conductance(c, 300.0)
    ),
}


def highest(cell, t_end=5.0):
    """The largest compartment - soma of a run with no input, and where."""
    t, x = run(cell, "step", t_end, t_end, 0.0, t_end)
    above = (x[:, :45] - x[:, :1]).max(axis=0)
    return above.max(), int(above.argmax()) + 1


# --- the start-up spike -------------------------------------------------------


def test_the_start_of_the_cell_of_the_issue_fires_far_from_its_node():
    peak, where = highest(OFF)
    assert where == 45
    assert peak > 100.0
    t, x = run(OFF, "step", 5.0, 5.0, 0.0, 5.0)
    assert (x[:, OFF.node - 1] - x[:, 0]).max() < 5.0  # under the criterion


def test_the_call_of_the_issue_is_refused_and_says_where_the_cell_fires():
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        coincidence.coincident_threshold(OFF, 0.0)
    text = str(e.value)
    assert text.startswith(
        "coincidence.coincident_threshold(Multi(v0=-60.0, node=3), delay=0.0, "
        "input_node=1): the cell fires with no input: before the input "
        "starts, at t = 5 ms, compartment 45 has already risen 116."
    )
    assert (
        "mV above the soma (the criterion is 10 mV; at the cell's node, "
        "where a spike is looked for, axon - soma reached only 4.81 mV), so "
        "there is no smallest input that fires." in text
    )
    assert 'Multi(membrane={..., "rebalance_rest": True})' in text


@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_refuses_a_cell_that_fires_at_its_start(name):
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"compartment 45 has already risen 11\d\.\d+ mV above the soma",
    ):
        SEARCHES[name](OFF)


def test_a_spike_at_the_node_keeps_its_message():
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"axon - soma has already reached 101\.\d mV \(the criterion",
    ):
        coincidence.coincident_threshold(Multi(v0=-60.0, node=9), 0.0)


@pytest.mark.parametrize(
    "cell",
    [
        Multi(),
        Multi(node=9),
        Multi(node=45),
        Multi(model_type="active-KLT"),
        Multi(v0=-60.0, membrane=REST),
        Multi(membrane={"soma_klt_scale": 0.5}),
    ],
    ids=["default", "node-9", "node-45", "KLT", "rebalanced", "less-KLT"],
)
def test_a_cell_at_rest_is_far_below_any_criterion_everywhere(cell):
    # 0.05 mV: no compartment of a cell at rest comes near a criterion
    assert highest(cell)[0] < 0.05
    assert highest(cell, 20.0)[0] < 0.05
    coincidence.coincident_threshold(cell, 0.0)  # is not refused


def test_a_start_that_drifts_without_a_spike_is_still_searched():
    cell = Multi(v0=-63.0)  # the far axon rises 6.9 mV, and no further
    peak, where = highest(cell)
    assert where == 45
    assert 5.0 < peak < 10.0
    assert coincidence.coincident_threshold(cell, 0.0) == pytest.approx(
        47.166, abs=0.01
    )
    # a criterion below that rise refuses it, as it does at the node
    with pytest.raises(_bisect.FiresWithoutInputError, match="compartment 45"):
        coincidence.coincident_threshold(cell, 0.0, criterion=6.0)


def test_the_check_reads_every_compartment_of_the_prefix():
    y = np.zeros((6, 4))  # 3 voltages, 3 gates; 4 times
    y[:3] = -68.0
    y[2, 2] = -50.0  # compartment 3 rises 18 mV above the soma
    y[4, 1] = 99.0  # a gate, not a voltage
    prefix = (np.arange(4.0), y)
    assert _solve._highest(prefix, 3) == (18.0, 3)
    assert _solve._highest(prefix, 2) == (0.0, 1)
    assert _solve._highest(prefix, None) is None
    assert _solve._highest(None, 3) is None


def test_the_message_of_each_case():
    _bisect.check_quiet_prefix(4.0, 10.0, 5.0)
    _bisect.check_quiet_prefix(4.0, 10.0, 5.0, (9.99, 45))
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        _bisect.check_quiet_prefix(4.0, 10.0, 5.0, (116.17, 45))
    assert str(e.value) == (
        "the cell fires with no input: before the input starts, at t = 5 ms, "
        "compartment 45 has already risen 116.2 mV above the soma (the "
        "criterion is 10 mV; at the cell's node, where a spike is looked "
        "for, axon - soma reached only 4 mV), so there is no smallest input "
        "that fires. v0 is not a resting potential of this cell, or the "
        "cell is spontaneously active. " + _bisect.REST_HINT
    )
    with pytest.raises(_bisect.FiresWithoutInputError, match="axon - soma has"):
        _bisect.check_quiet_prefix(12.0, 10.0, 5.0, (116.17, 45))


# --- peak_above_rest ----------------------------------------------------------


@pytest.mark.parametrize(
    ("v0", "now", "was"), [(-55.0, 33.33, 20.35), (-75.0, 34.24, 41.04)]
)
def test_the_peak_of_a_cell_off_rest_is_above_the_soma_before_the_step(
    v0, now, was
):
    r = somatic.ap_amplitude(Multi(v0=v0), 6000.0, with_trace=True)
    t, x = r.trace
    before = np.interp(somatic.START, t, x[:, 0])
    assert abs(before - v0) > 5.0  # the soma has left v0
    peak = x[t < r.t_spike + 1.0, 0].max()
    assert r.peak_above_rest == pytest.approx(peak - before, abs=0.01)
    assert r.peak_above_rest == pytest.approx(now, abs=0.02)
    assert peak - v0 == pytest.approx(was, abs=0.02)  # what it gave


@pytest.mark.parametrize(
    ("cell", "value"),
    [
        (Multi(), 33.766),
        (Multi(v0=-60.0, membrane=REST), 13.397),
        (Two(), 30.411),
        (Two(v0=-60.0), None),
    ],
    ids=["Multi", "rebalanced", "Two", "Two-at-60"],
)
def test_the_peak_of_a_cell_at_rest_is_still_above_v0(cell, value):
    r = somatic.ap_amplitude(cell, 6000.0, with_trace=True)
    t, x = r.trace
    assert somatic._rest(models._resolve(cell), t, x) == cell.v0
    peak = x[t < r.t_spike + 1.0, 0].max()
    assert r.peak_above_rest == pytest.approx(peak - cell.v0, abs=0.01)
    if value is not None:
        assert r.peak_above_rest == pytest.approx(value, abs=2e-3)


def test_the_rest_of_a_cell_off_rest_is_the_soma_at_the_steps_start():
    t = np.array([0.0, 4.0, 6.0, 8.0])
    x = np.array([[-55.0], [-70.0], [-66.0], [0.0]])
    off = models._resolve(Multi(v0=-55.0))
    assert somatic._rest(off, t, x) == -68.0  # at 5 ms, between two samples
    assert somatic._rest(models._resolve(Multi()), t, x) == -68.0
    assert somatic._rest(models._resolve(Two(v0=-55.0)), t, x) == -55.0
