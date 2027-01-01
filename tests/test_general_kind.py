"""A general cell runs where a Multi runs (#622, the private kind).

Each result is checked against _general.General called directly, or
against a count made here from a trace of it. A criterion is a height in
mV above the voltage that the read compartment has at the start of the
run (#621: the base belongs to the cell), so a cell is read at its soma
too, and a cell of one compartment has a spike test.
"""

import dataclasses
import warnings

import general_cells as cells
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    _common,
    _general,
    _general_cell,
    _solve,
    coincidence,
    initiation,
    measure,
    models,
    multi,
    somatic,
    synaptic,
)

TOL = {"rtol": multi.RTOL, "atol": multi.ATOL}


@pytest.fixture(scope="module")
def data():
    """The small cell, started where it settles with no input."""
    settling = _general.General(cells.small(), cells.FILES)
    _, y, _ = settling.run([0.0, 2000.0])
    return cells.small(rest_mv=y[-1, :3].tolist())


@pytest.fixture
def cell(data):
    return _general_cell.Cell(data, cells.FILES, node=3)


@pytest.fixture
def runs(monkeypatch):
    made = []
    run = _common.run_prepared

    def counted(*args, **kw):
        made.append(args[1][0])  # the stimulus of a run that starts
        return run(*args, **kw)

    monkeypatch.setattr(_common, "run_prepared", counted)
    return made


def direct(data, stim, start, stop, amp, t_end, syn=None, nodes=(1, 1)):
    """The trace of _general.General itself, cut where the input switches."""
    kw, s = cells.stimulus(stim, start, stop, amp, t_end, syn, nodes)
    onsets = () if s.events is None else s.events["t"]
    if stim == "Events":
        start, stop = s.start, s.stop
    cuts = _solve.breakpoints(stim, start, stop, t_end, onsets=onsets)
    t, y, _ = _general.General(data, cells.FILES, kw).run(
        [0.0, *cuts, t_end], max_step=multi.MAX_STEP_FRACTION * t_end, **TOL
    )
    return t, y


def spiked(trace, after, node=3, criterion=10.0):
    """Whether compartment `node` rose above its start by the criterion."""
    t, y = trace
    rise = y[:, node - 1] - y[0, node - 1]
    return bool((rise[t > after] > criterion).any())


EVENTS = synaptic.SynParams(
    t_end=20.0,
    events=(
        synaptic.Event(5.0, 1, 300.0, (0.1, 0.2), 0.0),
        synaptic.Event(5.3, 3, 40.0, (0.1, 0.2), 0.0),
    ),
)


# (the ramp at the second compartment is scaled by its area, as a Multi's)
@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
@pytest.mark.parametrize(
    ("stim", "syn", "more"),
    [
        (("step", 5.0, 10.0, 6000.0, 20.0), None, {}),
        (("ramp", 5.0, 8.0, 900.0, 20.0), None, {"input_node": 2}),
        (("Events", 0.0, 0.0, 1.0, 20.0), EVENTS, {}),
    ],
)
def test_a_run_is_the_general_cell_s_own_bit_for_bit(
    cell, data, stim, syn, more
):
    t, x = msoaxon.run(cell, *stim, syn=syn, **more)
    node = more.get("input_node", 1)
    want = direct(data, *stim, syn, (node, 1))
    assert np.array_equal(t, want[0])
    assert np.array_equal(x, want[1])


def test_its_rheobase_stands_between_a_run_that_fires_and_one_that_does_not(
    cell, data
):
    found = somatic.rheobase_current(cell)
    step = ("step", somatic.START, somatic.STOP)
    assert 0 < found < np.inf
    for factor, fires in ((0.99, False), (1.01, True)):
        trace = direct(data, *step, factor * found, somatic.T_END)
        assert spiked(trace, somatic.START) is fires


ONE = {
    "cap": [0.008],
    "sa": [8750.0],
    "g_lk": [0.0005],
    "vlk": [-68.0],
    "parent": [],
    "child": [],
    "g_ax": [],
    "channels": [
        {"channel": "na", "density": {0: 0.6}},
        {"channel": "klt", "density": {0: 1.55}},
    ],
    "e_na_mv": 69.0,
    "e_k_mv": -90.0,
}


@pytest.mark.parametrize("node", [1, 2, 3])
def test_it_is_read_at_any_compartment_the_soma_too(cell, data, node):
    read = dataclasses.replace(cell, node=node)
    found = somatic.rheobase_current(read, criterion=20.0)
    step = ("step", somatic.START, somatic.STOP)
    assert 0 < found < np.inf
    for factor, fires in ((0.99, False), (1.01, True)):
        trace = direct(data, *step, factor * found, somatic.T_END)
        assert spiked(trace, somatic.START, node, 20.0) is fires


def test_a_cell_of_one_compartment_has_a_spike_test():
    settling = _general.General({**ONE, "rest_mv": -68.0}, cells.FILES)
    _, y, _ = settling.run([0.0, 2000.0])
    one = {**ONE, "rest_mv": [float(y[-1, 0])]}
    found = somatic.rheobase_current(_general_cell.Cell(one, cells.FILES))
    step = ("step", somatic.START, somatic.STOP)
    assert 0 < found < np.inf
    for factor, fires in ((0.99, False), (1.01, True)):
        trace = direct(one, *step, factor * found, somatic.T_END)
        assert spiked(trace, somatic.START, 1) is fires


def test_its_pair_threshold_stands_between_two_runs_likewise(cell, data):
    delay = 0.1
    found = coincidence.coincident_threshold(cell, delay)
    pair = ("EPSGpair", coincidence.START, coincidence.START + delay)
    assert 0 < found < np.inf
    for factor, fires in ((0.99, False), (1.01, True)):
        trace = direct(data, *pair, factor * found, coincidence.T_END)
        assert spiked(trace, coincidence.START) is fires


def test_its_input_resistance_is_read_from_the_same_run(cell, data):
    amp = 100.0
    found = measure.passive_response(cell, amp=amp)
    step = ("step", _common.START, 45.0)
    (t, y), (t0, y0) = (direct(data, *step, a, 50.0) for a in (amp, 0.0))
    # the step's run less the same run with no current, just before its end
    steady = np.interp(44.9, t, y[:, 0]) - np.interp(44.9, t0, y0[:, 0])
    assert found.rin_steady == pytest.approx(steady / amp * 1e3, rel=1e-12)
    peak = (y[t < 45.0, 0] - np.interp(t[t < 45.0], t0, y0[:, 0])).max()
    assert found.rin_peak == pytest.approx(peak / amp * 1e3, rel=1e-3)


REFUSED = {
    "no axon": (
        initiation.initiation_fractions,
        TypeError,
        "^initiation_fractions needs a Multi: a general cell has no Morph",
    ),
    "no gNa2": (
        lambda c: coincidence.calibrated_gna2(c, 30.0),
        TypeError,
        "^calibrated_gna2 needs a Two: a general cell has no gNa2",
    ),
    "a membrane": (
        lambda c: msoaxon.run(
            c, "step", 5.0, 10.0, 1.0, 20.0, mem=multi.membrane(-68.0)
        ),
        ValueError,
        "^mem only apply to a Multi: a general cell holds its own",
    ),
    "a morphology": (
        lambda c: msoaxon.run(
            c, "step", 5.0, 10.0, 1.0, 20.0, morph=multi.LUMPED
        ),
        ValueError,
        "morph only apply to a Multi",
    ),
    "a stimulus of a Two": (
        lambda c: msoaxon.run(c, "EPSGpair2", 5.0, 5.1, 30.0, 20.0),
        ValueError,
        "^unknown stim 'EPSGpair2'",
    ),
    "a site that is none": (
        lambda c: msoaxon.run(c, "step", 5.0, 10.0, 1.0, 20.0, input_node=4),
        ValueError,
        "input_node",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_what_it_cannot_do_is_refused_in_words_before_any_run(cell, runs, name):
    fn, error, text = REFUSED[name]
    with pytest.raises(error, match=text):
        fn(cell)
    assert runs == []


@pytest.mark.parametrize(
    ("change", "error", "text"),
    [
        ({"node": 4}, ValueError, r"^node must be in 1\.\.3, got 4"),
        ({"data": {"cap": [1.0]}}, ValueError, "."),
        ({"files": {}}, ValueError, "na"),
    ],
)
def test_a_cell_that_is_not_as_described_is_refused_before_any_run(
    data, runs, change, error, text
):
    fields = {"data": data, "files": cells.FILES, "node": 3, **change}
    with pytest.raises(error, match=text):
        somatic.rheobase_current(_general_cell.Cell(**fields))
    assert runs == []


def test_a_cell_at_rest_is_silent_and_one_that_drifts_is_warned_of(cell):
    step = ("step", 5.0, 10.0, 100.0, 20.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        msoaxon.run(cell, *step)
    moved = _general_cell.Cell(cells.small(rest_mv=-60.0), cells.FILES, 3)
    with pytest.warns(
        msoaxon.NotAtRestWarning, match="^a general cell starts away from"
    ):
        msoaxon.run(moved, *step)
    # counted here from the cell's own run with no input
    _, y, _ = _general.General(moved.data, cells.FILES).run([0.0, 50.0])
    assert np.abs(y[:, :3] - y[0, :3]).max() > _general_cell.DRIFT_MV


def test_every_number_of_the_cell_is_in_its_key(data):
    held = _general_cell._Held(_general_cell.Cell(data, cells.FILES, 3))
    same = _general_cell._Held(_general_cell.Cell(dict(data), cells.FILES, 2))
    assert held == same
    assert hash(held) == hash(same)
    changes = [
        {"cap": [0.008, 0.008, 0.0081]},
        {"g_ax": [2e-7, 5.1e-8]},
        {"e_k_mv": -89.0},
        {"temperature_c": 34.0},
        {"rest_mv": [v + 1e-9 for v in data["rest_mv"]]},
        {
            "channels": [
                {**data["channels"][0], "version": "scott_2010"},
                *data["channels"][1:],
            ]
        },
        {"channels": data["channels"][:3]},
    ]
    for change in changes:
        other = _general_cell.Cell({**data, **change}, cells.FILES, 3)
        assert _general_cell._Held(other) != held, change


def test_the_kind_is_the_package_s_only_once_the_module_is_loaded(cell):
    resolved = models._resolve(cell)
    assert resolved.model == _general_cell.KIND
    assert models._KINDS[resolved.model].cls is _general_cell.Cell
    assert list(models._KINDS)[:2] == ["multi", "two"]
