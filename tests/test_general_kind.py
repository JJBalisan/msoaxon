"""A general cell runs where a Multi runs (#622, the private kind).

Each result is checked against _general.General called directly, or
against a count made here from a trace of it. A criterion is a height in
mV above the voltage that the read compartment has at the start of the
run (#621: the base belongs to the cell), so a cell is read at its soma
too, and a cell of one compartment has a spike test.
"""

import copy
import dataclasses
import types
import warnings

import general_cells as cells
import numpy as np
import pytest
import test_spike_base as base

import msoaxon
from msoaxon import (
    _common,
    _dispatch,
    _general,
    _general_cell,
    _solve,
    chains,
    coincidence,
    initiation,
    measure,
    models,
    multi,
    somatic,
    synaptic,
    trains,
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
    """Every run that starts: a model's, and the general cell's own."""
    made = []
    run, own = _common.run_prepared, _general.General.run

    def counted(*args, **kw):
        made.append(args[1][0])  # the stimulus of a run that starts
        return run(*args, **kw)

    def solved(self, edges, *args, **kw):
        made.append((list(edges), kw))  # also the look for a drift
        return own(self, edges, *args, **kw)

    monkeypatch.setattr(_common, "run_prepared", counted)
    monkeypatch.setattr(_general.General, "run", solved)
    _general_cell._drift.cache_clear()  # no answer kept from another test
    return made


@pytest.fixture
def moved():
    """A cell that starts 8 mV above its rest, and drifts back."""
    return _general_cell.Cell(cells.small(rest_mv=-60.0), cells.FILES, 3)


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


def spiked(trace, after, node=3, criterion=23.5):  # a Cell's default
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
    "a settled stop": (
        lambda c: msoaxon.run(
            *(c, "step", 5.0, 10.0, 1.0, 20.0),
            stop_on_spike=10.0,
            stop_when_settled=True,
        ),
        ValueError,
        "^stop_when_settled compares the axon with the soma",
    ),
    "a settled stop alone": (
        lambda c: msoaxon.run(
            c, "step", 5.0, 10.0, 1.0, 20.0, stop_when_settled=True
        ),
        ValueError,
        "^stop_when_settled needs stop_on_spike",
    ),
    "steps without number": (
        lambda c: msoaxon.run(c, "step", 5.0, 10.0, 1.0, 20.0, max_step=1e-9),
        ValueError,
        "^max_step=1e-09 ms needs",
    ),
    "steps without number, in a search": (
        lambda c: somatic.rheobase_current(c, max_step=1e-9),
        ValueError,
        "max_step=1e-09 ms needs",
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


# What the review of the first attempt found (review-622).


def test_a_result_that_is_kept_is_given_again(cell):
    # the second call finds the first one's result by the cell's keywords
    height = coincidence.axon_spike_height(cell)
    assert height > 0
    assert coincidence.axon_spike_height(cell) == height
    half = coincidence.Relative(0.5)
    assert coincidence.spike_criterion(cell, half) == 0.5 * height
    found = somatic.rheobase_current(cell, criterion=half)
    assert somatic.rheobase_current(cell, criterion=half) == found
    assert found == somatic.rheobase_current(cell, criterion=0.5 * height)


@pytest.mark.parametrize("name", REFUSED)
def test_a_refusal_comes_before_the_look_for_a_drift(moved, runs, name):
    fn, error, text = REFUSED[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nor is the drift warned of
        with pytest.raises(error, match=text):
            fn(moved)
    assert runs == []


def test_a_chain_looks_for_no_drift_until_it_runs(moved, runs):
    fibres = trains.Train("a", "fibres", (5.0,))
    link = chains.Link("a", "c", delay=1.0, strength=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chain = chains.Chain({"a": fibres, "c": moved}, [link])
    assert runs == []
    with pytest.warns(msoaxon.NotAtRestWarning, match="^a general cell"):
        chain.run(20.0)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("tol", [None, 1e-5])
def test_the_drift_is_looked_for_once_at_the_cell_s_tolerance(moved, runs, tol):
    step = ("step", 5.0, 10.0, 100.0, 20.0)
    loose = dataclasses.replace(moved, tol=tol)
    msoaxon.run(loose, *step)
    msoaxon.run(loose, *step)
    want = multi.RTOL if tol is None else tol
    span = [0.0, _general_cell.DRIFT_MS]
    # the look, just before the first run, then the two runs themselves
    assert runs == [(span, {"rtol": want, "atol": want}), "step", "step"]


def slow(klt):
    """Makes the w gate of a loaded KLT file 50 times slower, by force."""
    parts = klt.versions["code"].gates["w"].parts
    cells.forced(parts, "numerator_ms", parts["numerator_ms"] * 50.0)


def test_a_cell_keeps_its_numbers_when_what_it_was_made_from_changes(data):
    given, files = copy.deepcopy(data), copy.deepcopy(cells.FILES)
    mine = _general_cell.Cell(given, files, 3)
    step = ("step", 5.0, 10.0, 6000.0, 20.0)
    before = msoaxon.run(mine, *step)
    given["cap"][0] *= 2.0
    given["channels"][0]["density"][2] = 0.0
    # a gate's time constant: nothing of the start changes with it
    slow(files["klt"])
    after = msoaxon.run(mine, *step)
    assert np.array_equal(before[0], after[0])
    assert np.array_equal(before[1], after[1])
    changed = msoaxon.run(_general_cell.Cell(given, files, 3), *step)
    assert not np.array_equal(before[1][-1], changed[1][-1])


def test_an_unknown_keyword_s_list_leaves_out_what_the_cell_holds(cell):
    with pytest.raises(TypeError, match="bogus") as e:
        msoaxon.run(cell, "step", 5.0, 10.0, 100.0, 20.0, bogus=1)
    listed = str(e.value).split("The keywords are:")[1]
    assert "input_node" in listed
    assert "cell" not in listed
    with pytest.raises(TypeError, match="cell"):
        msoaxon.run(cell, "step", 5.0, 10.0, 100.0, 20.0, cell=cell)


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
def test_an_input_is_scaled_by_area_unless_the_call_says_not(cell, data):
    step = ("step", 5.0, 10.0, 900.0, 20.0)
    whole = msoaxon.run(cell, *step, input_node=2, input_scaling="none")
    by_area = msoaxon.run(cell, *step, input_node=2)
    assert not np.array_equal(whole[1][-1], by_area[1][-1])
    # the whole current enters compartment 2: the general cell's own run
    kw, _ = cells.stimulus(*step, None, (2, 1))
    t, y, _ = _general.General(data, cells.FILES, {**kw, "whole": True}).run(
        [0.0, 5.0, 10.0, 20.0], max_step=multi.MAX_STEP_FRACTION * 20.0, **TOL
    )
    assert np.array_equal(whole[0], t)
    assert np.array_equal(whole[1], y)


def test_its_v0_is_the_voltage_that_the_soma_starts_at(cell, data):
    assert models._resolve(cell).v0 == data["rest_mv"][0]
    assert data["rest_mv"][0] != data["rest_mv"][2]


def test_an_event_at_a_compartment_that_is_none_is_refused(cell, runs):
    late = (synaptic.Event(5.0, 4, 1.0, (0.1, 0.2), 0.0),)
    for search in (somatic.rheobase_current, coincidence.coincident_threshold):
        with pytest.raises(ValueError, match="node"):
            search(cell, events=late)
    assert runs == []
    inside = (synaptic.Event(5.0, 3, 1.0, (0.1, 0.2), 0.0),)
    assert 0 < coincidence.coincident_threshold(cell, events=inside) < np.inf


def test_a_run_is_solved_at_the_cell_s_tolerance(cell, data):
    step = ("step", 5.0, 10.0, 6000.0, 20.0)
    loose = msoaxon.run(dataclasses.replace(cell, tol=1e-5), *step)
    kw, _ = cells.stimulus(*step)
    t, y, _ = _general.General(data, cells.FILES, kw).run(
        [0.0, 5.0, 10.0, 20.0],
        max_step=multi.MAX_STEP_FRACTION * 20.0,
        rtol=1e-5,
        atol=1e-5,
    )
    assert np.array_equal(loose[0], t)
    assert np.array_equal(loose[1], y)
    assert len(t) < len(msoaxon.run(cell, *step)[0])


@pytest.mark.parametrize(
    ("stim", "second"),
    [("EPSGbilateral", None), ("EPSGbilateral", 4), ("EPSGpair", 2)],
)
def test_a_second_site_is_the_bilateral_pair_s_and_inside_the_cell(
    cell, runs, stim, second
):
    with pytest.raises(ValueError, match="^input_node2 is for stim"):
        msoaxon.run(cell, stim, 5.0, 5.1, 30.0, 20.0, input_node2=second)
    assert runs == []


def test_a_drift_above_the_criterion_ends_a_search_in_words():
    # the base is the start of the run (#621): this cell starts 8 mV below
    # its rest and rises to it with no input
    low = _general_cell.Cell(cells.small(rest_mv=-76.0), cells.FILES, 3)
    general = _general.General(low.data, cells.FILES)
    _, y, _ = general.run([0.0, somatic.T_END])
    top = float((y[:, 2] - y[0, 2]).max())  # the most that it rises
    assert top > 5.0
    under, over = top - 2.0, top + 2.0
    with pytest.warns(msoaxon.NotAtRestWarning):
        # it is above `under` 0.6 ms into the run, before the step: that
        # is in a step's peak, and not in its spiked (#280)
        assert not somatic.step_fires(low, 0.0, criterion=under)
        assert somatic.step_response(low, 0.0, criterion=under).peak > under
        assert not somatic.step_fires(low, 0.0, criterion=over)
        with pytest.raises(
            msoaxon.FiresWithoutInputError,
            match="drifts above the criterion from its start voltage",
        ):
            somatic.rheobase_current(low, criterion=under)
        assert 0 < somatic.rheobase_current(low, criterion=over) < np.inf


def test_a_search_warns_of_a_drift_once(moved):
    # a search in Python makes many runs of the one resolved cell
    weak = (synaptic.Event(5.0, 1, 1.0, (0.1, 0.2), 0.0),)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        found = somatic.rheobase_current(moved, events=weak, criterion=40.0)
    assert 0 < found < np.inf
    drifts = [w for w in seen if w.category is msoaxon.NotAtRestWarning]
    assert len(drifts) == 1


def test_a_kept_result_warns_of_the_drift_again():
    drifting = _general_cell.Cell(cells.small(), cells.FILES, 3)
    for _ in range(2):  # the second is found by the cell's keywords
        with pytest.warns(msoaxon.NotAtRestWarning, match="^a general cell"):
            assert coincidence.axon_spike_height(drifting) > 0


def test_a_link_s_site_is_a_compartment_of_the_cell(cell):
    fibres = trains.Train("a", "fibres", (5.0,))
    for site, fits in ((3, True), (4, False)):
        link = chains.Link("a", "c", delay=1.0, strength=1.0, site=site)
        if fits:
            chains.Chain({"a": fibres, "c": cell}, [link])
            continue
        with pytest.raises(ValueError, match="site"):
            chains.Chain({"a": fibres, "c": cell}, [link])


# What the second review found (review-622b).


def _one_compartment():
    settling = _general.General({**ONE, "rest_mv": -68.0}, cells.FILES)
    _, y, _ = settling.run([0.0, 2000.0])
    return {**ONE, "rest_mv": [float(y[-1, 0])]}


@pytest.mark.parametrize("node", [3, 1, None])
def test_the_spike_height_is_above_the_compartment_s_own_start(data, node):
    # None: a cell of one compartment
    own = _one_compartment() if node is None else data
    read = 1 if node is None else node
    cell = _general_cell.Cell(own, cells.FILES, read)
    height = coincidence.axon_spike_height(cell)
    threshold = coincidence.coincident_threshold(
        cell, 0.0, rel_tol=coincidence.HEIGHT_REL_TOL
    )
    pair = ("EPSGpair", coincidence.START, coincidence.START)
    amp = coincidence.HEIGHT_AT * threshold
    _, y = direct(own, *pair, amp, coincidence.T_END)
    rise = float((y[:, read - 1] - y[0, read - 1]).max())
    assert rise > 20.0  # a spike, and not the soma's own zero
    assert height == pytest.approx(rise, rel=1e-3)
    half = coincidence.Relative(0.5)
    assert coincidence.spike_criterion(cell, half) == 0.5 * height
    found = somatic.rheobase_current(cell, criterion=half)
    step = ("step", somatic.START, somatic.STOP)
    for factor, fires in ((0.99, False), (1.01, True)):
        trace = direct(own, *step, factor * found, somatic.T_END)
        assert spiked(trace, somatic.START, read, 0.5 * height) is fires


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
@pytest.mark.parametrize("name", base.WALK)
def test_every_protocol_sees_a_general_cell_fire_at_its_soma(data, name):
    cell = _general_cell.Cell(data, cells.FILES, 1)
    assert 0 < base.WALK[name](cell) < np.inf, name


def test_a_kept_result_and_its_run_warn_of_a_drift_once(moved):
    coincidence.axon_spike_height(moved)  # kept from here on
    half = coincidence.Relative(0.5)
    for search in (somatic.rheobase_current, coincidence.coincident_threshold):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            assert 0 < search(moved, criterion=half) < np.inf
        drifts = [w for w in seen if w.category is msoaxon.NotAtRestWarning]
        assert len(drifts) == 1, search.__name__


def test_a_cell_takes_any_mapping_as_its_fields_say(data):
    step = ("step", 5.0, 10.0, 6000.0, 20.0)
    want = msoaxon.run(_general_cell.Cell(data, cells.FILES, 3), *step)
    held = _general_cell.Cell(
        types.MappingProxyType(data), types.MappingProxyType(cells.FILES), 3
    )
    got = msoaxon.run(held, *step)
    assert np.array_equal(got[0], want[0])
    assert np.array_equal(got[1], want[1])


def test_a_resolved_cell_keeps_its_files_when_the_cell_s_change(data):
    cell = _general_cell.Cell(data, cells.FILES, 3)
    resolved = models._resolve(cell)
    step = ("step", 5.0, 10.0, 6000.0, 20.0)
    before = _dispatch._run(resolved, *step)
    # a gate's time constant, in the cell's own copy of the files
    slow(cell.files["klt"])
    after = _dispatch._run(resolved, *step)
    assert np.array_equal(before[1], after[1])
    changed = msoaxon.run(cell, *step)
    assert not np.array_equal(before[1][-1], changed[1][-1])


def test_a_held_cell_has_its_own_copy_of_the_files(data):
    # _Held itself, which another caller than _resolve may make
    cell = _general_cell.Cell(data, cells.FILES, 3)
    held = _general_cell._Held(cell)
    before = held.build().run([0.0, 5.0])
    gate = cell.files["klt"].versions["code"].gates["w"]
    slow(cell.files["klt"])
    mine = held.files["klt"].versions["code"].gates["w"]
    assert mine is not gate
    assert mine.parts["numerator_ms"] * 50.0 == gate.parts["numerator_ms"]
    after = held.build().run([0.0, 5.0])
    assert np.array_equal(before[1], after[1])
