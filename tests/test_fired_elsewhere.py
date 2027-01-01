"""A threshold of inf although the axon fired at another compartment (#506).

A spike is counted at the cell's node. An input further out can fire the
axon there without the node meeting the criterion: the search then finds
nothing, and coincident_threshold raises instead of returning inf. Which
compartments fire is tested, not by how many mV.
"""

import dataclasses
import math
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    _dispatch,
    _fast,
    coincidence,
    models,
    multi,
    somatic,
    synaptic,
)

Multi, Two = models.Multi, models.Two
AT_4 = (synaptic.Event(5.0, 4, 1.0), synaptic.Event(5.0, 4, 1.0))
ELSEWHERE = "met the spike criterion at another compartment"


def own_source(delay, amp):
    return (
        synaptic.Event(5.0, 4, amp),
        synaptic.Event(5.0 + delay, 4, amp),
    )


@pytest.fixture
def runs(monkeypatch):
    """The amplitude and settings of every run made in Python."""
    made, real = [], _dispatch._run

    def run(*args, **kw):
        made.append((args, kw))
        return real(*args, **kw)

    monkeypatch.setattr(_dispatch, "_run", run)
    return made


@pytest.mark.parametrize(
    "kw",
    [
        {"input_node": 4},
        {"input_node": 45},
        {"input_node": 4, "delay": 0.1},
        {"input_node": 4, "input_node2": 5},
        {"input_node": 4, "guess": 5000.0},
        {"input_node": 4, "ceiling": 20.0},
        {"events": AT_4},
        {"events": synaptic.PairSource(node=4)},
        {"events": own_source, "delay": 0.1},
    ],
    ids=[
        "axon-4",
        "axon-45",
        "delay",
        "two-sites",
        "guess-above-ceiling",
        "ceiling-20",
        "tuple",
        "PairSource",
        "own-source",
    ],
)
def test_an_input_beyond_the_node_that_fires_the_axon_is_refused(kw):
    with pytest.raises(ValueError, match=ELSEWHERE) as error:
        coincidence.coincident_threshold(Multi(), **kw)
    text = str(error.value)
    assert "compartment 3 rose" in text
    assert "to 45 " in text
    assert "Multi(node=" in text and "criterion" in text


@pytest.mark.parametrize(
    ("morph", "node"),
    [
        ({"ais_length": 5.0}, 2),
        ({"ais_length": 5.0}, 3),
        ({"ais_start": 10.0}, 2),
    ],
    ids=["short-ais-2", "short-ais-3", "hillock-2"],
)
def test_an_input_at_the_soma_that_fires_only_further_down_is_refused(
    morph, node
):
    cell = Multi(node=node, morph=multi.with_axon(**morph))
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(cell)


def test_a_ceiling_between_two_nodes_thresholds_is_refused():
    # the axon beyond fires at less than node 3 needs
    here = coincidence.coincident_threshold(Multi())
    there = coincidence.coincident_threshold(Multi(node=10))
    assert there < 0.99 * here
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(Multi(), ceiling=0.99 * here)
    low = coincidence.coincident_threshold(Multi(), ceiling=0.5 * there)
    assert low == math.inf


@pytest.mark.parametrize(
    "kw",
    [
        {"input_node": 4},
        {"events": AT_4},
        {"events": synaptic.PairSource(node=4)},
    ],
    ids=["pair", "tuple", "PairSource"],
)
def test_with_no_ceiling_the_error_comes_in_place_of_the_warning(kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=ELSEWHERE):
            coincidence.coincident_threshold(Multi(), ceiling=math.inf, **kw)


def test_the_advice_of_the_message_gives_a_threshold():
    with pytest.raises(ValueError, match=r"compartments 4 to 45 "):
        coincidence.coincident_threshold(Multi(), input_node=4, ceiling=50.0)
    for node in (4, 10, 45):
        got = coincidence.coincident_threshold(Multi(node=node), input_node=4)
        assert got < 50.0
    got = coincidence.coincident_threshold(Multi(), input_node=4, criterion=1.0)
    assert got < 50.0


@pytest.mark.parametrize(
    ("cell", "kw"),
    [
        (Multi(), {"ceiling": 1.0}),
        (Multi(), {"input_node": 4, "ceiling": 0.1}),
        (Multi(), {"input_node": 4, "ceiling": 0.0}),
        (Multi(model_type="active-H"), {}),
        (Two(model_type="active-H", node=9), {}),
        (Two(), {"ceiling": 20.0}),
        (Two(), {"input_node": 2, "ceiling": 1.0}),
        (Multi(), {"events": (synaptic.Event(5.0, 4, 0.0),)}),
    ],
    ids=[
        "low-ceiling",
        "low-ceiling-axon",
        "no-run",
        "silent-multi",
        "silent-two",
        "two-below",
        "two-axon-below",
        "no-conductance",
    ],
)
def test_inf_stays_where_no_compartment_met_the_criterion(cell, kw):
    assert coincidence.coincident_threshold(cell, **kw) == math.inf


def no_sodium():
    """The default morphology with no Na in any compartment."""
    return dataclasses.replace(
        multi.LUMPED, g_na=np.zeros_like(multi.LUMPED.g_na)
    )


@pytest.mark.parametrize("ceiling", [2000.0, 200.0])
@pytest.mark.parametrize("input_node", [1, 4, 45])
@pytest.mark.parametrize(
    "cell",
    [
        *(
            Multi(model_type=kind)
            for kind in (
                *("passive", "active-KLT", "active-H"),
                *("active-KLT+H", "active-KHT"),
            )
        ),
        Multi(morph=no_sodium()),
        Multi(morph=no_sodium(), membrane={"soma_klt_scale": 0.5}),
    ],
    ids=["passive", "KLT", "H", "KLT+H", "KHT", "no-Na", "no-Na-membrane"],
)
def test_a_cell_with_no_sodium_current_keeps_inf(cell, input_node, ceiling):
    # it cannot fire: its inf is the true answer, whatever the input lifts
    got = coincidence.coincident_threshold(
        cell, input_node=input_node, ceiling=ceiling
    )
    assert got == math.inf


def test_a_multi_of_active_sodium_can_fire_where_a_two_cannot():
    # TwoCpt.m has sodium for "Active-sodium" only, msoAxon.m for the name
    # in lower case: a list of a Two's types is not a Multi's
    cell = Multi(model_type="active-sodium")
    _, x = msoaxon.run(cell, "EPSGpair", 5.0, 5.0, 100.0, 20.0, input_node=4)
    assert x[:, 1:45].max() > 0.0  # above the EPSG's reversal: a spike
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(cell, input_node=4)


def test_a_soma_that_falls_below_a_resting_axon_is_no_spike():
    # the KLT cell with sodium in the soma only: its soma falls 10 mV at
    # 2000 nS, and the far axon stays where it is
    g_na = np.zeros_like(multi.LUMPED.g_na)
    g_na[0] = 1e-6
    cell = Multi(morph=dataclasses.replace(multi.LUMPED, g_na=g_na))
    _, x = msoaxon.run(cell, "EPSGpair", 5.0, 5.0, 2000.0, 20.0)
    v = x[:, :45]
    assert (v[:, 1:] - v[:, :1]).max() > 10.0
    assert coincidence.coincident_threshold(cell) == math.inf


def test_a_dendrite_that_the_input_depolarises_is_not_the_axon():
    morph = multi.with_dendrites()
    cell = Multi(morph=morph)
    far = int(morph.lateral[-1])
    # the dendrite is 10 mV above the soma, the axon nowhere
    got = coincidence.coincident_threshold(cell, input_node=far, ceiling=50.0)
    assert got == math.inf


def test_the_other_searches_keep_inf():
    cell, beyond = Multi(), synaptic.PairSource(node=4)
    curve = coincidence.coincident_threshold_curve
    got = curve(cell, [0.0, 0.1], input_node=4, workers=1)
    assert np.all(got == math.inf)
    assert np.all(curve(cell, [0.1], events=own_source, workers=1) == math.inf)
    low = coincidence.lowest_threshold(cell, events=beyond)
    assert low.threshold == math.inf and math.isnan(low.delay)
    window = coincidence.coincidence_window(cell, 50.0, input_node=4)
    assert window.threshold == math.inf
    assert somatic.rheobase_current(cell, events=AT_4) == math.inf


def test_a_source_of_the_callers_is_called_no_more_than_by_the_curve():
    calls = []

    def source(delay, amp):
        calls.append(amp)
        return own_source(delay, amp)

    coincidence.coincident_threshold_curve(
        Multi(), [0.1], events=source, workers=1
    )
    want, calls[:] = list(calls), []
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(Multi(), 0.1, events=source)
    assert want and calls == want


def test_only_a_search_that_found_nothing_makes_the_extra_run(runs):
    def count(search, ceiling):
        runs.clear()
        return search(ceiling), len(runs)

    def curves(ceiling):
        # one point of the curve: the same search, without the extra run
        cell = models._enter(Multi(), fn="coincident_threshold")
        return coincidence._threshold(cell, 0.1, ceiling=ceiling)

    def ours(ceiling):
        return coincidence.coincident_threshold(Multi(), 0.1, ceiling=ceiling)

    value, n = count(curves, 2000.0)
    assert value < math.inf and count(ours, 2000.0) == (value, n)
    value, n = count(curves, 1.0)
    assert value == math.inf and count(ours, 1.0) == (value, n + 1)


@pytest.mark.parametrize("events", [None, "fires"], ids=["pair", "pre-pulse"])
def test_a_ceiling_below_what_a_search_tries_makes_no_extra_run(events, runs):
    # a search tries nothing below _bisect.LEAST: with no run of its own
    # there is no largest one, whatever a pre-pulse of the source fires
    if events:
        events = synaptic.PairSource(node=4, pre=((-1.0, 50.0),))
    got = coincidence.coincident_threshold(
        Multi(), events=events, guess=1e-315, ceiling=1e-310
    )
    assert got == math.inf
    assert all("_decide" in kw for _, kw in runs)


def test_a_morphology_class_is_not_asked_for_equality():
    asked = []

    class Meta(type):
        __hash__ = type.__hash__

        def __eq__(cls, other):
            asked.append(other)
            return other is multi.Morphology

    class Theirs(multi.Morphology, metaclass=Meta):
        pass

    names = [f.name for f in dataclasses.fields(multi.LUMPED) if f.init]
    shape = Theirs(**{name: getattr(multi.LUMPED, name) for name in names})
    asked.clear()
    cell = models._Resolved(
        "multi", -68.0, 3, {"model_type": "active-full", "morph": shape}
    )
    assert coincidence._has_sodium(cell)
    assert not asked


def test_the_extra_run_is_the_searchs_largest(runs):
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(Multi(), input_node=4, ceiling=321.0)
    # and the same run without the input, to compare it with (#476)
    whole = [(args, kw) for args, kw in runs if "_decide" not in kw]
    assert whole == runs[-2:]
    for ((*_, amp, t_end), kw), given in zip(whole, (321.0, 0.0), strict=True):
        assert (amp, t_end) == (given, coincidence.T_END)
        assert kw["input_node"] == 4
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(
            Multi(), events=synaptic.PairSource(node=4), ceiling=321.0
        )
    given = [[e.g for e in kw["syn"].events] for _, kw in runs[-2:]]
    assert given == [[321.0, 321.0], [0.0, 0.0]]


def test_a_failure_in_rust_on_the_extra_run_leaves_inf(monkeypatch):
    """As below, but the run is real down to the call into the extension."""
    solver, failed = _fast._solver, []

    def fails(call, *args, **kw):
        if getattr(call, "__name__", "") != "run_segments":
            return solver(call, *args, **kw)

        def rust(*args, **kw):  # noqa: ARG001
            error = _fast._ext.SolverError("integration failed on [5.0, 20.0]")
            error.from_solver = True  # as lib.rs marks what it makes
            failed.append(error)
            raise error

        return solver(rust, *args, **kw)

    monkeypatch.setattr(_fast, "_solver", fails)
    got = coincidence.coincident_threshold(Multi(), input_node=4)
    assert got == math.inf
    assert len(failed) == 1


def test_a_solver_that_fails_on_the_extra_run_leaves_inf(monkeypatch):
    real = _dispatch._run

    def run(*args, **kw):
        if "_decide" in kw:
            return real(*args, **kw)
        error = RuntimeError("integration failed on [5.0, 20.0]: diffsol: no")
        error.from_solver = True  # as the solver's is, claimed for its run
        if kw.get("_own") is not None:
            kw["_own"].claim(error)
        raise error

    monkeypatch.setattr(_dispatch, "_run", run)
    got = coincidence.coincident_threshold(Multi(), input_node=4)
    assert got == math.inf
