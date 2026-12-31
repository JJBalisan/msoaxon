"""A bad event of spiking_trials and a wrong syn field are named (#486)."""

import field_read_counts
import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _checks, coincidence, multi, synaptic

GOOD = (Event(5.0, 1, 40.0),)
LOUD = (Event(5.0, 1, 100.0), Event(5.0, 55, 0.0))  # the second is silent
RELATIVE = coincidence.Relative(0.5)


def _with(made, **fields):
    for name, value in fields.items():
        object.__setattr__(made, name, value)  # frozen: changed since
    return made


def _refusal(lists, cell=None, workers=1, **kw):
    with pytest.raises((TypeError, ValueError)) as caught:
        coincidence.spiking_trials(cell or Two(), lists, workers=workers, **kw)
    return caught.value


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
@pytest.mark.parametrize(
    ("bad", "text"),
    [
        (Event(25.0), ".t must be in [0, t_end=20.0), got 25.0"),
        (Event(5.0, 99), ".node must be 1..45 (1-indexed), got 99"),
        (Event(5.0, tau=(2.0, 1.0)), ".tau needs 0 < rise < decay"),
        (_with(Event(5.0), tau=(0.2,)), ".tau needs (rise, decay), got (0.2,)"),
        (Event(5.0, g=float("nan")), " needs finite g and e_rev"),
        (_with(Event(5.0), g=True), ".g must be a number, not a bool"),
    ],
)
def test_a_bad_event_is_named_with_its_place(bad, text, cell):
    # an iterator: the check of the call's arguments does not look in it
    error = _refusal([GOOD, iter([*GOOD, bad])], cell)
    assert str(error).startswith("event_lists[1][1]" + text)
    assert str(error).endswith(" of spiking_trials())")
    assert _checks.is_bool(error) == ("bool" in text)


@pytest.mark.parametrize("workers", [1, 2])
def test_the_place_counts_the_trials_of_earlier_groups(workers):
    error = _refusal([GOOD] * 18 + [(*GOOD, Event(25.0))], workers=workers)
    assert str(error).startswith("event_lists[18][1].t must be in")


def test_an_error_of_the_callers_own_is_the_same_object():
    mine = ValueError("events[0].t must be mine")

    class Raises:
        def __getattr__(self, name):
            raise mine

    assert _refusal([GOOD, [Raises()]]) is mine
    assert mine.args == ("events[0].t must be mine",)


def test_a_dendrites_event_runs_with_a_relative_criterion():
    cell = Multi(morph=multi.with_dendrites())  # it has 55 compartments
    lists = [[Event(5.0, 55, 100.0)], [*LOUD]]
    got = coincidence.spiking_trials(cell, lists, workers=1, criterion=RELATIVE)
    assert got.tolist() == [False, True]


def test_the_check_reads_an_event_as_often_as_before():
    got = field_read_counts.outcome("spiking_trials | lists of events")
    assert sum(n for k, n in got["reads"].items() if k.endswith(".g")) == 12


def test_a_square_tau_of_an_event_stays_a_type_error():
    lists = [[Event(5.0, tau=np.ones((2, 2)))]]
    assert isinstance(_refusal(lists, criterion=RELATIVE), TypeError)


SQUARE = np.array([[0.2, 0.3], [1.0, 2.0]])
SHAPES = [(0.2,), (0.2, 0.3, 0.4), (), 2.0, None, [[[1.0]]], [1.0, [2.0]]]
SHAPES += [[[0.2, 0.3], [1.0, 2.0]], SQUARE, np.array(1.0), np.ones(3)]


def _run(stim, **fields):
    syn = _with(synaptic.SynParams(), **fields)
    with pytest.raises((TypeError, ValueError)) as caught:
        msoaxon.run(Two(), stim, 5.0, 6.0, 10.0, 20.0, syn=syn)
    return caught.value


@pytest.mark.parametrize("tau", SHAPES, ids=repr)
def test_an_epsg_tau_of_a_wrong_shape_is_named(tau):
    text = "epsg_tau must be two numbers (rise, decay), got "
    for stim in ("step", "Synaptic", "EPSG"):
        error = _run(stim, epsg_tau=tau)
        assert str(error).startswith("syn." + text)
        assert str(error).endswith(" (syn.epsg_tau of msoaxon.run())")
        # caught as either was before, which depended on the stimulus
        assert isinstance(error, TypeError) and isinstance(error, ValueError)
    with pytest.raises(_checks.NotPlainError) as caught:
        synaptic.SynParams(epsg_tau=tau)
    assert str(caught.value).startswith(text)


@pytest.mark.parametrize(
    ("diff", "stim", "kind"),
    [
        ([[1.0]], "Synaptic", TypeError),
        ([1.0, [2.0]], "Synaptic", TypeError),
        (SQUARE, "Synaptic", TypeError),
        (SQUARE, "SynapticPair", TypeError),
        ([[1.0]], "SynapticPair", ValueError),  # as it was
    ],
)
def test_a_nested_diff_is_named(diff, stim, kind):
    error = _run(stim, diff=diff)
    assert type(error) is kind
    assert str(error).startswith("syn.diff must be a number, got ")
    assert str(error).endswith(" (syn.diff of msoaxon.run())")


def test_a_diff_that_the_run_does_not_use_is_not_refused():
    syn = _with(synaptic.SynParams(), diff=[[1.0]])
    msoaxon.run(Two(), "step", 5.0, 6.0, 10.0, 20.0, syn=syn)
