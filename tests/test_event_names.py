"""A bad event of spiking_trials and a nested syn field are named (#486)."""

import collections
import re

import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, Two, _checks, coincidence, synaptic

GOOD = Event(5.0, 1, 40.0)
RELATIVE = {"criterion": coincidence.Relative(0.5)}


class Sub(Event):
    """An event of a caller's class."""


def _with(made, **fields):
    for name, value in fields.items():
        object.__setattr__(made, name, value)  # frozen: changed since
    return made


BAD = {
    "text": (_with(Event(5.0, 1, 40.0), g="x"), ".g must be a number"),
    "bool": (_with(Event(5.0, 1, 40.0), g=True), ".g must be a number, not"),
    "onset": (Event(25.0), ".t must be in [0, t_end=20.0), got 25.0"),
    "node": (Event(5.0, 99), ".node must be 1..45 (1-indexed), got 99"),
    "tau": (Event(5.0, tau=(2.0, 1.0)), ".tau needs 0 < rise < decay"),
    "nan": (Event(5.0, g=float("nan")), " needs finite g and e_rev"),
}


def _refusal(lists, cell=None, workers=1, **kw):
    with pytest.raises((TypeError, ValueError)) as caught:
        coincidence.spiking_trials(cell or Two(), lists, workers=workers, **kw)
    return caught.value


@pytest.mark.parametrize("kw", [{}, RELATIVE], ids=["mV", "relative"])
@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
@pytest.mark.parametrize("holder", [tuple, list, collections.deque])
@pytest.mark.parametrize("bad", BAD)
def test_a_bad_event_is_named_with_its_place(bad, holder, cell, kw):
    event, text = BAD[bad]
    for lists, place in (
        ([holder([GOOD, event]), (GOOD,)], "event_lists[0][1]"),
        ([(GOOD,), holder([event])], "event_lists[1][0]"),
    ):
        error = _refusal(lists, cell, **kw)
        assert str(error).startswith(place + text)
        assert str(error).endswith(" of spiking_trials())")
        assert _checks.is_bool(error) == (bad == "bool")


@pytest.mark.parametrize("workers", [1, 2])
def test_the_place_counts_the_trials_of_earlier_groups(workers):
    lists = [(GOOD,)] * 18 + [(GOOD, Event(25.0)), (Event(26.0),)]
    error = _refusal(lists, workers=workers)
    assert str(error).startswith("event_lists[18][1].t must be in")


@pytest.mark.parametrize("kw", [{}, RELATIVE], ids=["mV", "relative"])
def test_the_first_bad_event_is_named(kw):
    late = Event(25.0)
    error = _refusal([[Sub(1.0), late], [late]], **kw)
    assert str(error).startswith("event_lists[0][1].t must be in")
    text = collections.deque([BAD["text"][0]])
    error = _refusal([[late], text], **kw)
    assert str(error).startswith("event_lists[0][0].t must be in")


@pytest.mark.parametrize("kw", [{}, RELATIVE], ids=["mV", "relative"])
def test_an_error_of_the_callers_own_is_the_same_object(kw):
    class OwnError(ValueError):
        def __str__(self):
            raise AssertionError("asked for its text")

    mine = OwnError("events[0].t must be mine")

    class Raises:
        def __getattr__(self, name):
            raise mine

    assert _refusal([[GOOD], [Raises()]], **kw) is mine


SQUARE = np.array([[0.2, 0.3], [1.0, 2.0]])
SHAPE = "syn.epsg_tau must be two numbers (rise, decay), got "


def _run(stim, **fields):
    syn = _with(synaptic.SynParams(), **fields)
    with pytest.raises((TypeError, ValueError)) as caught:
        msoaxon.run(Two(), stim, 5.0, 6.0, 10.0, 20.0, syn=syn)
    return caught.value


@pytest.mark.parametrize("stim", ["step", "Synaptic", "EPSG", "EPSGpair"])
@pytest.mark.parametrize(
    ("tau", "kind", "epsg_kind"),
    [
        ([[0.2, 0.3], [1.0, 2.0]], TypeError, TypeError),
        ([1.0, [2.0]], TypeError, TypeError),
        ([[[1.0]]], TypeError, ValueError),
        (SQUARE, ValueError, ValueError),
    ],
    ids=["pairs", "second", "deep", "square"],
)
def test_a_nested_epsg_tau_is_named(tau, kind, epsg_kind, stim):
    error = _run(stim, epsg_tau=tau)
    assert type(error) is (epsg_kind if stim.startswith("EPSG") else kind)
    assert str(error).startswith(SHAPE)
    assert str(error).endswith(" (syn.epsg_tau of msoaxon.run())")


def test_a_nested_epsg_tau_is_named_when_syn_is_made():
    with pytest.raises(TypeError, match=re.escape(SHAPE[4:] + "[[0.2], [1.")):
        synaptic.SynParams(epsg_tau=[[0.2], [1.0]])


def test_an_epsg_tau_that_was_named_keeps_its_text():
    text = "^epsg_tau needs two different positive time constants"
    with pytest.raises(ValueError, match=text):
        raise _run("EPSG", epsg_tau=[-1.0, [1.0]])


@pytest.mark.parametrize(
    ("diff", "stim", "kind"),
    [
        ([[1.0]], "Synaptic", TypeError),
        (SQUARE, "Synaptic", TypeError),
        (SQUARE, "SynapticPair", TypeError),
        ([[1.0]], "SynapticPair", ValueError),  # as it was
    ],
)
def test_a_nested_diff_is_named(diff, stim, kind):
    error = _run(stim, diff=diff)
    assert type(error) is kind
    assert str(error).startswith("syn.diff must be a number, got [[")
    assert str(error).endswith(" (syn.diff of msoaxon.run())")
