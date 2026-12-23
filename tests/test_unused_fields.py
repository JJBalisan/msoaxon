"""See tests/unused_fields.py: an unused field of a syn decides nothing."""

import functools
import types

import pytest
import unused_fields

import msoaxon
from msoaxon import Two
from msoaxon.synaptic import SynParams

outcome = functools.cache(unused_fields.outcome)


@pytest.mark.parametrize(
    ("cell", "stim", "holder", "field", "at"),
    [pytest.param(*rest, id=name) for name, *rest in unused_fields.cases()],
)
def test_a_field_that_the_stimulus_does_not_use_decides_nothing(
    cell, stim, holder, field, at
):
    want = outcome(cell, stim, holder, "", None)
    assert type(want) is str, want  # the run with defaults works
    assert outcome(cell, stim, holder, field, at) == want


def test_events_in_a_list_and_in_a_tuple_give_one_trace():
    for cell in unused_fields.CELLS:
        assert outcome(cell, "Events", "list", "", None) == outcome(
            cell, "Events", "tuple", "", None
        )


@pytest.mark.parametrize(
    "syn",
    ["junk", {"f": 3.0}, [("f", 3.0)], 3.0, object()],
    ids=["text", "dict", "pairs", "a number", "an object"],
)
@pytest.mark.parametrize("cell", unused_fields.CELLS)
def test_what_has_no_field_of_a_syn_is_refused_by_name(cell, syn):
    # it ran the default 200 Hz sine: every field was "not given"
    with pytest.raises(TypeError, match="^syn must be a SynParams, got "):
        msoaxon.run(
            unused_fields.CELLS[cell](), "sine", 0.0, 0.5, 100.0, 0.5, syn=syn
        )


def test_one_field_of_a_syn_is_enough():
    like = types.SimpleNamespace(f=300.0)
    got = msoaxon.run(Two(), "sine", 0.0, 0.5, 100.0, 0.5, syn=like)
    want = msoaxon.run(
        Two(), "sine", 0.0, 0.5, 100.0, 0.5, syn=SynParams(f=300.0)
    )
    assert got[1].tobytes() == want[1].tobytes()
