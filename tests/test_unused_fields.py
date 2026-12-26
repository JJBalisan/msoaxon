"""See tests/unused_fields.py: an unused field of a syn decides nothing."""

import functools

import pytest
import unused_fields

import msoaxon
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
    ["junk", {"sine_freq": 3.0}, [("sine_freq", 3.0)], 3.0, object()],
    ids=["text", "dict", "pairs", "a number", "an object"],
)
@pytest.mark.parametrize("cell", unused_fields.CELLS)
def test_what_has_no_field_of_a_syn_is_refused_by_name(cell, syn):
    # it ran the default 200 Hz sine: every field was "not given"
    with pytest.raises(TypeError, match="^syn must be a SynParams, got "):
        msoaxon.run(
            unused_fields.CELLS[cell](), "sine", 0.0, 0.5, 100.0, 0.5, syn=syn
        )


# --- the eighth review -------------------------------------------------------


@pytest.mark.parametrize(
    "syn",
    ["", {}, [], (), 0, 0.0, False],
    ids=["text", "dict", "list", "tuple", "0", "0.0", "False"],
)
@pytest.mark.parametrize("cell", unused_fields.CELLS)
def test_only_none_is_the_default_syn(cell, syn):
    # what is false to Python ran the default stimulus: `if not syn`
    with pytest.raises(TypeError, match="^syn must be a SynParams, got "):
        msoaxon.run(
            unused_fields.CELLS[cell](), "sine", 0.0, 1.0, 10.0, 1.0, syn=syn
        )


@pytest.mark.parametrize("cell", unused_fields.CELLS)
@pytest.mark.parametrize(
    ("stim", "field"),
    [
        ("sine", "sine_freq"),
        ("Synaptic", "syn_freq"),
        ("Synaptic", "gE"),
        ("Synaptic", "VsynE"),
        ("SynapticPair", "diff"),
    ],
)
def test_a_field_that_the_stimulus_uses_is_refused_when_nested_too_deep(
    cell, stim, field
):
    syn = SynParams(t_end=1.0)
    setattr(syn, field, unused_fields.nested())
    with pytest.raises(ValueError, match=f"^syn.{field} must not contain"):
        msoaxon.run(
            unused_fields.CELLS[cell](), stim, 0.0, 1.0, 10.0, 1.0, syn=syn
        )
