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


# --- the eighth review -------------------------------------------------------


class _FalseSyn(SynParams):
    def __bool__(self):
        return False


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
def test_a_syn_that_says_it_is_false_is_read(cell):
    def run(syn):
        made = unused_fields.CELLS[cell]()
        return msoaxon.run(made, "sine", 0.0, 1.0, 10.0, 1.0, syn=syn)[1]

    want = run(SynParams(f=3.0))
    assert run(_FalseSyn(f=3.0)).tobytes() == want.tobytes()
    assert run(None).tobytes() != want.tobytes()  # the default is 200 Hz


@pytest.mark.parametrize("cell", unused_fields.CELLS)
@pytest.mark.parametrize("how", ["keyword", "positional"])
def test_a_run_reads_a_field_of_a_syn_of_another_class_once(cell, how):
    # it was read by the model's check and again for the run, which then
    # computed with the second reading
    class Changing(SynParams):
        reads = 0

        @property
        def f(self):
            Changing.reads += 1
            return 3.0 if Changing.reads == 2 else 200.0

        @f.setter
        def f(self, value):
            pass

    syn = Changing()
    assert Changing.reads == 1  # when it was made
    made = unused_fields.CELLS[cell]()
    if how == "keyword":
        got = msoaxon.run(made, "sine", 0.0, 1.0, 10.0, 1.0, syn=syn)[1]
    else:
        model = msoaxon.two.two_cpt if cell == "Two" else msoaxon.multi.mso_axon
        first = ("sine", 0.0, 1.0, 10.0, made.node, made.model_type, 1.0)
        got = model(*first, made.v0, 1, syn)[1]
        want = model(*first, made.v0, 1, SynParams(f=3.0))[1]
        assert got.tobytes() == want.tobytes()
    assert Changing.reads == 2
    want = msoaxon.run(made, "sine", 0.0, 1.0, 10.0, 1.0, syn=SynParams(f=3.0))
    if how == "keyword":
        assert got.tobytes() == want[1].tobytes()


@pytest.mark.parametrize("cell", unused_fields.CELLS)
@pytest.mark.parametrize(
    ("stim", "field"),
    [
        ("sine", "f"),
        ("Synaptic", "freq"),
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


def test_an_inhibition_that_says_it_is_false_is_read():
    from msoaxon import coincidence  # noqa: PLC0415
    from msoaxon.synaptic import Inhibition  # noqa: PLC0415

    class FalseInhibition(Inhibition):
        def __bool__(self):
            return False

    def fires(inh):
        return coincidence.spike_probability(
            Two(), [0.0], 60.0, n_trials=4, seed=1, inh=inh
        )[0]

    # `inh or Inhibition()` took the default for it, which lets it fire
    assert fires(None) == fires(Inhibition()) == 1.0
    assert fires(Inhibition(g=2000.0)) == 0.0
    assert fires(FalseInhibition(g=2000.0)) == 0.0
