"""An input to a Cell goes whole into the compartment input_node names.

msoAxon.m's habits are a Multi's: a step into the soma whatever
input_node is, a ramp, a sine and a Synaptic conductance scaled by their
compartment's area over the soma's, and an EPSG cut off at stop. A Cell
has them only where its caller asks: input_scaling="area". A Multi, a
Two and the private general cell keep every one.
"""

import inspect
import pickle
import warnings

import general_cells as cells
import numpy as np
import pytest
import test_cell as made

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    _common,
    _general_cell,
    coincidence,
    somatic,
)

T_END = 12.0
SYN = SynParams(t_end=T_END, sine_freq=500.0)
INPUTS = {
    "step": ("step", 5.0, 6.0, 50.0),
    "ramp": ("ramp", 5.0, 6.0, 50.0),
    "ramp2": ("ramp2", 5.0, 6.0, 50.0),
    "sine": ("sine", 5.0, 6.0, 50.0),
    "Synaptic": ("Synaptic", 5.0, 6.0, 1.0),
    "SynapticPair": ("SynapticPair", 5.0, 6.0, 1.0),
}
AWAY = 3  # a compartment of the axon: its area is not the soma's
OTHERS = "45-compartment", "two_cpt", "Multi", "a Two"


def cell(**more):
    return made.small(hold="offset", **more)


def run(given, name, k=AWAY, **kw):
    """The run and the texts of its StimulusWarnings."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        t, x = msoaxon.run(
            given, *INPUTS[name], T_END, input_node=k, syn=SYN, **kw
        )
    said = [
        str(w.message) for w in seen if w.category is msoaxon.StimulusWarning
    ]
    return t, x, said


def same(a, b):
    return all(
        np.array_equal(one, other) for one, other in zip(a, b, strict=True)
    )


@pytest.mark.parametrize("name", INPUTS)
def test_an_input_is_whole_where_input_node_says(name):
    own = run(cell(), name)
    assert not own[2]  # it is as its arguments say: no warning
    assert same(own[:2], run(cell(), name, input_scaling="none")[:2])
    # and it is another run than msoAxon.m's, which stays there to ask for
    area = run(cell(), name, input_scaling="area")
    assert not same(own[:2], area[:2])


@pytest.mark.parametrize("name", INPUTS)
def test_the_scaling_a_caller_asks_for_warns_in_a_cell_s_words(name):
    (said,) = run(cell(), name, input_scaling="area")[2]
    assert "input_scaling='area'" in said
    assert "Leave input_scaling out" in said
    for other in OTHERS:
        assert other not in said


@pytest.mark.parametrize("name", INPUTS)
def test_an_input_into_the_soma_is_the_same_run_as_before(name):
    own = run(cell(), name, k=1)
    assert not own[2]
    assert same(own[:2], run(cell(), name, k=1, input_scaling="area")[:2])


def test_the_protocols_that_inject_into_the_soma_give_the_same_numbers():
    # as printed before this change, on fix/622-messages (60a78044), on
    # Windows. Other systems differ from the 15th digit on; an input by
    # the other rule changes the first ones
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        height = somatic.ap_amplitude(cell(), 300.0)
        found = [
            somatic.rheobase_current(cell()),
            somatic.step_response(cell(), 300.0).peak,
            height.amplitude,
            height.t_spike,
            coincidence.coincident_threshold(cell(), 0.1),
            coincidence.axon_spike_height(cell()),
        ]
    assert found == pytest.approx(
        [
            22.7923749602446,
            23.500000000000078,
            63.817388553011284,
            5.531404847570007,
            1.4088949327092826,
            109.86164055381168,
        ],
        rel=1e-7,
    )


def test_an_epsg_of_a_cell_is_not_cut_off_at_stop():
    def epsg(stop, **kw):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            run = msoaxon.run(cell(), "EPSG", 5.0, stop, 5.0, T_END, **kw)
        return *run, [w for w in seen if "EPSG" in str(w.message)]

    short, long = epsg(5.2), epsg(11.0)
    assert not short[2]
    assert same(short[:2], long[:2])
    assert same(short[:2], epsg(5.0)[:2])  # stop means nothing to it
    # also where the caller asks for msoAxon.m's scaling: that is of the
    # area, and an EPSG takes its own compartment's in either
    assert same(short[:2], epsg(5.2, input_scaling="area")[:2])


def test_a_ramp_before_5_ms_warns_in_a_cell_s_words():
    with pytest.warns(msoaxon.StimulusWarning) as seen:
        msoaxon.run(cell(), "ramp", 1.0, 10.0, 50.0, T_END)
    (said,) = {str(w.message) for w in seen if "ramp" in str(w.message)}
    assert said.startswith("the ramp from start=1 ms is off until t = 5 ms")
    for other in OTHERS:
        assert other not in said


def test_the_other_kinds_keep_msoaxon_m_s_habits():
    default = inspect.signature(msoaxon.run).parameters["input_scaling"]
    assert default.default == "area"
    assert repr(default.default) == "'area'"
    step = ("step", 5.0, 6.0, 50.0, T_END)
    with pytest.warns(msoaxon.StimulusWarning, match="45-compartment model"):
        t, x = msoaxon.run(Multi(), *step, input_node=AWAY)
    with pytest.warns(msoaxon.StimulusWarning):
        given = msoaxon.run(
            Multi(), *step, input_node=AWAY, input_scaling="area"
        )
    assert same((t, x), given)
    # the private general cell is a Multi rebuilt: its step enters the soma
    private = _general_cell.Cell(cells.small(), cells.FILES, 3)
    with pytest.warns(msoaxon.StimulusWarning, match="45-compartment model"):
        msoaxon.run(private, *step, input_node=2)
    with pytest.warns(msoaxon.StimulusWarning, match="ends it at stop"):
        msoaxon.run(private, "EPSG", 5.0, 5.2, 5.0, T_END)


def test_a_default_that_was_pickled_is_still_no_caller_s():
    again = pickle.loads(pickle.dumps(_common.BY_AREA))  # noqa: S301
    assert again == "area"
    assert _common.given_scaling(again) is None
    assert _common.given_scaling(_common.BY_AREA) is None
    assert _common.given_scaling("area") == "area"
    assert _common.given_scaling("none") == "none"
