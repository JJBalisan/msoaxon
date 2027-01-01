"""The arguments that 2.0.0 renamed in the old entry points (#438, group C).

`I` is `amp` and `stim_type` is `stim` in multi.mso_axon and two.two_cpt, as
in msoaxon.run; threshold.halving_threshold takes `stim` and `max_amp`. A
call by position is what it was, and the new keyword gives the same.
"""

import functools
import inspect

import numpy as np
import pytest

import msoaxon
from msoaxon import measure, multi, threshold, two

# stim, start, stop, amp, node, model_type, t_end, v0, input_node
RUN = ("EPSG", 5.0, 6.0, 30.0, 3, "active-full", 8.0, -68.0, 1)
NAMES = (
    "stim",
    "start",
    "stop",
    "amp",
    "node",
    "model_type",
    "t_end",
    "v0",
    "input_node",
)
MODELS = {"mso_axon": multi.mso_axon, "two_cpt": two.two_cpt}
# stim, n_points, node, the criterion, the ceiling
SWEEP = ("EPSGpair", 1, 3, 10.0, 150.0)
LOOSE = {"zoom": 40.0, "workers": 1}


def same(a, b):
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("name", MODELS)
def test_a_model_takes_stim_and_amp_by_name(name):
    model = MODELS[name]
    by_position = model(*RUN)
    same(model(**dict(zip(NAMES, RUN, strict=True))), by_position)
    # and a mix: the first by position, amp by name
    rest = dict(zip(NAMES[3:], RUN[3:], strict=True))
    same(model(*RUN[:3], **rest), by_position)


@pytest.mark.parametrize("name", MODELS)
def test_a_models_signature_starts_as_run_does(name):
    names = tuple(inspect.signature(MODELS[name]).parameters)
    assert names[:4] == NAMES[:4]
    # after its cell, run's are the same four
    assert tuple(inspect.signature(msoaxon.run).parameters)[1:5] == names[:4]


def test_the_sweep_takes_stim_and_max_amp_by_name():
    by_position = threshold.halving_threshold(*SWEEP, **LOOSE)
    by_name = threshold.halving_threshold(
        stim=SWEEP[0],
        n_points=SWEEP[1],
        node=SWEEP[2],
        criterion=SWEEP[3],
        max_amp=SWEEP[4],
        **LOOSE,
    )
    assert by_name == by_position


def test_the_sweeps_ceiling_is_called_max_amp_in_its_errors():
    with pytest.raises(ValueError, match="^max_amp must be"):
        threshold.halving_threshold("EPSGpair", 1, 3, 10.0, -1.0, **LOOSE)
    with pytest.raises(ValueError, match="^zoom must be below max_amp, got"):
        threshold.halving_threshold("EPSGpair", 1, 3, 10.0, 5.0, zoom=9.0)


def test_a_models_amplitude_is_called_amp_in_its_errors():
    for name, model in MODELS.items():
        bad = (*RUN[:3], float("nan"), *RUN[4:])
        with pytest.raises(ValueError) as error:
            model(*bad)
        assert str(error.value) == (
            f"amp must be finite, got nan (amp of {name}())"
        )
    with pytest.raises(ValueError) as error:
        msoaxon.run(msoaxon.Two(), "EPSG", 5.0, 6.0, float("nan"), 8.0)
    assert str(error.value) == (
        "amp must be finite, got nan (amp of msoaxon.run())"
    )


# Every public way that hands keywords on to a model: msoaxon.run (and so
# scripts/checked_run.py, which calls it), a row of batch, and model_kw of
# halving_threshold. The functions that take a cell bind their own keywords
# and never took I, stim_type or max_I.


@pytest.mark.parametrize("value", [1, 1.5, True, float("nan"), "x", None])
@pytest.mark.parametrize("n_points", [0, 1])
def test_model_kw_cannot_give_the_amplitude_the_sweep_sets(n_points, value):
    """The search sets amp: refused whatever the value, before any run.

    The text is the one main gave for amp when a point ran (its dispatch
    layer called the amplitude I, so amp was a keyword no run takes).
    """
    text = (
        r"^msoaxon.run\(\) got an unexpected keyword argument 'amp'. "
        r"The keywords are: input_node, syn, max_step, stop_on_spike, "
        r"input_node2, stop_when_settled, input_scaling.$"
    )
    with pytest.raises(TypeError, match=text):
        threshold.halving_threshold(
            "EPSGpair", n_points, 3, 10.0, 100.0, model_kw={"amp": value}
        )


TAKEN = {"model": "two", "stim": "EPSG", "start": 1.0, "stop": 1.0}


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("name", TAKEN)
def test_model_kw_with_another_argument_of_the_run_says_what_it_said(
    name, workers
):
    text = f"^_simulate\\(\\) got multiple values for argument {name!r}$"
    with pytest.raises(TypeError, match=text):
        threshold.halving_threshold(
            "EPSGpair", 2, 3, 10.0, 150.0, 40.0,
            workers=workers, model_kw={name: TAKEN[name]},
        )  # fmt: skip


@pytest.mark.parametrize(("old", "new"), [("I", "amp"), ("stim_type", "stim")])
def test_model_kw_refuses_an_old_keyword_with_no_point_to_run_too(old, new):
    text = f"^msoaxon.run\\(\\) got an unexpected keyword argument {old!r}. "
    with pytest.raises(TypeError, match=text):
        threshold.halving_threshold(
            "EPSGpair", 0, 3, 10.0, 100.0, model_kw={old: 1}
        )


# batch binds a quantity's keywords itself (msoaxon/_batch.py). What it says
# is main's for anything that is not one of these functions' old names.


class Quantity:
    def __call__(self, cell, amp=1.0):
        return amp


def own(cell, amp=1.0):
    return amp


@pytest.mark.parametrize("old", ["I", "stim_type", "max_I", "bogus"])
@pytest.mark.parametrize(
    "quantity",
    [
        own,
        Quantity(),
        functools.partial(own, amp=2.0),
        functools.partial(measure.passive_response, amp=1.0),
    ],
    ids=["function", "instance", "partial", "partial of msoaxon's"],
)
def test_batch_says_what_it_said_for_a_keyword_a_quantity_lacks(quantity, old):
    """No AttributeError for a partial or an instance, and no rename hint."""
    with pytest.raises(TypeError) as error:
        msoaxon.batch(quantity, [msoaxon.Two()], **{old: 1})
    assert str(error.value) == f"got an unexpected keyword argument {old!r}"


def test_a_partial_of_run_in_batch_names_run_for_a_wrong_keyword():
    run = {"stim": "EPSG", "start": 5.0, "stop": 6.0, "amp": 30.0, "t_end": 8.0}
    quantity = functools.partial(msoaxon.run, **run)
    # no run takes it: refused before the first row, in run's name
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(quantity, [msoaxon.Two()], bogus=1)
    assert str(caught.value).startswith(
        "msoaxon.run() got an unexpected keyword argument 'bogus'. "
        "The keywords are: "
    )
