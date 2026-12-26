"""The arguments that 2.0.0 renamed in the old entry points (#438, group C).

`I` is `amp` and `stim_type` is `stim` in multi.mso_axon and two.two_cpt, as
in msoaxon.run; threshold.halving_threshold takes `stim` and `max_amp`. A
call by position is what it was, the new keyword gives the same, and the
old keyword is refused with the new one in the error.
"""

import functools
import inspect
import re

import numpy as np
import pytest

import msoaxon
from msoaxon import _removed, measure, multi, threshold, two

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


def gone(old, new):
    """The start of the sentence for a removed keyword, as a pattern."""
    return re.escape(f"{old}= was renamed in msoaxon 2.0; use {new}= (see ")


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
@pytest.mark.parametrize(
    "old, new, at", [("I", "amp", 3), ("stim_type", "stim", 0)]
)
def test_a_model_refuses_the_old_name_and_gives_the_new(name, old, new, at):
    model = MODELS[name]
    given = dict(zip(NAMES, RUN, strict=True))
    given[old] = given.pop(new)
    with pytest.raises(TypeError, match=gone(old, new)) as error:
        model(**given)
    text = str(error.value)
    assert text.startswith(
        f"{name}() got an unexpected keyword argument {old!r}. "
    )
    assert f"The keywords are: {new}, " in text or f", {new}, " in text
    # by position before it, the old name is refused all the same
    if at:
        rest = dict(zip(NAMES[at:], RUN[at:], strict=True))
        rest[old] = rest.pop(new)
        with pytest.raises(TypeError, match=gone(old, new)):
            model(*RUN[:at], **rest)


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


@pytest.mark.parametrize(
    "old, new", [("stim_type", "stim"), ("max_I", "max_amp")]
)
def test_the_sweep_refuses_the_old_name_and_gives_the_new(old, new):
    given = {
        "stim": SWEEP[0],
        "n_points": SWEEP[1],
        "node": SWEEP[2],
        "criterion": SWEEP[3],
        "max_amp": SWEEP[4],
    }
    given[old] = given.pop(new)
    with pytest.raises(TypeError, match=gone(old, new)) as error:
        threshold.halving_threshold(**given, **LOOSE)
    assert str(error.value).startswith(
        f"halving_threshold() got an unexpected keyword argument {old!r}. "
    )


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


def test_run_names_the_new_keyword_for_an_old_one():
    # run hands its further keywords to the model, which has no I now
    for old, new in (("I", "amp"), ("stim_type", "stim")):
        with pytest.raises(TypeError, match=gone(old, new)) as error:
            msoaxon.run(msoaxon.Two(), "EPSG", 5.0, 6.0, 30.0, 8.0, **{old: 1})
        assert str(error.value).startswith(
            f"msoaxon.run() got an unexpected keyword argument {old!r}. "
        )


# Every public way that hands keywords on to a model: msoaxon.run (and so
# scripts/checked_run.py, which calls it), a row of batch, and model_kw of
# halving_threshold. The functions that take a cell bind their own keywords
# and never took I, stim_type or max_I.


@pytest.mark.parametrize("cell", [msoaxon.Two(), msoaxon.Multi()], ids=repr)
@pytest.mark.parametrize(("old", "new"), [("I", "amp"), ("stim_type", "stim")])
def test_a_row_of_batch_gives_the_new_keyword_for_an_old_one(cell, old, new):
    run = {"stim": "EPSG", "start": 5.0, "stop": 6.0, "amp": 30.0, "t_end": 8.0}
    (row,) = msoaxon.batch(msoaxon.run, [cell], **run, **{old: 1})
    assert row["error"].startswith(
        f"TypeError: msoaxon.run() got an unexpected keyword argument {old!r}. "
        f"{old}= was renamed in msoaxon 2.0; use {new}= (see "
    )


@pytest.mark.parametrize(("old", "new"), [("I", "amp"), ("stim_type", "stim")])
def test_model_kw_of_the_sweep_gives_the_new_keyword_for_an_old_one(old, new):
    with pytest.raises(TypeError, match=gone(old, new)):
        threshold.halving_threshold(
            "EPSGpair", 1, 3, 10.0, 100.0, model_kw={old: 1}
        )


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
def test_model_kw_gives_the_new_keyword_with_no_point_to_run_too(old, new):
    with pytest.raises(TypeError, match=gone(old, new)):
        threshold.halving_threshold(
            "EPSGpair", 0, 3, 10.0, 100.0, model_kw={old: 1}
        )


OLD = {"stim_type": "stim", "factor": "criterion", "max_I": "max_amp"}


@pytest.mark.parametrize("first", OLD)
@pytest.mark.parametrize("second", [None, *OLD])
def test_each_old_name_of_the_sweep_gets_its_hint_alone_or_with_another(
    first, second
):
    """After #515 too: its factor shares the function with stim_type, max_I."""
    now = {"stim": "EPSGpair", "n_points": 1, "node": 3}
    now |= {"criterion": 10.0, "max_amp": 100.0}
    given = {first: now[OLD[first]]}
    if second not in (None, first):
        given[second] = now[OLD[second]]
    rest = {k: v for k, v in now.items() if k not in map(OLD.get, given)}
    with pytest.raises(TypeError) as error:
        threshold.halving_threshold(**given, **rest)
    # Python names the first it meets: its hint, and never a bare refusal
    text = str(error.value)
    assert text.startswith(
        f"halving_threshold() got an unexpected keyword argument {first!r}. "
        f"{first}= was renamed in msoaxon 2.0; use {OLD[first]}= (see "
    ), text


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


def test_a_partial_of_run_in_batch_gives_the_new_keyword():
    run = {"stim": "EPSG", "start": 5.0, "stop": 6.0, "amp": 30.0, "t_end": 8.0}
    quantity = functools.partial(msoaxon.run, **run)
    (row,) = msoaxon.batch(quantity, [msoaxon.Two()], I=1)
    assert row["error"].startswith(
        "TypeError: msoaxon.run() got an unexpected keyword argument 'I'. "
        "I= was renamed in msoaxon 2.0; use amp= (see "
    )
    (row,) = msoaxon.batch(quantity, [msoaxon.Two()], bogus=1)
    assert row["error"].startswith(
        "TypeError: msoaxon.run() got an unexpected keyword argument 'bogus'. "
        "The keywords are: "
    )


def test_the_renamed_keywords_are_listed_with_what_replaces_them():
    for where in ("multi.mso_axon", "two.two_cpt"):
        assert _removed.KEYWORDS[where] == {
            "I": "use amp=",
            "stim_type": "use stim=",
        }
    # one mapping for the three: #515's factor and this branch's two
    assert _removed.KEYWORDS["threshold.halving_threshold"] == {
        "factor": "use criterion=",
        "stim_type": "use stim=",
        "max_I": "use max_amp=",
    }
