"""The arguments that 2.0.0 renamed in the old entry points (#438, group C).

`I` is `amp` and `stim_type` is `stim` in multi.mso_axon and two.two_cpt, as
in msoaxon.run; threshold.halving_threshold takes `stim` and `max_amp`. A
call by position is what it was, the new keyword gives the same, and the
old keyword is refused with the new one in the error.
"""

import inspect
import re

import numpy as np
import pytest

import msoaxon
from msoaxon import _removed, multi, threshold, two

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
    return re.escape(f"{old}= was removed in msoaxon 2.0; use {new} (see ")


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
        factor=SWEEP[3],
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
        "factor": SWEEP[3],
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
        f"{old}= was removed in msoaxon 2.0; use {new} (see "
    )


@pytest.mark.parametrize(("old", "new"), [("I", "amp"), ("stim_type", "stim")])
def test_model_kw_of_the_sweep_gives_the_new_keyword_for_an_old_one(old, new):
    with pytest.raises(TypeError, match=gone(old, new)):
        threshold.halving_threshold(
            "EPSGpair", 1, 3, 10.0, 100.0, model_kw={old: 1}
        )


def test_model_kw_cannot_give_the_amplitude_the_sweep_sets():
    """As main said it, when the dispatch layer called the amplitude I."""
    text = (
        r"^msoaxon.run\(\) got an unexpected keyword argument 'amp'. "
        "The keywords are: "
    )
    with pytest.raises(TypeError, match=text):
        threshold.halving_threshold(
            "EPSGpair", 1, 3, 10.0, 100.0, model_kw={"amp": 1}
        )


@pytest.mark.parametrize("name", ["stim", "start", "stop"])
def test_model_kw_with_another_argument_of_the_run_says_what_it_said(name):
    text = f"^_simulate\\(\\) got multiple values for argument {name!r}$"
    with pytest.raises(TypeError, match=text):
        threshold.halving_threshold(
            "EPSGpair", 1, 3, 10.0, 100.0, model_kw={name: 1}
        )


def test_the_renamed_keywords_are_listed_with_what_replaces_them():
    for where in ("multi.mso_axon", "two.two_cpt"):
        assert _removed.KEYWORDS[where] == {
            "I": "use amp",
            "stim_type": "use stim",
        }
    sweep = _removed.KEYWORDS["threshold.halving_threshold"]
    assert sweep["stim_type"] == "use stim"
    assert sweep["max_I"] == "use max_amp"
