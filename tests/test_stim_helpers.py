"""The stimulus is `stim` in the helpers too, and in what a refusal says (#438).

threshold.sweep_setting, threshold.sweep_x and two.applied_current called
it `stim_type`, and four refusals said "stimType", MATLAB's name. A call by
position is unchanged; the old keyword raises an error that gives the new
one, however it is given; any other keyword a helper lacks gets Python's
own text.
"""

import functools
import inspect
import pathlib
import re

import pytest

import msoaxon
from msoaxon import _common, _removed, synaptic, threshold, two

S = _common.stimulus("step", 5.0, 10.0, 100.0, 12.0, synaptic.SynParams())
# name -> (the function, a call by position, where the stimulus is in it)
HELPERS = {
    "sweep_setting": (threshold.sweep_setting, ("ramp", 4, 0.04), 0),
    "sweep_x": (threshold.sweep_x, ("EPSGpair", 3, 0.1), 0),
    "applied_current": (two.applied_current, (7.0, -68.0, "step", S), 2),
}
EACH = pytest.mark.parametrize("name", HELPERS)


def by_name(name, stim="stim"):
    """The helper's call with every argument by name, the stimulus as stim."""
    fn, args, at = HELPERS[name]
    names = list(inspect.signature(fn).parameters)
    names[at] = stim
    return fn, dict(zip(names, args, strict=True))


def hint(name):
    return (
        f"{name}() got an unexpected keyword argument 'stim_type'. "
        "stim_type= was renamed in msoaxon 2.0; use stim= (see "
    )


@EACH
def test_the_stimulus_is_called_stim(name):
    fn, _, at = HELPERS[name]
    names = list(inspect.signature(fn).parameters)
    assert names[at] == "stim" and "stim_type" not in names


@EACH
def test_a_call_by_position_and_one_by_name_give_the_same(name):
    fn, args, _ = HELPERS[name]
    want = fn(*args)
    fn, named = by_name(name)
    assert repr(fn(**named)) == repr(want)


def test_the_calls_by_position_give_what_they_gave():
    """The values main gives for the same calls, written out."""
    stop, syn, x = threshold.sweep_setting("ramp", 4, 0.04)
    assert (stop, x, syn.sine_freq) == (
        5.4,
        None,
        synaptic.SynParams().sine_freq,
    )
    assert threshold.sweep_x("EPSGpair", 3, 0.1) == 0.2
    assert two.applied_current(7.0, -68.0, "step", S) == 100.0


@EACH
@pytest.mark.parametrize("how", ["keyword", "dict", "partial"])
def test_the_old_keyword_gives_the_new_one(name, how):
    fn, named = by_name(name, "stim_type")
    rest = {k: v for k, v in named.items() if k != "stim_type"}
    with pytest.raises(TypeError) as error:
        if how == "keyword":
            fn(stim_type=named["stim_type"], **rest)
        elif how == "dict":
            fn(**named)
        else:
            functools.partial(fn, stim_type=named["stim_type"])(**rest)
    assert str(error.value).startswith(hint(name)), str(error.value)
    assert "The keywords are: " in str(error.value)


@EACH
def test_another_keyword_a_helper_lacks_gets_pythons_own_text(name):
    fn, named = by_name(name)
    text = f"^{name}\\(\\) got an unexpected keyword argument 'bogus'$"
    with pytest.raises(TypeError, match=text):
        fn(**named, bogus=1)
    with pytest.raises(TypeError, match=text):
        functools.partial(fn, bogus=1)(**named)


def test_the_old_keyword_inside_a_quantity_of_batch_is_in_its_row():
    def quantity(cell):
        return threshold.sweep_x(stim_type="ramp", i=2)

    (row,) = msoaxon.batch(quantity, [msoaxon.Two()])
    assert row["error"].startswith("TypeError: " + hint("sweep_x"))


def test_the_helpers_old_keyword_is_listed():
    for where in ("threshold.sweep_setting", "threshold.sweep_x"):
        assert _removed.KEYWORDS[where] == {"stim_type": "use stim="}
    assert _removed.KEYWORDS["two.applied_current"] == {
        "stim_type": "use stim="
    }


# --- what a refusal calls the stimulus ---------------------------------------


def test_an_unknown_stimulus_is_called_stim():
    text = "^unknown stim 'bogus'"
    with pytest.raises(ValueError, match=text):
        two.applied_current(0.0, -68.0, "bogus", None)
    run = ("bogus", 5.0, 6.0, 30.0)
    for cell in (msoaxon.Two(), msoaxon.Multi()):
        with pytest.raises(ValueError, match=text):
            msoaxon.run(cell, *run, 8.0)
    with pytest.raises(ValueError, match=text):
        msoaxon.two_cpt(*run, 3, "active-full", 8.0, -68.0, 1)
    with pytest.raises(ValueError, match=text):
        msoaxon.mso_axon(*run, 3, "active-full", 8.0, -68.0, 1)


@pytest.mark.parametrize("stim", ["Synaptic", "SynapticPair", "bogus"])
def test_a_stimulus_the_sweep_lacks_is_called_stim(stim):
    text = f"^stim {stim!r} is not supported by the threshold search"
    with pytest.raises(ValueError, match=text):
        threshold.sweep_setting(stim, 1)
    for workers in (1, 2):  # and through the sweep itself
        with pytest.raises(ValueError, match=text):
            threshold.halving_threshold(
                stim, 2, 3, 10.0, 150.0, 40.0, workers=workers
            )


def test_a_stimulus_without_an_x_axis_is_called_stim():
    with pytest.raises(ValueError, match="^no x-axis for stim 'step'"):
        threshold.sweep_x("step", 1)


def test_no_message_of_the_package_says_stimtype():
    """Only the saved figures' key keeps MATLAB's name (plotting.py)."""
    found = {}
    for path in pathlib.Path(msoaxon.__file__).parent.glob("*.py"):
        lines = path.read_text(encoding="utf-8").splitlines()
        hits = [x.strip() for x in lines if re.search("stimType", x)]
        if hits:
            found[path.name] = hits
    assert list(found) == ["plotting.py"]
    assert all(
        'graph["stimType"]' in x or x.startswith("stimType, inputNode")
        for x in found["plotting.py"]
    ), found
