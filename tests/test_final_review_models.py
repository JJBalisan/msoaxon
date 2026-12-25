"""Three refusals that the review before 2.0.0rc1 found wrong.

An infinite tol was refused at the first use and not where the cell is
written; a Multi listed a model type that it refuses; and the refusal of a
rebound preset constant told the user to do what is refused too.
"""

import math
import re

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _common, _watch, constants, multi, two

KINDS = {"Multi": Multi, "Two": Two}
INFINITE = [
    math.inf,
    np.float64(math.inf),
    np.float32(math.inf),
    np.longdouble("inf"),
]
PRESETS = sorted(k for k, kind in _watch.REFUSED.items() if kind == "preset")
MODULES = {"constants": constants, "multi": multi, "two": two}


def step(cell):
    return msoaxon.run(cell, "step", 0.2, 0.6, 50.0, 1.0)


def refusal(call, error=ValueError):
    with pytest.raises(error) as caught:
        call()
    assert type(caught.value) is error
    return str(caught.value)


# --- an infinite tol --------------------------------------------------------


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("tol", INFINITE, ids=repr)
def test_an_infinite_tol_is_refused_at_build_as_at_use(name, tol):
    want = f"tol must be finite, got {tol!r} (tol of "
    assert refusal(lambda: KINDS[name](tol=tol)) == f"{want}{name}())"
    cell = KINDS[name]()
    object.__setattr__(cell, "tol", tol)
    assert refusal(lambda: step(cell)) == f"{want}msoaxon.run())"


@pytest.mark.parametrize("name", KINDS)
def test_the_largest_tol_is_made(name):
    assert KINDS[name](tol=1e308).tol == 1e308


@pytest.mark.parametrize("name", KINDS)
@pytest.mark.parametrize("field", ["tol", "v0", "node", "model_type"])
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan], ids=repr)
def test_no_field_takes_inf_or_nan_at_build(name, field, value):
    text = refusal(lambda: KINDS[name](**{field: value}))
    assert text.endswith(f"({field} of {name}())")


# --- the model types that each model takes ----------------------------------


def listed(text):
    found = re.search(r"expected one of \((.*?)\)", text)
    return re.findall(r"'([^']*)'", found[1])


@pytest.mark.parametrize("name", KINDS)
def test_a_cell_lists_the_model_types_it_takes_and_no_other(name):
    names = listed(refusal(lambda: KINDS[name](model_type="nope")))
    assert len(names) == len(set(names))
    for kind in _common.MODEL_TYPES:
        if kind in names:
            assert step(KINDS[name](model_type=kind))[0].size
        else:
            refusal(lambda kind=kind: KINDS[name](model_type=kind))
    assert set(names) == set(
        multi.ACTIVE_GATES if name == "Multi" else _common.MODEL_TYPES
    )


def mso_axon(model_type, node=3):
    return multi.mso_axon(
        "step", 0.2, 0.6, 50.0, node, model_type, 1.0, -68.0, 1
    )


def test_mso_axon_lists_what_a_multi_lists():
    text = refusal(lambda: mso_axon("nope"))
    assert set(listed(text)) == set(multi.ACTIVE_GATES)
    built = refusal(lambda: Multi(model_type="nope"))
    assert built == f"{text} (model_type of Multi())"


def test_the_two_s_spelling_given_to_a_multi_gets_the_multi_s():
    text = refusal(lambda: mso_axon("Active-sodium"))
    assert text == (
        "unknown model type 'Active-sodium'; did you mean 'active-sodium'?"
    )
    built = refusal(lambda: Multi(model_type="Active-sodium"))
    assert built == f"{text} (model_type of Multi())"
    assert step(Multi(model_type="active-sodium"))[0].size
    # what else is wrong with the call is still said first
    assert "node must be" in refusal(lambda: mso_axon("Active-sodium", 99))


# --- a preset's constants ---------------------------------------------------


def advised(full):
    """What a rebinding of the constant says, and the calls it shows."""
    module, name = full.split(".")
    value = object()
    text = refusal(
        lambda: setattr(MODULES[module], name, value), AttributeError
    )
    return text, re.findall(r"`((?:Multi|Two)\(.*?\))`", text)


@pytest.mark.parametrize("full", PRESETS)
def test_a_preset_s_constant_advises_only_what_works(full):
    text, calls = advised(full)
    assert "rebind the preset" not in text
    assert len(calls) == 2
    for code in calls:
        cell = eval(  # noqa: S307  (the message's own code)
            code, {"Multi": Multi, "Two": Two, "multi": multi, "two": two}
        )
        own = dict(cell.membrane if type(cell) is Multi else cell.params)
        preset = (multi if type(cell) is Multi else two).KHURANA_2011_H
        assert own["ih_vhalf"] != preset["ih_vhalf"]
        assert step(cell)[0].size


@pytest.mark.parametrize("full", PRESETS)
def test_every_setting_of_a_preset_s_constant_can_be_given(full):
    # what the text says of the settings holds for each such constant
    module, name = full.split(".")
    value = getattr(MODULES[module], name)
    parts = value if type(value) is tuple else ()
    ran = 0
    for home, make in (
        (multi, lambda own: Multi(membrane=own)),
        (two, lambda own: Two(params=own)),
    ):
        own = {
            key: held
            for preset in vars(home).values()
            if type(preset) is dict
            for key, held in preset.items()
            if type(key) is str
            and (held is value or any(held is part for part in parts))
        }
        if own:
            assert step(make(own))[0].size
            ran += 1
    assert ran
