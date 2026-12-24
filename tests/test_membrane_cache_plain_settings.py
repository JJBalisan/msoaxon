"""A membrane setting is refused the same whether a membrane is kept (#519).

A cell's membrane is kept between calls (models._membrane), looked up
by the cell's settings. A Fraction, a Decimal or True that equals a
float has the float's hash, so a Multi of a class of the caller's with
such a setting found the membrane of a plain cell and ran, where the
same call with nothing kept is refused by multi.membrane().
"""

import decimal
import fractions

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, coincidence, constants, models


class OwnMulti(Multi):
    pass


FIT = tuple(float(x) for x in constants.IH_TAU_DORSAL_BAUMANN_2013)
# (the plain settings, the same with a value that only equals it)
NOT_PLAIN = {
    "a Fraction for 1.0": (
        {"soma_klt_scale": 1.0},
        {"soma_klt_scale": fractions.Fraction(1)},
    ),
    "a Decimal for 1.0": (
        {"soma_klt_scale": 1.0},
        {"soma_klt_scale": decimal.Decimal(1)},
    ),
    "True for 1.0": ({"soma_klt_scale": 1.0}, {"soma_klt_scale": True}),
    "NumPy's True for 1.0": (
        {"soma_klt_scale": 1.0},
        {"soma_klt_scale": np.True_},
    ),
    "a Fraction for 2.0": (
        {"soma_klt_scale": 2.0},
        {"soma_klt_scale": fractions.Fraction(2)},
    ),
    "a Decimal for 2.0": (
        {"soma_klt_scale": 2.0},
        {"soma_klt_scale": decimal.Decimal(2)},
    ),
    "Fractions in a fit": (
        {"ih_tau_fit": FIT},
        {"ih_tau_fit": tuple(fractions.Fraction(x) for x in FIT)},
    ),
    "a Fraction, second of two": (
        {"ais_klt_scale": 1.0, "soma_klt_scale": 1.0},
        {"ais_klt_scale": 1.0, "soma_klt_scale": fractions.Fraction(1)},
    ),
}
PLAIN = {
    "NumPy's float for 1.0": (
        {"soma_klt_scale": 1.0},
        {"soma_klt_scale": np.float64(1.0)},
    ),
    "an int for 1.0": ({"soma_klt_scale": 1.0}, {"soma_klt_scale": 1}),
    "NumPy's int for 2.0": (
        {"soma_klt_scale": 2.0},
        {"soma_klt_scale": np.int64(2)},
    ),
}
CALLS = {
    "run": lambda c: msoaxon.run(c, "step", 0.2, 0.6, 50.0, 1.0),
    "axon_spike_height": coincidence.axon_spike_height,
}
EVERY = [(how, call) for how in NOT_PLAIN for call in CALLS]


def nothing_kept():
    models._membrane.cache_clear()
    coincidence._HEIGHTS.clear()


@pytest.fixture(autouse=True)
def cold():
    nothing_kept()
    yield
    nothing_kept()


def same(got, want):
    if isinstance(want, tuple):
        return all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))
    return got == want


def refused(how, call):
    """The class and the text of the refusal of the call."""
    cell = OwnMulti(membrane=NOT_PLAIN[how][1])
    with pytest.raises(TypeError) as caught:
        CALLS[call](cell)
    assert " must be a number" in str(caught.value)
    return type(caught.value), str(caught.value)


@pytest.mark.parametrize(("how", "call"), EVERY)
def test_a_setting_that_is_no_plain_number_is_refused_with_nothing_kept(
    how, call
):
    refused(how, call)
    assert models._membrane.cache_info().currsize == 0


@pytest.mark.parametrize(("how", "call"), EVERY)
def test_it_is_refused_after_a_plain_cell_s_membrane_is_kept(how, call):
    cold = refused(how, call)
    plain = CALLS[call](OwnMulti(membrane=NOT_PLAIN[how][0]))
    assert models._membrane.cache_info().currsize == 1
    # the same refusal, to the letter, and the plain cell is as it was
    assert refused(how, call) == cold
    assert same(CALLS[call](OwnMulti(membrane=NOT_PLAIN[how][0])), plain)
    assert models._membrane.cache_info().currsize == 1


@pytest.mark.parametrize(("how", "call"), EVERY)
def test_it_is_refused_when_the_plain_cell_came_first(how, call):
    plain = CALLS[call](OwnMulti(membrane=NOT_PLAIN[how][0]))
    warm = refused(how, call)
    nothing_kept()
    assert refused(how, call) == warm
    assert same(CALLS[call](OwnMulti(membrane=NOT_PLAIN[how][0])), plain)


@pytest.mark.parametrize("how", NOT_PLAIN)
def test_a_multi_itself_refuses_it_when_it_is_made(how):
    with pytest.raises(TypeError, match=r"of Multi\(\)\)"):
        Multi(membrane=NOT_PLAIN[how][1])


@pytest.mark.parametrize("kind", [OwnMulti, Multi])
@pytest.mark.parametrize("how", PLAIN)
@pytest.mark.parametrize("first", ["the float", "the other"])
def test_a_plain_setting_of_another_type_runs_to_the_same(kind, how, first):
    usual, other = (kind(membrane=settings) for settings in PLAIN[how])
    cells = (usual, other) if first == "the float" else (other, usual)
    for call in CALLS.values():
        nothing_kept()
        alone = call(usual)
        nothing_kept()
        assert same(call(cells[0]), alone)
        assert same(call(cells[1]), alone)
