"""A cell's tol is refused the same whether a spike height is kept (#522).

The kept heights (coincidence._HEIGHTS) are looked up by the cell's
keywords. A Fraction or a Decimal that equals a float has the float's
hash, so a cell of a class of the caller's with such a tol found the
height of a plain cell and returned it, where the same call with nothing
kept is refused by the model's first run.
"""

import decimal
import fractions

import numpy as np
import pytest

from msoaxon import Event, Multi, Two, _checks, coincidence
from msoaxon.coincidence import Relative


class OwnTwo(Two):
    pass


class OwnMulti(Multi):
    pass


OWN = {"OwnTwo": OwnTwo, "OwnMulti": OwnMulti}
EXACT = {"Two": Two, "Multi": Multi}
KINDS = {**OWN, **EXACT}
NOT_PLAIN = {"a Fraction": fractions.Fraction, "a Decimal": decimal.Decimal}
CALLS = {
    "spike_criterion": lambda c: coincidence.spike_criterion(c, Relative(0.5)),
    "axon_spike_height": coincidence.axon_spike_height,
    # the height of the events' own source (_source_height), kept too
    "a reference source": lambda c: coincidence.coincident_threshold(
        c, events=[Event(5.0, 1, 1.0, (0.3, 1.0))], criterion=Relative(0.5)
    ),
}
# the function that refuses a tol: the model of a class of the caller's
# (as in 1.x up to there), the cell's own class for one of msoaxon's
REFUSES = {
    "OwnTwo": "two_cpt",
    "OwnMulti": "mso_axon",
    "Two": "Two",
    "Multi": "Multi",
}
EVERY = [
    (kind, how, call) for kind in KINDS for how in NOT_PLAIN for call in CALLS
]


@pytest.fixture(autouse=True)
def nothing_kept():
    coincidence._HEIGHTS.clear()
    yield
    coincidence._HEIGHTS.clear()


def changed(kind, how):
    cell = KINDS[kind]()
    object.__setattr__(cell, "tol", how(cell.tol))
    assert cell.tol == KINDS[kind]().tol
    assert hash(cell.tol) == hash(KINDS[kind]().tol)
    return cell


def refused(kind, how, call):
    with pytest.raises(_checks.NotPlainError) as caught:
        CALLS[call](changed(kind, NOT_PLAIN[how]))
    text = str(caught.value)
    assert text.startswith("tol must be a number, got ")
    assert text.endswith(f"(tol of {REFUSES[kind]}())")
    return text


@pytest.mark.parametrize(("kind", "how", "call"), EVERY)
def test_a_tol_that_is_no_plain_number_is_refused_with_nothing_kept(
    kind, how, call
):
    refused(kind, how, call)
    assert not coincidence._HEIGHTS


@pytest.mark.parametrize(("kind", "how", "call"), EVERY)
def test_it_is_refused_after_a_plain_cell_s_height_is_kept(kind, how, call):
    cold = refused(kind, how, call)
    plain = CALLS[call](KINDS[kind]())
    assert len(coincidence._HEIGHTS) == 1
    # the same refusal, to the letter, and the kept height is as it was
    assert refused(kind, how, call) == cold
    assert CALLS[call](KINDS[kind]()) == plain
    assert len(coincidence._HEIGHTS) == 1


@pytest.mark.parametrize(("kind", "how", "call"), EVERY)
def test_it_is_refused_when_the_plain_cell_came_first(kind, how, call):
    plain = CALLS[call](KINDS[kind]())
    warm = refused(kind, how, call)
    coincidence._HEIGHTS.clear()
    assert refused(kind, how, call) == warm
    assert CALLS[call](KINDS[kind]()) == plain


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("scalar", [np.float64, float])
def test_a_plain_tol_of_numpy_s_finds_the_kept_height(kind, scalar):
    # a NumPy float is a plain number: it runs, and with the float's key
    plain = coincidence.axon_spike_height(KINDS[kind]())
    assert len(coincidence._HEIGHTS) == 1
    cell = changed(kind, scalar)
    assert coincidence.axon_spike_height(cell) == plain
    assert coincidence.spike_criterion(cell, Relative(0.5)) == 0.5 * plain
    assert len(coincidence._HEIGHTS) == 1


@pytest.mark.parametrize("kind", OWN)
def test_a_plain_tol_of_numpy_s_runs_with_nothing_kept(kind):
    cell = changed(kind, np.float64)
    height = coincidence.axon_spike_height(cell)
    coincidence._HEIGHTS.clear()
    assert coincidence.axon_spike_height(KINDS[kind]()) == height
