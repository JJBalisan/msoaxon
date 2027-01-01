"""Statements that no test ran, and that a user can reach (#440)."""

import numpy as np
import pytest

from msoaxon import Multi, Two, _watch, constants, models, resonance, spiking


def test_a_constant_kht_time_constant_follows_the_rate_factor():
    # tau in place of Rothman and Manis's fit: the same at every voltage
    assert constants.taup(-60.0, 1.0, 3.0) == 3.0
    assert constants.taup(-20.0, 2.0, 3.0) == 1.5
    fit = constants.taup(np.array([-60.0, -20.0]))  # tau 0: the fit
    assert fit[0] != fit[1]
    assert constants.taup(-60.0, 2.0) == pytest.approx(fit[0] / 2)


@pytest.mark.parametrize("settle", [0.0, -5.0, float("nan")])
def test_soma_impedance_refuses_a_settle_that_is_not_above_0(settle):
    with pytest.raises(ValueError, match="settle must be > 0"):
        resonance.soma_impedance(Two(), 200.0, settle=settle)


@pytest.mark.parametrize("values", [[["a", "b"]], [[{}, 2]], [[1.0, "x"]]])
def test_spiking_refuses_what_is_not_numbers(values):
    # (#431: text among numbers is refused by the rule for plain numbers,
    # in its words: "x must be a number, ...". Still a ValueError, still
    # about x)
    with pytest.raises(ValueError, match="x must be a number"):
        spiking.spiking(values, 30.0, "two")


def test_the_kind_of_a_cell():
    assert models._kind(Multi()) == "multi"
    assert models._kind(Two()) == "two"
    with pytest.raises(
        TypeError, match="cell must be a Multi, a Two or a Cell"
    ):
        models._kind("two")


def test_a_numpy_truth_value_is_printed_as_python_s():
    assert models._scalar(np.bool_(True)) == "True"
    assert models._scalar(np.bool_(False)) == "False"


def test_constants_of_bytes_numpy_scalars_and_objects_have_a_plain_form():
    # what the caches' key is made of (_watch.key)
    assert _watch._plain(b"ab") == b"ab"
    plain = _watch._plain(np.float32(2.5))
    assert plain == 2.5 and type(plain) is float
    objects = np.empty(2, dtype=object)
    objects[:] = [1, "a"]
    assert _watch._plain(objects) == ("objects", (2,), _watch._plain([1, "a"]))
    assert _watch._plain(objects) != _watch._plain(objects[::-1].copy())
