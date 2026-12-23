"""A cell's settings are its own: nothing outside can change them later."""

import collections
import copy
import dataclasses
import enum
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, constants as C, multi, somatic

FIT = (79.0, 417.0, -61.5, 800.0)
CURVE = (-80.0, 10.0)
GATE = C.IH_TWO_GATE_KHURANA_2011


def test_a_finished_row_keeps_its_settings():
    fit = list(FIT)
    cell = Two(params={"ih_tau_fit": fit})
    row = msoaxon.batch(somatic.rheobase_current, [cell], workers=1)[0]
    assert row["error"] is None
    fit[0] = 300.0
    assert row["params"] == (("ih_tau_fit", FIT),)
    again = somatic.rheobase_current(Two(params=row["params"]))
    assert again == row["value"]


@pytest.mark.parametrize(
    "given",
    [
        list(FIT),
        np.array(FIT),
        np.array(FIT, dtype=np.float32),
    ],
    ids=["list", "array", "float32"],
)
def test_a_sequence_is_a_tuple(given):
    cell = Two(params={"ih_tau_fit": given})
    want = Two(params={"ih_tau_fit": FIT})
    given[0] = 300.0
    assert cell == want
    assert hash(cell) == hash(want)
    assert repr(cell) == repr(want)
    assert pickle.dumps(cell) == pickle.dumps(want)
    assert copy.deepcopy(cell) == want


@pytest.mark.parametrize(
    "given",
    [np.array(FIT, dtype=object), collections.deque(FIT), iter(FIT)],
    ids=["objects", "deque", "iterator"],
)
def test_only_a_list_a_tuple_or_an_array_of_numbers_is_taken(given):
    """Each was read into a tuple before #431."""
    with pytest.raises(TypeError, match="^ih_tau_fit must be .* is not taken"):
        Two(params={"ih_tau_fit": given})


@pytest.mark.parametrize(
    ("cls", "field"), [(Two, "params"), (Multi, "membrane")]
)
def test_nested_sequences_are_tuples(cls, field):
    inner = list(GATE.fast)
    cell = cls(**{field: {"ih_two_gate": [GATE.fast_share, inner, GATE.slow]}})
    named = cls(**{field: {"ih_two_gate": GATE._replace(fast=inner)}})
    inner[0] = 1.0
    want = cls(**{field: {"ih_two_gate": GATE}})
    assert cell == named == want
    assert hash(cell) == hash(named) == hash(want)
    kept = dict(getattr(named, field))["ih_two_gate"]
    assert isinstance(kept, C.TwoGateH)
    assert type(kept.fast) is tuple


@pytest.mark.parametrize("given", [list(CURVE), np.array(CURVE)])
def test_a_membrane_takes_a_list_or_an_array(given):
    cell = Multi(membrane={"ih_axon_curve": given})
    want = Multi(membrane={"ih_axon_curve": CURVE})
    assert cell == want
    got = msoaxon.models._resolve(cell).kw["mem"]
    built = msoaxon.models._resolve(want).kw["mem"]
    assert multi._contents(got) == multi._contents(built)


@pytest.mark.parametrize("cls", [Two, Multi])
def test_a_0d_array_is_the_number_it_holds(cls):
    v0, tol = np.array(-65.0), np.array(1e-7)
    cell = cls(v0=v0, tol=tol)
    v0[...] = -60.0
    tol[...] = 1.0
    assert cell == cls(v0=-65.0, tol=1e-7)
    assert hash(cell) == hash(cls(v0=-65.0, tol=1e-7))
    scale = np.array(56.4)
    cell = Two(params={"gC": scale})
    scale[...] = 1.0
    assert cell == Two(params={"gC": 56.4})


class _Number:
    """An object with a value of its own, equal only to itself."""

    def __float__(self) -> float:
        return 1.0


@pytest.mark.parametrize(
    "value",
    [set(FIT), dict.fromkeys(FIT), [79.0, {1.0}], _Number()],
    ids=["set", "dict", "nested", "object"],
)
@pytest.mark.parametrize(
    ("cls", "field"), [(Two, "params"), (Multi, "membrane")]
)
def test_what_can_change_is_refused(cls, field, value):
    with pytest.raises(TypeError, match="^ih_two_gate must be a number.* got"):
        cls(**{field: {"ih_two_gate": value}})


@pytest.mark.parametrize("given", [56.4, [79.0, 417.0, -61.5, 800.0]])
def test_a_masked_value_is_refused(given):
    """And since #431 a masked array with nothing masked, too."""
    mask = np.ones(np.shape(given), bool)
    told = "MaskedArray is not taken"
    with pytest.raises(TypeError, match="^gC must be a plain array.*" + told):
        Two(params={"gC": np.ma.array(given, mask=mask)})
    with pytest.raises(TypeError, match="^ih_tau_fit must be.*" + told):
        Two(params={"ih_tau_fit": np.ma.array(FIT, mask=[False] * 4)})


@pytest.mark.parametrize("cls", [Two, Multi])
@pytest.mark.parametrize("field", ["v0", "tol", "node"])
def test_a_masked_field_is_refused(cls, field):
    with pytest.raises(ValueError, match="masked|must be"):
        cls(**{field: np.ma.array(3.0, mask=True)})


def test_numpys_numbers_are_pythons():
    """np.float32(79.1) equals 79.1, but is another number with its digits."""
    items = [np.float32(79.1), np.int16(417), np.longdouble(-61.5), 800.0]
    kept = dict(Two(params={"ih_tau_fit": items}).params)["ih_tau_fit"]
    assert [type(k) for k in kept] == [float, int, float, float]
    assert kept[0] == float(np.float32(79.1)) != 79.1
    single = dict(Two(params={"gC": np.float32(56.4)}).params)["gC"]
    assert type(single) is float


def test_an_object_that_can_change_is_refused_with_a_hash_too():
    @dataclasses.dataclass(unsafe_hash=True)
    class Number:
        x: float

        def __float__(self) -> float:
            return self.x

    with pytest.raises(ValueError, match="ih_tau_fit must be a number"):
        Two(params={"ih_tau_fit": [Number(79.0), 417.0, -61.5, 800.0]})


def test_a_number_of_a_class_that_can_change_is_refused():
    """It was kept as its value before #431."""

    class Number(float):
        def __init__(self, x: float) -> None:
            self.x = x

        def __float__(self) -> float:
            return self.x

        def __hash__(self) -> int:
            return hash(self.x)

    with pytest.raises(
        TypeError,
        match="^ih_tau_fit must be a number, got a test_cell_settings.Number ",
    ):
        Two(params={"ih_tau_fit": [Number(79.0), 417.0, -61.5, 800.0]})


def test_settings_that_cannot_change_are_kept_as_given():
    params = {"gC": np.float64(56.4), "ih_two_gate": GATE, "ih_tau_fit": FIT}
    kept = dict(Two(params=params).params)
    assert all(kept[name] is value for name, value in params.items())
    cell = Two(params=params)
    assert dataclasses.replace(cell, v0=-60.0).params == cell.params


def test_a_cells_morphology_cannot_be_changed():
    cell = Multi(morph=multi.with_dendrites(n_seg=2))
    before = hash(cell)
    for name, value in vars(cell.morph).items():
        if isinstance(value, np.ndarray):
            with pytest.raises(ValueError, match="read-only"):
                value[...] = 0
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(cell.morph, name, value)
    assert hash(cell) == before


def test_a_text_class_is_kept_as_the_value_it_holds():
    """Not as what its own conversion says: str() of Mode.CHORD is its name.

    A number of a class of the caller's is refused since #431.
    """

    class Mode(str, enum.Enum):  # noqa: UP042  (StrEnum's str() is the value)
        CHORD = "chord"

    class Odd(float):
        def __float__(self) -> float:
            return 0.0

    kept = Two(params={"klt_to_leak": Mode.CHORD})
    assert kept == Two(params={"klt_to_leak": "chord"})
    assert type(dict(kept.params)["klt_to_leak"]) is str
    with pytest.raises(
        TypeError,
        match="^gNa2 must be a number, got a test_cell_settings.Odd object",
    ):
        Two(params={"gNa2": Odd(100.0)})
