"""A membrane setting is refused the same whether a membrane is kept (#519).

A cell's membrane is kept between calls (models._membrane), looked up
by the cell's settings. A Fraction, a Decimal or True that equals a
float has the float's hash, so a Multi of a class of the caller's with
such a setting found the membrane of a plain cell and ran, where the
same call with nothing kept is refused by multi.membrane().
"""

import collections
import decimal
import fractions

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, coincidence, constants, models, multi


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


# --- the review of #524: with a membrane kept as with none, whatever it is --
# A kept membrane is asked for only when every name and value of the
# settings is of an exact plain kind. Anything else is built as with
# nothing kept, so it ends as that does: refused, or run. These are the
# kinds that the first fix let through or changed.


class Changing(OwnMulti):
    """Its membrane is a Fraction's on three readings, a float's after."""

    def __getattribute__(self, name):
        if name == "membrane":
            read = vars(self).get("reads", 0) + 1
            vars(self)["reads"] = read
            if read >= 4:
                return (("soma_klt_scale", 1.0),)
        return super().__getattribute__(name)


class Fit(tuple):
    """A fit that cannot be iterated a third time."""

    __slots__ = ()
    looks = [0]

    def __iter__(self):
        self.looks[0] += 1
        if self.looks[0] > 2:
            raise RuntimeError("third iteration")
        return super().__iter__()


class Plain(tuple):
    __slots__ = ()


class NoHash(type):
    __hash__ = None


class Name(str, metaclass=NoHash):
    __slots__ = ()


Pair = collections.namedtuple("Pair", "mid slope")
KHURANA = constants.IH_TWO_GATE_KHURANA_2011
VALUES = (79.0, 417.0, -61.5, 800.0)


def changing():
    cell = Changing(membrane={"soma_klt_scale": fractions.Fraction(1)})
    vars(cell)["reads"] = 0
    return cell


def raising():
    Fit.looks[0] = 0
    return OwnMulti(
        membrane={
            "ih_tau_fit": Fit(VALUES),
            "ais_klt_scale": decimal.Decimal(1),
        }
    )


# what makes the cell, the plain settings whose membrane is kept before
# it, and how the call ends: the argument that the refusal names, or None
# for a call that runs
REVIEW = {
    "a named tuple for a curve": (
        lambda: OwnMulti(membrane={"ih_axon_curve": Pair(-70.0, 10.0)}),
        {"ih_axon_curve": (-70.0, 10.0)},
        "ih_axon_curve",
    ),
    "a tuple of a class of the caller's for a fit": (
        lambda: OwnMulti(membrane={"ih_tau_fit": Plain(VALUES)}),
        {"ih_tau_fit": VALUES},
        "ih_tau_fit",
    ),
    "a named tuple inside the two gates": (
        lambda: OwnMulti(
            membrane={"ih_two_gate": KHURANA._replace(fast=Plain(KHURANA.fast))}
        ),
        {"ih_two_gate": KHURANA},
        "ih_two_gate",
    ),
    "a Fraction inside the two gates": (
        lambda: OwnMulti(
            membrane={
                "ih_two_gate": KHURANA._replace(
                    fast_share=fractions.Fraction(KHURANA.fast_share)
                )
            }
        ),
        {"ih_two_gate": KHURANA},
        "ih_two_gate",
    ),
    "a membrane that reads otherwise the fourth time": (
        changing,
        {"soma_klt_scale": 1.0},
        "soma_klt_scale",
    ),
    "a fit that raises when it is iterated again": (
        raising,
        {"ih_tau_fit": VALUES, "ais_klt_scale": 1.0},
        "ais_klt_scale",
    ),
    "a name of a class that cannot be hashed, a Multi": (
        lambda: Multi(membrane={Name("soma_klt_scale"): 1.0}),
        {"soma_klt_scale": 1.0},
        None,
    ),
    "a name of a class that cannot be hashed": (
        lambda: OwnMulti(membrane={Name("soma_klt_scale"): 1.0}),
        {"soma_klt_scale": 1.0},
        None,
    ),
}


def step(cell):
    return msoaxon.run(cell, "step", 0.2, 0.6, 50.0, 1.0)


def ending(make):
    """How a step of the cell ends: the error, or the trace's bytes."""
    try:
        cell = make()
        t, x = step(cell)
    except Exception as error:  # noqa: BLE001  (an outcome to compare)
        return type(error), str(error)
    return t.tobytes(), x.tobytes()


@pytest.mark.parametrize("how", REVIEW)
def test_a_call_ends_with_a_membrane_kept_as_with_none(how):
    make, settings, names = REVIEW[how]
    cold = ending(make)
    plain = ending(lambda: Multi(membrane=settings))
    if names is None:
        assert cold == plain  # it runs, to the plain cell's trace
    else:
        assert issubclass(cold[0], TypeError), cold
        assert names in cold[1]
    nothing_kept()
    for kind in (Multi, OwnMulti):
        assert ending(lambda kind=kind: kind(membrane=settings)) == plain
    kept = models._membrane.cache_info().currsize
    assert kept == 1
    assert ending(make) == cold
    assert ending(make) == cold
    # and nothing was kept for it, or dropped
    assert models._membrane.cache_info().currsize == kept
    assert ending(lambda: Multi(membrane=settings)) == plain
    nothing_kept()
    assert ending(make) == cold


@pytest.fixture
def built(monkeypatch):
    """How often a membrane was built."""
    calls = []
    build = multi._silent_membrane

    def counted(*args, **kw):
        calls.append(kw)
        return build(*args, **kw)

    monkeypatch.setattr(multi, "_silent_membrane", counted)
    return calls


EXACT = {
    "a float": {"soma_klt_scale": 2.0},
    "an int": {"soma_klt_scale": 2},
    "NumPy's float": {"soma_klt_scale": np.float64(2.0)},
    "a fit": {"ih_tau_fit": VALUES},
    "a list for a fit": {"ih_tau_fit": list(VALUES)},
    "the two gates": {"ih_two_gate": KHURANA},
    "a flag and text": {"rebalance_rest": True, "klt_to_leak": None},
}


@pytest.mark.parametrize("kind", [OwnMulti, Multi])
@pytest.mark.parametrize("how", EXACT)
def test_plain_settings_find_the_kept_membrane(kind, how, built):
    for _ in range(3):
        step(kind(membrane=EXACT[how]))
    assert len(built) == 1
    assert models._membrane.cache_info().currsize == 1


@pytest.mark.parametrize("kind", [OwnMulti, Multi])
def test_equal_plain_numbers_share_a_kept_membrane_as_before(kind, built):
    # an int and NumPy's float find the float's, as they did
    for how in ("a float", "an int", "NumPy's float"):
        step(kind(membrane=EXACT[how]))
    assert len(built) == 1


@pytest.mark.parametrize(
    "how", [how for how in REVIEW if REVIEW[how][2] is None]
)
def test_what_is_not_plain_and_runs_is_built_each_time(how, built):
    make = REVIEW[how][0]
    for _ in range(3):
        step(make())
    assert len(built) == 3
    assert models._membrane.cache_info().currsize == 0
