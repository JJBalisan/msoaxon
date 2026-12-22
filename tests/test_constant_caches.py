"""The membrane and stability caches follow the module constants (#321).

As the quiet prefix and the spike height do: an entry is keyed by the
constants its result was built with, and one built while a constant
changed is not kept.
"""

import sys

import numpy as np
import pytest

from msoaxon import (
    Multi,
    _common,
    _fast,
    _solve,
    _watch,
    constants,
    models,
    multi,
    two,
)

REBALANCED = {"soma_klt_scale": 0.8, "rebalance_rest": True}
CHANGES = [
    (multi, "V_NA", 74.0),
    (multi, "V_K", -85.0),
    (constants, "_P_TEMP", 0.5),
    (constants, "NA_H_SLOPE", 7.0),
]


@pytest.fixture
def fresh(monkeypatch):
    models._membrane.cache_clear()
    monkeypatch.setattr(multi, "_STABILITY", {})
    monkeypatch.setattr(two, "_STABILITY", {})
    yield
    models._membrane.cache_clear()


def counted(monkeypatch, module, name):
    calls = []
    real = getattr(module, name)

    def count(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(module, name, count)
    return calls


def membrane_of(cell):
    return models._resolve(cell)[3]["mem"]


def same(a, b):
    return multi._contents(a) == multi._contents(b)


@pytest.mark.parametrize(("module", "name", "value"), CHANGES)
def test_a_cell_gets_the_membrane_of_the_constants_now(
    unlocked, fresh, monkeypatch, module, name, value
):
    cell = Multi(membrane=REBALANCED)
    before = membrane_of(cell)
    with monkeypatch.context() as m:
        m.setattr(module, name, value)
        now = membrane_of(cell)
        assert same(now, multi._silent_membrane(-68.0, **REBALANCED))
        assert now is not before
    # the old entry is right again once the constant is back
    assert membrane_of(cell) is before


def numbers_of(module):
    for name, value in sorted(vars(module).items()):
        if _watch._CONSTANT.fullmatch(name) and type(value) in (int, float):
            yield name, value


@pytest.mark.parametrize("name", _watch.WATCHED[:3])
def test_the_key_holds_every_constant(monkeypatch, name):
    module = sys.modules[name]
    before = _watch.key()
    found = list(numbers_of(module))
    assert found
    for attr, value in found:
        # also the constants that are refused: the key holds them regardless
        with _watch.unlocked(), monkeypatch.context() as m:
            m.setattr(module, attr, value + 1)
            assert _watch.key() != before, attr
    assert _watch.key() == before


def test_the_key_holds_arrays_and_frozen_values(monkeypatch):
    before = _watch.key()
    changes = [
        (constants, "G_NA", constants.G_NA * 2),
        (constants, "GATE_FITS", constants.GATE_FITS._replace(kht_power=2)),
        (multi, "_AXON_LABELS", ("internode", "node", "x")),
        (multi, "LUMPED", multi.with_dendrites()),
        (_fast, "_GATING", {**_fast._GATING, "taum_a": 0.2}),
    ]
    for module, attr, value in changes:
        with _watch.unlocked(), monkeypatch.context() as m:
            m.setattr(module, attr, value)
            assert _watch.key() != before, attr
    assert _watch.key() == before


def test_a_cell_follows_the_axon_rest(unlocked, fresh, monkeypatch):
    knobs = {"rebalance_rest": True}
    cell = Multi(membrane=knobs)
    before = membrane_of(cell)
    monkeypatch.setattr(multi, "AXON_REST", -65.0)
    now = membrane_of(cell)
    assert same(now, multi._silent_membrane(-68.0, **knobs))
    assert not same(now, before)


def test_two_cpt_s_verdict_follows_its_na_slope(unlocked, fresh, monkeypatch):
    calls = counted(monkeypatch, two, "_leading_eigenvalue")
    P = two.get_params(-58.0, 3, 1, "active-full", gNa2=800.0)
    with pytest.warns(_common.UnstableRestWarning):  # stable at slope 2
        two._warn_if_unstable(P, 3, -58.0)
    monkeypatch.setattr(constants, "NA_H_SLOPE", 2.0)
    two._warn_if_unstable(P, 3, -58.0)
    assert len(calls) == 2


@pytest.mark.parametrize("change", [(multi, "V_H", -30.0), CHANGES[2]])
def test_a_verdict_is_reached_again_under_other_constants(
    fresh, monkeypatch, change
):
    calls = counted(monkeypatch, multi, "_instability")
    mem = multi._silent_membrane(-68.0, **REBALANCED)
    multi._unstable_rest(mem)
    multi._unstable_rest(mem)
    assert len(calls) == 1
    with monkeypatch.context() as m:
        m.setattr(*change)
        multi._unstable_rest(mem)
    assert len(calls) == 2
    multi._unstable_rest(mem)
    assert len(calls) == 2


def test_two_cpt_s_verdict_follows_the_constants(fresh, monkeypatch):
    calls = counted(monkeypatch, two, "_leading_eigenvalue")
    P = two.get_params(-68.0, 3, 1, "active-full")
    two._warn_if_unstable(P, 3, -68.0)
    two._warn_if_unstable(P, 3, -68.0)
    with monkeypatch.context() as m:
        m.setattr(constants, "_P_TEMP", 0.5)
        two._warn_if_unstable(P, 3, -68.0)
    assert len(calls) == 2


def changing(monkeypatch, module, name):
    """Makes module.name change a constant, as another thread would."""
    real = getattr(module, name)

    def then_change(*args, **kw):
        out = real(*args, **kw)
        monkeypatch.setattr(constants, "_P_TEMP", constants._P_TEMP * 1.5)
        return out

    monkeypatch.setattr(module, name, then_change)


def test_a_membrane_built_during_a_change_is_not_kept(fresh, monkeypatch):
    want = multi._silent_membrane(-68.0, **REBALANCED)
    cell = Multi(membrane=REBALANCED)
    with monkeypatch.context() as m:
        changing(m, multi, "_silent_membrane")
        assert same(membrane_of(cell), want)
    assert models._membrane.cache_info().currsize == 0


@pytest.mark.parametrize("model", ["multi", "two"])
def test_a_verdict_reached_during_a_change_is_not_kept(
    fresh, monkeypatch, model
):
    with monkeypatch.context() as m:
        if model == "multi":
            changing(m, multi, "_instability")
            multi._unstable_rest(multi._silent_membrane(-68.0, **REBALANCED))
        else:
            changing(m, two, "_leading_eigenvalue")
            two._warn_if_unstable(
                two.get_params(-68.0, 3, 1, "active-full"), 3, -68.0
            )
    assert not (multi if model == "multi" else two)._STABILITY


def test_the_default_cells_are_unchanged(fresh):
    """A cached membrane runs as a fresh one, to the bit."""
    args = ("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1)
    kw = models._resolve(Multi(membrane=REBALANCED))[3]
    assert models._resolve(Multi(membrane=REBALANCED))[3]["mem"] is kw["mem"]
    got = multi.mso_axon(*args, mem=kw["mem"])
    _solve.clear_quiet_cache()
    want = multi.mso_axon(
        *args, mem=multi._silent_membrane(-68.0, **REBALANCED)
    )
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)


def test_every_constant_is_digested():
    """Each name in capitals of the watched modules, or it is a cache."""
    listed = {f"{m}.{a}" for m, a, _ in _watch.constants()}
    for name in _watch.WATCHED:
        for attr, value in vars(sys.modules[name]).items():
            if not _watch._CONSTANT.fullmatch(attr):
                continue
            full = f"{name}.{attr}"
            assert (full in listed) != (full in _watch.CACHES), full
            if full in listed:
                _watch._named(name, attr, value)  # raises if it is not


@pytest.mark.parametrize(
    "value",
    [object(), np.ma.masked_array([1.0, 2.0], mask=[False, True])],
    ids=["object", "masked array"],
)
def test_a_constant_of_an_unknown_kind_is_an_error(
    unlocked, monkeypatch, value
):
    monkeypatch.setattr(multi, "_NEW_THING", value, raising=False)
    with pytest.raises(TypeError, match="msoaxon.multi._NEW_THING"):
        _watch.key()


@pytest.mark.parametrize(
    ("first", "then"),
    [
        (["internode", "node"], ["node"]),
        ({"internode", "node"}, {"node"}),
        ((["internode"], {"node": [1]}), (["internode"], {"node": [2]})),
        (np.array(["internode", "node"]), np.array(["node"])),
    ],
    ids=["list", "set", "nested", "array of str"],
)
def test_containers_count_in_the_key(unlocked, fresh, monkeypatch, first, then):
    monkeypatch.setattr(multi, "_AXON_LABELS", first)
    before = _watch.key()
    # at -65 mV the axon's rest differs from the soma's, so the labels count
    cell = Multi(v0=-65.0, membrane={"rebalance_rest": True})
    if isinstance(then, list):  # the review's case: the axon's rest moves
        cached = membrane_of(cell)
    monkeypatch.setattr(multi, "_AXON_LABELS", then)
    assert _watch.key() != before
    if isinstance(then, list):
        now = membrane_of(cell)
        assert not same(now, cached)
        assert same(now, multi._silent_membrane(-65.0, rebalance_rest=True))
