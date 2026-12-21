"""The membrane and stability caches follow the module constants (#321).

As the quiet prefix and the spike height do: an entry is keyed by the
constants its result was built with, and one built while a constant
changed is not kept.
"""

import numpy as np
import pytest

from msoaxon import Multi, _fast, constants, models, multi, two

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
    return models._args(cell)[3]["mem"]


def same(a, b):
    return multi._contents(a) == multi._contents(b)


@pytest.mark.parametrize(("module", "name", "value"), CHANGES)
def test_a_cell_gets_the_membrane_of_the_constants_now(
    fresh, monkeypatch, module, name, value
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


def test_the_constants_name_what_membrane_reads(monkeypatch):
    before = multi._constants()
    for module, name, value in [*CHANGES, (constants, "E_H", -30.0)]:
        with monkeypatch.context() as m:
            m.setattr(module, name, value)
            assert multi._constants() != before
    assert multi._constants() == before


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


def test_the_default_cells_are_unchanged():
    gating = tuple(_fast._gating().items())
    assert multi._constants()[: len(gating)] == gating
    a = multi.mso_axon("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1)
    kw = models._args(Multi(membrane=REBALANCED))[3]
    b = multi.mso_axon(
        "EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1, mem=kw["mem"]
    )
    assert np.isfinite(a[1]).all() and np.isfinite(b[1]).all()
