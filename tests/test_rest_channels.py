"""The unstable-rest warning judges the channels a run uses (A23).

A run with another model_type than active-full holds the other gates at
their rest, so its rest is stable or not by the block of the Jacobian that
evolves: V, the active gates, the M gate u with w and the slow h gate b
with a. The warning judged every gate evolving whatever the model_type.
"""

import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import constants as C, models, multi

MINUS_58 = {"rebalance_rest": True, "axon_rest": -58.0}
MINUS_60 = {"rebalance_rest": True, "axon_rest": -60.6}


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(multi, "_STABILITY", {})
    models._membrane.cache_clear()
    yield
    models._membrane.cache_clear()


def unstable_warnings(cell):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        msoaxon.run(cell, "step", 5.0, 6.0, 0.0, 6.0)
    return [
        str(w.message)
        for w in seen
        if w.category is msoaxon.UnstableRestWarning
    ]


def test_a_passive_run_at_an_unstable_full_rest_does_not_warn():
    # leading eigenvalue +1.088 /ms with every gate, -4.786 with V alone
    full = models.Multi(v0=-58.0, membrane=MINUS_58)
    passive = models.Multi(v0=-58.0, membrane=MINUS_58, model_type="passive")
    (message,) = unstable_warnings(full)
    assert "+1.088 +/- 2.250j /ms" in message
    assert unstable_warnings(passive) == []


def test_a_sodium_only_run_at_a_stable_full_rest_warns():
    # every gate: -0.00281 /ms; m and h alone: +0.0961, and a 1e-5 pA kick
    # for 1 ms gives a 44 mV spike in 500 ms
    full = models.Multi(v0=-60.0, membrane=MINUS_60)
    sodium = models.Multi(
        v0=-60.0, membrane=MINUS_60, model_type="active-sodium"
    )
    assert unstable_warnings(full) == []
    (message,) = unstable_warnings(sodium)
    assert "with the channels of active-sodium" in message
    assert "+0.096 +/- 0.547j /ms" in message


def test_the_message_says_a_disturbance_can_grow():
    (message,) = unstable_warnings(models.Multi(v0=-58.0, membrane=MINUS_58))
    assert "will fire" not in message
    assert "A small disturbance can grow away from it" in message
    assert "with the channels of active-full" in message


def test_the_builder_judges_every_gate():
    with pytest.warns(msoaxon.UnstableRestWarning) as seen:
        multi.membrane(-58.0, **MINUS_58)
    assert "active-full" in str(seen[0].message)
    assert "+1.088 +/- 2.250j /ms" in str(seen[0].message)


def test_active_full_takes_the_whole_jacobian():
    mem = multi._silent_membrane(-58.0, **MINUS_58)
    J, _ = multi.rest_jacobian(mem)
    lead = np.linalg.eigvals(J).real.max()
    message = multi._instability(mem, -58.0, multi.ALL_GATES)
    assert f"{lead:+.3f}" in message
    assert multi._evolving(mem, multi.ALL_GATES).tolist() == list(
        range(J.shape[0])
    )


def test_the_m_gate_goes_with_w_and_the_slow_h_gate_with_a():
    mem = multi._silent_membrane(
        -68.0,
        soma_m_density=1.0,
        ih_two_gate=C.IH_TWO_GATE_KHURANA_2011,
        rebalance_rest=True,
    )
    n = mem.morph.n
    assert mem.blocks == 9  # V, m, h, p, w, z, a, u, b

    def blocks(model_type):
        gates = tuple(bool(g) for g in multi.ACTIVE_GATES[model_type])
        keep = multi._evolving(mem, gates)
        return sorted({int(i) // n for i in keep})

    assert blocks("active-full") == list(range(9))
    assert blocks("passive") == [0]
    assert blocks("active-sodium") == [0, 1, 2]
    assert blocks("active-KLT") == [0, 4, 5, 7]
    assert blocks("active-H") == [0, 6, 8]
    assert blocks("active-KLT+H") == [0, 4, 5, 6, 7, 8]
    assert blocks("active-KHT") == [0, 3]


def test_the_verdict_is_kept_for_each_channel_set(monkeypatch):
    solved = []
    real = multi._instability
    monkeypatch.setattr(
        multi,
        "_instability",
        lambda *args: solved.append(args[2]) or real(*args),
    )
    mem = multi._silent_membrane(-58.0, **MINUS_58)
    sodium = tuple(bool(g) for g in multi.ACTIVE_GATES["active-sodium"])
    for active in (multi.ALL_GATES, sodium, multi.ALL_GATES, sodium):
        multi._unstable_rest(mem, active)
    assert solved == [multi.ALL_GATES, sodium]
