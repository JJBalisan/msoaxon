"""A run may not settle while a voltage is at -50 mV or above (#293).

After a strong step a 45-compartment cell with Na but no KLT stays depolarised.
Axon - soma falls for a moment, with every voltage falling, and then climbs to
a second peak milliseconds later. The stop missed it, and the search gave inf.
"""

import pytest

from msoaxon import _dispatch, _fast, models, somatic

MODES = [
    "exact",
    *(
        pytest.param(
            mode,
            marks=pytest.mark.skipif(
                not _fast.available(), reason="needs the fast extra"
            ),
        )
        for mode in ("fast", "native")
    ),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("node", "guess", "criterion", "rheobase"),
    [
        (9, 20949.6, 27.11, 618.87),
        (7, 15922.1, 27.24, 618.07),
        (5, 27023.1041, 18.47, 620.16),
    ],
)
def test_a_late_rebound_is_a_spike(
    node, guess, criterion, rheobase, mode, monkeypatch
):
    cell = models.Multi(v0=-68.0, model_type="active-sodium", node=node)
    monkeypatch.setenv("MSOAXON_MODE", mode)
    found = []
    for settled in (True, False):
        monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", settled)
        found.append(
            somatic.rheobase_current(
                cell, guess=guess, criterion=criterion, rel_tol=0.01
            )
        )
    assert found[0] == pytest.approx(rheobase, abs=0.01)
    assert found[0] == pytest.approx(found[1], rel=1e-9)
