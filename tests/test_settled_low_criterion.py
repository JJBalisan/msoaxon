"""A run may not settle while axon - soma still grows (#279).

Every voltage can fall while the soma falls faster than the axon: the gap
between them then still grows, past a criterion below 10 mV.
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
def test_a_soma_that_falls_faster_than_the_axon_does_not_settle_the_run(
    mode, monkeypatch
):
    """Both V fall just after the step, yet axon - soma rises to 7.46 mV."""
    cell = models.Two(v0=-72.0, node=9, model_type="active-H")
    monkeypatch.setenv("MSOAXON_MODE", mode)
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", False)
    full = somatic.step_response(cell, 7507.3, criterion=20.0)
    assert full.peak == pytest.approx(7.46, abs=0.01)
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", True)
    assert somatic.step_fires(cell, 7507.3, criterion=5.0)
    # a run that does not spike keeps its peak
    quiet = somatic.step_response(cell, 7507.3, criterion=20.0)
    assert quiet.peak == pytest.approx(full.peak, rel=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_a_low_criterion_search_finds_the_full_runs_threshold(
    mode, monkeypatch
):
    """It gave 9577 pA in native mode and inf in exact, not 9352."""
    cell = models.Two(node=9, model_type="active-KLT+H")
    monkeypatch.setenv("MSOAXON_MODE", mode)
    found = []
    for settled in (False, True):
        monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", settled)
        found.append(somatic.rheobase_current(cell, criterion=5.0))
    assert found[0] == pytest.approx(9352, abs=2)
    assert found[1] == pytest.approx(found[0], rel=1e-4)
