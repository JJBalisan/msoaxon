"""coincidence.calibrate_gna2: gNa2 for a target threshold (#163)."""

import warnings

import pytest

from msoaxon import _common, coincidence, multi, two

# the gNa2 values #163 reports would match the 45-compartment thresholds
# (about 117.6 nS at -68 mV, 62.8 nS at -58 mV), to this [nS]
GNA2_TOL = 0.1
# the threshold at the gNa2 found, relative to the target
TH_REL_TOL = 1e-3


def _check(cal, target, gna2):
    assert cal.gNa2 == pytest.approx(gna2, abs=GNA2_TOL)
    assert cal.threshold == pytest.approx(target, rel=TH_REL_TOL)
    assert isinstance(cal.gNa2, float)
    assert isinstance(cal.threshold, float)


def test_matches_the_45_compartment_threshold_at_minus_68():
    target = coincidence.threshold("multi", 0.0, 3, -68.0)
    assert target == pytest.approx(48.01, abs=0.005)
    _check(coincidence.calibrate_gna2(target, 3, -68.0), target, 117.6)


@pytest.mark.slow
def test_matches_the_rebalanced_45_compartment_threshold_at_minus_58():
    mem = multi.membrane(-58.0, rebalance_rest=True)
    target = coincidence.threshold(
        "multi", 0.0, 3, -58.0, model_kw={"mem": mem}
    )
    assert target == pytest.approx(66.59, abs=0.005)
    with warnings.catch_warnings():
        # the bracket's 1000 nS end rests unstably at -58 mV: the search
        # keeps that to itself, and the cell it returns is stable
        warnings.simplefilter("error", _common.UnstableRestWarning)
        cal = coincidence.calibrate_gna2(target, 3, -58.0)
    _check(cal, target, 62.8)


def test_covers_a_node_on_the_placeholder():
    # node 4 has no calibrated gNa2: the lookup gives 140 nS
    assert two.get_params(-68.0, 4, 1, "active-full").gNa2 == 140.0
    cal = coincidence.calibrate_gna2(48.0, 4, -68.0, rel_tol=1e-3)
    assert cal.threshold == pytest.approx(48.0, rel=1e-2)
    assert cal.gNa2 != pytest.approx(140.0, rel=0.05)
    th = coincidence.threshold("two", 0.0, 4, -68.0, model_kw={"gNa2": 140.0})
    assert th < 48.0  # the placeholder makes node 4 the more excitable


def test_other_keywords_reach_the_model():
    # a weaker forward coupling (node 3 has 0.976) needs more Na for the
    # same threshold
    base = coincidence.calibrate_gna2(48.0, 3, -68.0, rel_tol=1e-3)
    weak = coincidence.calibrate_gna2(
        48.0, 3, -68.0, rel_tol=1e-3, model_kw={"couple12": 0.9}
    )
    assert weak.threshold == pytest.approx(48.0, rel=1e-2)
    assert weak.gNa2 > 1.1 * base.gNa2


def test_no_default_moves():
    assert two.get_params(-68.0, 3, 1, "active-full").gNa2 == 119.0
    assert two.get_params(-58.0, 3, 1, "active-full").gNa2 == 119.0
    assert two.get_params(-68.0, 5, 1, "active-full").gNa2 == 25.5


@pytest.mark.parametrize(
    "kw",
    [
        {"target": 0.0},
        {"target": -1.0},
        {"rel_tol": 0.0},
        {"bracket": (0.0, 10.0)},
        {"bracket": (10.0, 10.0)},
        {"ceiling": 40.0},
        {"model_kw": {"gNa2": 100.0}},
    ],
)
def test_bad_arguments_raise_before_any_run(kw, monkeypatch):
    def no_run(*a, **k):
        raise AssertionError("ran a threshold search")

    monkeypatch.setattr(coincidence, "threshold", no_run)
    args = {"target": 48.0, **kw}
    with pytest.raises(ValueError):
        coincidence.calibrate_gna2(**args)


def test_target_outside_the_bracket_raises():
    # 1-2 nS of axonal Na is far too little to spike at 48 nS
    with pytest.raises(ValueError, match="no gNa2 in"):
        coincidence.calibrate_gna2(48.0, 3, -68.0, bracket=(1.0, 2.0))
