"""coincidence.calibrate_gna2: gNa2 for a target threshold (#163)."""

import math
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


def test_a_ceiling_below_the_default_guess_still_searches():
    # 12 nS gives the default ceiling 48 nS, below threshold()'s default
    # 50 nS guess, which alone would read as "no spike up to the ceiling"
    # at every sample; with ceiling=60 the same calibration gives ~1185 nS
    cal = coincidence.calibrate_gna2(12.0, bracket=(1, 5000), rel_tol=1e-3)
    assert cal.threshold == pytest.approx(12.0, rel=1e-2)
    assert cal.gNa2 == pytest.approx(1185.4, rel=1e-2)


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
        {"samples": 1},
        {"samples": 2.5},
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


def _fake_threshold(curve):
    """A stand-in for coincidence.threshold: curve(gNa2) as the threshold."""

    def fake(model, delay, node, v0, *, model_kw, **kw):
        return curve(model_kw["gNa2"])

    return fake


def test_finds_a_root_when_both_ends_are_on_one_side(monkeypatch):
    # falls from 110 nS at gNa2 1 to 90 near 1000, then rises back to 170
    # at 1e4: both ends are above 100, but 100 is crossed twice in between
    def curve(g):
        x = math.log10(g)
        return 110.0 - 20.0 * x / 3 if x <= 3 else 90.0 + 80.0 * (x - 3)

    monkeypatch.setattr(coincidence, "threshold", _fake_threshold(curve))
    cal = coincidence.calibrate_gna2(100.0, bracket=(1.0, 1e4))
    # the falling crossing, at 10**1.5
    assert cal.gNa2 == pytest.approx(10**1.5, rel=1e-3)
    assert cal.threshold == pytest.approx(100.0, rel=1e-3)


@pytest.mark.parametrize("low", [90.0, 100.0, 0.0])
def test_a_low_end_at_or_below_the_target_raises(low, monkeypatch):
    # the pair already reaches the target with the bracket's least Na
    # (0.0: fires with no input), so the first crossing would be a rising
    # one, where more Na stops the pair spiking: not g_Na^ref. Only the
    # low end is run.
    runs = []

    def curve(g):
        runs.append(g)
        x = math.log10(g)
        return low + 20.0 * x / 3 if x <= 3 else 110.0 - 80.0 * (x - 3)

    monkeypatch.setattr(coincidence, "threshold", _fake_threshold(curve))
    with pytest.raises(ValueError, match="already at or below"):
        coincidence.calibrate_gna2(100.0, bracket=(1.0, 1e4))
    assert runs == [1.0]


def test_returns_the_smallest_of_several_roots(monkeypatch):
    # three crossings of 50 nS, at gNa2 10, 100 and 1000; the ends differ in
    # sign, so a bare root finder over the whole bracket may return any
    def curve(g):
        x = math.log10(g)
        return 50.0 * 10 ** (-0.2 * (x - 1) * (x - 2) * (x - 3))

    monkeypatch.setattr(coincidence, "threshold", _fake_threshold(curve))
    cal = coincidence.calibrate_gna2(50.0, bracket=(1.0, 1e4))
    assert cal.gNa2 == pytest.approx(10.0, rel=1e-3)


def test_threshold_that_rises_from_below_the_target_is_refused():
    # at weak coupling the threshold rises with gNa2 (91.2 nS at 1 nS, 94.9
    # at 3162) before it falls (37.6 at 1e4): 92.5 nS is crossed rising
    # first, which is not g_Na^ref, so the low end refuses it
    kw = {"couple12": 0.2, "couple21": 0.2}
    with pytest.raises(ValueError, match="already at or below"):
        coincidence.calibrate_gna2(
            92.5, 3, -68.0, model_kw=kw, bracket=(1, 1e4)
        )
