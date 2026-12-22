"""A spike event whose margin is exactly zero where a segment starts (#242).

solve_ivp's rising event is g <= 0 at a step's start and g >= 0 at its end,
so exact mode stops at that start unless the margin falls. diffsol only
looks for a change of sign, and native mode used to run on, for good if the
margin stayed above the criterion. Exact mode repeats the start's row there
(its root is the step's start); native does not.
"""

import against_reference
import numpy as np
import pytest
from scipy import interpolate

from msoaxon import Multi, _fast, multi, synaptic, two

T_END = 8.0
AXON = {multi.mso_axon: 2, two.two_cpt: 1}  # node 3's column
MODES = [pytest.param("exact", marks=pytest.mark.old_modes), "native"]


def run(model, start, input_node, mode, **stop):
    return model(
        "EPSGpair", start, start + 0.1, 60.0, 3, "active-full", T_END, -68.0,
        input_node, synaptic.SynParams(t_end=T_END), mode=mode, **stop,
    )  # fmt: skip


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", AXON)
@pytest.mark.parametrize("start", [0.0, 5.0])
def test_a_margin_at_zero_at_the_onset(model, start, mode, monkeypatch):
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    t, x = run(model, start, 3, mode)
    i = int(np.flatnonzero(t == start)[0])
    factor = float(x[i, AXON[model]] - x[i, 0])
    # an EPSG into the axon raises the margin: the run stops on the onset
    got, y = run(model, start, 3, mode, stop_on_spike=factor)
    assert got[-1] == start
    np.testing.assert_array_equal(y[-1], x[i])
    if mode == "native":
        np.testing.assert_array_equal(got, t[: i + 1])
    else:
        np.testing.assert_array_equal(got, [*t[: i + 1], start])
    decision = run(model, start, 3, mode, stop_on_spike=factor, _decide=True)
    assert decision.t_last == start


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("model", AXON)
def test_a_margin_that_falls_from_zero_runs_on(model, mode, monkeypatch):
    # one into the soma lowers it first: the stop is the later, real crossing
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    t, x = run(model, 5.0, 1, mode)
    i = int(np.flatnonzero(t == 5.0)[0])
    factor = float(x[i, AXON[model]] - x[i, 0])
    got, _ = run(model, 5.0, 1, mode, stop_on_spike=factor)
    assert 5.1 < got[-1] < T_END


# --- one step holding a fall and a rise (#262) ------------------------------

# multi from a start voltage far above rest, and no input: every V falls, so
# the settled function is 1 where the events start (at `start`; the prefix
# before it has none), just before node's margin passes 0. The criteria are
# 1e-4 to 0.2 mV, for a native step to pass from under half of one to above it
NEAR_ZERO = {
    "rises-early": (-60.0, 5, 0.0003),
    "rises-late": (-40.0, 2, 0.5585),
    "falls-early": (-58.0, 9, 0.5867),
    "falls-late": (-62.0, 9, 1.1327),
}


@pytest.mark.parametrize("case", NEAR_ZERO)
def test_a_fall_hides_no_rise_in_the_same_step(case, monkeypatch):
    """diffsol names a step's first root only: here the one that falls."""
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    v0, node, start = NEAR_ZERO[case]

    def go(**stop):
        return multi.mso_axon(
            "step", start, start, 0.0, node, "active-full", start + 1.0, v0,
            1, **stop,
        )  # fmt: skip

    t, x = go()
    margin = x[:, node - 1] - x[:, 0]
    i = int(np.flatnonzero(t == start)[0])
    rises = case.startswith("rises")
    # the step k - 1 -> k that takes the margin through 0
    sign = 1 if rises else -1
    k = i + 1 + int(np.flatnonzero(sign * margin[i + 1 :] > 0)[0])
    assert (np.diff(x[i : k + 1, :45], axis=0) < 0).all()
    factor = 0.6 * float(margin[k] if rises else margin[k - 1])
    assert sign * margin[k - 1] < 0 < sign * margin[k]
    stop = {"stop_on_spike": factor, "stop_when_settled": True}

    native = go(**stop, _decide=True)
    assert native.spiked == rises
    assert t[k - 1] < native.t_last <= t[k]
    # the reference's margin passes the criterion there, going up, or half of
    # it, going down: the settled stop
    end, fine = float(t[k]) + 0.01, 2e-4
    s, y = against_reference.run(
        Multi(v0, node), "step", start, start, 0.0, end, max_step=fine
    )
    gap = y[:, node - 1] - y[:, 0] - (factor if rises else factor / 2)
    passes = interpolate.CubicSpline(s, gap).roots(extrapolate=False)
    (at,) = passes[(passes > t[k - 1]) & (passes <= t[k])]
    assert native.t_last == pytest.approx(at, abs=1e-6)
    # the steps before the stop are the event-free run's
    got, _ = go(**stop)
    np.testing.assert_array_equal(got[:-1], t[:k])


def test_a_rise_after_a_skipped_fall_is_in_its_own_step(monkeypatch):
    """diffsol 0.18 searches on from before the skipped root's step.

    Native mode then put the stop back inside that step, with the state
    interpolated there: not a spike.
    """
    monkeypatch.setitem(_fast._STATE, "warned_native", True)

    def go(**stop):
        return multi.mso_axon(
            "step", 0.0003, 0.0003, 0.0, 5, "active-full", 1.0003, -60.0,
            1, **stop,
        )  # fmt: skip

    stop = {"stop_on_spike": 0.0005, "stop_when_settled": True}
    native = go(**stop, _decide=True)
    step = ("step", 0.0003, 0.0003, 0.0, 1.0003)
    s, _ = against_reference.run(Multi(-60.0, 5), *step, above=0.0005)
    assert native.spiked and s[-1] < 1.0
    assert native.t_last == pytest.approx(s[-1], abs=1e-6)
    (t, x), (free, _) = go(**stop), go()
    assert (np.diff(t) > 0).all()
    np.testing.assert_array_equal(t[:-1], free[: len(t) - 1])
    assert t[-2] < t[-1] <= free[len(t) - 1]
    assert x[-1, 4] - x[-1, 0] == pytest.approx(0.0005, abs=1e-12)


@pytest.mark.parametrize("model", AXON)
def test_native_times_increase_whatever_the_criterion(model, monkeypatch):
    """Tiny criteria, so that the two events fall and rise steps apart."""
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    rng = np.random.default_rng(262)
    for i in range(600):
        # the first half is dense in falls: the margin passes 0 at ~1 us
        early = i < 300
        v0 = float(rng.choice([-60, -58] if early else [-80, -68, -55, -40]))
        start = float(rng.uniform(0, 1e-3 if early else 3))
        stop = start + float(rng.choice([0.0, 0.0 if early else 0.5]))
        amp = float(rng.choice([-3000, 0, 300, 5000]))
        node = int(rng.choice([5, 9] if early else [2, 3, 5, 9]))
        criterion = float(10 ** rng.uniform(-4.5, -3 if early else -0.5))
        t, x = model(
            "step", start, stop, amp, node, "active-full", start + 3.0, v0,
            1, tol=float(rng.choice([1e-8, 1e-6, 1e-4])),
            stop_on_spike=criterion, stop_when_settled=True,
        )  # fmt: skip
        case = (v0, start, stop, amp, node, criterion)
        assert (np.diff(t) > 0).all(), case
        assert np.isfinite(x).all(), case
