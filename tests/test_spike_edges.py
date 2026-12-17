"""A spike event whose margin is exactly zero where a segment starts (#242).

solve_ivp's rising event is g <= 0 at a step's start and g >= 0 at its end,
so exact mode stops at that start unless the margin falls. diffsol only
looks for a change of sign, and native mode used to run on, for good if the
margin stayed above the criterion. Exact mode repeats the start's row there
(its root is the step's start); native does not.
"""

import numpy as np
import pytest

from msoaxon import _fast, multi, synaptic, two

T_END = 8.0
AXON = {multi.mso_axon: 2, two.two_cpt: 1}  # node 3's column
MODES = [
    "exact",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
        ),
    ),
]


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
