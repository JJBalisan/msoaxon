"""Conductance inputs use the receiving compartment's voltage (#583)."""

import numpy as np
import pytest
from against_reference import two_rates

from msoaxon import Two, _common, coincidence, plotting, synaptic, two


@pytest.mark.parametrize(
    "criterion", [5, 10, 20, 40, coincidence.Relative(0.5)]
)
def test_plain_pair_matches_events_at_the_axon(criterion):
    threshold = coincidence.coincident_threshold
    plain = threshold(Two(), 0.0, input_node=2, criterion=criterion)
    events = synaptic.PairSource(node=2)
    listed = threshold(Two(), 0.0, events=events, criterion=criterion)
    assert plain == pytest.approx(listed, rel=1e-6)


@pytest.mark.parametrize(
    "stim", ["EPSG", "EPSGpair", "Synaptic", "SynapticPair"]
)
@pytest.mark.parametrize("node", [2, 3])
def test_engine_and_plot_follow_axon_voltage(stim, node):
    syn = synaptic.SynParams(t_end=20.0, random_in=3, diff=0.7)
    amp = 0.0 if stim.startswith("Synaptic") else 30.0
    s = _common.stimulus(stim, 5.0, 5.2, amp, 20.0, syn)
    graph = {
        "stimType": stim,
        "inputNode": node,
        "I": amp,
        "Syn": syn,
        "start": 5.0,
        "stop": 5.2,
        "tEnd": 20.0,
    }
    p = two.get_params(-68.0, 3, node, "active-full")
    x = two.initial_state(p)
    x[:2] = -65.0, -35.0
    t = 5.15
    expected = two.applied_current(t, x[1], stim, s)
    assert expected != 0.0
    on = two_rates(t, x, p, stim, s)
    off = two_rates(t, x, p, "none", s)
    assert (on[1] - off[1]) * p.cap2 == pytest.approx(expected)
    assert on[0] == off[0]
    assert plotting.input_trace(graph, np.array([t]), x[None])[0] == expected
