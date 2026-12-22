"""scripts/combine_all.py: a saved run redrawn from its JSON."""

import numpy as np
import pytest


@pytest.mark.parametrize("digits", [6, 12])
def test_a_pulse_at_the_end_of_a_rounded_run_keeps_its_samples(
    digits, load_script
):
    # 1.14.0 rounded the times to 6 digits: 101.00045 became 101
    graph = {"start": 101.0001, "stop": 101.0004, "tEnd": 101.00045}
    t = np.array([float(f"{v:.{digits}g}") for v in (0.0, 50.0, 101.00045)])
    x = np.column_stack([t, -t])
    with_switches = load_script("combine_all").with_switches
    grid, states = with_switches(graph, t, x)
    assert ((grid > graph["start"]) & (grid < graph["stop"])).sum() >= 24
    assert grid[-1] <= graph["tEnd"] and np.all(np.diff(grid) > 0)
    assert states[-1] == pytest.approx([grid[-1], -grid[-1]], abs=1e-3)
