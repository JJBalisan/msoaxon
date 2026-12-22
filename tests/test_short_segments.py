"""A segment shorter than 1e-9 ms is stepped to its end (deep review B13).

A fixed 1e-9 ms allowance took the first stop of a capped step for the end
of the segment and labelled that earlier state with the end time. A passive
Two under a step has an exact answer: the matrix exponential.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from msoaxon import Two, run, two

CELL = Two(model_type="passive")
AMP = 1e11  # pA: a change of ~1 mV within 1e-9 ms


def exact(v0, t_on, t_off=0.0):
    """The soma from rest v0 after AMP for t_on ms, then t_off ms without."""
    p = two.get_params(CELL.v0, CELL.node, 1, CELL.model_type)
    c = np.diag([p.cap1, p.cap2])
    g = np.array([[p.gTot1 + p.gC, -p.gC], [-p.gC, p.gTot2 + p.gC]])
    a = -np.linalg.solve(c, g)
    full = np.linalg.solve(g, [AMP, 0.0])  # the steady change [mV]
    dv = (np.eye(2) - expm(a * t_on)) @ full
    return v0 + (expm(a * t_off) @ dv)[0]


@pytest.mark.parametrize("t_end", [1e-9, 1.05e-9, 1e-8])
def test_a_short_step_run_ends_where_it_says(t_end):
    # 1.05e-9: a last step shorter than the cap
    cap = 1e-10 if t_end < 1e-8 else 1e-9
    ts, x = run(CELL, "step", 0.0, 1.0, AMP, t_end, max_step=cap)
    assert ts[-1] == t_end
    assert np.all(np.diff(ts) <= cap * (1 + 1e-9))
    assert x[-1, 0] == pytest.approx(exact(x[0, 0], t_end), abs=1e-6)


def test_close_breakpoints_are_each_stepped_through():
    # the step is on for 1e-9 ms, then off for 1e-9 ms
    ts, x = run(CELL, "step", 0.0, 1e-9, AMP, 2e-9, max_step=1e-10)
    assert ts[-1] == 2e-9
    assert x[-1, 0] == pytest.approx(exact(x[0, 0], 1e-9, 1e-9), abs=1e-6)
