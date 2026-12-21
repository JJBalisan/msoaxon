"""P5 for the segment rules (#28, PR 4): Rust equals Python exactly.

msoaxon-engine's `segments` module holds `breakpoints`, `input_end` and
`pre_stimulus_is_quiet`; the binding exposes them so these tests can run
both on the same arguments: every case of tests/test_solve.py's tables, the
edges, and a seeded random sweep. Equality is exact (P5: Python-only rules).
"""

import itertools
import math

import numpy as np
import pytest

from msoaxon import _common, _fast, _solve

pytestmark = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)

STIMS = (*_common.STIM_TYPES, "EPSGbilateral", "none")
# NaN and both zeros: the max/min tie and NaN rules must be Python's
EDGES = (
    -3.0,
    -0.0,
    0.0,
    2.0,
    4.0,
    5.0,
    5.3,
    7.0,
    9.0,
    10.0,
    15.0,
    20.0,
    50.0,
    math.nan,
)
T_ENDS = (8.0, 9.0, 20.0, 30.0)
ONSETS = ((), (7.0, 5.0, 12.5), (0.0, 20.0, 5.0, 5.0), (3.0, -1.0, 19.999))


def ext():
    return _fast._ext


def same(got, want):
    """Exact equality, NaN equal to NaN and -0.0 not 0.0 (P5)."""
    got, want = np.asarray(got), np.asarray(want)
    np.testing.assert_array_equal(got, want)
    assert np.array_equal(np.signbit(got), np.signbit(want), equal_nan=True)


@pytest.mark.parametrize("stim", STIMS)
def test_breakpoints_equal_python_on_the_edges(stim):
    for start, stop, t_end, onsets in itertools.product(
        EDGES, EDGES, T_ENDS, ONSETS
    ):
        want = _solve.breakpoints(stim, start, stop, t_end, onsets)
        got = ext().breakpoints(stim, start, stop, t_end, list(onsets))
        assert got == want, (stim, start, stop, t_end, onsets)


@pytest.mark.parametrize("stim", STIMS)
@pytest.mark.parametrize(
    "tau",
    [(0.1, 0.3), (0.5, 0.2), (0.18, 0.18), (math.nan, 0.2), (0.2, math.nan)],
)
def test_input_end_equals_python_on_the_edges(stim, tau):
    for start, stop in itertools.product(EDGES, EDGES):
        for decay in (
            None,
            [0.2],
            [0.2, 0.5, 0.1],
            [math.nan, 0.2],
            [0.2, math.nan],
        ):
            want = _solve.input_end(stim, start, stop, 50.0, tau, decay)
            got = ext().input_end(stim, start, stop, 50.0, tau, decay)
            same(got, want)


def test_input_end_refuses_an_empty_ev_decay_as_numpy_does():
    with pytest.raises(ValueError):
        _solve.input_end("Events", 5.0, 8.0, 20.0, (0.1, 0.3), [])
    with pytest.raises(ValueError, match="empty"):
        ext().input_end("Events", 5.0, 8.0, 20.0, (0.1, 0.3), [])


def test_pre_stimulus_is_quiet_equals_python_on_the_edges():
    for stim, start, stop, t_end in itertools.product(
        STIMS, EDGES, EDGES, T_ENDS
    ):
        cuts = _solve.breakpoints(stim, start, stop, t_end)
        for c in (cuts, [], [start], [stop]):
            want = _solve.pre_stimulus_is_quiet(c, start, stop)
            assert ext().pre_stimulus_is_quiet(c, start, stop) is want


def test_the_rules_equal_python_on_random_arguments():
    rng = np.random.default_rng(28)
    for _ in range(3000):
        stim = STIMS[rng.integers(len(STIMS))]
        start, stop = (float(x) for x in rng.uniform(-5, 40, 2).round(3))
        t_end = round(float(rng.uniform(1, 60)), 2)
        onsets = [
            float(x) for x in rng.uniform(-5, 60, rng.integers(0, 6)).round(2)
        ]
        tau = tuple(float(x) for x in rng.uniform(0.05, 1, 2))
        decay = [float(x) for x in rng.uniform(0.05, 2, rng.integers(1, 4))]
        cuts = _solve.breakpoints(stim, start, stop, t_end, onsets)
        assert ext().breakpoints(stim, start, stop, t_end, onsets) == cuts
        same(
            ext().input_end(stim, start, stop, t_end, tau, decay),
            _solve.input_end(stim, start, stop, t_end, tau, decay),
        )
        assert ext().pre_stimulus_is_quiet(
            cuts, start, stop
        ) is _solve.pre_stimulus_is_quiet(cuts, start, stop)
