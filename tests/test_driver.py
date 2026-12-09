"""PR 5 of the #28 port: native mode's whole run is one Rust call (P1, P6).

_solve.integrate hands every segment after the quiet prefix to
_fast.Native.run_segments, the Rust loop (integrate.rs, run_segments);
without that method it runs its Python loop over Native.segment. The two
agree to the bit, for every golden case and every stop, so moving the loop
changes no step, and the Rust loop is the one that runs.
"""

import numpy as np
import pytest
import test_golden

from msoaxon import _common, _fast, multi, synaptic, two

pytestmark = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)

SPIKE = {"stop_on_spike": 20.0}
SETTLED = {"stop_on_spike": 20.0, "stop_when_settled": True}
# (model, EPSG pair amplitude [nS], stop): a spike stop, and the settled
# stop after a spike and with none
STOPS = [
    (model, amp, stop)
    for model in (multi.mso_axon, two.two_cpt)
    for amp, stop in ((100, SPIKE), (100, SETTLED), (30, SETTLED))
]


@pytest.fixture
def calls(monkeypatch):
    """The edges of every run_segments call, made through a spy."""
    monkeypatch.setitem(_fast._STATE, "warned_native", True)
    seen = []
    real = _fast.Native.run_segments

    def spy(self, edges, *args):
        seen.append(list(edges))
        return real(self, edges, *args)

    monkeypatch.setattr(_fast.Native, "run_segments", spy)
    return seen


def python_loop(monkeypatch, run):
    """run() with _solve.integrate's Python loop over Native.segment."""
    with monkeypatch.context() as m:
        m.delattr(_fast.Native, "run_segments")
        return run()


def assert_same(got, want):
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b, strict=True)


@pytest.mark.parametrize("name", sorted(test_golden.CASES))
def test_a_golden_run_is_one_rust_call_equal_to_the_python_loop(
    name, calls, monkeypatch
):
    model, kw, _ = test_golden.CASES[name]

    def run():
        return test_golden._run(model, **kw, mode="native")

    got = run()
    assert len(calls) == 1
    assert_same(got, python_loop(monkeypatch, run))


@pytest.mark.parametrize(("model", "amp", "stop"), STOPS)
def test_a_stopped_run_equals_the_python_loop(
    model, amp, stop, calls, monkeypatch
):
    def run():
        args = ("EPSGpair", 5, 5.1, amp, 3, "active-full", 20, -68.0, 1)
        return model(*args, mode="native", **stop)

    t, x = run()
    assert len(calls) == 1 and t[-1] < 20  # stopped, in one call
    assert_same((t, x), python_loop(monkeypatch, run))


def test_the_quiet_prefix_stays_in_python(calls):
    # the first segment is the cached stimulus-free solution; Rust runs from
    # its end (PR 6 moves the cache)
    multi.mso_axon("EPSGpair", 5, 5.1, 30, 3, "active-full", 8, -68.0, 1)
    assert calls[0][0] > 0.0 and calls[0][-1] == 8


def test_run_segments_needs_two_edges():
    mem = multi.membrane(-68.0)
    s = _common.stimulus("EPSGpair", 5.0, 5.1, 30.0, 8.0, synaptic.SynParams())
    rhs = _fast._build("EPSGpair", s, 1, (True,) * 6, mem, multi.LUMPED)
    y0 = multi.initial_state(multi.LUMPED, mem, -68.0)
    with pytest.raises(ValueError, match="need two edges or more, got 1"):
        _fast.Native(rhs).run_segments([0.0], y0, 1e-8, 1e-8, 0.8)
