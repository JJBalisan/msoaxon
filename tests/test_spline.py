"""The crate's not-a-knot cubic spline (#28 port, PR 12) against scipy's
CubicSpline: to rel 1e-12 on random data and on the solver's samples (the
plan's bound; 1e-8 for the samples' third derivative, see below; on linux
x86_64 it agrees to the bit from four points up)."""

import platform
import sys

import numpy as np
import pytest
from scipy import interpolate

from msoaxon import _dispatch, _fast, somatic

pytestmark = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_core)"
)


def same(x, y, at, nus=(0, 1, 2, 3), rtol3=1e-12):
    """Holds the port to scipy at `at`, per derivative, to rel 1e-12 of
    that derivative's largest value (rtol3 for the third)."""
    sp = interpolate.CubicSpline(x, y)
    got = _fast._ext.cubic_spline(x, y, at, list(nus))
    for nu, g in zip(nus, got, strict=True):
        want = sp(at, nu)
        rtol = rtol3 if nu == 3 else 1e-12
        np.testing.assert_allclose(
            g, want, rtol=rtol, atol=rtol * np.max(np.abs(want))
        )


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 100, 1000])
def test_the_spline_is_scipys_on_random_data(n):
    rng = np.random.default_rng(n)
    for _ in range(10):
        x = np.cumsum(rng.uniform(1e-4, 1.0, n))
        y = rng.normal(size=n)
        at = np.concatenate([rng.uniform(x[0] - 1, x[-1] + 1, 300), x])
        # a parabola's third derivative is rounding noise about 0
        same(x, y, at, (0, 1, 2) if n == 3 else (0, 1, 2, 3))


@pytest.mark.parametrize("model", ["multi", "two"])
def test_the_spline_is_scipys_on_the_solver_samples(model):
    # spike_amplitude's fine run of a step at about 2x rheobase
    I = 2 * {"multi": 3784.1, "two": 3850.9}[model]
    t, x = _dispatch.run_model(
        model, "step", 5.0, 50.0, I, 3, 12.0, -68.0, 1, max_step=0.005
    )
    keep = (t > 5.0) & np.r_[True, np.diff(t) > 0]
    # the solver's first steps are ~1e-6 ms apart, and the third derivative
    # divides by their cube: on aarch64, where scipy's LAPACK rounds
    # differently (as on macOS), it agrees to ~1e-9 of the largest value
    # (somatic uses only nu 0 and 2)
    same(t[keep], x[keep, 0], np.arange(5.001, 12.0, 0.001), rtol3=1e-8)


def test_bad_input_is_refused():
    def spline(x, y, nu=0):
        a = np.asarray
        return _fast._ext.cubic_spline(a(x), a(y), a([0.5]), [nu])

    with pytest.raises(ValueError, match="strictly increasing"):
        spline([0.0, 0.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="two points"):
        spline([0.0], [1.0])
    for bad in (np.nan, np.inf):  # scipy refuses a non-finite y too
        with pytest.raises(ValueError, match="y must contain only finite"):
            spline([0.0, 1.0, 2.0], [1.0, bad, 3.0])
    with pytest.raises(ValueError, match="derivatives 0 to 3"):
        spline([0.0, 1.0], [1.0, 2.0], 4)


def test_native_spike_amplitude_uses_the_port(monkeypatch):
    # P3e: native mode takes the port, and the table's value still holds
    calls = []
    real = _fast._ext.cubic_spline

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(_fast._ext, "cubic_spline", spy, raising=False)
    got = somatic.spike_amplitude(
        "two", 2 * 3850.9, model_kw={"mode": "native"}
    )
    assert len(calls) == 1
    assert got["amplitude"] == pytest.approx(12.9, abs=0.06)


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64",
    reason="the port equals scipy to the bit on linux x86_64 only",
)
@pytest.mark.parametrize("model", ["multi", "two"])
def test_native_spike_amplitude_is_scipys_to_the_bit(monkeypatch, model):
    # the CHANGELOG's claim: every amplitude unchanged by the port
    I = 2 * {"multi": 3784.1, "two": 3850.9}[model]
    got = somatic.spike_amplitude(model, I, model_kw={"mode": "native"})

    def scipys(t, v, grid, mode):  # noqa: ARG001
        spline = interpolate.CubicSpline(t, v)
        return spline(grid), spline(grid, 2)

    monkeypatch.setattr(somatic, "_spline", scipys)
    want = somatic.spike_amplitude(model, I, model_kw={"mode": "native"})
    assert got.keys() == want.keys()
    for key in got.keys() - {"trace"}:
        assert np.array_equal(got[key], want[key], equal_nan=True), key
