"""Arrays that numpy lays out in ways ndarray's views cannot read.

One field of a packed record array is a float64 array 9 bytes apart, and
misaligned; numpy's own np.asarray keeps it. The Rust binding read it at the
wrong places: a width of -3e231 ms, and no spike in a trace with one.
"""

import numpy as np
import pytest

from msoaxon import _common, _fast, coincidence, initiation, multi, synaptic

DELAYS = np.array([0.0, 1.0, 2.0])
THRESHOLDS = np.array([10.0, 12.0, 18.0])


def packed(a):
    """Its elements 1 byte more than their size apart."""
    kind = np.dtype([("value", a.dtype, a.shape[1:]), ("flag", "u1")])
    record = np.zeros(len(a), kind)
    record["value"] = a
    return record["value"]


def shifted(a):
    """Contiguous, but 1 byte off its alignment."""
    out = np.frombuffer(b"0" + a.tobytes(), a.dtype, offset=1)
    return out.reshape(a.shape)


def swapped(a):
    return a.astype(a.dtype.newbyteorder())


def reversed_(a):
    return a[::-1].copy()[::-1]


def spread(a):
    return np.repeat(a, 2, axis=0)[::2]


ODD = [packed, shifted]
PUBLIC = [*ODD, swapped, reversed_, spread, np.asfortranarray]


@pytest.fixture(scope="module")
def spike():
    """A run with one spike: its times and states."""
    return multi.mso_axon("step", 5, 6, 6000, 3, "active-full", 7, -68.0, 1)


def test_the_odd_layouts_are_odd():
    assert packed(DELAYS).strides == (9,)
    for layout in ODD:
        a = layout(DELAYS)
        assert a.dtype == np.float64 and not a.flags.aligned
        np.testing.assert_array_equal(a, DELAYS)


@pytest.mark.parametrize("layout", PUBLIC)
def test_a_width_from_any_layout(layout):
    width = coincidence.threshold_curve_width
    assert width(DELAYS, THRESHOLDS, 0.5) == 3.0
    assert width(layout(DELAYS), THRESHOLDS, 0.5) == 3.0
    assert width(DELAYS, layout(THRESHOLDS), 0.5) == 3.0


@pytest.mark.parametrize("layout", PUBLIC)
def test_the_spikes_of_a_run_in_any_layout(layout, spike):
    def found(t, x):
        return [
            (s.compartment, s.time, s.times.tolist())
            for s in initiation.spike_sites(t, x)
        ]

    t, x = spike
    want = found(t, x)
    assert len(want) == 1
    assert found(layout(t), x) == want
    assert found(t, layout(x)) == want


@pytest.mark.parametrize("layout", ODD)
def test_the_binding_reads_any_layout(layout, spike):
    """What holds without the public calls' own copies."""
    t, x = spike
    ext, a, b = _fast._ext, layout(DELAYS), layout(THRESHOLDS)
    assert ext.interp(a, b, 0.5) == 11.0
    assert ext.half_width(a, b, 0.5) == 3.0
    got, want = (
        ext.cubic_spline(p, q, r, [0])[0]
        for p, q, r in ((a, b, a), (DELAYS, THRESHOLDS, DELAYS))
    )
    np.testing.assert_array_equal(got, want)
    args = (45, [1, 2], 2, 0, 60.0, 0.6)
    got, want = (
        ext.find_spikes(*run, *args) for run in ((layout(t), layout(x)), (t, x))
    )
    assert got[:2] == want[:2] and len(want[0]) == 1
    np.testing.assert_array_equal(got[2], want[2])


@pytest.mark.parametrize("layout", ODD)
def test_a_cell_and_its_events_in_any_layout(layout, monkeypatch, spike):
    """Every array of MultiRhs, those of integers too, and the state."""
    x = spike[1][-1]
    events = (synaptic.Event(1.0, 1, 5.0), synaptic.Event(1.2, 4, 3.0))
    syn = synaptic.SynParams(t_end=3.0, events=events)
    stim = _common.stimulus("Events", 0.0, 0.0, 1.0, 3.0, syn)
    mem = multi.membrane(-68.0)
    args = ("Events", stim, 1, (True,) * 6, mem, multi.LUMPED)
    want = _fast._build(*args)
    real, seen = _fast._ext.MultiRhs, []

    def odd(**kw):
        for name, value in kw.items():
            if isinstance(value, np.ndarray):
                seen.append(name)
                kw[name] = layout(value)
        return real(**kw)

    monkeypatch.setattr(_fast._ext, "MultiRhs", odd)
    got = _fast._build(*args)
    assert {"g_na", "parent", "child", "ev_t", "ev_k"} <= set(seen)
    np.testing.assert_array_equal(got(1.5, layout(x)), want(1.5, x))
    tols = (1e-6, 1e-6, np.inf)
    for a, b in zip(
        got.integrator().run_segments(layout(x), [0.0, 1.0, 3.0], *tols),
        want.integrator().run_segments(x, [0.0, 1.0, 3.0], *tols),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


class _PackedCopy(np.ndarray):
    """Its copy() is packed again, 9 bytes from one number to the next."""

    def copy(self, order="C"):  # noqa: ARG002
        rec = np.zeros(self.size, dtype=[("pad", "i1"), ("v", "f8")])
        rec["v"] = np.array(self)
        return rec["v"].view(_PackedCopy)


def test_a_subclass_whose_copy_is_packed_is_read_right():
    d = np.array([0.0, 1.0, 2.0]).view(_PackedCopy).copy()
    th = np.array([10.0, 12.0, 18.0]).view(_PackedCopy).copy()
    plain = _fast._ext.half_width(np.array(d), np.array(th), 0.5)
    assert _fast._ext.half_width(d, th, 0.5) == plain


def test_spike_sites_reads_strided_states_without_a_copy():
    x = np.broadcast_to(-68.0, (2, 2**55))  # 512 PiB as an array of its own
    assert initiation.spike_sites([0.0, 1.0], x) == []
