"""Where a spike starts: msoaxon.initiation's criterion (see its docstring)."""

import numpy as np
from scipy import interpolate


def spaced(t):
    """Samples at least 1e-5 ms apart: over less, rounding is a slope."""
    keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] >= 1e-5:
            keep.append(i)
    return keep


def stands_out(slope, k, top):
    """How far a peak between samples k and k + 1 is above its higher foot."""
    top, feet = max(top, slope[k], slope[k + 1]), []
    for side in (slope[k::-1], slope[k + 1 :]):
        foot = top
        for s in side:
            if s > top:
                break
            foot = min(foot, s)
        feet.append(foot)
    return top - max(feet)


def steepest(t, v, lo, hi, least=None):
    """(time, slope) of v's steepest rise in [lo, hi].

    With `least`, of the last slope peak there that is half as steep as the
    steepest one; only peaks that stand out by more than `least` count.
    """
    near = slice(
        max(np.sum(t < lo) - 8, 0), np.sum(t <= hi) + 8
    )  # the curve also goes through 8 samples on each side
    t = t[near]
    curve = interpolate.CubicSpline(t, v[near])
    slope, bend = curve(t, 1), curve(t, 2)
    peaks = [] if least is not None else [max(lo, t[0]), min(hi, t[-1])]
    for k in np.flatnonzero((bend[:-1] > 0) & (bend[1:] <= 0)):
        # the bend is a straight line between two samples: its zero
        at = t[k] + bend[k] / (bend[k] - bend[k + 1]) * (t[k + 1] - t[k])
        top = curve(at, 1)
        if lo <= at <= hi and (
            least is None or (top > 0 and stands_out(slope, k, top) > least)
        ):
            peaks.append(at)
    if not peaks:
        return np.nan, -np.inf
    peaks = np.sort(peaks)
    tops = curve(peaks, 1)
    if least is None:
        k = np.argmax(tops)
    else:
        k = np.flatnonzero(tops >= 0.5 * tops.max())[-1]
    return peaks[k], tops[k]


def spike_sites(t, x, labels, **kw):
    """(compartment, time) of every spike, 1-indexed; by the last node's."""
    return [spike[:2] for spike in spikes(t, x, labels, **kw)]


def spikes(
    t, x, labels, of=("AIS", "node"), rise=60.0, lead=0.6, reference=None
):
    """As spike_sites, with the time in every compartment (nan: none).

    of: the labels that can be a site, never the soma; a spike is `reference`
    (1-indexed; the last of these) `rise` mV above its first sample.
    """
    new = np.r_[True, np.diff(t) > 0]
    t, v, labels = t[new], x[new, : len(labels)], np.array(labels)
    can = np.flatnonzero(np.isin(labels, [k for k in of if k != "soma"]))
    last = can[-1] if reference is None else reference - 1
    end, level = v[:, last], v[0, last] + rise
    i = np.flatnonzero((end[:-1] < level) & (end[1:] >= level))
    at = t[i] + (level - end[i]) / (end[i + 1] - end[i]) * (t[i + 1] - t[i])
    read = spaced(t)  # by the curves; a spike is found on all samples
    if len(read) < 2:
        return []
    ts, vs = t[read], v[read]
    edges, out = np.r_[t[0], (at[:-1] + at[1:]) / 2, t[-1]], []
    for s, left, right in zip(at, edges, edges[1:], strict=False):
        a, b = max(left, s - 1.5), min(right, s + 1.5)
        if np.sum((t >= a) & (t <= b)) < 3:
            continue
        ref, slope = steepest(ts, vs[:, last], a, b)
        lo, hi = max(a, ref - lead), min(b, ref + 0.1)
        if np.sum((t >= lo) & (t <= hi)) < 3:
            continue
        every = np.array(
            [steepest(ts, one, lo, hi, 1e-7 * slope) for one in vs.T]
        )
        found = every[can]
        # no faster than the soma is an EPSP going by
        fires = found[:, 1] > steepest(ts, vs[:, 0], a, b)[1]
        if not fires.any():
            continue
        first = np.argmin(np.where(fires, found[:, 0], np.inf))
        out.append((int(can[first]) + 1, float(found[first, 0]), every[:, 0]))
    return out
