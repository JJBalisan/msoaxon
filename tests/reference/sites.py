"""Where a spike starts: msoaxon.initiation's criterion (see its docstring)."""

import numpy as np


def steepest(t, v, last=False):
    """(time, slope) of v's steepest rise, or of the last one half as steep."""
    slope, mid = np.diff(v) / np.diff(t), (t[:-1] + t[1:]) / 2
    k = int(np.argmax(slope))
    if last:
        a, b, c = slope[:-2], slope[1:-1], slope[2:]
        peaks = 1 + np.flatnonzero((b > a) & (b >= c) & (b > 0))
        if len(peaks) == 0:
            return np.nan, -np.inf
        k = peaks[slope[peaks] >= 0.5 * slope[peaks].max()][-1]
    if k in (0, len(slope) - 1):
        return mid[k], slope[k]
    (x0, x1, x2), (a, b, c) = mid[k - 1 : k + 2], slope[k - 1 : k + 2]
    num = (x1 - x0) ** 2 * (b - c) - (x1 - x2) ** 2 * (b - a)
    den = (x1 - x0) * (b - c) - (x1 - x2) * (b - a)
    return np.clip(x1 - num / (2 * den), x0, x2), b  # a parabola's top


def spike_sites(t, x, labels):
    """(compartment, time) of every spike, 1-indexed; by the last node's."""
    new = np.r_[True, np.diff(t) > 0]
    t, v, labels = t[new], x[new, : len(labels)], np.array(labels)
    can = np.flatnonzero(np.isin(labels, ["AIS", "node"]))
    end, level = v[:, can[-1]], v[0, can[-1]] + 60.0
    i = np.flatnonzero((end[:-1] < level) & (end[1:] >= level))
    at = t[i] + (level - end[i]) / (end[i + 1] - end[i]) * (t[i + 1] - t[i])
    edges, out = np.r_[t[0], (at[:-1] + at[1:]) / 2, t[-1]], []
    for s, left, right in zip(at, edges, edges[1:], strict=False):
        a, b = max(left, s - 1.5), min(right, s + 1.5)
        wide = (t >= a) & (t <= b)
        ref = steepest(t[wide], end[wide])[0]
        w = (t >= max(a, ref - 0.6)) & (t <= min(b, ref + 0.1))
        found = np.array([steepest(t[w], v[w, c], last=True) for c in can])
        # no faster than the soma is an EPSP going by
        fires = found[:, 1] > steepest(t[wide], v[wide, 0])[1]
        first = np.argmin(np.where(fires, found[:, 0], np.inf))
        out.append((int(can[first]) + 1, float(found[first, 0])))
    return out
