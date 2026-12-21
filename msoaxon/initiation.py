"""Where each spike starts in the multi-compartment model (issue #80).

Lehnert et al 2014 (J Neurosci 34:5370) found that under sustained,
high-rate input 5-60% of spikes start at node 1 or 2 rather than in the
axon initial segment (AIS). Nothing here changes the model: this reads a
finished run (t, x) and says which compartment fired first.

The criterion. A spike is located by the time of steepest rise (peak dV/dt)
of each spike-generating compartment, and its site is the earliest of them.
Two simpler readouts fail:
- A fixed fraction of each compartment's own peak (or a dV/dt threshold)
  reports the soma. The input enters at the soma, so the EPSP half-rises
  before the AIS has fired (pair at 60 nS: soma 5.15 ms, AIS 5.33 ms), and a
  non-regenerative AIS compartment (peak 35 mV above rest) half-rises on the
  EPSP too.
- A fixed voltage level is meaningless across compartments: nodal spikes are
  ~100 mV, somatic ones ~10-40 mV, and under sustained input the baseline
  moves from spike to spike.
The steepest rise of a compartment that fires is its Na upstroke, which the
EPSP does not match, so the criterion is read on the compartments whose
membrane regenerates (labels in SITE_LABELS: "AIS" and "node") and never on
the soma, internodes or dendrites. Their times are still returned, as the
propagation profile. One more guard: a compartment next to the soma, shunted
by it, can rise faster on the EPSP than on a barely-threshold spike, so a
compartment whose steepest rise is no steeper than the soma's is following
the soma and is not eligible for that spike.

Spikes are found on a reference node, by default the most distal one: every
spike propagates there, so a spike is the reference rising `rise` mV above
its resting value (the first sample). Each spike's window runs from the
midpoint to the previous spike to the midpoint to the next, at most REACH
either side of the reference's rise. The reference's steepest rise in it is
the spike's; each compartment's steepest rise is then sought from LEAD before
that to LAG after it, so neither the EPSP ahead of the spike nor the next
input is mistaken for the upstroke. Slopes are those of a cubic spline through
the solver's samples, including samples outside the window. This makes the site
less sensitive to where the steps fall (issue #314). A peak of the slope counts
only if it stands out by more than STAND_OUT of the reference's steepest rise:
a straight rise has no peak, but rounding in the spline makes tiny ones.
The splines leave out samples closer than SPACING to the last one they read; a
spike itself is found on all samples.

For the 45-compartment chain the site is the 1-indexed compartment: 2 or 3 is
the AIS, 5 node 1, 7 node 2 (Morphology.labels names them).
"""

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import interpolate

from msoaxon import _checks, _common, _deprecate, _fast, models, multi, synaptic

SITE_LABELS = ("AIS", "node")  # compartments that can be the initiation site
RISE = 60.0  # a reference spike: this far [mV] above its resting level
# A spike's wide window reaches this far [ms] either side of the reference's
# rise (and no further than the midpoints to the neighbouring spikes). Inside
# it the compartments' steepest rises are sought from LEAD before the
# reference's steepest rise to LAG after it. The AIS leads the last node by
# 0.35-0.4 ms in the 45-compartment chain; much beyond that an EPSP's own peak
# in the AIS starts to pass for the upstroke (the share of spikes that start
# at node 1 or 2 is flat for LEAD 0.4-0.6, then falls: see PYTHON.md).
REACH = 1.5
LEAD = 0.6
LAG = 0.1
PEAK_FRAC = 0.5  # see _steepest
PAD = 8  # samples on each side of a window that its spline goes through
# A slope peak must stand out by this share of the reference's steepest rise
# (2000-2900 mV/ms in the published runs). Rounding in the spline gives even a
# straight rise tiny peaks: up to 2e-8 of that, at the steps of those runs. This
# does not bound the solver's own error. 1e-7 moves no spike of the published
# runs; 1e-6 moves some.
STAND_OUT = 1e-7
# A spline leaves out samples less than this [ms] after its last one: rounding
# of the voltage, 1.4e-14 mV, over a tiny step is a steep slope. It is worst at
# an end of the spline, where a short step next to a long one h sets the curve
# over both: about 1.4e-14 h / SPACING^2, so 1e-5 mV/ms for h = 0.1 ms, against
# the 2e-4 that STAND_OUT asks for.
SPACING = 1e-5
# the groups group_fractions() reports, in its order
GROUPS = ("AIS", "node 1", "node 2", "other")


@dataclasses.dataclass(frozen=True)
class Spike:
    """One spike and where it started.

    Attributes:
        compartment: The 1-indexed initiation site: the eligible
            compartment with the earliest steepest rise.
        time: That compartment's time of steepest rise [ms].
        times: The time of steepest rise of every compartment [ms]
            (n entries, 0-indexed); only the eligible ones compete.
    """

    compartment: int
    time: float
    times: np.ndarray


@dataclasses.dataclass(frozen=True)
class Fractions:
    """The share of spikes starting in each group of compartments.

    Attributes:
        n_spikes: The number of spikes counted.
        ais: Fraction starting in the AIS (labels "AIS").
        node1: Fraction starting at the first node.
        node2: Fraction starting at the second node.
        other: Fraction starting anywhere else.
    """

    n_spikes: int
    ais: float
    node1: float
    node2: float
    other: float

    @property
    def distal(self) -> float:
        """The fraction starting at node 1 or 2 (Lehnert 2014's 5-60%)."""
        return self.node1 + self.node2


def _sites(morph: multi.Morphology, labels: Sequence[str]) -> np.ndarray:
    """Returns the 0-indexed compartments whose label is in `labels`."""
    return np.array(
        [i for i, name in enumerate(morph.labels) if name in labels], dtype=int
    )


def _spaced(t: np.ndarray) -> list[int]:
    """Returns the samples for the splines: the first, and each SPACING later.

    Chosen on the whole run, before any window, so that a window's edge does
    not decide which of several close samples is read.
    """
    keep, last = [], -math.inf
    for i, s in enumerate(np.asarray(t, float).tolist()):
        if s - last >= SPACING:
            keep.append(i)
            last = s
    return keep


def _crossings(t: np.ndarray, v: np.ndarray, level: float) -> np.ndarray:
    """Returns the times v rises through `level`, interpolated linearly."""
    i = np.flatnonzero((v[:-1] < level) & (v[1:] >= level))
    frac = (level - v[i]) / (v[i + 1] - v[i])
    return t[i] + frac * (t[i + 1] - t[i])


def _prominence(slopes: np.ndarray, k: int, top: float) -> float:
    """Returns how far a slope peak stands out from the slopes around it.

    On each side, the fall from the peak to the lowest slope before one that
    is higher than the peak, or before the end; the smaller of the two falls.

    Args:
        slopes: The slope at the samples.
        k: The peak lies between samples k and k + 1.
        top: Its slope.
    """
    top = max(top, slopes[k], slopes[k + 1])  # rounding may put it below
    falls = []
    for side in (slopes[k::-1], slopes[k + 1 :]):
        higher = np.flatnonzero(side > top)
        falls.append(top - (side[: higher[0]] if len(higher) else side).min())
    return min(falls)


def _steepest(
    t: np.ndarray,
    v: np.ndarray,
    lo: float = -math.inf,
    hi: float = math.inf,
    last: bool = False,
    least: float = 0.0,
) -> tuple[float, float]:
    """Returns the time [ms] and slope [mV/ms] of a steep rise of v(t).

    The slope is that of a cubic spline through the samples, PAD of them
    beyond each end of the window. So a peak near an end is found or not by
    its own time, as the spline has it (issue #314).

    Args:
        t: Strictly increasing times.
        v: The voltage at t.
        lo: The window's start [ms].
        hi: Its end [ms].
        last: False takes the steepest rise anywhere, the window's ends
            included. True takes the last peak of the slope that reaches
            PEAK_FRAC of the highest: the upstroke after an EPSP's own, and
            never the rise that is still climbing at the window's edge.
            (nan, -inf) if there is no peak.
        least: With last=True, only peaks that stand out by more than this
            [mV/ms] count (_prominence).
    """
    a = max(int(np.searchsorted(t, lo)) - PAD, 0)
    b = int(np.searchsorted(t, hi, "right")) + PAD
    t, v = t[a:b], v[a:b]
    spline = interpolate.CubicSpline(t, v)
    bend = spline(t, 2)  # linear between samples
    k = np.flatnonzero((bend[:-1] > 0) & (bend[1:] <= 0))
    at = t[k] + bend[k] / (bend[k] - bend[k + 1]) * (t[k + 1] - t[k])
    inside = (at >= lo) & (at <= hi)
    k, at = k[inside], at[inside]
    if not last:
        at = np.array([max(lo, t[0]), *at, min(hi, t[-1])])
    slope = spline(at, 1)
    if last:
        every = spline(t, 1)
        real = [
            s > 0 and _prominence(every, i, s) > least
            for i, s in zip(k, slope, strict=True)
        ]
        at, slope = at[real], slope[real]
        if len(at) == 0:
            return math.nan, -math.inf
        j = np.flatnonzero(slope >= PEAK_FRAC * slope.max())[-1]
    else:
        j = np.argmax(slope)
    return float(at[j]), float(slope[j])


@_deprecate.renamed("initiation.spike_sites")
def find_spikes(
    t: np.ndarray,
    x: np.ndarray,
    morph: multi.Morphology = multi.LUMPED,
    reference: int | None = None,
    rise: float = RISE,
    labels: Sequence[str] = SITE_LABELS,
    lead: float = LEAD,
    *,
    mode: str | None = None,
) -> list[Spike]:
    """Finds the spikes of a run and the compartment each starts in.

    See the module docstring for the criterion.

    Args:
        t: The run's times [ms].
        x: The run's state, compartment voltages in the first columns.
        morph: The morphology the run used.
        reference: The 1-indexed node spikes are detected on; None is the
            most distal compartment whose label is in `labels`.
        rise: A spike is the reference rising this far above its resting
            level, its first sample [mV].
        labels: The labels of the compartments eligible as the site. The
            soma never is: a site must rise faster than it.
        lead: How long before the reference's steepest rise [ms] a
            compartment's steepest rise is sought.
        mode: As in mso_axon: native mode (the default with the fast
            extension) reads the run in Rust (msoaxon_core.find_spikes,
            the same arithmetic with the crate's spline, which is
            scipy's to the bit on x86_64); the other modes in Python.

    Returns:
        One Spike per spike, in time order; empty if there is none.

    Raises:
        ValueError: If no compartment has a label in `labels`, or
            `reference` is out of range or not a whole number, rise or
            lead is nan, t is empty or falls anywhere, or x is not one
            row per time with a column for each compartment of morph. Also
            if a voltage that a slope is read from is not finite. The rest
            of the run is not checked: a run whose reference never rises
            gives no spikes, NaN or not.
    """
    n = morph.n
    _checks.check_run(t, x, n)
    _checks.check_finite_or_inf(rise=rise, lead=lead)
    if reference is not None:
        reference = _checks.whole("reference", reference)
    eligible = _sites(morph, labels)
    if len(eligible) == 0:
        raise ValueError(f"no compartment is labelled any of {tuple(labels)}")
    ref = int(eligible[-1]) if reference is None else reference - 1
    if not 0 <= ref < n:
        raise ValueError(f"reference must be 1..{n}, got {reference}")
    soma = [i for i, name in enumerate(morph.labels) if name == "soma"]
    if _fast.effective(mode) == "native":
        sites, times, every = _fast._ext.find_spikes(
            np.asarray(t, float),
            np.asarray(x, float),
            n,
            [int(c) for c in eligible],
            ref,
            soma[0] if soma else None,
            float(rise),
            float(lead),
        )
        return [
            Spike(c + 1, time, row)
            for c, time, row in zip(sites, times, every, strict=True)
        ]
    # the solver repeats a time at a restart
    new = np.concatenate([[True], np.diff(t) > 0])
    t, v = np.asarray(t)[new], np.asarray(x)[new, :n]
    onsets = _crossings(t, v[:, ref], v[0, ref] + rise)
    keep = _spaced(t)
    if len(onsets) == 0 or len(keep) < 2:
        return []
    ts, vs = t[keep], v[keep]
    edges = np.concatenate([[t[0]], (onsets[:-1] + onsets[1:]) / 2, [t[-1]]])
    spikes = []
    for onset, left, right in zip(onsets, edges[:-1], edges[1:], strict=True):
        lo, hi = max(left, onset - REACH), min(right, onset + REACH)
        if ((t >= lo) & (t <= hi)).sum() < 3:
            continue
        # the reference sits far from the input, so its steepest rise is the
        # spike's; the others' are sought just before it
        t_ref, steepest = _steepest(ts, vs[:, ref], lo, hi)
        start, end = max(lo, t_ref - lead), min(hi, t_ref + LAG)
        if ((t >= start) & (t <= end)).sum() < 3:
            continue
        least = STAND_OUT * steepest
        found = [
            _steepest(ts, vs[:, c], start, end, last=True, least=least)
            for c in range(n)
        ]
        times, slopes = (np.array(a) for a in zip(*found, strict=True))
        # a compartment that rises no faster than the soma did, anywhere in
        # the wide window, is following the EPSP and not firing; the soma is
        # never faster than itself, whatever rounding says
        floor = _steepest(ts, vs[:, soma[0]], lo, hi)[1] if soma else -np.inf
        faster = (slopes > floor) & ~np.isin(np.arange(n), soma[:1])
        firing = eligible[faster[eligible]]
        if len(firing) == 0:  # only if `reference` is not itself eligible
            continue
        first = firing[np.argmin(times[firing])]
        spikes.append(Spike(int(first) + 1, float(times[first]), times))
    return spikes


@_deprecate.renamed("initiation.site_fractions")
def group_fractions(
    spikes: Sequence[Spike], morph: multi.Morphology = multi.LUMPED
) -> Fractions:
    """Sorts spikes into AIS / node 1 / node 2 / other, by label.

    Node 1 is the first compartment labelled "node" along the axon, node 2
    the second.

    Args:
        spikes: find_spikes' result.
        morph: The morphology the run used.

    Returns:
        The fractions; all nan if there are no spikes.
    """
    ais = set(_sites(morph, ("AIS",)) + 1)
    nodes = _sites(morph, ("node",)) + 1
    where = {int(nodes[0]): "node 1", int(nodes[1]): "node 2"}
    where.update(dict.fromkeys((int(c) for c in ais), "AIS"))
    counts = dict.fromkeys(GROUPS, 0)
    for s in spikes:
        counts[where.get(s.compartment, "other")] += 1
    total = len(spikes)
    share = {g: c / total if total else float("nan") for g, c in counts.items()}
    return Fractions(
        n_spikes=total,
        ais=share["AIS"],
        node1=share["node 1"],
        node2=share["node 2"],
        other=share["other"],
    )


@_deprecate.renamed("initiation.initiation_fractions")
def sustained_input(
    freq: float = 350.0,
    g_e: float = 1.3e7,
    t_end: float = 100.0,
    random_in: int = 1396,
    morph: multi.Morphology | None = None,
    *,
    v0: float = -68.0,
    node: int = 3,
    model_type: str = "active-full",
    **model_kw: Any,
) -> Fractions:
    """Runs the model on sustained Synaptic input and reads where it fires.

    The input is the gammatone-filtered noise of synaptic.synaptic at
    `freq`, on from 5 ms (_common.START) to the end of the run, into the
    soma.

    Args:
        freq: The input's centre frequency [Hz].
        g_e: The EPSG conductance (SynParams.gE).
        t_end: The run's length [ms]; 100 ms gives ~20 spikes at the
            defaults.
        random_in: The noise seed (SynParams.random_in).
        morph: The morphology; default the one mem was built for, else
            multi.LUMPED.
        v0: Initial potential [mV].
        node: mso_axon's node.
        model_type: Which channels are active.
        **model_kw: Further mso_axon keywords (mem, mode, ...).

    Returns:
        The fractions of spikes by site.
    """
    mem = model_kw.get("mem")
    morph = morph or (mem.morph if mem is not None else multi.LUMPED)
    syn = synaptic.SynParams(
        t_end=t_end, freq=freq, gE=g_e, random_in=random_in
    )
    t, x = multi.mso_axon(
        "Synaptic",
        _common.START,
        t_end,
        0.0,
        node,
        model_type,
        t_end,
        v0,
        1,
        syn=syn,
        morph=morph,
        **model_kw,
    )
    spikes = find_spikes(t, x, morph, mode=model_kw.get("mode"))
    return group_fractions(spikes, morph)


# The new API (plan row 15a): the functions above under new names; each
# computes what its old function does. Fractions is kept as the result.


def spike_sites(
    t: np.ndarray,
    x: np.ndarray,
    morph: multi.Morphology | None = None,
    *,
    reference: int | None = None,
    rise: float = RISE,
    labels: Sequence[str] = SITE_LABELS,
    lead: float = LEAD,
) -> list[Spike]:
    """A run's spikes and the compartment each starts in: find_spikes().

    morph None is multi.LUMPED; see find_spikes() for the rest.
    """
    morph = morph or multi.LUMPED
    return find_spikes(t, x, morph, reference, rise, labels, lead)


def site_fractions(
    spikes: Sequence[Spike], morph: multi.Morphology | None = None
) -> Fractions:
    """The share of spikes by site: group_fractions(); morph None is LUMPED."""
    return group_fractions(spikes, morph or multi.LUMPED)


def initiation_fractions(
    cell: models.Multi,
    *,
    freq: float = 350.0,
    g_e: float = 1.3e7,
    t_end: float = 100.0,
    random_in: int = 1396,
) -> Fractions:
    """Where spikes start under sustained input: sustained_input() on cell.

    One run of the 45-compartment model; see sustained_input(). cell.node
    is only range-checked: mso_axon reads node to stop on a spike, which
    this run never does, so no valid node changes the result.

    Raises:
        TypeError: If cell is not a Multi.
        ValueError: If cell.node is out of range.
    """
    if not isinstance(cell, models.Multi):
        raise TypeError(f"initiation_fractions needs a Multi, got {cell!r}")
    _, v0, node, kw = models._args(cell)
    return sustained_input(freq, g_e, t_end, random_in, v0=v0, node=node, **kw)
